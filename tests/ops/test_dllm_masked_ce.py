# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the per-token weighted cross-entropy op (``cross_entropy_loss``, ``weighted``).

Pins both ``eager`` (logits and fused linear+CE) and ``chunk_loss`` (chunked
fused linear+CE) against an independent implementation of the masked-CE recipe::

    token_loss = CE(logits[mask], target[mask], reduction='none') / p_mask[mask]
    ce_loss    = sum(token_loss / answer_lengths[mask]) / B

with ``loss_weight_i = 1/(p_mask_i * answer_length_i)`` and ``num_samples=B``.
"""

import pytest
import torch
import torch.nn.functional as F

from veomni.ops import VeomniOp
from veomni.utils.device import get_device_type


IGNORE = -100

_WEIGHTED_EAGER = VeomniOp("cross_entropy_loss", "weighted", "eager")
_WEIGHTED_CHUNK = VeomniOp("cross_entropy_loss", "weighted", "chunk_loss")

_ACTIVE_DEVICE = get_device_type()
_TEST_DEVICES = ["cpu"] if _ACTIVE_DEVICE == "cpu" else ["cpu", _ACTIVE_DEVICE]


def _dllm_recipe_loss(logits, input_ids, masked, p_mask, answer_lengths, batch_size, softcapping=None):
    """Reference masked-CE (no shift, masked positions only)."""
    logits_f = logits.reshape(-1, logits.shape[-1]).float()
    if softcapping is not None:
        logits_f = torch.tanh(logits_f / softcapping) * softcapping
    ids = input_ids.reshape(-1)
    m = masked.reshape(-1)
    pmf = p_mask.reshape(-1)
    alf = answer_lengths.reshape(-1)

    token_loss = F.cross_entropy(logits_f[m], ids[m], reduction="none") / pmf[m]
    return (token_loss / alf[m]).sum() / batch_size


def _build_batch(seed=0, device="cpu"):
    torch.manual_seed(seed)
    b, length, hidden_dim, vocab = 2, 6, 8, 16
    hidden = torch.randn(b, length, hidden_dim, dtype=torch.float32, device=device)
    weight = torch.randn(vocab, hidden_dim, dtype=torch.float32, device=device)
    logits = F.linear(hidden, weight)
    input_ids = torch.randint(0, vocab, (b, length), device=device)

    # Per-sample mask ratio and answer length (the prompt is positions [0:prompt_len)).
    p_mask = torch.tensor([0.4, 0.7], device=device)  # t_s per sample
    prompt_lens = torch.tensor([2, 3], device=device)
    answer_lengths = (length - prompt_lens).float()  # N_s

    # Mask a subset of the answer region per sample.
    masked = torch.zeros(b, length, dtype=torch.bool, device=device)
    masked[0, 3] = True
    masked[0, 5] = True
    masked[1, 4] = True

    # labels: original id at masked positions, IGNORE elsewhere.
    labels = torch.full((b, length), IGNORE, dtype=torch.long, device=device)
    labels[masked] = input_ids[masked]

    # loss_weight_i = 1 / (t_s * N_s), broadcast per sample.
    p_mask_full = p_mask[:, None].expand(b, length)
    answer_len_full = answer_lengths[:, None].expand(b, length)

    return hidden, weight, logits, input_ids, labels, masked, p_mask_full, answer_len_full, b


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize("softcapping", [None, 30.0])
def test_matches_dllm_masked_ce_recipe(device, softcapping):
    hidden, weight, logits, input_ids, labels, masked, p_mask_full, answer_len_full, b = _build_batch(device=device)
    lw = 1.0 / (p_mask_full * answer_len_full)

    ref = _dllm_recipe_loss(logits, input_ids, masked, p_mask_full, answer_len_full, b, softcapping=softcapping)
    got_logits = _WEIGHTED_EAGER(
        logits, labels, logits.new_empty(0), lw, ignore_index=IGNORE, softcapping=softcapping, num_samples=b
    )
    got_eager = _WEIGHTED_EAGER(
        hidden, labels, weight, lw, ignore_index=IGNORE, softcapping=softcapping, num_samples=b
    )
    got_chunk = _WEIGHTED_CHUNK(
        hidden, labels, weight, lw, ignore_index=IGNORE, softcapping=softcapping, num_samples=b, chunk_size=3
    )
    torch.testing.assert_close(got_logits, ref)
    torch.testing.assert_close(got_eager, ref)
    torch.testing.assert_close(got_chunk, ref)


def test_sum_vs_mean_reduction():
    hidden, weight, logits, _, labels, _, p_mask_full, answer_len_full, b = _build_batch()
    lw = 1.0 / (p_mask_full * answer_len_full)

    s = _WEIGHTED_EAGER(logits, labels, logits.new_empty(0), lw, ignore_index=IGNORE)
    m = _WEIGHTED_EAGER(logits, labels, logits.new_empty(0), lw, ignore_index=IGNORE, num_samples=b)
    torch.testing.assert_close(m, s / b)

    s_chunk = _WEIGHTED_CHUNK(hidden, labels, weight, lw, ignore_index=IGNORE, chunk_size=4)
    m_chunk = _WEIGHTED_CHUNK(hidden, labels, weight, lw, ignore_index=IGNORE, num_samples=b, chunk_size=4)
    torch.testing.assert_close(m_chunk, s_chunk / b)
    torch.testing.assert_close(s_chunk, s)


def test_ignore_positions_excluded():
    """Garbage logits at IGNORE positions must not change the loss."""
    _, _, logits, _, labels, masked, p_mask_full, answer_len_full, _ = _build_batch()
    lw = 1.0 / (p_mask_full * answer_len_full)

    base = _WEIGHTED_EAGER(logits, labels, logits.new_empty(0), lw, ignore_index=IGNORE)

    corrupted = logits.clone()
    corrupted[~masked] += 1000.0  # only non-loss positions
    after = _WEIGHTED_EAGER(corrupted, labels, corrupted.new_empty(0), lw, ignore_index=IGNORE)
    torch.testing.assert_close(base, after)


def test_weighting_scales_contribution():
    """Doubling every weight doubles the (linear) weighted sum."""
    _, _, logits, _, labels, _, p_mask_full, answer_len_full, _ = _build_batch()
    lw = 1.0 / (p_mask_full * answer_len_full)

    s1 = _WEIGHTED_EAGER(logits, labels, logits.new_empty(0), lw, ignore_index=IGNORE)
    s2 = _WEIGHTED_EAGER(logits, labels, logits.new_empty(0), 2.0 * lw, ignore_index=IGNORE)
    torch.testing.assert_close(s2, 2.0 * s1)


@pytest.mark.parametrize("device", _TEST_DEVICES)
@pytest.mark.parametrize("softcapping", [None, 30.0])
def test_eager_and_chunk_loss_gradients_match(device, softcapping):
    hidden, weight, _, _, labels, _, p_mask_full, answer_len_full, b = _build_batch(seed=7, device=device)
    lw = 1.0 / (p_mask_full * answer_len_full)

    h_e = hidden.clone().requires_grad_(True)
    w_e = weight.clone().requires_grad_(True)
    loss_e = _WEIGHTED_EAGER(h_e, labels, w_e, lw, ignore_index=IGNORE, softcapping=softcapping, num_samples=b)
    loss_e.backward()

    h_c = hidden.clone().requires_grad_(True)
    w_c = weight.clone().requires_grad_(True)
    loss_c = _WEIGHTED_CHUNK(
        h_c, labels, w_c, lw, ignore_index=IGNORE, softcapping=softcapping, num_samples=b, chunk_size=3
    )
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_e)
    torch.testing.assert_close(h_c.grad, h_e.grad)
    torch.testing.assert_close(w_c.grad, w_e.grad)


def test_no_masked_token_returns_zero_with_grad():
    torch.manual_seed(1)
    logits = torch.randn(2, 4, 8, requires_grad=True)
    labels = torch.full((2, 4), IGNORE, dtype=torch.long)
    lw = torch.ones(2, 4)

    loss = _WEIGHTED_EAGER(logits, labels, logits.new_empty(0), lw, ignore_index=IGNORE)
    assert loss.item() == 0.0
    loss.backward()  # graph must be intact
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad) == 0

    hidden = torch.randn(2, 4, 6, requires_grad=True)
    weight = torch.randn(8, 6, requires_grad=True)
    loss_chunk = _WEIGHTED_CHUNK(hidden, labels, weight, lw, ignore_index=IGNORE, chunk_size=3)
    assert loss_chunk.item() == 0.0
    loss_chunk.backward()
    assert hidden.grad is not None and torch.count_nonzero(hidden.grad) == 0
    assert weight.grad is not None and torch.count_nonzero(weight.grad) == 0


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_chunk_loss_compatible_with_saved_tensors_hooks(device):
    """Chunked weighted CE suspends outer saved-tensor hooks around torch.func."""
    hidden, weight, _, _, labels, _, p_mask_full, answer_len_full, _ = _build_batch(seed=11, device=device)
    lw = 1.0 / (p_mask_full * answer_len_full)
    h = hidden.clone().requires_grad_(True)
    w = weight.clone().requires_grad_(True)
    packed_shapes = []
    with torch.autograd.graph.saved_tensors_hooks(lambda x: (packed_shapes.append(x.shape), x)[1], lambda x: x):
        loss = _WEIGHTED_CHUNK(h, labels, w, lw, ignore_index=IGNORE, softcapping=30.0, chunk_size=3)
        loss.backward()
    assert h.grad is not None and w.grad is not None and len(packed_shapes) > 0


@pytest.mark.parametrize("device", _TEST_DEVICES)
def test_chunk_loss_accumulates_bf16_weight_grad_in_fp32(device):
    """Accumulating many BF16 chunks must not saturate at BF16 ULP=1 rounding boundaries."""
    hidden = torch.ones(1024, 1, dtype=torch.bfloat16, device=device)
    weight = torch.zeros(2, 1, dtype=torch.bfloat16, device=device, requires_grad=True)
    labels = torch.zeros(1024, dtype=torch.long, device=device)
    lw = torch.ones(1024, dtype=torch.float32, device=device)

    loss = _WEIGHTED_CHUNK(hidden, labels, weight, lw, ignore_index=IGNORE, chunk_size=1)
    loss.backward()
    assert weight.grad is not None and weight.grad.dtype == torch.bfloat16
    torch.testing.assert_close(
        weight.grad.float(), torch.tensor([[-512.0], [512.0]], device=device), atol=1e-2, rtol=1e-2
    )
