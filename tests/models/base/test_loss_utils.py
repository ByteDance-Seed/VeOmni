# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Model-facing causal-LM and sequence-classification loss policy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.loss.loss_utils import fixed_cross_entropy

import veomni.models.loss_utils.cross_entropy_loss as loss_utils
from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.models.loss_utils import ForCausalLMLoss, ForSequenceClassificationLoss
from veomni.ops import VeomniOp


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


IGNORE_INDEX = -100
VOCAB = 16
HIDDEN = 8


class _RecordingOp:
    def __init__(self, inner: VeomniOp) -> None:
        self.inner = inner
        self.labels: Tensor | None = None
        self.kwargs: dict | None = None

    def __call__(self, hidden: Tensor, labels: Tensor, weight: Tensor, **kwargs):
        self.labels = labels.detach().clone()
        self.kwargs = dict(kwargs)
        return self.inner(hidden, labels, weight, **kwargs)


def _hf_fused_ce(hidden: Tensor, weight: Tensor, target: Tensor) -> Tensor:
    hidden_flat = hidden.reshape(-1, hidden.shape[-1])
    logits = F.linear(hidden_flat, weight).float()
    return fixed_cross_entropy(logits, target.reshape(-1), ignore_index=IGNORE_INDEX)


def _packed_targets() -> tuple[Tensor, Tensor, Tensor]:
    """Two packed length-3 segments.

    Naive causal shift of the concatenated labels would train across the
    segment boundary. The pre-shifted target marks each segment tail as
    ``ignore_index``.
    """
    labels = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    naive_shift = torch.tensor([[2, 3, 4, 5, 6, IGNORE_INDEX]], dtype=torch.long)
    packed_shift = torch.tensor([[2, 3, IGNORE_INDEX, 5, 6, IGNORE_INDEX]], dtype=torch.long)
    return labels, naive_shift, packed_shift


def test_packed_shift_labels_match_hf_loss_and_grads(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(0)
    _labels, naive_shift, packed_shift = _packed_targets()
    hidden = torch.randn(1, 6, HIDDEN, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32, requires_grad=True)

    hidden_h = hidden.detach().clone().requires_grad_(True)
    weight_h = weight.detach().clone().requires_grad_(True)
    expected = _hf_fused_ce(hidden_h, weight_h, packed_shift)
    expected.backward()

    hidden_o = hidden.detach().clone().requires_grad_(True)
    weight_o = weight.detach().clone().requires_grad_(True)
    op = _RecordingOp(VeomniOp("cross_entropy_loss", "standard", "eager"))
    loss, _logits, _aux = ForCausalLMLoss(
        hidden_states=hidden_o,
        weights=weight_o,
        labels=_labels,
        shift_labels=packed_shift,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    assert op.kwargs is not None
    assert "shift_labels" not in op.kwargs
    assert "loss_reduction_group" not in op.kwargs
    torch.testing.assert_close(op.labels, packed_shift.reshape(-1))
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    loss.backward()
    torch.testing.assert_close(hidden_o.grad, hidden_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(weight_o.grad, weight_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)

    naive = _hf_fused_ce(hidden.detach(), weight.detach(), naive_shift)
    assert not torch.allclose(expected.detach(), naive, atol=EAGER_ATOL, rtol=EAGER_RTOL)


@pytest.mark.parametrize("fused", [False, True], ids=["logits", "hidden_states"])
def test_causal_loss_with_sliced_next_token_inputs(monkeypatch, fused):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(0)
    hidden = torch.randn(2, 5, HIDDEN, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, requires_grad=True)
    labels = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, IGNORE_INDEX]])

    if fused:
        inputs = {"hidden_states": hidden[:, :-1], "weights": weight}
    else:
        inputs = {"logits": F.linear(hidden, weight)[:, :-1]}
    loss, _, _ = ForCausalLMLoss(shift_labels=labels[:, 1:], **inputs)

    logits = F.linear(hidden[:, :-1], weight)
    expected = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:])
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(
        torch.autograd.grad(loss, (hidden, weight)),
        torch.autograd.grad(expected, (hidden, weight)),
        atol=EAGER_GRAD_ATOL,
        rtol=EAGER_GRAD_RTOL,
    )


def test_shift_labels_win_when_sp_enabled(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=True))
    recorded: dict = {}

    def fake_reduce(loss: Tensor, num_valid_tokens: Tensor, group=None) -> Tensor:
        recorded["num_valid_tokens"] = int(num_valid_tokens.detach())
        recorded["group"] = group
        return loss

    monkeypatch.setattr(loss_utils, "reduce_sequence_parallel_loss", fake_reduce)

    torch.manual_seed(1)
    labels, _naive_shift, packed_shift = _packed_targets()
    hidden = torch.randn(1, 6, HIDDEN, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32, requires_grad=True)

    hidden_h = hidden.detach().clone().requires_grad_(True)
    weight_h = weight.detach().clone().requires_grad_(True)
    expected = _hf_fused_ce(hidden_h, weight_h, packed_shift)
    expected.backward()

    hidden_o = hidden.detach().clone().requires_grad_(True)
    weight_o = weight.detach().clone().requires_grad_(True)
    op = _RecordingOp(VeomniOp("cross_entropy_loss", "standard", "eager"))
    loss, _logits, _aux = ForCausalLMLoss(
        hidden_states=hidden_o,
        weights=weight_o,
        labels=labels,
        shift_labels=packed_shift,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    torch.testing.assert_close(op.labels, packed_shift.reshape(-1))
    assert recorded["num_valid_tokens"] == int((packed_shift != IGNORE_INDEX).sum())
    assert recorded["num_valid_tokens"] != int((labels != IGNORE_INDEX).sum())
    assert recorded["group"] is None
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    loss.backward()
    torch.testing.assert_close(hidden_o.grad, hidden_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(weight_o.grad, weight_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_explicit_reduction_group_without_sp(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    recorded: dict = {}
    sentinel_group = object()

    def fake_reduce(loss: Tensor, num_valid_tokens: Tensor, group=None) -> Tensor:
        recorded["num_valid_tokens"] = int(num_valid_tokens.detach())
        recorded["group"] = group
        return loss

    monkeypatch.setattr(loss_utils, "reduce_sequence_parallel_loss", fake_reduce)

    torch.manual_seed(2)
    _labels, _naive_shift, packed_shift = _packed_targets()
    hidden = torch.randn(1, 6, HIDDEN, dtype=torch.float32)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32)
    op = _RecordingOp(VeomniOp("cross_entropy_loss", "standard", "eager"))

    ForCausalLMLoss(
        hidden_states=hidden,
        weights=weight,
        labels=None,
        shift_labels=packed_shift,
        ignore_index=IGNORE_INDEX,
        op=op,
        loss_reduction_group=sentinel_group,
    )
    assert recorded["group"] is sentinel_group
    assert recorded["num_valid_tokens"] == int((packed_shift != IGNORE_INDEX).sum())
    assert op.kwargs is not None
    assert "loss_reduction_group" not in op.kwargs


def test_no_reduce_when_sp_off_and_group_missing(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))

    def fail_reduce(*_args, **_kwargs):
        raise AssertionError("reduction must stay off when SP is off and no group is given")

    monkeypatch.setattr(loss_utils, "reduce_sequence_parallel_loss", fail_reduce)

    labels, naive_shift, _packed_shift = _packed_targets()
    hidden = torch.randn(1, 6, HIDDEN, dtype=torch.float32)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32)
    op = _RecordingOp(VeomniOp("cross_entropy_loss", "standard", "eager"))
    ForCausalLMLoss(
        hidden_states=hidden,
        weights=weight,
        labels=labels,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    torch.testing.assert_close(op.labels, naive_shift.reshape(-1))


def test_sp_without_shift_labels_uses_collator_labels(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=True))
    monkeypatch.setattr(loss_utils, "reduce_sequence_parallel_loss", lambda loss, *_args, **_kwargs: loss)

    _labels, naive_shift, _packed_shift = _packed_targets()
    hidden = torch.randn(1, 6, HIDDEN, dtype=torch.float32)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32)
    op = _RecordingOp(VeomniOp("cross_entropy_loss", "standard", "eager"))
    ForCausalLMLoss(
        hidden_states=hidden,
        weights=weight,
        labels=naive_shift,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    torch.testing.assert_close(op.labels, naive_shift.reshape(-1))


def test_causal_logits_path_matches_hf_and_returns_flattened_logits(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(5)
    logits = torch.randn(2, 4, VOCAB, requires_grad=True)
    labels = torch.randint(0, VOCAB, (2, 4))
    shifted = F.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:].contiguous()

    loss, out_logits, aux = ForCausalLMLoss(
        logits=logits,
        labels=labels,
        vocab_size=VOCAB,
        op=VeomniOp("cross_entropy_loss", "standard", "eager"),
    )

    expected = fixed_cross_entropy(logits.float().view(-1, VOCAB), shifted.view(-1))
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(out_logits, logits.float().view(-1, VOCAB))
    assert aux is None


def test_causal_logprobs_dispatch_returns_aux_without_calling_ce(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    hidden = torch.randn(1, 3, HIDDEN)
    weight = torch.randn(VOCAB, HIDDEN)
    labels = torch.tensor([[1, 2, 3]])
    expected_log_probs = torch.randn(1, 3)
    expected_entropy = torch.rand(1, 3)
    seen = {}

    def fake_chunk_logprobs(*args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return expected_log_probs, expected_entropy

    class FailOp:
        def __call__(self, *_args, **_kwargs):
            raise AssertionError("plain CE op must not run on return_log_probs=True")

    monkeypatch.setattr(loss_utils, "chunk_logprobs_function", fake_chunk_logprobs)
    loss, logits, aux = ForCausalLMLoss(
        hidden_states=hidden,
        weights=weight,
        labels=labels,
        return_log_probs=True,
        temperature=0.7,
        chunk_size=2,
        op=FailOp(),
    )

    assert loss is None and logits is None
    assert aux is not None
    assert aux.log_probs is expected_log_probs
    assert aux.entropy is expected_entropy
    assert seen["args"] == (hidden, weight, labels)
    assert seen["kwargs"]["temperature"] == 0.7
    assert seen["kwargs"]["chunk_size"] == 2


def test_causal_topk_teacher_tensors_must_be_paired(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    with pytest.raises(ValueError, match="must be provided together"):
        ForCausalLMLoss(
            hidden_states=torch.randn(1, 3, HIDDEN),
            weights=torch.randn(VOCAB, HIDDEN),
            labels=torch.tensor([[1, 2, 3]]),
            return_log_probs=True,
            teacher_topk_ids=torch.zeros(1, 3, 2, dtype=torch.long),
        )


def test_seqcls_logits_path_matches_hf(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(6)
    logits = torch.randn(2, 3, 5, requires_grad=True)
    labels = torch.tensor([[IGNORE_INDEX, 1, IGNORE_INDEX], [2, IGNORE_INDEX, 4]])

    loss, out_logits, aux = ForSequenceClassificationLoss(
        logits=logits,
        labels=labels,
        num_labels=5,
        op=VeomniOp("cross_entropy_loss", "standard", "eager"),
    )

    expected = fixed_cross_entropy(logits.float().view(-1, 5), labels.view(-1))
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(out_logits, logits.float().view(-1, 5))
    assert aux is None


@pytest.mark.parametrize("impl", ["eager", "chunk_loss"])
def test_seqcls_hidden_weight_path_matches_hf_and_does_not_materialize_output_logits(monkeypatch, impl):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(7)
    hidden = torch.randn(2, 3, HIDDEN, requires_grad=True)
    weight = torch.randn(5, HIDDEN, requires_grad=True)
    labels = torch.tensor([[IGNORE_INDEX, 1, IGNORE_INDEX], [2, IGNORE_INDEX, 4]])

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    expected = fixed_cross_entropy(F.linear(hidden_ref.view(-1, HIDDEN), weight_ref), labels.view(-1))
    expected.backward()

    loss, out_logits, aux = ForSequenceClassificationLoss(
        labels=labels,
        num_labels=5,
        hidden_states=hidden,
        weights=weight,
        op=VeomniOp("cross_entropy_loss", "standard", impl),
    )
    loss.backward()

    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert out_logits is None
    assert aux is None


def test_seqcls_prefers_fused_inputs_and_preserves_caller_logits(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    logits = torch.randn(1, 3, 5)
    hidden = torch.randn(1, 3, HIDDEN)
    weight = torch.randn(5, HIDDEN)
    labels = torch.tensor([[IGNORE_INDEX, 1, 2]])
    op = _RecordingOp(VeomniOp("cross_entropy_loss", "standard", "eager"))

    loss, out_logits, _aux = ForSequenceClassificationLoss(
        logits=logits,
        labels=labels,
        num_labels=5,
        hidden_states=hidden,
        weights=weight,
        op=op,
    )

    expected = fixed_cross_entropy(F.linear(hidden.view(-1, HIDDEN), weight), labels.view(-1))
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(out_logits, logits.float().view(-1, 5))


def test_seqcls_sp_reduces_with_valid_target_count(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=True))
    seen = {}

    def fake_reduce(loss, num_valid_tokens):
        seen["num_valid_tokens"] = int(num_valid_tokens)
        return loss

    monkeypatch.setattr(loss_utils, "reduce_sequence_parallel_loss", fake_reduce)
    ForSequenceClassificationLoss(
        logits=torch.randn(1, 4, 3),
        labels=torch.tensor([[0, IGNORE_INDEX, 1, IGNORE_INDEX]]),
        num_labels=3,
        op=VeomniOp("cross_entropy_loss", "standard", "eager"),
    )
    assert seen["num_valid_tokens"] == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"logits": torch.zeros(1, 2, 3), "labels": None, "num_labels": 3}, "labels must be provided"),
        ({"logits": torch.zeros(1, 2, 3), "labels": torch.zeros(1, 2, dtype=torch.long)}, "num_labels"),
        ({"labels": torch.zeros(1, 2, dtype=torch.long), "num_labels": 3}, "Either hidden_states or logits"),
    ],
)
def test_seqcls_validates_required_inputs(monkeypatch, kwargs, message):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    with pytest.raises(ValueError, match=message):
        ForSequenceClassificationLoss(**kwargs)


@pytest.mark.parametrize("impl", ["chunk_loss", "eager", None])
def test_chunk_loss_logits_bias_matches_reference_loss_and_grads(monkeypatch, impl):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(42)
    shift_labels = torch.tensor([[IGNORE_INDEX, 2, 5, IGNORE_INDEX, 7, 1, 9]], dtype=torch.long)
    hidden = torch.randn(1, 7, HIDDEN, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(1, 7, VOCAB, dtype=torch.float32, requires_grad=True)

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    logits_ref = F.linear(hidden_ref.reshape(-1, HIDDEN), weight_ref).float() + bias_ref.reshape(-1, VOCAB).float()
    expected = fixed_cross_entropy(logits_ref, shift_labels.reshape(-1), ignore_index=IGNORE_INDEX)
    expected.backward()

    op = None if impl is None else VeomniOp("cross_entropy_loss", "standard", impl)
    loss, out_logits, aux = ForCausalLMLoss(
        logits=None,
        labels=None,
        shift_labels=shift_labels,
        vocab_size=VOCAB,
        hidden_states=hidden,
        weights=weight,
        logits_bias=bias,
        chunk_size=2,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    assert out_logits is None
    assert aux is None
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    loss.backward()
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(bias.grad, bias_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_chunk_loss_logits_bias_all_ignored_returns_zero_with_zero_grads(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    shift_labels = torch.full((1, 4), IGNORE_INDEX, dtype=torch.long)
    hidden = torch.randn(1, 4, HIDDEN, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(1, 4, VOCAB, dtype=torch.float32, requires_grad=True)

    op = VeomniOp("cross_entropy_loss", "standard", "chunk_loss")
    loss, _, _ = ForCausalLMLoss(
        logits=None,
        labels=None,
        shift_labels=shift_labels,
        vocab_size=VOCAB,
        hidden_states=hidden,
        weights=weight,
        logits_bias=bias,
        chunk_size=2,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    assert loss.item() == 0.0
    loss.backward()
    assert hidden.grad is not None and torch.count_nonzero(hidden.grad) == 0
    assert weight.grad is not None and torch.count_nonzero(weight.grad) == 0
    assert bias.grad is not None and torch.count_nonzero(bias.grad) == 0


def test_logits_bias_rejects_unsupported_op_and_mismatched_rows(monkeypatch):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    hidden = torch.randn(1, 4, HIDDEN)
    weight = torch.randn(VOCAB, HIDDEN)
    labels = torch.ones(1, 4, dtype=torch.long)
    bias = torch.randn(1, 4, VOCAB)

    with pytest.raises(NotImplementedError, match="logits_bias is only supported"):
        ForCausalLMLoss(
            hidden_states=hidden,
            weights=weight,
            labels=labels,
            logits_bias=bias,
            op=SimpleNamespace(impl="liger_kernel"),
        )

    with pytest.raises(ValueError, match="logits_bias rows"):
        ForCausalLMLoss(
            hidden_states=hidden,
            weights=weight,
            labels=labels,
            logits_bias=torch.randn(1, 3, VOCAB),
            op=VeomniOp("cross_entropy_loss", "standard", "chunk_loss"),
        )

    with pytest.raises(ValueError, match="logits_bias_weight requires logits_bias"):
        ForCausalLMLoss(
            hidden_states=hidden,
            weights=weight,
            labels=labels,
            logits_bias_weight=torch.randn(VOCAB, 4),
            op=VeomniOp("cross_entropy_loss", "standard", "chunk_loss"),
        )

    with pytest.raises(ValueError, match="logits_bias_weight shape"):
        ForCausalLMLoss(
            hidden_states=hidden,
            weights=weight,
            labels=labels,
            logits_bias=torch.randn(1, 4, 4),
            logits_bias_weight=torch.randn(VOCAB, 5),
            op=VeomniOp("cross_entropy_loss", "standard", "chunk_loss"),
        )


@pytest.mark.parametrize("impl", ["chunk_loss", "eager", None])
def test_factored_logits_bias_weight_matches_reference_loss_and_grads(monkeypatch, impl):
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: SimpleNamespace(sp_enabled=False))
    torch.manual_seed(42)
    rank = 4
    shift_labels = torch.tensor([[IGNORE_INDEX, 2, 5, IGNORE_INDEX, 7, 1, 9]], dtype=torch.long)
    hidden = torch.randn(1, 7, HIDDEN, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, dtype=torch.float32, requires_grad=True)
    bias_embed = torch.randn(1, 7, rank, dtype=torch.float32, requires_grad=True)
    bias_weight = torch.randn(VOCAB, rank, dtype=torch.float32, requires_grad=True)

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_embed_ref = bias_embed.detach().clone().requires_grad_(True)
    bias_weight_ref = bias_weight.detach().clone().requires_grad_(True)
    logits_ref = (
        F.linear(hidden_ref.reshape(-1, HIDDEN), weight_ref).float()
        + F.linear(bias_embed_ref.reshape(-1, rank), bias_weight_ref).float()
    )
    expected = fixed_cross_entropy(logits_ref, shift_labels.reshape(-1), ignore_index=IGNORE_INDEX)
    expected.backward()

    op = None if impl is None else VeomniOp("cross_entropy_loss", "standard", impl)
    loss, out_logits, aux = ForCausalLMLoss(
        logits=None,
        labels=None,
        shift_labels=shift_labels,
        vocab_size=VOCAB,
        hidden_states=hidden,
        weights=weight,
        logits_bias=bias_embed,
        logits_bias_weight=bias_weight,
        chunk_size=2,
        ignore_index=IGNORE_INDEX,
        op=op,
    )
    assert out_logits is None
    assert aux is None
    torch.testing.assert_close(loss, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    loss.backward()
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(bias_embed.grad, bias_embed_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    torch.testing.assert_close(bias_weight.grad, bias_weight_ref.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
