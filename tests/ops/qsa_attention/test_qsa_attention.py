# Copyright 2026 ByteDance Ltd. and/or its affiliates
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

"""Qwen4-Exp QSA rows: eager reference parity, accelerator kernels, and dispatch guards."""

import copy
import importlib
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.configuration_base import as_veomni_config
from veomni.ops import resolve_op
from veomni.ops.kernels.qsa_attention.standard import tilelang, triton
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


DEVICE = get_device_type()
_VENDOR_PACKAGE = "veomni.ops.kernels.qsa_attention.vendor"


def _require_tilelang_cuda():
    pytest.importorskip("tilelang")
    if torch.version.hip is not None or not IS_CUDA_AVAILABLE:
        pytest.skip("Qwen4-Exp TileLang kernels require an NVIDIA CUDA GPU")


def _tilelang_qsa():
    _require_tilelang_cuda()
    return resolve_op("qsa_attention", "standard", "tilelang").wrapper


def _triton_qsa():
    if torch.version.hip is None or not IS_CUDA_AVAILABLE:
        pytest.skip("Triton QSA requires AMD ROCm")
    return resolve_op("qsa_attention", "standard", "triton").wrapper


def _eager_qsa():
    return resolve_op("qsa_attention", "standard", "eager").wrapper


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_vendor_package_does_not_import_tilelang_eagerly():
    sys.modules.pop(_VENDOR_PACKAGE, None)
    before = "tilelang" in sys.modules

    importlib.import_module(_VENDOR_PACKAGE)

    assert ("tilelang" in sys.modules) is before


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_triton_qsa_validates_before_importing_kernels():
    module = f"{_VENDOR_PACKAGE}.triton_qsa"
    before = module in sys.modules
    x = torch.zeros(1, 1, 4, 16, dtype=torch.bfloat16, device="cpu")
    ids = torch.zeros(1, 4, 1, dtype=torch.int32, device="cpu")
    with pytest.raises(TypeError, match="bfloat16"):
        triton.wrapper(x.float(), x, x, ids, scaling=0.25)
    with pytest.raises(ValueError, match="AMD ROCm"):
        triton.wrapper(x, x, x, ids, scaling=0.25)
    assert (module in sys.modules) is before


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_eager_full_causal_selection_matches_hf_eager_attention():
    from transformers.models.qwen4_exp.modeling_qwen4_exp import eager_attention_forward

    torch.manual_seed(0)
    batch, heads, kv_heads, seq_len, dim = 2, 4, 2, 7, 8
    query = torch.randn(batch, heads, seq_len, dim)
    key = torch.randn(batch, kv_heads, seq_len, dim)
    value = torch.randn(batch, kv_heads, seq_len, dim)
    positions = torch.arange(seq_len)
    indices = torch.where(positions[None, :] <= positions[:, None], positions[None, :], -1)
    indices = indices.expand(batch, seq_len, seq_len).to(torch.int32)
    causal_mask = torch.triu(torch.full((batch, 1, seq_len, seq_len), float("-inf")), diagonal=1)
    module = SimpleNamespace(num_key_value_groups=heads // kv_heads, training=False)

    expected, _ = eager_attention_forward(module, query, key, value, causal_mask, scaling=dim**-0.5)
    actual, _ = _eager_qsa()(query, key, value, indices, scaling=dim**-0.5)

    torch.testing.assert_close(actual, expected)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_eager_empty_selection_row_is_zero():
    torch.manual_seed(0)
    query = torch.randn(1, 2, 4, 8)
    key = torch.randn(1, 1, 4, 8)
    value = torch.randn(1, 1, 4, 8)
    indices = torch.tensor([[[0, -1], [-1, -1], [1, 2], [3, 0]]], dtype=torch.int64)

    actual, _ = _eager_qsa()(query, key, value, indices, scaling=8**-0.5)

    assert torch.all(actual[:, 1] == 0)
    assert torch.isfinite(actual).all()


def _qsa_reference(q, k, v, indices, scale):
    output, _ = _eager_qsa()(q.float(), k.float(), v.float(), indices, scaling=scale)
    return output


def _cosine_similarity(actual, expected):
    return F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)


def _make_qsa_tensors(batch, seq_len, heads, kv_heads, dim, topk, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(batch, heads, seq_len, dim, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(batch, kv_heads, seq_len, dim, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(batch, kv_heads, seq_len, dim, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.full((batch, seq_len, topk), -1, device=DEVICE, dtype=torch.int32)
    valid_topk = min(seq_len, max(0, topk - 3))
    if valid_topk:
        # QSA selects distinct blocks, whose token ranges do not overlap. Keep
        # the synthetic inputs faithful to that contract: valid indices within
        # each query row are unique, while unused slots remain -1 padding.
        indices[..., :valid_topk] = torch.rand(batch, seq_len, seq_len, device=DEVICE).argsort(dim=-1)[
            ..., :valid_topk
        ]
    return q, k, v, indices


@pytest.mark.parametrize(
    "batch,seq_len,heads,kv_heads,dim,topk",
    [
        (2, 64, 8, 2, 64, 48),  # production-like GQA grouping
        (2, 64, 2, 1, 16, 64),  # toy head dim: zero-pad D up to the 64-wide MMA floor
        (1, 32, 4, 1, 256, 65),  # MQA + non-multiple-of-64 topk padding path
        (1, 33, 6, 6, 128, 32),  # no GQA expansion
        (2, 64, 8, 2, 256, 64),  # production head dim
        (1, 513, 24, 2, 256, 129),  # 12 heads/group and multiple dKV reduction splits
    ],
)
def test_tilelang_qsa_forward_backward_matches_reference(batch, seq_len, heads, kv_heads, dim, topk):
    _check_qsa_forward_backward(_tilelang_qsa(), batch, seq_len, heads, kv_heads, dim, topk)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_triton_qsa_forward_backward_matches_reference():
    _check_qsa_forward_backward(_triton_qsa(), 2, 67, 6, 1, 64, 35)


def _check_qsa_forward_backward(qsa, batch, seq_len, heads, kv_heads, dim, topk):
    q, k, v, indices = _make_qsa_tensors(batch, seq_len, heads, kv_heads, dim, topk)
    scale = dim**-0.5

    actual, weights = qsa(q, k, v, indices, scaling=scale)
    assert weights is None
    expected = _qsa_reference(q, k, v, indices, scale)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad((expected * grad.float()).sum(), (q, k, v))
    actual.backward(grad)
    for actual_grad, expected_grad in zip((q.grad, k.grad, v.grad), expected_grads, strict=True):
        assert actual_grad is not None and torch.isfinite(actual_grad).all()
        assert actual_grad.shape == expected_grad.shape
        assert _cosine_similarity(actual_grad, expected_grad) > 0.95


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_triton_qsa_prepared_boundaries_isolate_partial_first_segment():
    """The first complete block belongs to segment two and has packed ID 1."""
    _triton_qsa()
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoConfig

    from tests.tools.training_utils import make_eager_ops_config
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention
    from veomni.models.transformers.qwen4_exp.qsa_metadata import prepare_qsa_metadata

    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
    config.head_dim, config.indexer_head_dim, config.indexer_compress_ratio = 64, 32, 4
    ops = make_eager_ops_config(qsa_attention_implementation="triton", qsa_indexer_implementation="stable")
    as_veomni_config(config, validate=False)._set_ops_implementation(ops)
    torch.manual_seed(31)
    layer = Qwen4ExpTextAttention(config, 1).to(DEVICE, dtype=torch.bfloat16)
    x = torch.randn(1, 8, config.hidden_size, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    angles = tuple(torch.full((1, 8, 32), v, device=DEVICE, dtype=x.dtype) for v in (1.0, 0.0))
    cu = torch.tensor([0, 2, 8], device=DEVICE, dtype=torch.int32)
    metadata = prepare_qsa_metadata(1, 8, 4, 0, 1, x.device, cu, (2, 6))
    ids = layer.indexer(x, angles, None, None, qsa_metadata=metadata, return_block_ids=True)
    assert ids[0, :, 0].tolist() == [-1, -1, -1, -1, -1, 1, 1, 1]
    with pytest.raises(ValueError, match="boundaries disagree"):
        prepare_qsa_metadata(1, 8, 4, 0, 1, x.device, torch.tensor([0, 4, 8], device="cpu"), (2, 6))

    def attend(t, **kwargs):
        return layer(t, position_embeddings=angles, attention_mask=None, **kwargs)[0]

    actual = checkpoint(attend, x, qsa_metadata=metadata, use_reentrant=False)
    expected = attend(x, cu_seq_lens_q=cu, packed_seq_lens=(2, 6))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    (dx,) = torch.autograd.grad(actual[:, 2:].float().sum(), x)
    assert not dx[:, :2].any() and dx[:, 2:].isfinite().all() and dx[:, 2:].any()
    torch.testing.assert_close(attend(x), attend(x, cu_seq_lens_q=cu[::2]), atol=0, rtol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("heads,ratio,seq,budget", [(3, 4, 2305, 512), (4, 2, 69, 13)])
def test_triton_qsa_packed_blocks_match_explicit_tokens(heads, ratio, seq, budget):
    """Select every other whole block plus the causal tail, with an unaligned boundary."""
    qsa = _triton_qsa()
    q, k, v, _ = _make_qsa_tensors(1, seq, heads, 1, 256, 0)
    cu = torch.tensor([0, 17, seq], dtype=torch.int32, device=DEVICE)
    rows = torch.arange(seq, dtype=torch.int32, device=DEVICE)
    start = torch.where(rows < 17, 0, 17)[:, None]
    whole = (rows[:, None] - start + 1) // ratio
    local = torch.arange(0, 2 * budget, 2, device=DEVICE, dtype=torch.int32)
    base = torch.where(start == 0, 0, (17 + ratio - 1) // ratio)
    blocks = torch.where(local < whole, local + base, -1)[None]
    # Independent dense visibility oracle; include only this segment's keys.
    pos = rows[None, :] - start
    visible = (pos >= 0) & (rows[None, :] <= rows[:, None]) & ((pos // ratio % 2 == 0) | (pos // ratio == whole))
    tokens = torch.where(visible, rows[None, :], -1)[None]

    out, _ = qsa(q, k, v, blocks, scaling=1 / 16, block_size=ratio, cu_seqlens=cu)
    ref = _qsa_reference(q, k, v, tokens, 1 / 16)
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.02)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, k, v), grad)
    expected = torch.autograd.grad(ref, (q, k, v), grad.float())
    for got, want in zip(actual, expected, strict=True):
        assert (got.float() - want.float()).norm() < 0.01 * want.float().norm()


def test_tilelang_qsa_default_scale_uses_unpadded_head_dim():
    _require_tilelang_cuda()
    from veomni.ops.kernels.qsa_attention.vendor.tilelang_qsa import qsa_attn_tilelang

    q, k, v, indices = _make_qsa_tensors(1, 64, 2, 1, 16, 32)
    actual = qsa_attn_tilelang(q, k, v, indices)
    expected = _qsa_reference(q, k, v, indices, 16**-0.5)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad((expected * grad.float()).sum(), (q, k, v))
    actual.backward(grad)
    for actual_grad, expected_grad in zip((q.grad, k.grad, v.grad), expected_grads, strict=True):
        assert _cosine_similarity(actual_grad, expected_grad) > 0.95


@pytest.mark.parametrize("topk", [0, 65, 333])
def test_qsa_reverse_tiles_preserve_exact_selections(topk):
    _require_tilelang_cuda()
    from veomni.ops.kernels.qsa_attention.vendor.tilelang_qsa_dkv import build_reverse_tiles

    batch, seq, kv_len = 2, 37, 301 if topk == 333 else 61
    torch.manual_seed(19)
    indices = torch.full((batch, seq, topk), -1, dtype=torch.int32, device=DEVICE)
    if topk:
        valid_count = kv_len - 7 if topk == 333 else 31
        indices[..., :valid_count] = torch.rand(batch, seq, kv_len, device=DEVICE).argsort(-1)[..., :valid_count]
        indices[:, 0] = -1
        # A single selected token in the final, incomplete KV storage tile.
        indices[:, 1] = -1
        indices[:, 1, -1] = kv_len - 1
    original = indices.clone()
    offsets, queries, masks = (t.cpu() for t in build_reverse_tiles(indices, kv_len))
    actual = torch.zeros(batch, seq, kv_len, dtype=torch.bool)
    num_blocks = (kv_len + 15) // 16
    for b in range(batch):
        for block in range(num_blocks):
            first, last = offsets[b * num_blocks + block : b * num_blocks + block + 2].tolist()
            rows = queries[first:last].tolist()
            assert len(rows) == len(set(rows))
            for row, mask in zip(rows, masks[first:last].tolist(), strict=True):
                assert 0 <= row < seq and mask != 0
                for offset in range(16):
                    if mask & (1 << offset):
                        token = block * 16 + offset
                        assert token < kv_len
                        actual[b, row, token] = True
    reference_indices = indices.cpu().long()
    expected = torch.zeros(batch, seq, kv_len + 1, dtype=torch.bool).scatter_(
        -1, reference_indices.masked_fill(reference_indices < 0, kv_len), True
    )[..., :kv_len]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(indices, original)


def test_qsa_unequal_lengths_and_unused_kv_gradients():
    qsa = _triton_qsa() if torch.version.hip else _tilelang_qsa()

    torch.manual_seed(23)
    q = torch.randn(2, 24, 33, 64, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 2, 79, 64, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    indices = torch.full((2, 33, 17), -1, device=DEVICE, dtype=torch.int64)
    # Cross storage-tile boundaries, leaving complete KV tiles unused.
    indices[0, 1:, :5] = torch.tensor([78, 16, 0, 15, 77], device=DEVICE)
    actual, _ = qsa(q, k, v, indices, scaling=64**-0.5)
    expected = _qsa_reference(q, k, v, indices, 64**-0.5)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)
    grad = torch.randn_like(actual)
    borrowed_grad = grad.clone()
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad)
    expected_grads = torch.autograd.grad(expected, (q, k, v), grad.float())
    assert not actual[:, 0].any() and not actual_grads[0][:, :, 0].any()
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        # Many queries accumulate onto just five tokens. Local cancellation
        # makes a per-element relative tolerance misleading for BF16 sums.
        assert torch.isfinite(actual_grad).all()
        relative_error = (actual_grad.float() - expected_grad.float()).norm() / expected_grad.float().norm()
        assert relative_error < 1e-2
        assert torch.count_nonzero(actual_grad[1]) == 0
    assert torch.count_nonzero(actual_grads[1][:, :, 17:77]) == 0
    assert torch.count_nonzero(actual_grads[2][:, :, 17:77]) == 0
    torch.testing.assert_close(grad, borrowed_grad)


def test_tilelang_qsa_causal_packed_indices_match_reference():
    """Indices that respect causality and packed-sample boundaries, as the QSA indexer emits."""
    qsa = _tilelang_qsa()

    batch, seq_len, heads, kv_heads, dim, topk = 1, 96, 8, 2, 128, 40
    q, k, v, _ = _make_qsa_tensors(batch, seq_len, heads, kv_heads, dim, topk)
    # Two packed segments [0, 40) and [40, 96); selections never cross the
    # boundary and never look ahead.
    boundaries = [(0, 40), (40, 96)]
    indices = torch.full((batch, seq_len, topk), -1, device=DEVICE, dtype=torch.int32)
    for start, end in boundaries:
        for s in range(start, end):
            width = min(s - start + 1, topk)
            pool = torch.arange(s - width + 1, s + 1, device=DEVICE, dtype=torch.int32)
            indices[:, s, :width] = pool
    scale = dim**-0.5

    actual, _ = qsa(q, k, v, indices, scaling=scale)
    expected = _qsa_reference(q, k, v, indices, scale)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad((expected * grad.float()).sum(), (q, k, v))
    actual.backward(grad)
    for actual_grad, expected_grad in zip((q.grad, k.grad, v.grad), expected_grads, strict=True):
        assert _cosine_similarity(actual_grad, expected_grad) > 0.95


def test_tilelang_qsa_empty_selection_row_is_zero():
    qsa = _tilelang_qsa()

    batch, seq_len, heads, kv_heads, dim, topk = 1, 16, 8, 2, 64, 32
    q, k, v, indices = _make_qsa_tensors(batch, seq_len, heads, kv_heads, dim, topk)
    indices[:, 5, :] = -1

    actual, _ = qsa(q, k, v, indices, scaling=dim**-0.5)
    expected = _qsa_reference(q, k, v, indices, dim**-0.5)
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)
    assert torch.all(actual[:, 5] == 0)

    actual.backward(torch.ones_like(actual))
    assert torch.all(q.grad[:, :, 5] == 0)
    assert torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()


def test_tilelang_qsa_rejects_non_bf16_and_bad_shapes():
    qsa = _tilelang_qsa()

    q, k, v, indices = _make_qsa_tensors(1, 16, 8, 2, 64, 32)
    with pytest.raises(ValueError, match="bfloat16"):
        qsa(q.float(), k, v, indices, scaling=0.125)
    with pytest.raises(ValueError, match="power-of-two head dim"):
        qsa(
            q[:, :, :, :48].contiguous(),
            k[:, :, :, :48].contiguous(),
            v[:, :, :, :48].contiguous(),
            indices,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="divisible"):
        qsa(
            q,
            k[:, :1].repeat(1, 3, 1, 1).contiguous(),
            v[:, :1].repeat(1, 3, 1, 1).contiguous(),
            indices,
            scaling=0.125,
        )
    with pytest.raises(ValueError, match="key/value shapes must match"):
        qsa(q, k, v[:, :, :-1], indices, scaling=0.125)
    with pytest.raises(ValueError, match="query batch and sequence"):
        qsa(q, k, v, indices[:, :-1], scaling=0.125)
    with pytest.raises(TypeError, match="int32 or int64"):
        qsa(q, k, v, indices.float(), scaling=0.125)
    invalid_indices = indices.clone()
    invalid_indices[0, 0, 0] = k.shape[2]
    with pytest.raises(ValueError, match="valid global KV token indices"):
        qsa(q, k, v, invalid_indices, scaling=0.125)


def _causal_indices(seq_len):
    positions = torch.arange(seq_len, dtype=torch.int32)
    return torch.where(positions[None, :] <= positions[:, None], positions[None, :], -1)[None]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("row", [tilelang, triton], ids=["tilelang", "triton"])
def test_gpu_row_rejects_an_attention_mask(row):
    q, k, v = torch.randn(1, 2, 4, 8), torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8)
    with pytest.raises(ValueError, match="requires no attention_mask"):
        row.wrapper(q, k, v, _causal_indices(4), scaling=0.25, attention_mask=torch.zeros(1, 1, 4, 4))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("row", [tilelang, triton], ids=["tilelang", "triton"])
def test_gpu_row_dropout_falls_back_to_eager_with_warning(monkeypatch, row):
    warnings = []
    monkeypatch.setattr(row.logger, "warning_once", lambda message, *args, **kwargs: warnings.append(message))
    torch.manual_seed(0)
    # fp32 CPU inputs would be rejected by the GPU kernel, so a matching
    # result also proves that the dropout branch never reached it.
    q = torch.randn(1, 4, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)
    indices = _causal_indices(8)

    torch.manual_seed(1)
    actual, _ = row.wrapper(q, k, v, indices, scaling=0.25, dropout=0.1)
    torch.manual_seed(1)
    expected, _ = _eager_qsa()(q, k, v, indices, scaling=0.25, dropout=0.1)

    torch.testing.assert_close(actual, expected)
    assert len(warnings) == 1 and "no dropout path" in warnings[0]


def test_qwen4_exp_attention_layer_tilelang_matches_fp32_reference():
    """Full attention-layer integration: indexer -> compact selection -> TileLang kernel.

    Exercises the generated Qwen4ExpTextAttention forward/backward end to end
    (compact selection with packed cu_seq_lens included) and compares against
    the fp32 eager reference, not just the same-precision one.
    """
    _require_tilelang_cuda()
    from transformers import AutoConfig

    from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling

    config = AutoConfig.from_pretrained("tests/toy_config/qwen4_exp_toy").text_config
    config.num_attention_heads = 8
    config.num_key_value_heads = 2
    # The toy head_dim (16) is below the TileLang MMA tiling floor; use the
    # smallest tileable dim, keeping the indexer head dim at or above the
    # rotary width as Qwen4-Exp config validation requires.
    from tests.models.compare import eager_ops_config

    config.head_dim = 64
    config.indexer_head_dim = 32
    torch.manual_seed(31)
    eager_ops = eager_ops_config()
    eager_ops.qsa_attention_implementation = "eager"
    as_veomni_config(config, validate=False)._set_ops_implementation(eager_ops)
    reference = modeling.Qwen4ExpTextAttention(config, layer_idx=1).float().to(DEVICE)
    tilelang_ops = eager_ops_config()
    tilelang_ops.qsa_attention_implementation = "tilelang"
    as_veomni_config(config, validate=False)._set_ops_implementation(tilelang_ops)
    attention = modeling.Qwen4ExpTextAttention(config, layer_idx=1).to(DEVICE, dtype=torch.bfloat16)
    attention.load_state_dict(copy.deepcopy(reference.state_dict()))
    assert reference.veomni_qsa_attn.impl == "eager"
    assert attention.veomni_qsa_attn.impl == "tilelang"

    seq_len = 64
    packed_boundary = 17
    # transformers 5.24.1 dropped the flat `partial_rotary_factor` attribute and
    # reads it out of `rope_parameters` instead, as this repo's modeling does.
    rotary_dim = int(config.head_dim * (config.rope_parameters or {}).get("partial_rotary_factor", 1.0))
    position_embeddings = (
        torch.ones(1, seq_len, rotary_dim, device=DEVICE),
        torch.zeros(1, seq_len, rotary_dim, device=DEVICE),
    )
    cu_seq_lens_q = torch.tensor([0, packed_boundary, seq_len], dtype=torch.int32, device=DEVICE)
    torch.manual_seed(7)
    hidden = torch.randn(1, seq_len, config.hidden_size, device=DEVICE)

    reference_input = hidden.clone().requires_grad_(True)
    expected, _ = reference(
        reference_input,
        position_embeddings=position_embeddings,
        attention_mask=None,
        cu_seq_lens_q=cu_seq_lens_q,
    )
    (expected.sum() / expected.numel()).backward()

    actual_input = hidden.to(torch.bfloat16).requires_grad_(True)
    actual, _ = attention(
        actual_input,
        position_embeddings=tuple(t.to(torch.bfloat16) for t in position_embeddings),
        attention_mask=None,
        cu_seq_lens_q=cu_seq_lens_q,
    )
    (actual.sum() / actual.numel()).backward()

    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)
    assert _cosine_similarity(actual_input.grad, reference_input.grad) > 0.95


def _npu_reference_forward(q, k, v, blocked, scale):
    repeats = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
    scores = (q @ k.transpose(-1, -2)) * scale
    maximum = scores.masked_fill(blocked, -torch.inf).amax(-1, keepdim=True)
    maximum = maximum.masked_fill(~torch.isfinite(maximum), 0)
    # CPU FP32 exp can lose accuracy on its first parallel call (observed with
    # PyTorch 2.11). Stabilize the mock kernel's exponential only; attention
    # matmuls, normalization and gradient accumulation retain the input dtype.
    weights = torch.exp((scores - maximum).double()).to(scores.dtype).masked_fill(blocked, 0)
    denominator = weights.sum(-1, keepdim=True).clamp_min(1e-30)
    return (weights / denominator) @ v, maximum, denominator


def _npu_reference_backward(q, k, v, grad, blocked, output, maximum, denominator, scale):
    repeats = q.shape[1] // k.shape[1]
    kr, vr = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
    exponent = (q @ kr.transpose(-1, -2)) * scale - maximum
    probabilities = torch.exp(exponent.double()).to(exponent.dtype).masked_fill(blocked, 0) / denominator
    ds = probabilities * ((grad @ vr.transpose(-1, -2)) - (grad * output).sum(-1, keepdim=True))
    dq = (ds @ kr) * scale
    dk = (ds.transpose(-1, -2) @ q) * scale
    dv = probabilities.transpose(-1, -2) @ grad
    shape = (*k.shape[:2], repeats, *k.shape[2:])
    return dq, dk.reshape(shape).sum(2), dv.reshape(shape).sum(2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_pruned_gqa_output_gradients_and_saved_tensors(monkeypatch):
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_qsa

    torch.manual_seed(71)
    calls = []

    def forward(*args):
        calls.append(args[1].shape[2])
        return _npu_reference_forward(*args)

    monkeypatch.setattr(npu_qsa, "_forward", forward)
    monkeypatch.setattr(npu_qsa, "_backward", _npu_reference_backward)
    q = torch.randn(2, 6, 257, 8, device="cpu", dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 2, 769, 8, device="cpu", dtype=torch.float32, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    indices = torch.randint(0, 127, (2, 257, 7), device=q.device)
    indices[:, 128:256] += 512
    indices[:, 0] = -1
    indices[:, -1] = -1
    indices[:, 1, 1] = indices[:, 1, 0]
    indices[:, 2, 1:] = -1
    grad = torch.randn_like(q)
    saved = []

    def pack(tensor):
        saved.append((tensor.dtype, tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        result = npu_qsa._CompactFusedAttention.apply(q, k, v, indices, 0.31, 128)
    candidate = torch.autograd.grad(result, (q, k, v), grad)
    assert calls == [128, 128, 1]  # Backward does not replay forward or gather KV.
    assert not any(dtype == torch.bool for dtype, _ in saved)
    allowed = ~npu_qsa._blocked_mask(indices, k.shape[2])
    # Keep the candidate and its KV-gradient accumulation in FP32. The oracle
    # uses independent FP64 leaves and explicit math SDPA, so CPU Flash kernel
    # selection cannot change the reference arithmetic across CI hosts.
    reference_inputs = tuple(tensor.detach().double().requires_grad_(True) for tensor in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(*reference_inputs, attn_mask=allowed, enable_gqa=True, scale=0.31)
        expected = torch.autograd.grad(reference, reference_inputs, grad.double())
    diagnostics = (
        f"CPU QSA seed=71, oracle=FP64 math SDPA, mock_exp=FP64, candidate={q.device}/{q.dtype}, "
        f"qkv_shapes={[tuple(tensor.shape) for tensor in (q, k, v)]}, scale=0.31, chunk_size=128, "
        f"torch={torch.__version__}, cpu={torch.backends.cpu.get_cpu_capability()}, "
        f"threads={torch.get_num_threads()}, matmul_precision={torch.get_float32_matmul_precision()}"
    )

    def assert_aligned(name, actual, ref, rtol, atol):
        def message(detail):
            delta = (actual.double() - ref).abs()
            flat_index = delta.reshape(-1).argmax().item()
            return (
                f"{name}: {detail}\n{diagnostics}\n"
                f"max_abs_error={delta.max().item():.9g}, flat_index={flat_index}, "
                f"actual={actual.reshape(-1)[flat_index].item():.9g}, "
                f"reference={ref.reshape(-1)[flat_index].item():.9g}"
            )

        torch.testing.assert_close(actual.double(), ref, rtol=rtol, atol=atol, msg=message)

    assert_aligned("output", result, reference, rtol=2e-5, atol=2e-6)
    for name, actual, ref in zip(("dq", "dk", "dv"), candidate, expected, strict=True):
        assert_aligned(name, actual, ref, rtol=3e-5, atol=4e-6)
    assert torch.count_nonzero(result[:, :, 0]) == 0
    assert torch.count_nonzero(result[:, :, -1]) == 0


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_ranges_cover_every_selected_index_with_partial_last_block():
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_qsa

    indices = torch.tensor([[[300, -1, 300], [511, 420, -1], [768, -1, -1]]])
    ranges = npu_qsa._kv_ranges(indices, 769, 2)
    assert ranges == [(256, 512), (768, 769)]
    for block, (lo, hi) in enumerate(ranges):
        local = indices[:, block * 2 : (block + 1) * 2]
        valid = local[local >= 0]
        assert torch.all((valid >= lo) & (valid < hi))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_masked_rows_are_constant_zero_even_with_backend_residue(monkeypatch):
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_qsa

    torch.manual_seed(83)

    def forward(*args):
        output, maximum, denominator = _npu_reference_forward(*args)
        # A fused backend may leave subnormal values on fully masked rows.
        output = output.masked_fill(args[3].all(-1, keepdim=True), 1e-38)
        return output, maximum, denominator

    def backward(*args):
        dq, dk, dv = _npu_reference_backward(*args)
        dq = dq.masked_fill(args[4].all(-1, keepdim=True), 1e-38)
        empty = args[4].all((-1, -2), keepdim=True)
        return dq, dk.masked_fill(empty, 1e-38), dv.masked_fill(empty, 1e-38)

    monkeypatch.setattr(npu_qsa, "_forward", forward)
    monkeypatch.setattr(npu_qsa, "_backward", backward)
    q = torch.randn(2, 4, 4, 8, requires_grad=True)
    k = torch.randn(2, 2, 128, 8, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    indices = torch.tensor([[[0, 2], [-1, -1], [-1, -1], [-1, -1]]] * 2)
    output = npu_qsa._CompactFusedAttention.apply(q, k, v, indices, 0.31, 2)
    # Only masked rows contribute to this objective. Every gradient is zero.
    grad = torch.ones_like(output)
    grad[:, :, 0] = 0
    gradients = torch.autograd.grad(output, (q, k, v), grad)
    assert torch.count_nonzero(output[:, :, 1:]) == 0
    for gradient in gradients:
        assert torch.count_nonzero(gradient) == 0


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_int8_scatter_mask_matches_boolean_reference_exactly():
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_qsa

    # Non-contiguous indices, duplicates, padding and an entirely masked row.
    indices = torch.tensor([[[0, 0, -1, 6], [-1, -1, -1, -1], [5, 2, 5, -1]]])
    indices = indices.repeat(2, 1, 2)[..., ::2]
    reference = torch.ones((*indices.shape[:-1], 8), dtype=torch.bool)
    slots = torch.where(indices >= 0, indices, 7).long()
    reference.scatter_(-1, slots, False)
    expected = reference[..., :7].unsqueeze(1).contiguous()
    actual = npu_qsa._blocked_mask(indices, 7)
    assert actual.dtype == torch.bool
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_row_rejects_an_attention_mask():
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_row

    q, k, v = torch.randn(1, 2, 4, 8), torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8)
    with pytest.raises(ValueError, match="requires no attention_mask"):
        npu_row.wrapper(q, k, v, _causal_indices(4), scaling=0.25, attention_mask=torch.zeros(1, 1, 4, 4))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_torch_npu_row_dropout_falls_back_to_eager_with_warning(monkeypatch):
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_row

    warnings = []
    monkeypatch.setattr(npu_row.logger, "warning_once", lambda message, *args, **kwargs: warnings.append(message))
    torch.manual_seed(0)
    q = torch.randn(1, 4, 8, 16)
    k = torch.randn(1, 2, 8, 16)
    v = torch.randn(1, 2, 8, 16)
    indices = _causal_indices(8)

    torch.manual_seed(1)
    actual, _ = npu_row.wrapper(q, k, v, indices, scaling=0.25, dropout=0.1)
    torch.manual_seed(1)
    expected, _ = _eager_qsa()(q, k, v, indices, scaling=0.25, dropout=0.1)

    torch.testing.assert_close(actual, expected)
    assert len(warnings) == 1 and "no dropout path" in warnings[0]


def _require_npu():
    pytest.importorskip("torch_npu")
    if not IS_NPU_AVAILABLE:
        pytest.skip("requires an Ascend NPU")


def test_torch_npu_native_int8_mask_and_fused_gqa_backward():
    _require_npu()
    from veomni.ops.kernels.qsa_attention.standard import torch_npu as npu_qsa

    torch.manual_seed(71)
    # Two pruned KV intervals, duplicate indices, padding, one masked row,
    # and a final entirely masked query block exercise native CANN semantics.
    indices = torch.randint(0, 128, (1, 192, 16))
    indices[:, 64:128] += 128
    indices[:, 0] = -1
    indices[:, 128:] = -1
    indices[:, 1, 1] = indices[:, 1, 0]
    indices[:, 2, 1:] = -1
    blocked = torch.ones((1, 192, 257), dtype=torch.bool)
    blocked.scatter_(-1, torch.where(indices >= 0, indices, 256), False)
    blocked = blocked[..., :256].unsqueeze(1).contiguous()
    native_indices = indices.to("npu")
    torch.testing.assert_close(npu_qsa._blocked_mask(native_indices, 256).cpu(), blocked, rtol=0, atol=0)

    shape_q, shape_kv = (1, 4, 192, 64), (1, 2, 256, 64)
    inputs = [torch.randn(shape, dtype=torch.bfloat16) for shape in (shape_q, shape_kv, shape_kv)]
    reference_inputs = [x.float().requires_grad_() for x in inputs]
    native_inputs = [x.to("npu").requires_grad_() for x in inputs]
    grad = torch.randn(shape_q, dtype=torch.bfloat16)
    scale = 64**-0.5
    reference, _, _ = _npu_reference_forward(*reference_inputs, blocked, scale)
    expected_grads = torch.autograd.grad(reference, reference_inputs, grad.float())
    actual = npu_qsa._CompactFusedAttention.apply(*native_inputs, native_indices, scale, 64)
    actual_grads = torch.autograd.grad(actual, native_inputs, grad.to("npu"))
    torch.testing.assert_close(actual.float().cpu(), reference, rtol=0.03, atol=0.02)
    for candidate, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(candidate.float().cpu(), expected, rtol=0.03, atol=0.02)
    assert torch.count_nonzero(actual[:, :, 0]).item() == 0
    assert torch.count_nonzero(actual[:, :, 128:]).item() == 0
    assert torch.count_nonzero(actual_grads[0][:, :, 128:]).item() == 0
