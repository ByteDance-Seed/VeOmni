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

"""``dsa_attention`` ``glm`` ``cann`` row.

The layout translation (TND, canonical index rows, document bounds) and every
refusal are host work, so those cases ask for no accelerator: a fake
``cann_ops_transformer`` records what the adapter hands the kernel. The parity
case runs the real Sparse FlashMLA on Ascend against the eager GLM row.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.dsa.attention.glm import cann as cann_attention
from veomni.ops.kernels.dsa.attention.glm import eager as eager_attention
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_type


# Only the parity case below executes a kernel; every other case records the
# arguments an adapter hands its kernel, which is host work.
pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_HEADS, _DIM = 2, 512


class _FakeOps:
    """Records the Sparse FlashMLA call and returns zero outputs."""

    def __init__(self) -> None:
        self.calls: list[SimpleNamespace] = []
        self.metadata_calls = 0
        self.grad_calls = 0

    def sparse_flash_mla_metadata(self, *args, **kwargs):
        self.metadata_calls += 1
        return {"meta": kwargs}

    def sparse_flash_mla(self, q, **kwargs):
        self.calls.append(SimpleNamespace(op="forward", q=q, **kwargs))
        heads = q.shape[1]
        out = torch.zeros_like(q)
        lse = torch.zeros(q.shape[0], heads, dtype=torch.float32, device=q.device)
        return out, lse

    def sparse_flash_mla_grad_metadata(self, *args, **kwargs):
        return {"meta": kwargs}

    def sparse_flash_mla_grad(self, q, dout, out, lse, **kwargs):
        self.grad_calls += 1
        self.calls.append(SimpleNamespace(op="backward", q=q, dout=dout, **kwargs))
        # Deterministic non-zero gradients derived from dout so the test checks
        # both gradient slots and the TND reshape/ordering handed to the kernel.
        dq = dout * 2
        dkv = dout.sum(dim=1, keepdim=True) + 1
        return dq, dkv, None, None


@pytest.fixture
def fake_ops(monkeypatch: pytest.MonkeyPatch) -> _FakeOps:
    ops = _FakeOps()
    monkeypatch.setattr(cann_attention, "_cann", lambda: ops)
    monkeypatch.setattr(cann_attention, "_supports_sparse_index_rows", lambda: True)
    return ops


def _inputs(batch: int = 2, seq: int = 4, heads: int = _HEADS, topk: int = 4):
    q_pe = torch.empty(batch, seq, heads, 0)
    k_pe = torch.empty(batch, seq, 1, 0)
    kv_cache = torch.randn(batch, seq, 1, _DIM, dtype=torch.bfloat16)
    q_nope = torch.randn(batch, seq, heads, _DIM, dtype=torch.bfloat16)
    # A deliberately unsorted selection per token: ``[2, 0, -1, 1]`` then
    # ``[1, 3, -1, 2]``, wrapping around, with ``-1`` when the token is shorter
    # than ``topk``. ``_canonical_indices`` must sort each row and push ``-1``.
    rows = torch.arange(seq).view(1, seq, 1)
    columns = torch.arange(topk).view(1, 1, topk)
    pattern = torch.tensor([2, 0, -1, 1, 3], dtype=torch.long)
    raw = pattern[(rows + columns) % pattern.numel()]
    short = rows < (topk - 1)
    indices = torch.where(short, raw, torch.full_like(raw, -1))
    indices = indices.expand(batch, -1, -1).contiguous().to(torch.int32)
    return q_pe, k_pe, kv_cache, q_nope, indices


def test_canonical_indices():
    base = torch.tensor([[2, 0, -1, 1], [1, 3, -1, 2], [-1, -1, -1, -1]], dtype=torch.int32)
    expected = torch.tensor([[0, 1, 2, -1], [1, 2, 3, -1], [-1, -1, -1, -1]], dtype=torch.int32)
    assert torch.equal(cann_attention._canonical_indices(base), expected)

    # Above 2048, float16 stops representing consecutive integers; every real
    # index is below 2**24 and must round-trip exactly through the fp32 sort.
    wide = torch.tensor([[12345, 99999, -1, 12346], [-1, -1, -1, -1], [1234567, 12345, 123456, 234567]])
    wide_expected = torch.tensor(
        [[12345, 12346, 99999, -1], [-1, -1, -1, -1], [12345, 123456, 234567, 1234567]],
        dtype=torch.int32,
    )
    for dtype in (torch.int32, torch.int64):
        out = cann_attention._canonical_indices(wide.to(dtype))
        assert out.dtype == torch.int32
        assert torch.equal(out, wide_expected)

    saturated = torch.arange(2051, dtype=torch.int32).unsqueeze(0).flip(-1)
    out = cann_attention._canonical_indices(saturated)
    assert torch.equal(out, saturated.flip(-1))
    assert int(out.ge(0).sum()) == int(saturated.ge(0).sum())


def test_document_bounds():
    assert cann_attention._document_bounds(2, 3, None) == [(0, 3), (3, 6)]
    assert cann_attention._document_bounds(1, 6, ((0, 2), (2, 6))) == [(0, 2), (2, 6)]
    for slices, match in [
        (((0, 2), (3, 4)), "non-contiguous"),
        (((1, 4),), "span the whole packed sequence"),
        (((0, 0),), "empty packed slice"),
        ((), "empty packed_sequence_slices"),
    ]:
        with pytest.raises(ValueError, match=match):
            cann_attention._document_bounds(1, 4, slices)


def test_wrapper_forward_backward_contract(fake_ops: _FakeOps):
    q_pe, k_pe, kv_cache, q_nope, indices = _inputs()
    q_nope.requires_grad_(True)
    kv_cache.requires_grad_(True)
    out = cann_attention.wrapper(q_pe, k_pe, kv_cache, q_nope, indices)

    assert out.shape == (2, 4, _HEADS, _DIM)
    assert fake_ops.metadata_calls == 1
    call = fake_ops.calls[0]
    # TND: one row per token, one shared KV head, canonical ascending indices.
    assert call.q.shape == (8, _HEADS, _DIM)
    assert call.ori_kv.shape == (8, 1, _DIM)
    assert call.ori_sparse_indices.shape == (8, 1, 4)
    rows = call.ori_sparse_indices.squeeze(1).tolist()
    for row in rows:
        live = [value for value in row if value >= 0]
        assert live == sorted(live)
        assert row[: len(live)] == live
    assert call.ori_topk_length.tolist() == [[len([v for v in row if v >= 0])] for row in rows]
    assert call.cu_seqlens_q.tolist() == [0, 4, 8]
    # No implicit mask: the index list decides visibility.
    assert call.ori_mask_mode == 0
    assert call.ori_win_left == -1
    assert call.ori_win_right == -1
    assert call.layout_q == "TND"
    assert call.layout_kv == "TND"
    assert call.topk_value_mode == 1

    metadata = cann_attention._metadata_dict(torch.tensor([[1], [2]], dtype=torch.int32), call.cu_seqlens_q, 8, 1)
    assert metadata["ori_topk"] == 8
    assert metadata["ori_mask_mode"] == 0
    assert metadata["batch_size"] == 2
    assert (metadata["layout_q"], metadata["layout_kv"]) == ("TND", "TND")

    grad_out = (torch.arange(out.numel()) % 7 + 1).to(out.dtype).view_as(out)
    out.backward(grad_out)
    assert fake_ops.grad_calls == 1
    backward = fake_ops.calls[-1]
    assert backward.op == "backward"
    assert torch.equal(backward.dout, grad_out.reshape(-1, _HEADS, _DIM))
    assert q_nope.grad is not None and kv_cache.grad is not None
    torch.testing.assert_close(q_nope.grad, grad_out * 2)
    torch.testing.assert_close(kv_cache.grad, grad_out.sum(dim=2, keepdim=True) + 1)


def test_wrapper_segments_and_4d_indices(fake_ops: _FakeOps):
    q_pe, k_pe, kv_cache, q_nope, indices = _inputs(batch=1, seq=6)
    cann_attention.wrapper(q_pe, k_pe, kv_cache, q_nope, indices, packed_sequence_slices=((0, 2), (2, 6)))
    call = fake_ops.calls[0]
    assert call.cu_seqlens_q.tolist() == [0, 2, 6]
    assert call.q.shape == (6, _HEADS, _DIM)

    fake_ops.calls.clear()
    q_pe, k_pe, kv_cache, q_nope, indices = _inputs()
    cann_attention.wrapper(q_pe, k_pe, kv_cache, q_nope, indices.unsqueeze(2))
    assert fake_ops.calls[0].ori_sparse_indices.shape == (8, 1, 4)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"q_pe": torch.empty(2, 4, _HEADS, 64)}, "no fused RoPE"),
        ({"return_attn_weights": True}, "does not return attention weights"),
        ({"use_cache": True}, "does not support an inference KV cache"),
        ({"attention_mask": torch.ones(2, 4)}, "takes no dense mask"),
        ({"training": True, "attention_dropout": 0.1}, "requires attention_dropout=0"),
        ({"q_nope_absorbed": torch.randn(2, 4, 2, 256, dtype=torch.bfloat16)}, "expects head dim 512"),
        ({"kv_cache": torch.randn(2, 4, 2, _DIM, dtype=torch.bfloat16)}, "expects a single shared KV head"),
        ({"kv_cache": torch.randn(2, 3, 1, _DIM, dtype=torch.bfloat16)}, "one KV row per query row"),
        ({"q_nope_absorbed": torch.randn(2, 4, 2, 512, dtype=torch.float32)}, "requires q_nope_absorbed bf16/fp16"),
        (
            {
                "q_nope_absorbed": torch.randn(2, 4, 2, 512, dtype=torch.bfloat16),
                "kv_cache": torch.randn(2, 4, 1, 512, dtype=torch.float16),
            },
            "share a dtype",
        ),
        ({"q_pe": torch.empty(2, 2, 4, 0)}, "expects q_pe"),
    ],
    ids=[
        "rope",
        "attn-weights",
        "cache",
        "mask",
        "dropout",
        "q-head-dim",
        "kv-heads",
        "kv-seq",
        "q-dtype",
        "dtype-mismatch",
        "q-pe-shape",
    ],
)
def test_wrapper_rejects_invalid_inputs(fake_ops: _FakeOps, overrides, match: str):
    q_pe, k_pe, kv_cache, q_nope, indices = _inputs()
    call = dict(q_pe=q_pe, k_pe=k_pe, kv_cache=kv_cache, q_nope_absorbed=q_nope, topk_indices=indices)
    call.update(overrides)
    with pytest.raises(ValueError, match=match):
        cann_attention.wrapper(**call)
    assert fake_ops.calls == []


def test_cann_availability_and_capability_gate(fake_ops: _FakeOps, monkeypatch):
    monkeypatch.setattr(cann_attention, "_cann", lambda: SimpleNamespace(sparse_flash_mla=lambda: None))
    assert cann_attention.is_available() is False
    monkeypatch.setattr(cann_attention, "_cann", lambda: fake_ops)
    monkeypatch.setattr(cann_attention, "_supports_sparse_index_rows", lambda: True)
    assert cann_attention.is_available() is True
    # CANN 9.1 exposes the four ops but only supports the fixed-window mask mode.
    monkeypatch.setattr(cann_attention, "_supports_sparse_index_rows", lambda: False)
    assert cann_attention.is_available() is False
    with pytest.raises(RuntimeError, match="ori_mask_mode=0"):
        cann_attention.wrapper(*_inputs())
    assert fake_ops.calls == []


def _parity_indices(batch: int, seq_len: int, topk: int, device) -> torch.Tensor:
    """Causal, doc-local rows with leading ``-1`` holes and an unsorted live tail.

    Each row keeps ``min(row + 1, topk - 1)`` live tokens so at least one
    leading ``-1`` remains inside the first ``ori_topk_length`` entries. Live
    values are descending and causal (``<= row``), so ``_canonical_indices``
    must reorder them and push the ``-1`` holes to the tail; skipping the
    rewrite makes the kernel read ``-1`` as an index and return NaN.
    """
    rows = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    columns = torch.arange(topk, device=device).view(1, 1, topk)
    live_counts = torch.clamp(rows + 1, max=topk - 1)
    live_start = topk - live_counts
    pos = columns - live_start
    values = rows - pos
    indices = torch.where((pos >= 0) & (pos < live_counts), values, torch.full_like(columns, -1))
    return indices.expand(batch, seq_len, topk).to(torch.int32).contiguous()


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or not cann_attention.is_available(),
    reason="needs Ascend NPU and cann_ops_transformer TND sparse FlashMLA (ori_mask_mode=0)",
)
@pytest.mark.parametrize(
    ("batch", "seq_len", "topk"),
    [(1, 256, 8), (2, 512, 64)],
    ids=["single-doc", "multi-doc"],
)
def test_cann_matches_eager(batch, seq_len: int, topk: int):
    device = get_device_type()
    torch.manual_seed(0)
    heads = 4
    q_nope = torch.randn(batch, seq_len, heads, _DIM, dtype=torch.bfloat16, device=device)
    kv_cache = torch.randn(batch, seq_len, 1, _DIM, dtype=torch.bfloat16, device=device)
    q_pe = torch.empty(batch, seq_len, heads, 0, dtype=torch.bfloat16, device=device)
    k_pe = torch.empty(batch, seq_len, 1, 0, dtype=torch.bfloat16, device=device)
    indices = _parity_indices(batch, seq_len, topk, device)

    kv_eager = kv_cache.detach().clone().requires_grad_(True)
    q_eager = q_nope.detach().clone().requires_grad_(True)
    kv_cann = kv_cache.detach().clone().requires_grad_(True)
    q_cann = q_nope.detach().clone().requires_grad_(True)

    expected = eager_attention.wrapper(q_pe, k_pe, kv_eager, q_eager, indices, softmax_scale=_DIM**-0.5)
    actual = cann_attention.wrapper(q_pe, k_pe, kv_cann, q_cann, indices, softmax_scale=_DIM**-0.5)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(expected)
    expected.backward(grad_out)
    actual.backward(grad_out)
    assert q_eager.grad is not None and q_cann.grad is not None
    assert kv_eager.grad is not None and kv_cann.grad is not None
    # bfloat16 gradients: the kernel accumulates in bf16 (relative L2 error is
    # ~5e-3 in both directions; one element near the gradient scale can differ
    # by one bf16 step). Check both the elementwise bound and the L2 norm.
    for name, actual_grad, eager_grad in (
        ("q", q_cann.grad, q_eager.grad),
        ("kv", kv_cann.grad, kv_eager.grad),
    ):
        torch.testing.assert_close(actual_grad, eager_grad, atol=1.5e-1, rtol=2e-2)
        rel_l2 = (actual_grad.float() - eager_grad.float()).norm() / eager_grad.float().norm().clamp_min(1e-9)
        assert rel_l2 <= 1e-2, f"{name} gradient relative L2 {rel_l2.item():.3e} exceeds 1e-2"
