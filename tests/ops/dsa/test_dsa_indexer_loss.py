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

"""DSA indexer-loss teacher reference math and the direct TileLang / Triton helper contract."""

import math
import sys
from types import ModuleType

import pytest
import torch

from tests.ops.tol import ATTN_ATOL, ATTN_RTOL
from tests.ops.utils import require_nvidia_cuda
from veomni.ops.kernels.dsa.sparse_indices import CompressedCandidates
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type


DEVICE = get_device_type()

_VENDOR_TARGET = "veomni.ops.kernels.dsa.vendor.tilelang_sparse_mla_target"
_TRITON_TARGET = "veomni.ops.kernels.dsa.vendor.triton_sparse_mla_target"


def _require_teacher_gpu():
    """Skip unless this GPU runs a teacher kernel: TileLang on SM90+ NVIDIA, Triton on AMD ROCm."""
    if IS_CUDA_AVAILABLE and torch.version.hip is not None:
        pytest.importorskip("triton")
        return
    require_nvidia_cuda("tilelang", min_cc=90)


def _attention_lse(q, kv, attn_sink, topk_idxs, sm_scale):
    """The base-2, sink-inclusive LSE the sparse attention forward hands the teacher.

    NVIDIA takes it from the TileLang forward. ROCm has no TileLang, so it is
    computed here in FP32 over ``[selected slots ‖ sink]``.
    """
    if torch.version.hip is None:
        from veomni.ops.kernels.dsa.vendor.tilelang_sparse_mla_fwd import sparse_mqa_fwd_interface

        return sparse_mqa_fwd_interface(q, kv, attn_sink, topk_idxs, sm_scale=sm_scale)[1]
    b, s, h, _ = q.shape
    batch_index = torch.arange(b, device=kv.device).view(b, 1, 1)
    gathered = kv[batch_index, topk_idxs.clamp_min(0)]
    logits = torch.einsum("bshd,bskd->bshk", q.float(), gathered.float()) * sm_scale
    logits = logits.masked_fill(~(topk_idxs >= 0).unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
    return (torch.logsumexp(torch.cat([logits, sink], dim=-1), dim=-1) / math.log(2)).contiguous()


def test_wrapper_rejects_pre_sm90_nvidia_before_import(monkeypatch):
    sys.modules.pop(_VENDOR_TARGET, None)
    import veomni.ops.kernels.dsa.sparse_mqa_target as target

    monkeypatch.setattr(target.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(target, "IS_CUDA_AVAILABLE", True)
    monkeypatch.setattr(target, "get_gpu_compute_capability", lambda: 89)

    with pytest.raises(RuntimeError, match="SM90 or later"):
        target.sparse_mqa_target_fwd(torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0))
    assert _VENDOR_TARGET not in sys.modules


def test_wrapper_routes_rocm_to_the_triton_teacher(monkeypatch):
    sys.modules.pop(_VENDOR_TARGET, None)
    import veomni.ops.kernels.dsa.sparse_mqa_target as target

    calls = []
    vendor = ModuleType(_TRITON_TARGET)
    vendor.sparse_mqa_target_fwd_interface = lambda *args: calls.append(args) or "target"
    monkeypatch.setitem(sys.modules, _TRITON_TARGET, vendor)
    monkeypatch.setattr(target.torch.version, "hip", "7.14", raising=False)
    monkeypatch.setattr(target, "IS_CUDA_AVAILABLE", True)

    assert target.sparse_mqa_target_fwd("q", "kv", "topk", "lse", 0.125) == "target"
    assert calls == [("q", "kv", "topk", "lse", 0.125)]
    assert _VENDOR_TARGET not in sys.modules


def reference_compressed_target(q, kv, attn_sink, topk_idxs, compressed_start, sm_scale):
    """Paper-correct teacher for DeepSeek-V3.2 eq. (4), in fp32.

    Deliberately written without reference to any LSE: the per-head denominator
    comes from one softmax over ``[selected slots ‖ sink]``, so the window and
    sink contributions are structurally present. This is the property Megatron's
    teacher violates (NVIDIA/Megatron-LM#5776) and the reason this reference must
    never be replaced by a call into the implementation.

    Args:
        q:               [B, S, H, D] any float dtype
        kv:              [B, S_kv, D] any float dtype
        attn_sink:       [H]
        topk_idxs:       [B, S, W + C] int, -1 for misses
        compressed_start: W, the index where the compressed slice begins
        sm_scale:        float

    Returns:
        [B, S, C] fp32, L1-normalised over the compressed slice.
    """
    b, s, h, d = q.shape
    valid = topk_idxs >= 0
    batch_index = torch.arange(b, device=kv.device).view(b, 1, 1)
    gathered = kv[batch_index, topk_idxs.clamp_min(0)]  # [B, S, W + C, D]
    logits = torch.einsum("bshd,bskd->bshk", q.float(), gathered.float()) * sm_scale
    logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, h, 1).expand(b, s, h, 1)
    probs = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]
    compressed = probs[..., compressed_start:].sum(dim=2)  # head sum -> [B, S, C]
    return compressed / compressed.sum(-1, keepdim=True).clamp_min(1e-20)


def test_reference_target_responds_to_sink_and_window():
    """The two perturbations Megatron's compressed-only teacher is blind to.

    A per-head softmax over the compressed entries alone would make both of
    these no-ops, so this test is what distinguishes a correct teacher from a
    plausible one. Two heads with opposing preferences are required: with one
    head the outer normalisation cancels the denominator entirely.
    """
    torch.manual_seed(0)
    b, s, h, d, w, c = 1, 3, 2, 16, 2, 4
    q = torch.randn(b, s, h, d)
    kv = torch.randn(b, w + c, d)
    topk = torch.arange(w + c).view(1, 1, -1).expand(b, s, -1).contiguous().to(torch.int32)
    sink = torch.zeros(h)
    scale = d**-0.5

    base = reference_compressed_target(q, kv, sink, topk, w, scale)

    bumped_sink = sink.clone()
    bumped_sink[0] = 5.0
    assert not torch.allclose(base, reference_compressed_target(q, kv, bumped_sink, topk, w, scale), atol=1e-4)

    bumped_kv = kv.clone()
    bumped_kv[:, 0] *= 4.0  # a window row, not a compressed row
    assert not torch.allclose(base, reference_compressed_target(q, bumped_kv, sink, topk, w, scale), atol=1e-4)


def test_reference_target_is_normalised():
    torch.manual_seed(1)
    q = torch.randn(2, 5, 4, 16)
    kv = torch.randn(2, 12, 16)
    topk = torch.randint(0, 12, (2, 5, 8), dtype=torch.int32)
    topk[0, 0, 0] = -1
    target = reference_compressed_target(q, kv, torch.zeros(4), topk, 4, 16**-0.5)
    assert torch.allclose(target.sum(-1), torch.ones(2, 5), atol=1e-5)
    assert (target >= 0).all()


def test_reference_target_all_invalid_compressed_row_is_zero():
    """A query whose *compressed* slots are all misses is not a distribution.

    ``test_reference_target_is_normalised`` only masks a slot in the window slice,
    where the compressed mass is unaffected. When the whole compressed slice
    misses, the mass being normalised is exactly zero and the ``clamp_min(1e-20)``
    divides it by a floor instead of by itself, so the row comes out as zeros
    rather than as a uniform distribution or a NaN. A later task takes a KL
    against this row and has to tolerate it, so the contract is pinned here and
    in ``test_target_kernel_all_invalid_compressed_row_is_zero`` for the kernel.
    """
    torch.manual_seed(3)
    b, s, h, d, w, c = 1, 2, 2, 16, 4, 4
    q = torch.randn(b, s, h, d)
    kv = torch.randn(b, w + c, d)
    topk = torch.arange(w + c).view(1, 1, -1).expand(b, s, -1).contiguous().to(torch.int32)
    topk[0, 0, w:] = -1  # query 0 keeps a valid window and loses every compressed slot

    target = reference_compressed_target(q, kv, torch.zeros(h), topk, w, d**-0.5)
    assert (target[0, 0] == 0).all()
    assert not torch.isnan(target).any()
    # The zero row is local: the untouched query is still normalised.
    assert torch.allclose(target[0, 1].sum(), torch.ones(()), atol=1e-5)


@pytest.mark.parametrize("heads", [8, 16, 64])
@pytest.mark.parametrize("c", [64, 128, 100])
def test_target_kernel_matches_reference(heads, c):
    """``heads=8`` pads to 16 inside the kernel; the padded heads must contribute
    nothing to the head sum. That is not automatic — a padded head has zero Q and
    would contribute ``exp2(0 - lse_pad)`` unless its LSE is padded to +inf.

    The ``c`` axis is the number of ``block_I``-sized slot tiles the kernel's
    ``T.Pipelined(NI)`` loop runs, which is the axis production actually stresses:
    ``index_topk = 512`` at ``block_I = 64`` is ``NI = 8``, never the ``NI = 1``
    that ``c = 64`` alone exercises. ``c = 128`` gives ``NI = 2``, so the loop body
    runs more than once against a reused ``tgt`` fragment and a moving output
    slice. ``c = 100`` gives ``NI = 2`` *and* is not a multiple of ``block_I``, so
    it is the only case that runs the interface's ``-1``-sentinel padding and the
    final ``[:, :, :topk]`` slice that has to hide it again.
    """
    _require_teacher_gpu()
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    torch.manual_seed(0)
    b, s, d, w = 2, 8, 64, 64
    device = DEVICE
    q = torch.randn(b, s, heads, d, device=device, dtype=torch.bfloat16)
    kv = torch.randn(b, 256, d, device=device, dtype=torch.bfloat16)
    sink = torch.randn(heads, device=device, dtype=torch.float32)
    topk = torch.randint(0, 256, (b, s, w + c), device=device, dtype=torch.int32)
    topk[0, 0, w] = -1  # a compressed miss in the first slot tile
    topk[1, 0, w + c - 1] = -1  # and one in the last, which only NI > 1 reaches
    scale = d**-0.5

    lse = _attention_lse(q, kv, sink, topk, scale)
    actual = sparse_mqa_target_fwd(q, kv, topk[:, :, w:].contiguous(), lse, sm_scale=scale)
    # The sentinel padding a non-multiple ``c`` needs must not survive into the
    # returned shape.
    assert actual.shape == (b, s, c)
    actual = actual / actual.sum(-1, keepdim=True).clamp_min(1e-20)

    expected = reference_compressed_target(q, kv, sink, topk, w, scale)
    # A normalised entry is ~1/C, i.e. 0.008 to 0.016 across this
    # parametrisation, so a tolerance of the order of
    # 1e-2 would exceed the values being compared and accept anything. It is not
    # a hypothetical: summing the wrong axis of the score tile yields a
    # per-head row sum whose normalised form sits 1.5e-2 from the truth, i.e.
    # inside a 2e-2 tolerance. The kernel and this reference consume the same
    # bf16 inputs and both accumulate in fp32, so they agree to 2e-8 absolute
    # and 5e-7 relative as measured on GB200; the bounds below leave three
    # orders of magnitude of headroom for a different GEMM summation order or a
    # TF32 einsum, while still rejecting the wrong-axis sum by a factor of 60.
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-2)


def test_rocm_attention_lse_feeds_the_triton_teacher():
    """The Triton attention LSE and the ROCm teacher share one base-2 contract."""
    if not (IS_CUDA_AVAILABLE and torch.version.hip is not None):
        pytest.skip("requires an AMD ROCm GPU")
    pytest.importorskip("triton")

    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd
    from veomni.ops.kernels.dsa.vendor.triton_sparse_mla import sparse_attn_triton

    torch.manual_seed(5)
    b, s, heads, dim, pool, window, compressed = 1, 4, 8, 512, 256, 64, 64
    q = torch.randn(b, s, heads, dim, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(b, pool, dim, device=DEVICE, dtype=torch.bfloat16)
    sink = torch.randn(heads, device=DEVICE, dtype=torch.float32)
    topk = torch.randint(0, pool, (b, s, window + compressed), device=DEVICE, dtype=torch.int32)
    topk[0, 0, window] = -1
    scale = dim**-0.5

    _, lse = sparse_attn_triton(q, kv, sink, topk, sm_scale=scale, return_lse=True)
    actual = sparse_mqa_target_fwd(q, kv, topk[:, :, window:].contiguous(), lse, sm_scale=scale)
    actual = actual / actual.sum(-1, keepdim=True).clamp_min(1e-20)
    expected = reference_compressed_target(q, kv, sink, topk, window, scale)

    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-2)


def test_target_kernel_zeroes_invalid_slots():
    _require_teacher_gpu()
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    torch.manual_seed(2)
    b, s, heads, d, w, c = 1, 4, 16, 64, 64, 64
    q = torch.randn(b, s, heads, d, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(b, 256, d, device=DEVICE, dtype=torch.bfloat16)
    sink = torch.zeros(heads, device=DEVICE, dtype=torch.float32)
    topk = torch.randint(0, 256, (b, s, w + c), device=DEVICE, dtype=torch.int32)
    topk[:, :, w + 3] = -1
    scale = d**-0.5

    lse = _attention_lse(q, kv, sink, topk, scale)
    target = sparse_mqa_target_fwd(q, kv, topk[:, :, w:].contiguous(), lse, sm_scale=scale)
    assert (target[:, :, 3] == 0).all()


def test_target_kernel_all_invalid_compressed_row_is_zero():
    """The kernel's half of the contract pinned in
    ``test_reference_target_all_invalid_compressed_row_is_zero``: an all-miss
    compressed row comes back as exact zeros, and the caller's ``clamp_min``
    normalisation leaves it as zeros rather than turning it into a NaN or a
    uniform distribution."""
    _require_teacher_gpu()
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    torch.manual_seed(4)
    b, s, heads, d, w, c = 1, 4, 16, 64, 64, 64
    q = torch.randn(b, s, heads, d, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(b, 256, d, device=DEVICE, dtype=torch.bfloat16)
    sink = torch.zeros(heads, device=DEVICE, dtype=torch.float32)
    topk = torch.randint(0, 256, (b, s, w + c), device=DEVICE, dtype=torch.int32)
    topk[0, 0, w:] = -1  # query 0 keeps a valid window and loses every compressed slot
    scale = d**-0.5

    lse = _attention_lse(q, kv, sink, topk, scale)
    raw = sparse_mqa_target_fwd(q, kv, topk[:, :, w:].contiguous(), lse, sm_scale=scale)
    assert (raw[0, 0] == 0).all()

    normalised = raw / raw.sum(-1, keepdim=True).clamp_min(1e-20)
    assert (normalised[0, 0] == 0).all()
    assert not torch.isnan(normalised).any()
    # Still local: the queries with valid compressed slots are unaffected.
    assert (raw[0, 1:] > 0).any()
    assert torch.allclose(normalised[0, 1:].sum(-1), torch.ones(s - 1, device=DEVICE), atol=1e-5)
    # And the reference agrees on the same input, so the contract is one contract.
    assert (reference_compressed_target(q, kv, sink, topk, w, scale)[0, 0] == 0).all()


def test_target_kernel_rejects_more_than_64_heads():
    _require_teacher_gpu()
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    q = torch.randn(1, 2, 128, 64, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(1, 128, 64, device=DEVICE, dtype=torch.bfloat16)
    topk = torch.zeros(1, 2, 64, device=DEVICE, dtype=torch.int32)
    lse = torch.zeros(1, 2, 128, device=DEVICE, dtype=torch.float32)
    # Matching on "64" alone would also be satisfied by the head-multiple assert
    # or by any message that happens to mention a shape of 64.
    with pytest.raises(RuntimeError, match="one block owns the head sum"):
        sparse_mqa_target_fwd(q, kv, topk, lse)


def test_target_kernel_rejects_non_bfloat16_inputs():
    """The kernel hardcodes ``dtype = T.bfloat16``; the interface names that
    constraint instead of letting an fp16 caller fall into tilelang's lowering."""
    _require_teacher_gpu()
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    q = torch.randn(1, 2, 16, 64, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(1, 128, 64, device=DEVICE, dtype=torch.bfloat16)
    topk = torch.zeros(1, 2, 64, device=DEVICE, dtype=torch.int32)
    lse = torch.zeros(1, 2, 16, device=DEVICE, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="bfloat16-only, got q"):
        sparse_mqa_target_fwd(q.to(torch.float16), kv, topk, lse)
    with pytest.raises(RuntimeError, match="bfloat16-only, got kv"):
        sparse_mqa_target_fwd(q, kv.to(torch.float16), topk, lse)


def test_target_kernel_rejects_empty_kv():
    """The gather clamps candidate rows into ``[0, S_kv - 1]``, so an empty kv
    would clamp to row 0 of a tensor with no rows -- an out-of-bounds device read
    that the candidate mask cannot prevent, since it only zeroes the score after
    the gather. ``sparse_mqa_fwd_interface`` guards this; mirror it here."""
    _require_teacher_gpu()
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    q = torch.randn(1, 2, 16, 64, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(1, 0, 64, device=DEVICE, dtype=torch.bfloat16)
    topk = torch.zeros(1, 2, 64, device=DEVICE, dtype=torch.int32)
    lse = torch.zeros(1, 2, 16, device=DEVICE, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="at least one row"):
        sparse_mqa_target_fwd(q, kv, topk, lse)


def test_rocm_target_allows_empty_pool_when_candidate_width_is_zero():
    if not (IS_CUDA_AVAILABLE and torch.version.hip is not None):
        pytest.skip("requires the ROCm Triton teacher")
    pytest.importorskip("triton")
    from veomni.ops.kernels.dsa.sparse_mqa_target import sparse_mqa_target_fwd

    q = torch.randn(1, 2, 16, 64, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.empty(1, 0, 64, device=DEVICE, dtype=torch.bfloat16)
    topk = torch.empty(1, 2, 0, device=DEVICE, dtype=torch.int32)
    lse = torch.zeros(1, 2, 16, device=DEVICE, dtype=torch.float32)

    target = sparse_mqa_target_fwd(q, kv, topk, lse)
    assert target.shape == (1, 2, 0)
    assert target.dtype == torch.float32
    assert target.device == q.device


def test_rocm_target_rejects_mismatched_shapes():
    if not (IS_CUDA_AVAILABLE and torch.version.hip is not None):
        pytest.skip("requires the ROCm Triton teacher")
    pytest.importorskip("triton")
    from veomni.ops.kernels.dsa.vendor.triton_sparse_mla_target import sparse_mqa_target_fwd_interface

    q = torch.randn(1, 2, 16, 64, device=DEVICE, dtype=torch.bfloat16)
    kv = torch.randn(1, 8, 64, device=DEVICE, dtype=torch.bfloat16)
    topk = torch.zeros(1, 2, 4, device=DEVICE, dtype=torch.int32)
    lse = torch.zeros(1, 2, 16, device=DEVICE, dtype=torch.float32)

    with pytest.raises(RuntimeError, match=r"kv must be \[B=1, P, D=64\]"):
        sparse_mqa_target_fwd_interface(q, kv[:, 0], topk, lse)
    with pytest.raises(RuntimeError, match=r"kv must be \[B=1, P, D=64\]"):
        sparse_mqa_target_fwd_interface(q, kv.repeat(2, 1, 1), topk, lse)
    with pytest.raises(RuntimeError, match=r"kv must be \[B=1, P, D=64\]"):
        sparse_mqa_target_fwd_interface(q, kv[..., :-1], topk, lse)
    with pytest.raises(RuntimeError, match=r"topk_idxs must be \[B=1, S=2, C\]"):
        sparse_mqa_target_fwd_interface(q, kv, topk[..., 0], lse)
    with pytest.raises(RuntimeError, match=r"topk_idxs must be \[B=1, S=2, C\]"):
        sparse_mqa_target_fwd_interface(q, kv, topk.repeat(2, 1, 1), lse)
    with pytest.raises(RuntimeError, match=r"lse must be \[B=1, S=2, H=16\]"):
        sparse_mqa_target_fwd_interface(q, kv, topk, lse[..., :-1])


def test_sparse_attn_returns_non_differentiable_lse():
    require_nvidia_cuda("tilelang", min_cc=90)
    from veomni.ops import VeomniOp

    sparse_attn_tilelang = VeomniOp("dsa_attention", "deepseek_v4", "tilelang")

    torch.manual_seed(3)
    b, s, heads, d = 1, 8, 16, 64
    q = torch.randn(b, s, heads, d, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(b, 128, d, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    sink = torch.randn(heads, device=DEVICE, dtype=torch.float32, requires_grad=True)
    topk = torch.randint(0, 128, (b, s, 64), device=DEVICE, dtype=torch.int32)
    # No full-resolution rows means no sliding window, so ``topk`` is every slot.
    positions = torch.zeros(b, s, dtype=torch.long, device=DEVICE)
    contract = {
        "sliding_window": 1,
        "compress_ratio": 1,
        "candidates": CompressedCandidates(topk_indices=topk),
        "sm_scale": d**-0.5,
    }

    out_only = sparse_attn_tilelang(q, kv[:, :0], kv, sink, positions, **contract)
    out, lse = sparse_attn_tilelang(q, kv[:, :0], kv, sink, positions, **contract, return_lse=True)
    _, eager_lse = VeomniOp("dsa_attention", "deepseek_v4", "eager")(
        q.detach(), kv.detach()[:, :0], kv.detach(), sink.detach(), positions, **contract, return_lse=True
    )

    torch.testing.assert_close(out_only, out)
    torch.testing.assert_close(lse, eager_lse, atol=ATTN_ATOL, rtol=ATTN_RTOL)
    assert lse.shape == (b, s, heads)
    assert lse.dtype == torch.float32
    assert not lse.requires_grad, "the LSE feeds a detached teacher and must not open a path back into attention"

    out.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
