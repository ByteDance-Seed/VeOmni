# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Hopper/Blackwell FP8 numerics against independent quantized and BF16 references."""

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.ops.moe_experts.reference import standard_ep_reference
from veomni.ops import resolve_op


_DEVICE_CONTEXT_LAUNCH = LaunchSpec(nproc=2)


@pytest.fixture(autouse=True)
def _supported_gpu():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA Hopper or Blackwell is required.")
    if torch.cuda.get_device_capability() not in ((9, 0), (10, 0)):
        pytest.skip("The DeepGEMM FP8 training backend targets SM90/SM100.")
    pytest.importorskip("deep_gemm")


def _relative_error(actual, expected, limit, label):
    assert torch.isfinite(actual).all(), label
    error = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
    assert error < limit, f"{label}: relative L2 {error.item():.6f} >= {limit}"


def _scale_for_device(scales):
    if torch.cuda.get_device_capability(scales.device) == (10, 0):
        scales = torch.exp2(torch.ceil(torch.log2(scales)))
    return scales


def _quantized_rows(x):
    blocks = x.float().reshape(x.shape[0], -1, 128)
    scales = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
    scales = _scale_for_device(scales)
    return ((blocks / scales).to(torch.float8_e4m3fn).float() * scales).reshape(x.shape)


def _quantized_columns(x):
    padded = F.pad(x.float(), (0, 0, 0, (-x.shape[0]) % 128))
    blocks = padded.reshape(-1, 128, x.shape[1])
    scales = blocks.abs().amax(1, keepdim=True).clamp_min(1e-4) / 448
    scales = _scale_for_device(scales)
    return ((blocks / scales).to(torch.float8_e4m3fn).float() * scales).reshape(padded.shape)[: x.shape[0]]


def _quantized_weight(w):
    n, k = w.shape
    blocks = w.float().reshape(n // 128, 128, k // 128, 128)
    scales = blocks.abs().amax((1, 3), keepdim=True).clamp_min(1e-4) / 448
    scales = _scale_for_device(scales)
    return ((blocks / scales).to(torch.float8_e4m3fn).float() * scales).reshape(n, k)


class _ReferenceLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return (_quantized_rows(x) @ _quantized_weight(w).T).bfloat16()

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        dx = (_quantized_rows(g) @ _quantized_weight(w)).bfloat16()
        dw = (_quantized_columns(g).T @ _quantized_columns(x)).bfloat16()
        return dx, dw


def _quantized_moe_reference(x, routing, selected, w1, w2, limit):
    output = torch.zeros_like(x)
    for expert in range(w1.shape[0]):
        rows, slots = torch.where(selected == expert)
        if rows.numel() == 0:
            continue
        gate, up = _ReferenceLinear.apply(x[rows], w1[expert]).chunk(2, dim=-1)
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        values = _ReferenceLinear.apply(F.silu(gate) * up, w2[expert])
        output.index_add_(0, rows, (values * routing[rows, slots, None]).to(x.dtype))
    return output


def test_dynamic_routed_sizes_reuse_preparation_kernels():
    """Changing token counts reuses row-quantization and SwiGLU binaries."""
    from veomni.ops.kernels.moe_experts.shared.deepgemm import (
        GroupedLayout,
        RecomputedSwiGLU,
        _row_quant_kernel,
        _swiglu_kernel,
        quantize_rows,
    )

    device = torch.cuda.current_device()
    cache_sizes = None
    for tokens in (129, 257, 385):
        x = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        layout = GroupedLayout.from_counts(torch.tensor([tokens]), x.device)
        q, scales = quantize_rows(x, layout)
        restored = q[layout.unpad].float() * scales[layout.unpad].repeat_interleave(128, dim=1)
        torch.testing.assert_close(restored, _quantized_rows(x.detach()), rtol=0, atol=0)
        output = RecomputedSwiGLU.apply(x, None)
        grad = torch.randn_like(output)
        dx = torch.autograd.grad(output, x, grad)[0]
        gate, up = x.chunk(2, dim=-1)
        expected = F.silu(gate) * up
        expected_dx = torch.autograd.grad(expected, x, grad)[0]
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(dx, expected_dx, rtol=0.01, atol=0.015625)
        # Inspect actual compiled binaries, not annotations on the Python signature.
        current = tuple(len(kernel.device_caches[device][0]) for kernel in (_row_quant_kernel, _swiglu_kernel))
        if cache_sizes is None:
            cache_sizes = current
        else:
            assert current == cache_sizes, "Dynamic routed sizes created additional kernel specializations."


@pytest.mark.parametrize("counts", [[0, 17, 129, 33], [128, 256, 0, 1]])
def test_grouped_linear_quantization_axes(counts):
    from deep_gemm.testing import calc_diff

    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, GroupedLinear

    torch.manual_seed(42)
    # Adjacent experts have very different ranges; sharing a token block across
    # their boundary would corrupt both the FP8 reference and the BF16 comparison.
    x = torch.cat([torch.randn(n, 256, device="cuda") * (0.1 * (i + 1)) for i, n in enumerate(counts)])
    x = x.bfloat16().requires_grad_()
    w = (torch.randn(4, 384, 256, device="cuda") * 0.04).bfloat16().requires_grad_()
    g = (torch.randn(sum(counts), 384, device="cuda") * 0.1).bfloat16()
    y = GroupedLinear.apply(x, w, GroupedLayout.from_counts(torch.tensor(counts), x.device))
    dx, dw = torch.autograd.grad(y, (x, w), g)
    offset = 0
    for i, n in enumerate(counts):
        if not n:
            assert torch.count_nonzero(dw[i]) == 0
            continue
        xe, ge = x[offset : offset + n].detach(), g[offset : offset + n]
        we = w[i].detach()
        qx, qg, qw = _quantized_rows(xe), _quantized_rows(ge), _quantized_weight(we)
        references = (
            (y[offset : offset + n], qx @ qw.T, xe.float() @ we.float().T, "forward"),
            (dx[offset : offset + n], qg @ qw, ge.float() @ we.float(), "dgrad"),
            (dw[i], _quantized_columns(ge).T @ _quantized_columns(xe), ge.float().T @ xe.float(), "wgrad"),
        )
        for actual, quantized, bf16, label in references:
            _relative_error(actual, quantized.bfloat16(), 0.005, f"quantized {label}")
            # Upstream's FP8 GEMM gate is a normalized SQUARED error, not
            # relative L2. Test each GEMM against the same 0.001 criterion.
            diff = calc_diff(actual, bf16.bfloat16())
            assert diff < 0.001, f"BF16 {label}: upstream calc_diff={diff}"
        offset += n


@pytest.mark.parametrize("input_grad,weight_grad", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("counts", [[511, 513], [1, 1, 1, 1]])
@pytest.mark.parametrize("recompute_weight", [True, False])
def test_grouped_linear_compact_saved_state_and_retained_graph(input_grad, weight_grad, counts, recompute_weight):
    """Saved state stays compact while frozen operands and repeated backward work."""
    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, GroupedLinear

    torch.manual_seed(57)
    x = torch.randn(sum(counts), 256, device="cuda", dtype=torch.bfloat16).requires_grad_(input_grad)
    w = (torch.randn(len(counts), 384, 256, device="cuda") * 0.04).bfloat16().requires_grad_(weight_grad)
    saved_bytes = 0

    def pack(tensor):
        nonlocal saved_bytes
        # An alias to a live source parameter adds no storage.
        if tensor.data_ptr() != w.data_ptr():
            saved_bytes += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        y = GroupedLinear.apply(x, w, GroupedLayout.from_counts(torch.tensor(counts), x.device), recompute_weight)
    # Include ragged-group alignment and scale metadata in the budget. Saving
    # the BF16 input as well as the FP8 weight transpose would exceed it.
    if sum(counts) > 128:
        assert saved_bytes < 1.2 * (x.numel() + w.numel())
    else:
        # Padding tiny groups must not inflate saved activations beyond BF16.
        assert saved_bytes < 1.01 * w.numel() + x.numel() * x.element_size()
    g = torch.randn_like(y)
    leaves = tuple(value for value in (x, w) if value.requires_grad)
    first = torch.autograd.grad(y, leaves, g, retain_graph=True)
    second = torch.autograd.grad(y, leaves, g)
    for actual, expected in zip(second, first):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("limit", [None, 0.7, 1.0, 10.0])
@pytest.mark.parametrize("strided", [False, True])
def test_recomputed_swiglu_matches_eager_rounding(limit, strided):
    from veomni.ops.kernels.moe_experts.shared.deepgemm import RecomputedSwiGLU

    torch.manual_seed(2026)
    projected = (torch.randn(131, 256, device="cuda") * 10).bfloat16()
    if strided:
        projected = projected.T.contiguous().T
    projected.requires_grad_()
    # Exact clamp boundaries must pass the gradient through, as torch.clamp does.
    with torch.no_grad():
        boundary = 10 if limit is None else limit
        projected[0, :3] = projected[0, 128:131] = torch.tensor([-boundary, 0, boundary], device="cuda")
    source = projected.detach().clone()
    gate, up = projected.chunk(2, dim=-1)
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    expected = F.silu(gate) * up
    actual = RecomputedSwiGLU.apply(projected, limit)
    grad = torch.randn_like(expected)
    if strided:
        grad = grad.T.contiguous().T
    expected_grad = torch.autograd.grad(expected, projected, grad)[0]
    actual_grad = torch.autograd.grad(actual, projected, grad)[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    torch.testing.assert_close(projected, source, atol=0, rtol=0)


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_chunked_wgrad_matches_full_expert_group(monkeypatch, chunk_size):
    import veomni.ops.kernels.moe_experts.shared.deepgemm as fp8

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Only SM90 uses the bounded FP32 wgrad workspace.")
    torch.manual_seed(2026)
    # Cover an empty first chunk, an empty final chunk, a partial expert group,
    # and a reused accumulator whose previous expert had a nonzero gradient.
    counts = [0, 0, 129, 17, 0, 0, 3, 0, 0]
    n, k = 384, 256
    x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn(len(counts), n, k, device="cuda") * 0.04).bfloat16().requires_grad_()
    g = torch.randn(sum(counts), n, device="cuda", dtype=torch.bfloat16)
    layout = fp8.GroupedLayout.from_counts(torch.tensor(counts), x.device)
    y = fp8.GroupedLinear.apply(x, w, layout)
    full = torch.autograd.grad(y, (x, w), g, retain_graph=True)
    monkeypatch.setattr(fp8, "_WGRAD_WORKSPACE_BYTES", chunk_size * n * k * 4)
    chunked = torch.autograd.grad(y, (x, w), g)
    for actual, expected in zip(chunked, full):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.count_nonzero(chunked[1][torch.tensor(counts, device="cuda") == 0]) == 0


@pytest.mark.parametrize("experts", [7, 129, 257])
def test_sm100_direct_wgrad_matches_fp32_accumulation(experts, monkeypatch):
    import deep_gemm

    from veomni.ops.kernels.moe_experts.shared import deepgemm as fp8

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Direct K-grouped BF16 output requires SM100.")
    torch.manual_seed(2026)
    counts = [0] * experts
    # Includes empty groups, unaligned token counts, a tail beyond 128 groups,
    # and an entirely empty middle chunk when experts=257.
    counts[1], counts[-1] = 17, 129
    x = torch.randn(sum(counts), 256, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(sum(counts), 128, device="cuda", dtype=torch.bfloat16)
    layout = fp8.GroupedLayout.from_counts(torch.tensor(counts), x.device)
    qa, sa = fp8.quantize_columns(g, layout)
    qb, sb = fp8.quantize_columns(x, layout)
    expected = torch.zeros(experts, 128, 256, device=x.device, dtype=torch.float32)
    begin = 0
    for first in range(0, experts, 128):
        last = min(first + 128, experts)
        ks = layout.padded_counts[first:last]
        end = begin + sum(ks)
        if end > begin:
            accumulator = expected[first:last]
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (qa[begin:end], sa[begin // 128 : end // 128]),
                (qb[begin:end], sb[begin // 128 : end // 128]),
                accumulator,
                ks,
                layout.ks[first:last],
                accumulator,
                recipe=(1, 1, 128),
                use_psum_layout=False,
            )
        begin = end

    # Poison uninitialized output so skipped empty experts cannot pass by luck.
    original_empty = torch.empty

    def poisoned_empty(*args, **kwargs):
        value = original_empty(*args, **kwargs)
        if value.dtype == torch.bfloat16:
            value.fill_(float("nan"))
        return value

    with monkeypatch.context() as patcher:
        patcher.setattr(torch, "empty", poisoned_empty)
        actual = fp8._weight_gradient(x, g, layout, expected.shape, torch.bfloat16)
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
    assert torch.count_nonzero(actual[torch.tensor(counts, device=x.device) == 0]) == 0


@pytest.mark.parametrize("use_ue8m0", [False, True])
def test_quantizers_match_deepgemm_reference(use_ue8m0):
    from deep_gemm.utils import per_block_cast_to_fp8, per_channel_cast_to_fp8, per_token_cast_to_fp8

    from veomni.ops.kernels.moe_experts.shared.deepgemm import (
        GroupedLayout,
        quantize_columns,
        quantize_rows,
        quantize_weights,
    )

    torch.manual_seed(2026)
    counts = [0, 1, 127, 128, 129, 511, 513]
    x = torch.cat(
        [torch.randn(n, 256, device="cuda", dtype=torch.bfloat16) * 10 ** (i - 5) for i, n in enumerate(counts)]
    )
    x = x.T.contiguous().T  # Quantizers must honor non-contiguous input strides.
    layout = GroupedLayout.from_counts(torch.tensor(counts), x.device)
    layout.use_ue8m0 = use_ue8m0
    qr, sr = quantize_rows(x, layout)
    qc, sc = quantize_columns(x, layout)
    w = torch.randn(len(counts), 384, 256, device="cuda", dtype=torch.bfloat16) * 0.02
    qw, sw, qwt, swt = quantize_weights(w, use_ue8m0=use_ue8m0)
    # Single-orientation kernels must preserve the exact payload and scales.
    normal = quantize_weights(w, use_ue8m0=use_ue8m0, store_transpose=False)
    transposed = quantize_weights(w, use_ue8m0=use_ue8m0, store_normal=False)
    assert normal[2:] == (None, None) and transposed[:2] == (None, None)
    for actual, expected in zip(normal[:2] + transposed[2:], (qw, sw, qwt, swt)):
        torch.testing.assert_close(actual.float(), expected.float(), atol=0, rtol=0)
    with pytest.raises(ValueError):
        quantize_weights(w, store_normal=False, store_transpose=False)
    source, target = 0, 0
    for expert, (n, p) in enumerate(zip(counts, layout.padded_counts)):
        expected_w, expected_s = per_block_cast_to_fp8(w[expert], use_ue8m0=use_ue8m0)
        torch.testing.assert_close(qw[expert].float(), expected_w.float(), atol=0, rtol=0)
        torch.testing.assert_close(sw[expert], expected_s, atol=0, rtol=0)
        torch.testing.assert_close(qwt[expert].float(), expected_w.float().T, atol=0, rtol=0)
        torch.testing.assert_close(swt[expert], expected_s.T, atol=0, rtol=0)
        if n:
            padded = F.pad(x[source : source + n], (0, 0, 0, p - n)).contiguous()
            expected_r, expected_rs = per_token_cast_to_fp8(padded, use_ue8m0=use_ue8m0)
            expected_c, expected_cs = per_channel_cast_to_fp8(padded, use_ue8m0=use_ue8m0)
            torch.testing.assert_close(qr[target : target + p].float(), expected_r.float(), atol=0, rtol=0)
            torch.testing.assert_close(sr[target : target + p], expected_rs, atol=0, rtol=0)
            if use_ue8m0:
                packed_columns = qc[target : target + p]
                column_scales = sc[target // 128 : (target + p) // 128]
            else:
                packed_columns = qc[target * 256 : (target + p) * 256].reshape(256, p).T
                column_scales = sc[:, target // 128 : (target + p) // 128].T
            torch.testing.assert_close(packed_columns.float(), expected_c.float(), atol=0, rtol=0)
            torch.testing.assert_close(column_scales, expected_cs, atol=0, rtol=0)
        source += n
        target += p


@pytest.mark.parametrize("merged,limit,routing_dtype", [(True, None, torch.float32), (False, 0.7, torch.bfloat16)])
def test_full_moe_forward_backward(merged, limit, routing_dtype):
    torch.manual_seed(19)
    e, t, h, intermediate = 4, 139, 256, 128
    x = torch.randn(t, h, device="cuda", dtype=torch.bfloat16)
    w1 = (torch.randn(e, 2 * intermediate, h, device="cuda") * 0.03).bfloat16()
    w2 = (torch.randn(e, h, intermediate, device="cuda") * 0.03).bfloat16()
    routing = torch.rand(t, 2, device="cuda", dtype=routing_dtype)
    # Expert 3 is empty. Duplicate assignments are legal on the non-EP path.
    selected = torch.randint(0, e - 1, (t, 2), device="cuda")
    grad = torch.randn_like(x) * 0.1
    backend = resolve_op("moe_experts", "standard", "deepgemm").wrapper
    empty = torch.empty(0, device="cuda")
    results = []
    for reference in ("kernel", "bf16", "quantized"):
        leaves = [a.detach().clone().requires_grad_() for a in (x, routing, w1, w2)]
        xi, ri, wi, wo = leaves
        a, b = wi.chunk(2, dim=1)
        if reference == "bf16":
            y = standard_ep_reference(xi, ri, selected, a, b, wo, num_experts=e, swiglu_limit=limit)
        elif reference == "quantized":
            y = _quantized_moe_reference(xi, ri, selected, wi, wo, limit)
        else:
            y = backend(
                xi,
                ri,
                selected,
                empty if merged else a,
                empty if merged else b,
                wo,
                wi if merged else empty,
                num_experts=e,
                swiglu_limit=limit,
            )
        results.append((y, *torch.autograd.grad(y, leaves, grad)))
    for label, actual, bf16, quantized in zip(("output", "hidden", "router", "gate_up", "down"), *results):
        _relative_error(actual, quantized, 0.01, f"quantized {label}")
        # The derivative at the clamp boundary is discontinuous; use the
        # independent FP8 oracle above for that deliberately adversarial case.
        if limit is None or label not in ("hidden", "gate_up"):
            _relative_error(actual, bf16, 0.085, f"BF16 {label}")
    assert torch.count_nonzero(results[0][-1][-1]) == 0
    assert torch.count_nonzero(results[0][-2][-1]) == 0


@pytest.mark.parametrize("weight_kind", ["parameter", "cast", "split", "strided"])
def test_weight_saved_state_avoids_temporary_bf16_storage(weight_kind):
    from veomni.ops.kernels.moe_experts.standard.deepgemm import wrapper

    torch.manual_seed(91)
    x = torch.randn(131, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.nn.Parameter(torch.randn(2, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.03)
    w2 = torch.nn.Parameter(torch.randn(2, 256, 128, device="cuda", dtype=torch.bfloat16) * 0.03)
    if weight_kind == "cast":
        w1, w2 = (torch.nn.Parameter(w.float()) for w in (w1, w2))
        fc1, fc2 = w1.bfloat16(), w2.bfloat16()
    elif weight_kind == "strided":
        w1, w2 = (torch.nn.Parameter(w.transpose(1, 2).contiguous().transpose(1, 2)) for w in (w1, w2))
        fc1, fc2 = w1, w2
    else:
        fc1, fc2 = w1, w2
    empty = x.new_empty(0)
    a, b = fc1.chunk(2, dim=1) if weight_kind == "split" else (empty, empty)
    saved = []

    def pack(tensor):
        saved.append((tensor.data_ptr(), tuple(tensor.shape), tensor.dtype))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        y = wrapper(
            x,
            torch.ones(131, 2, device="cuda") / 2,
            torch.tensor([0, 1], device="cuda").expand(131, -1),
            a,
            b,
            fc2,
            empty if weight_kind == "split" else fc1,
            num_experts=2,
        )
    # Real parameters can be referenced for dgrad. Temporary BF16 weight
    # buffers must be replaced by the smaller invocation-local FP8 transpose.
    for weight, shape, reuse in (
        (fc1, (2, 256, 256), weight_kind == "parameter"),
        (fc2, (2, 128, 256), weight_kind in ("parameter", "split")),
    ):
        assert any(ptr == weight.data_ptr() for ptr, _, _ in saved) == reuse
        assert any(size == shape and dtype == torch.float8_e4m3fn for _, size, dtype in saved) != reuse
    y.backward(torch.randn_like(y))
    assert all(torch.isfinite(value.grad).all() for value in (x, w1, w2))


def test_empty_moe_has_zero_gradients():
    from veomni.ops.kernels.moe_experts.standard.deepgemm import wrapper

    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    routing = torch.empty(0, 2, device="cuda", requires_grad=True)
    w1 = torch.randn(2, 256, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    empty = torch.empty(0, device="cuda")
    y = wrapper(x, routing, routing.long(), empty, empty, w2, w1, num_experts=2)
    grads = torch.autograd.grad(y.sum(), (x, routing, w1, w2))
    assert y.shape == x.shape
    assert all(torch.count_nonzero(g) == 0 for g in grads)


def test_checkpointed_fp8_gradients():
    from torch.utils.checkpoint import checkpoint

    from veomni.ops.kernels.moe_experts.standard.deepgemm import wrapper

    torch.manual_seed(77)
    x = torch.randn(257, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = (torch.randn(2, 256, 128, device="cuda", dtype=torch.bfloat16) * 0.03).requires_grad_()
    w2 = (torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.03).requires_grad_()
    routing = torch.rand(257, 2, device="cuda", requires_grad=True)
    indices = torch.tensor([0, 1], device="cuda").expand(257, -1)
    empty = x.new_empty(0)

    def run(x, routing, w1, w2):
        return wrapper(x, routing, indices, empty, empty, w2, w1, num_experts=2)

    grad = torch.randn_like(x)
    leaves = (x, routing, w1, w2)
    ordinary = torch.autograd.grad(run(*leaves), leaves, grad)
    recomputed = torch.autograd.grad(checkpoint(run, *leaves, use_reentrant=False), leaves, grad)
    for actual, expected in zip(recomputed, ordinary):
        _relative_error(actual, expected, 0.005, "checkpoint gradient")


@pytest.mark.parametrize("bad", ["shape", "dtype", "routing", "expert_id"])
def test_invalid_operands_fail_explicitly(bad):
    from veomni.ops.kernels.moe_experts.standard.deepgemm import wrapper

    h = 64 if bad == "shape" else 128
    x = torch.zeros(1, h, device="cuda", dtype=torch.float32 if bad == "dtype" else torch.bfloat16)
    w1 = torch.zeros(2, 256, h, device="cuda", dtype=torch.bfloat16)
    w2 = torch.zeros(2, h, 128, device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor([[2 if bad == "expert_id" else 0]], device="cuda")
    routing = torch.ones(1 if bad == "routing" else (1, 1), device="cuda")
    empty = x.new_empty(0)
    with pytest.raises(ValueError):
        wrapper(x, routing, indices, empty, empty, w2, w1, num_experts=2)


def test_quantization_offsets_above_int32():
    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, quantize_columns, quantize_rows

    # Only the last two rows are touched; the allocation makes their genuine
    # device addresses exceed 2^31 elements while strides themselves stay int32.
    # An unusually large stride alone would promote a Triton constexpr to int64
    # and would not expose multiplication overflow for ordinary contiguous rows.
    if torch.cuda.mem_get_info()[0] < 8 * 2**30:
        pytest.skip("Requires 8 GiB free for the large-address regression.")
    h, start = 5120, 2**31 // 5120 + 1
    x = torch.empty(start + 2, h, device="cuda", dtype=torch.bfloat16)
    x[-2:] = torch.linspace(-1, 1, 2 * h, device="cuda").reshape(2, h)
    layout = GroupedLayout.from_counts(torch.tensor([2]), x.device)
    layout.rows[:2] += start
    layout.metadata[0, 0] = start
    qc, sc = quantize_columns(x, layout)
    if layout.use_ue8m0:
        columns = qc[:2].float() * sc[0]
    else:
        columns = qc.view(h, 128).T[:2].float() * sc[:, 0]
    # Exercise overflow in Q stores as well as X loads. Invalid prefix rows
    # write zeros without reading the uninitialized prefix of X.
    padded_rows = (start + 2 + 127) // 128 * 128
    layout.rows = torch.full((padded_rows,), -1, device="cuda", dtype=torch.int32)
    layout.rows[-2:] = torch.arange(start, start + 2, device="cuda", dtype=torch.int32)
    qr, sr = quantize_rows(x, layout)
    rows = qr[-2:].float() * sr[-2:].repeat_interleave(128, dim=1)
    _relative_error(rows, _quantized_rows(x[-2:]), 0.001, "large-offset row quantization")
    _relative_error(columns, _quantized_columns(x[-2:]), 0.001, "large-offset column quantization")


def test_many_experts_with_empty_groups():
    from deep_gemm.testing import calc_diff

    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, GroupedLinear

    torch.manual_seed(51)
    counts = [0] * 384
    counts[0], counts[128], counts[383] = 17, 129, 1
    x = torch.randn(sum(counts), 128, device="cuda", dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn(384, 128, 128, device="cuda") * 0.04).bfloat16().requires_grad_()
    dy = torch.randn(sum(counts), 128, device="cuda", dtype=torch.bfloat16)
    y = GroupedLinear.apply(x, w, GroupedLayout.from_counts(torch.tensor(counts), x.device))
    dw = torch.autograd.grad(y, w, dy)[0]
    offset = 0
    for expert, n in enumerate(counts):
        if n:
            expected = dy[offset : offset + n].float().T @ x[offset : offset + n].float()
            assert calc_diff(dw[expert], expected.bfloat16()) < 0.001
        else:
            assert torch.count_nonzero(dw[expert]) == 0
        offset += n


@pytest.mark.launch_plan(provider=_DEVICE_CONTEXT_LAUNCH)
@pytest.mark.skipif(runner_device_count() < 2, reason="Two GPUs are required.")
def test_grouped_linear_uses_tensor_device():
    if torch.cuda.device_count() < 2 or torch.cuda.get_device_capability(1) != torch.cuda.get_device_capability(0):
        pytest.skip("Two GPUs of the same supported architecture are required.")
    # DeepGEMM caches device-bound CUfunction handles process-wide. Test device
    # guards in fresh workers, each using only the non-current device.
    mp.spawn(_non_current_device_worker, nprocs=_DEVICE_CONTEXT_LAUNCH.nproc, join=True)


def _non_current_device_worker(rank):
    from deep_gemm.testing import calc_diff

    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, GroupedLinear

    torch.manual_seed(104)
    operand_device = f"cuda:{1 - rank}"
    with torch.cuda.device(rank):
        x = torch.randn(129, 128, device=operand_device, dtype=torch.bfloat16).requires_grad_()
        w = (torch.randn(1, 128, 128, device=operand_device) * 0.04).bfloat16().requires_grad_()
        dy = torch.randn_like(x)
        y = GroupedLinear.apply(x, w, GroupedLayout.from_counts(torch.tensor([129]), x.device))
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        assert torch.cuda.current_device() == rank
        for actual, expected in (
            (y, x.float() @ w[0].float().T),
            (dx, dy.float() @ w[0].float()),
            (dw[0], dy.float().T @ x.float()),
        ):
            assert actual.device == x.device
            assert calc_diff(actual, expected.bfloat16()) < 0.001

        from veomni.ops.kernels.moe_experts.standard.deepgemm import wrapper

        routing = torch.ones(129, 1, device=x.device, dtype=x.dtype).requires_grad_()
        selected = torch.zeros(129, 1, device=x.device, dtype=torch.int64)
        w1 = torch.cat((w.detach(), w.detach()), dim=1).requires_grad_()
        w2 = w.detach().clone().requires_grad_()
        empty = x.new_empty(0)
        actual = wrapper(x, routing, selected, empty, empty, w2, w1, num_experts=1)
        actual_grads = torch.autograd.grad(actual, (x, routing, w1, w2), dy)
        expected = _quantized_moe_reference(x, routing, selected, w1, w2, None)
        expected_grads = torch.autograd.grad(expected, (x, routing, w1, w2), dy)
        assert torch.cuda.current_device() == rank
        for label, a, b in zip(
            ("output", "input", "routing", "gate_up", "down"),
            (actual,) + actual_grads,
            (expected,) + expected_grads,
        ):
            assert a.device == x.device
            _relative_error(a, b, 0.01, f"non-current-device MoE {label}")

        # Reject a second device before reaching upstream's invalid-handle error.
        with pytest.raises(RuntimeError, match="one CUDA device per process"):
            GroupedLayout.from_counts(torch.tensor([129]), torch.device(f"cuda:{rank}"))


def test_fp8_weight_transpose_preserves_every_byte():
    from veomni.ops.kernels.moe_experts.shared.deepgemm import transpose_fp8_weight

    # Include all 256 bit patterns, including NaN encodings: a byte transpose
    # must not decode, canonicalize or requantize even those payloads.
    shape = (2, 256, 384)
    raw = torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8)
    scale = torch.randn((shape[0], shape[1] // 128, shape[2] // 128), device="cuda")
    qt, st = transpose_fp8_weight(raw.view(torch.float8_e4m3fn), scale)
    assert qt.is_contiguous() and st.is_contiguous()
    torch.testing.assert_close(qt.view(torch.uint8), raw.transpose(1, 2), rtol=0, atol=0)
    torch.testing.assert_close(st, scale.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("fp8_weight", [False, True])
def test_grouped_linear_activation_offload_preserves_output_and_gradients(fp8_weight):
    from contextlib import nullcontext

    from veomni.distributed.fsdp2.low_precision_weight import GatheredWeight
    from veomni.distributed.offloading import custom_save_on_cpu
    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, GroupedLinear, quantize_weights

    torch.manual_seed(42)
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(2, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.03
    grad = torch.randn_like(x)
    layout = GroupedLayout.from_counts(torch.tensor([128, 128]), x.device)
    results = []
    for offload in (False, True):
        xi = x.clone().requires_grad_()
        wi = weight.clone()
        if fp8_weight:
            qdata, scale, _, _ = quantize_weights(wi, store_transpose=False)
            wi = GatheredWeight(qdata, fmt="fp8", payload=(qdata, scale))
        wi = torch.nn.Parameter(wi)
        with custom_save_on_cpu(pin_memory=True) if offload else nullcontext():
            y = GroupedLinear.apply(xi, wi, layout)
        dx, dw = torch.autograd.grad(y, (xi, wi), grad)
        results.append((y.detach(), dx, dw))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_linear_row_uses_the_dense_identity_unpad_path():
    """A dense projection is one group, so its layout must take the prefix-slice path.

    ``GroupedLinear`` normally gathers padded rows back into source order. With one
    group there is nothing to reorder, and the dense rows depend on that: a gather
    there would cost a full-size ``index_select`` per projection per step. This
    pins both halves -- the layout reports the fast path, and the row's output still
    matches a plain FP8 GEMM at a row count that is not a multiple of the alignment.
    """
    from deep_gemm.testing import calc_diff

    from veomni.ops import VeomniOp
    from veomni.ops.kernels.moe_experts.shared.deepgemm import get_uniform_layout

    torch.manual_seed(101)
    for n_rows in (128, 130, 257):
        layout = get_uniform_layout(n_rows, 1, torch.device("cuda"))
        assert layout.is_identity_unpad, n_rows
        assert len(layout.counts) == 1

        linear = torch.nn.Linear(256, 384, bias=False, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(n_rows, 256, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            actual = VeomniOp("linear", "standard", "deepgemm")(linear, x)
        assert actual.shape == (n_rows, 384)

        reference = _quantized_rows(x) @ _quantized_weight(linear.weight).T
        # Every row must survive: a dropped padding tail or a mis-sliced prefix
        # would show up as a wrong row count above and as a bad diff here.
        assert calc_diff(actual, reference.bfloat16()) < 0.001, n_rows


def test_linear_row_backward_matches_a_bf16_reference():
    """dgrad and wgrad go through the same one-group layout as the forward."""
    from deep_gemm.testing import calc_diff

    from veomni.ops import VeomniOp

    torch.manual_seed(102)
    for n_rows in (128, 130):
        linear = torch.nn.Linear(256, 384, bias=False, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(n_rows, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        op = VeomniOp("linear", "standard", "deepgemm")
        out = op(linear, x)
        grad = torch.randn_like(out)
        dx, dw = torch.autograd.grad(out, (x, linear.weight), grad)

        assert dx.shape == x.shape and dw.shape == linear.weight.shape
        assert calc_diff(dx, (grad.float() @ linear.weight.detach().float()).bfloat16()) < 0.001
        assert calc_diff(dw, (grad.float().T @ x.detach().float()).bfloat16()) < 0.001


def test_grouped_linear_row_matches_a_per_group_bmm():
    """The grouped row permutes to group-major, GEMMs, and permutes back.

    Covers both row counts: 128 is a multiple of the 128-column alignment (so the
    per-group layout is the identity) and 130 is not, which is where the padding and
    the unpad round trip have to line up. dgrad and wgrad are compared against a
    BF16 reference, not merely checked for finiteness -- the permute round trip is
    exactly the place a silently transposed or truncated gradient would hide.
    """
    from deep_gemm.testing import calc_diff

    from veomni.ops import VeomniOp

    class _Grouped(torch.nn.Linear):
        """The grouped layout ``DeepseekV4GroupedLinear`` owns."""

        def __init__(self, in_per_group: int, n_groups: int, out_per_group: int):
            super().__init__(in_per_group, n_groups * out_per_group, bias=False)
            self.n_groups = n_groups

    torch.manual_seed(103)
    # ``out_per_group`` must be a multiple of 128; 192 is not and the row refuses it.
    n_groups, in_per_group, out_per_group = 4, 256, 256
    for n_rows in (128, 130):
        linear = _Grouped(in_per_group, n_groups, out_per_group).cuda().to(torch.bfloat16)
        linear.weight.data.mul_(0.05)
        x = torch.randn(n_rows, n_groups, in_per_group, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = VeomniOp("linear", "grouped", "deepgemm")(linear, x)
        assert out.shape == (n_rows, n_groups, out_per_group)

        reference = torch.bmm(
            _quantized_rows(x.reshape(-1, in_per_group)).reshape(n_rows, n_groups, in_per_group).transpose(0, 1),
            _quantized_weight(linear.weight).view(n_groups, out_per_group, in_per_group).transpose(1, 2),
        ).transpose(0, 1)
        assert calc_diff(out, reference.bfloat16()) < 0.001, f"forward {n_rows}"

        grad = torch.randn_like(out)
        dx, dw = torch.autograd.grad(out, (x, linear.weight), grad)
        assert dx.shape == x.shape and dw.shape == linear.weight.shape
        # BF16 autocast reference over the same grouped layout, so the comparison
        # exercises the permute-back rather than a dense product that happens to
        # share the shapes.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xr = x.detach().clone().requires_grad_(True)
            wr = linear.weight.detach().clone().requires_grad_(True)
            grouped = xr.reshape(n_rows, n_groups, in_per_group).transpose(0, 1)
            ref = torch.bmm(grouped, wr.view(n_groups, out_per_group, in_per_group).transpose(1, 2))
            ref = ref.transpose(0, 1).reshape(n_rows, n_groups, out_per_group)
            rdx, rdw = torch.autograd.grad(ref, (xr, wr), grad)
        assert calc_diff(dx, rdx.bfloat16()) < 0.01, f"dgrad {n_rows}"
        assert calc_diff(dw, rdw.bfloat16()) < 0.01, f"wgrad {n_rows}"


def test_gated_mlp_row_backward_matches_a_bf16_reference():
    """dgrad and wgrad go through the same one-group layout as the forward."""
    from deep_gemm.testing import calc_diff

    from veomni.ops import VeomniOp

    torch.manual_seed(105)
    hidden, intermediate = 256, 384
    n_rows = 130
    mlp = torch.nn.Module()
    mlp.gate_proj = torch.nn.Linear(hidden, intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
    mlp.up_proj = torch.nn.Linear(hidden, intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
    mlp.down_proj = torch.nn.Linear(intermediate, hidden, bias=False, device="cuda", dtype=torch.bfloat16)
    for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        proj.weight.data.mul_(0.05)
    x = torch.randn(n_rows, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # No clamp, so the reference derivative is the plain chain through silu.
    out = VeomniOp("gated_mlp", "standard", "deepgemm")(mlp, x)
    grad = torch.randn_like(out)
    dx, dgate, dup, ddown = torch.autograd.grad(
        out, (x, mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight), grad
    )

    assert dx.shape == x.shape and torch.isfinite(dx).all()
    for name, actual, weight in (
        ("gate", dgate, mlp.gate_proj.weight),
        ("up", dup, mlp.up_proj.weight),
        ("down", ddown, mlp.down_proj.weight),
    ):
        assert actual.shape == weight.shape, name
        assert torch.isfinite(actual).all(), name

    # BF16 autocast reference over the same operands. ``calc_diff`` is a normalized
    # squared error, so 0.001 is the same gate the expert tests use.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xr = x.detach().clone().requires_grad_(True)
        gw, uw, dw = (
            p.detach().clone().requires_grad_(True)
            for p in (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
        )
        ref = torch.nn.functional.linear(torch.nn.functional.silu(xr @ gw.T) * (xr @ uw.T), dw)
        rdx, rgw, ruw, rdw = torch.autograd.grad(ref, (xr, gw, uw, dw), grad)
    for label, actual, reference in (
        ("dgrad", dx, rdx),
        ("wgrad gate", dgate, rgw),
        ("wgrad up", dup, ruw),
        ("wgrad down", ddown, rdw),
    ):
        assert calc_diff(actual, reference.bfloat16()) < 0.01, f"{label}: {calc_diff(actual, reference.bfloat16())}"


def test_gated_mlp_row_matches_the_quantized_reference():
    """gate/up share one GEMM, and the clamp plus act_fn multiply stay in the model dtype."""
    from deep_gemm.testing import calc_diff

    from veomni.ops import VeomniOp

    torch.manual_seed(104)
    hidden, intermediate, limit = 256, 384, 10.0
    for n_rows in (128, 130):
        mlp = torch.nn.Module()
        mlp.gate_proj = torch.nn.Linear(hidden, intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
        mlp.up_proj = torch.nn.Linear(hidden, intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
        mlp.down_proj = torch.nn.Linear(intermediate, hidden, bias=False, device="cuda", dtype=torch.bfloat16)
        for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            proj.weight.data.mul_(0.05)
        x = torch.randn(n_rows, hidden, device="cuda", dtype=torch.bfloat16)

        out = VeomniOp("gated_mlp", "standard", "deepgemm")(mlp, x, swiglu_limit=limit)
        assert out.shape == (n_rows, hidden)

        qx = _quantized_rows(x)
        g = (qx @ _quantized_weight(mlp.gate_proj.weight).T).clamp(max=limit)
        u = (qx @ _quantized_weight(mlp.up_proj.weight).T).clamp(min=-limit, max=limit)
        reference = _quantized_rows(torch.nn.functional.silu(g) * u) @ _quantized_weight(mlp.down_proj.weight).T
        assert calc_diff(out, reference.bfloat16()) < 0.001, n_rows


@pytest.mark.parametrize("top_k", [1, 2, 4, 6, 8])
def test_moe_weighted_combine_matches_reference(top_k):
    """``MoEWeightedCombine`` matches FP32-accumulated PyTorch combine in fwd and bwd."""
    from veomni.ops.kernels.moe_experts.shared.deepgemm import MoEWeightedCombine

    torch.manual_seed(106 + top_k)
    num_tokens, hidden_dim = 19, 1536
    total = num_tokens * top_k
    order = torch.randperm(total, device="cuda")
    inv_order = torch.empty(total, dtype=torch.int32, device="cuda")
    inv_order.scatter_(0, order, torch.arange(total, dtype=torch.int32, device="cuda"))
    token_indices = torch.div(order, top_k, rounding_mode="floor")

    returned = torch.randn(total, hidden_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = torch.randn(num_tokens, top_k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad_out = torch.randn(num_tokens, hidden_dim, device="cuda", dtype=torch.bfloat16)

    actual = MoEWeightedCombine.apply(returned, weights, inv_order)
    actual_dr, actual_dw = torch.autograd.grad(actual, (returned, weights), grad_out)

    ref_r = returned.detach().clone().requires_grad_(True)
    ref_w = weights.detach().clone().requires_grad_(True)
    sorted_w = ref_w.reshape(-1).index_select(0, order).unsqueeze(-1)
    combined = torch.zeros((num_tokens, hidden_dim), device="cuda", dtype=torch.float32)
    combined.index_add_(0, token_indices, ref_r.float() * sorted_w.float())
    expected = combined.to(torch.bfloat16)
    expected_dr, expected_dw = torch.autograd.grad(expected, (ref_r, ref_w), grad_out)

    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_dr, expected_dr, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual_dw, expected_dw, rtol=2e-2, atol=2e-2)

    # Zero-token boundary returns an empty tensor without launching the kernel.
    empty_r = torch.empty((0, hidden_dim), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    empty_w = torch.empty((0, top_k), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    empty_inv = torch.empty((0,), device="cuda", dtype=torch.int32)
    empty_out = MoEWeightedCombine.apply(empty_r, empty_w, empty_inv)
    assert empty_out.shape == (0, hidden_dim)
    empty_dr, empty_dw = torch.autograd.grad(empty_out, (empty_r, empty_w), torch.empty_like(empty_out))
    assert empty_dr.shape == empty_r.shape and empty_dw.shape == empty_w.shape


def test_grouped_linear_free_input_releases_storage_when_quantized():
    """``free_input=True`` frees a private input once quantized and keeps exact gradients."""
    from veomni.ops.kernels.moe_experts.shared.deepgemm import GroupedLayout, GroupedLinear

    torch.manual_seed(107)
    counts = torch.tensor([128, 128])
    layout = GroupedLayout.from_counts(counts, torch.device("cuda"))
    x_base = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    w_base = (torch.randn(2, 256, 256, device="cuda") * 0.04).bfloat16()
    grad = torch.randn_like(x_base)

    x_keep = x_base.clone().requires_grad_(True)
    w_keep = w_base.clone().requires_grad_(True)
    y_keep = GroupedLinear.apply(x_keep, w_keep, layout, True, False)
    dx_keep, dw_keep = torch.autograd.grad(y_keep, (x_keep, w_keep), grad)
    assert x_keep.untyped_storage().size() > 0

    x_free = x_base.clone().requires_grad_(True)
    w_free = w_base.clone().requires_grad_(True)
    y_free = GroupedLinear.apply(x_free, w_free, layout, True, True)
    assert x_free.untyped_storage().size() == 0
    dx_free, dw_free = torch.autograd.grad(y_free, (x_free, w_free), grad)

    torch.testing.assert_close(y_free, y_keep, rtol=0, atol=0)
    torch.testing.assert_close(dx_free, dx_keep, rtol=0, atol=0)
    torch.testing.assert_close(dw_free, dw_keep, rtol=0, atol=0)

    # When sparse padding makes quantized column storage larger than BF16 x,
    # BF16 x itself is retained for wgrad so free_input must leave its storage intact.
    sparse_layout = GroupedLayout.from_counts(torch.tensor([1, 1]), torch.device("cuda"))
    x_sparse = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_sparse = w_base.clone().requires_grad_(True)
    y_sparse = GroupedLinear.apply(x_sparse, w_sparse, sparse_layout, True, True)
    assert x_sparse.untyped_storage().size() > 0
    dx_sparse, dw_sparse = torch.autograd.grad(y_sparse, (x_sparse, w_sparse), torch.randn_like(y_sparse))
    assert torch.isfinite(dx_sparse).all() and torch.isfinite(dw_sparse).all()


@pytest.mark.parametrize("in_dim,out_dim", [(128, 256), (384, 640), (768, 512)])
def test_sm100_packed_ue8m0_scales_and_psum_match_fp32_reference(in_dim, out_dim):
    """SM100 direct packed UE8M0 scales and PSUM dispatch match FP32-scale DeepGEMM."""
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("SM100 packed UE8M0 and dynamic PSUM dispatch are Blackwell-only.")
    import deep_gemm

    from veomni.ops.kernels.moe_experts.shared.deepgemm import (
        GroupedLayout,
        GroupedLinear,
        quantize_rows,
        quantize_weights,
    )

    torch.manual_seed(209)
    counts = (0, 1, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129)
    device = torch.device("cuda")
    layout = GroupedLayout.from_counts(torch.tensor(counts), device)
    assert layout.psum is not None and layout.groups is None

    x = torch.randn(sum(counts), in_dim, device=device, dtype=torch.bfloat16)
    w = (torch.randn(len(counts), out_dim, in_dim, device=device, dtype=torch.bfloat16) * 0.04).bfloat16()

    # Check row quantizer packed UE8M0 against FP32 scales + DeepGEMM packer.
    rq_f32, rs_f32 = quantize_rows(x, layout, packed_ue8m0=False)
    rq_i32, rs_i32 = quantize_rows(x, layout, packed_ue8m0=True)
    torch.testing.assert_close(rq_i32.view(torch.uint8), rq_f32.view(torch.uint8), rtol=0, atol=0)
    ref_rs_i32 = deep_gemm.transform_sf_into_required_layout(
        rs_f32, layout.rows.numel(), in_dim, (1, 128), disable_ue8m0_cast=False
    )
    valid_bytes = in_dim // 128
    assert rs_i32.shape == ref_rs_i32.shape and rs_i32.stride() == ref_rs_i32.stride()
    for kp in range(rs_i32.shape[1]):
        active = min(4, valid_bytes - kp * 4)
        mask = (1 << (active * 8)) - 1
        torch.testing.assert_close(rs_i32[:, kp] & mask, ref_rs_i32[:, kp] & mask, rtol=0, atol=0)

    # Check weight quantizer packed UE8M0 for both orientations.
    qw_f, sw_f, qwt_f, swt_f = quantize_weights(w, use_ue8m0=True, packed_ue8m0=False)
    qw_i, sw_i, qwt_i, swt_i = quantize_weights(w, use_ue8m0=True, packed_ue8m0=True)
    torch.testing.assert_close(qw_i.view(torch.uint8), qw_f.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(qwt_i.view(torch.uint8), qwt_f.view(torch.uint8), rtol=0, atol=0)

    # Compare GroupedLinear (PSUM + packed int32) against explicit row-ID + FP32 scale GEMM.
    row_ids = torch.full((layout.rows.numel(),), -1, dtype=torch.int32, device=device)
    start = 0
    for g, (c, p) in enumerate(zip(layout.counts, layout.padded_counts)):
        row_ids[start : start + c] = g
        start += p
    ref_out_padded = torch.empty((layout.rows.numel(), out_dim), device=device, dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (rq_f32, rs_f32),
        (qw_f, sw_f),
        ref_out_padded,
        row_ids,
        recipe=(1, 128, 128),
        disable_ue8m0_cast=False,
        use_psum_layout=False,
        ensure_zero_padding=True,
    )
    ref_out = ref_out_padded.index_select(0, layout.unpad)

    grad_out = torch.randn_like(ref_out)
    for recompute_weight in (True, False):
        xi = x.clone().requires_grad_(True)
        wi = w.clone().requires_grad_(True)
        out = GroupedLinear.apply(xi, wi, layout, recompute_weight)
        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        dx, dw = torch.autograd.grad(out, (xi, wi), grad_out)
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()


def test_deepgemm_block_size_32_on_sm100():
    """Verify DeepGEMM block_size=32 forward/backward on Blackwell SM100 (and clear error on SM90)."""
    from veomni.ops import OpsSelection, VeomniOp

    if torch.cuda.get_device_capability() != (10, 0):
        linear = torch.nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="block_size=32 requires NVIDIA Blackwell SM100"):
            VeomniOp("linear", "standard", OpsSelection(name="deepgemm", kwargs={"block_size": 32}))(linear, x)
        return

    torch.manual_seed(108)
    # 1. Dense linear (shapes divisible by 32, not 128, to prove 32x32 tiling).
    linear = torch.nn.Linear(160, 96, bias=False, device="cuda", dtype=torch.float32)
    linear.weight.data.mul_(0.05)
    x_lin = torch.randn(17, 160, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_lin = VeomniOp("linear", "standard", OpsSelection(name="deepgemm", kwargs={"block_size": 32}))(linear, x_lin)
    y_ref = torch.nn.functional.linear(x_lin, linear.weight.bfloat16())
    torch.testing.assert_close(y_lin, y_ref, rtol=5e-2, atol=5e-2)
    dx_lin, dw_lin = torch.autograd.grad(y_lin.float().square().mean(), (x_lin, linear.weight))
    assert torch.isfinite(dx_lin).all() and torch.isfinite(dw_lin).all()

    # 2. Gated MLP with block_size=32.
    mlp = torch.nn.Module()
    mlp.gate_proj = torch.nn.Linear(160, 96, bias=False, device="cuda", dtype=torch.float32)
    mlp.up_proj = torch.nn.Linear(160, 96, bias=False, device="cuda", dtype=torch.float32)
    mlp.down_proj = torch.nn.Linear(96, 160, bias=False, device="cuda", dtype=torch.float32)
    for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        proj.weight.data.mul_(0.05)
    x_mlp = torch.randn(17, 160, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_mlp = VeomniOp("gated_mlp", "standard", OpsSelection(name="deepgemm", kwargs={"block_size": 32}))(mlp, x_mlp)
    y_mlp.float().square().mean().backward()
    assert torch.isfinite(x_mlp.grad).all() and torch.isfinite(mlp.down_proj.weight.grad).all()

    # 3. Routed MoE experts with block_size=32.
    e, h, inter = 4, 160, 96
    fc1 = (torch.randn(e, 2 * inter, h, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    fc2 = (torch.randn(e, h, inter, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    empty = torch.empty(0, device="cuda", dtype=torch.float32)
    x_moe = torch.randn(37, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    routing = torch.softmax(torch.randn(37, 2, device="cuda"), dim=-1).requires_grad_(True)
    indices = torch.randint(0, e, (37, 2), device="cuda")
    moe_op = VeomniOp("moe_experts", "standard", OpsSelection(name="deepgemm", kwargs={"block_size": 32}))
    y_moe = moe_op(x_moe, routing, indices, empty, empty, fc2, fc1, num_experts=e)
    grads = torch.autograd.grad(y_moe.float().square().mean(), (x_moe, routing, fc1, fc2))
    assert all(torch.isfinite(g).all() for g in grads)
