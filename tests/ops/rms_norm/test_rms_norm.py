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

"""RMSNorm eager vs HF, and fused impls vs eager."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4UnweightedRMSNorm
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import (
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
    RMS_FUSED_ATOL,
    RMS_FUSED_GRAD_ATOL,
    RMS_FUSED_GRAD_RTOL,
    RMS_FUSED_QWEN35_ATOL,
    RMS_FUSED_QWEN35_RTOL,
    RMS_FUSED_RTOL,
    RMS_NPU_ATOL,
    RMS_NPU_BF16_DIM256_ATOL,
    RMS_NPU_BF16_DIM512_ATOL,
    RMS_NPU_BF16_DIM1024_ATOL,
    RMS_NPU_BF16_DIM2048_ATOL,
    RMS_NPU_FP16_DIM256_ATOL,
    RMS_NPU_FP16_DIM1024_ATOL,
    RMS_NPU_FP16_DIM2048_ATOL,
    RMS_NPU_FP32_ATOL,
    RMS_NPU_FP32_RTOL,
    RMS_NPU_GRAD_ATOL,
    RMS_NPU_GRAD_RTOL,
    RMS_NPU_RTOL,
    RMS_TRITON_ATOL,
    RMS_TRITON_GRAD_ATOL,
    RMS_TRITON_GRAD_RTOL,
    RMS_TRITON_RTOL,
    RMS_UNWEIGHTED_ATOL,
    RMS_UNWEIGHTED_RTOL,
)
from tests.ops.utils import make_grad_leaves
from veomni.ops import resolve_op
from veomni.ops.kernels.rms_norm.deepseek_v4 import eager as deepseek_v4_eager
from veomni.ops.kernels.rms_norm.deepseek_v4 import torch_npu as deepseek_v4_npu
from veomni.ops.kernels.rms_norm.offset import eager as offset_eager
from veomni.ops.kernels.rms_norm.offset import torch_npu as offset_npu
from veomni.ops.kernels.rms_norm.residual_add import eager as residual_add_eager
from veomni.ops.kernels.rms_norm.residual_add import liger_kernel as residual_add_liger
from veomni.ops.kernels.rms_norm.residual_add import torch_npu as residual_add_npu
from veomni.ops.kernels.rms_norm.residual_add import triton as residual_add_triton
from veomni.ops.kernels.rms_norm.residual_add_offset import eager as residual_add_offset_eager
from veomni.ops.kernels.rms_norm.residual_add_offset import liger_kernel as residual_add_offset_liger
from veomni.ops.kernels.rms_norm.residual_add_offset import torch_npu as residual_add_offset_npu
from veomni.ops.kernels.rms_norm.standard import eager as standard_eager
from veomni.ops.kernels.rms_norm.standard import liger_kernel as standard_liger
from veomni.ops.kernels.rms_norm.standard import torch_npu as standard_npu
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _hf_rms_norm(variant: str, hidden: int, eps: float) -> nn.Module:
    if variant == "standard":
        return Qwen3RMSNorm(hidden, eps=eps)
    if variant == "offset":
        return Qwen3_5RMSNorm(hidden, eps=eps)
    raise KeyError(variant)


def _deepseek_v4_reference(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    x_f = x.float()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    return (weight.float() * (x_f * rstd)).to(x.dtype)


def _fused_weight(variant: str, hidden: int, device: str, dtype: torch.dtype) -> Tensor:
    if variant == "offset":
        weight = torch.zeros(hidden, device=device, dtype=dtype)
        return weight + 0.01 * torch.randn_like(weight)
    return torch.randn(hidden, device=device, dtype=dtype)


@pytest.mark.parametrize("variant", ["standard", "offset", "deepseek_v4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("shape", "seed"),
    (
        pytest.param((2, 16, 64), 0, id="rank-three"),
        pytest.param((64,), 9, id="rank-one"),
    ),
)
def test_weighted_eager_matches_reference(variant: str, dtype: torch.dtype, shape: tuple[int, ...], seed: int):
    """Weighted variants match their reference for batched and vector inputs."""
    torch.manual_seed(seed)
    eps = 1e-6
    x = torch.randn(shape, dtype=dtype)
    weight = torch.randn(shape[-1], dtype=dtype)

    if variant == "deepseek_v4":
        x_ref, weight_ref = make_grad_leaves(x, weight)
        out_ref = _deepseek_v4_reference(x_ref, weight_ref, eps)
        output_tolerance = {"atol": 0.0, "rtol": 0.0}
    else:
        module = _hf_rms_norm(variant, shape[-1], eps).to(dtype=dtype)
        with torch.no_grad():
            module.weight.copy_(weight)
        x_ref = x.detach().requires_grad_(True)
        weight_ref = module.weight
        out_ref = module(x_ref)
        output_tolerance = {"atol": EAGER_ATOL, "rtol": EAGER_RTOL}

    x_eager, weight_eager = make_grad_leaves(x, weight)
    out_eager = resolve_op("rms_norm", variant, "eager").wrapper(x_eager, weight_eager, eps=eps)
    torch.testing.assert_close(out_eager.float(), out_ref.float(), **output_tolerance)

    grad_output = torch.randn_like(out_eager)
    reference_grads = torch.autograd.grad(out_ref, (x_ref, weight_ref), grad_outputs=grad_output)
    eager_grads = torch.autograd.grad(out_eager, (x_eager, weight_eager), grad_outputs=grad_output)

    for actual, expected, expected_shape in zip(eager_grads, reference_grads, (x.shape, weight.shape), strict=True):
        assert actual.shape == expected_shape
        torch.testing.assert_close(actual.float(), expected.float(), atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_deepseek_v4_eager_preserves_fp32_weight_multiply_order():
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 3, 32, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(32, generator=generator, dtype=torch.bfloat16)
    eps = 1e-6

    normalized = x.float()
    normalized *= torch.rsqrt(normalized.square().mean(-1, keepdim=True) + eps)
    expected = (weight.float() * normalized).to(x.dtype)
    llama_cast_order = weight * normalized.to(x.dtype)
    actual = resolve_op("rms_norm", "deepseek_v4", "eager").wrapper(x, weight, eps=eps)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, llama_cast_order)


def test_unweighted_eager_matches_hf():
    torch.manual_seed(0)
    hidden = 64
    eps = 1e-6
    x = torch.randn(2, 16, hidden, dtype=torch.float32, requires_grad=True)

    module = DeepseekV4UnweightedRMSNorm(eps=eps)
    x_h = x.detach().requires_grad_(True)
    out_h = module(x_h)

    x_e = x.detach().requires_grad_(True)
    out_e = resolve_op("rms_norm", "unweighted", "eager").wrapper(x_e, eps=eps)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_gemma4_eager_matches_hf_bitwise():
    """The `gemma4` row is bitwise-equal to `Gemma4RMSNorm`, in fp32 and bf16.

    `Gemma4RMSNorm` normalizes in fp32 and casts the final product once. The
    shared `unweighted` row rounds `rstd` first, which costs about one bf16 ulp
    per element, so Gemma 4 binds its weightless norms to this row instead.
    """
    torch.manual_seed(0)
    hidden = 64
    eps = 1e-6

    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(2, 16, hidden, dtype=dtype)
        reference = Gemma4RMSNorm(hidden, eps=eps, with_scale=False).to(dtype=dtype)
        with torch.no_grad():
            expected = reference(x)
        actual = resolve_op("rms_norm", "gemma4", "eager").wrapper(x, eps=eps)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if dtype is torch.bfloat16:
            shared = resolve_op("rms_norm", "unweighted", "eager").wrapper(x, eps=eps)
            assert not torch.equal(actual, shared), "the two weightless rows must not collapse"


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gemma4_grouped_rms_norm(dtype):
    torch.manual_seed(1)
    x = torch.randn(2, 4, 64, requires_grad=True, device=get_device_type(), dtype=dtype)
    op = resolve_op("rms_norm", "gemma4", "eager").wrapper
    actual = op(x, eps=1e-6, group_size=16)
    ref = Gemma4RMSNorm(16, eps=1e-6, with_scale=False).to(x.device)
    expected = ref(x.reshape(2, 4, 4, 16)).reshape_as(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], torch.autograd.grad(expected, x, dy)[0])
    with pytest.raises(ValueError, match="divisible"):
        op(x, eps=1e-6, group_size=15)


def test_gemma4_eager_gradient_matches_unweighted_row():
    """The duplicated backward must stay the same analytic gradient as `unweighted`."""
    torch.manual_seed(0)
    hidden = 64
    eps = 1e-6
    x = torch.randn(2, 16, hidden, dtype=torch.float32)

    x_gemma4 = x.detach().requires_grad_(True)
    out_gemma4 = resolve_op("rms_norm", "gemma4", "eager").wrapper(x_gemma4, eps=eps)
    grad_output = torch.randn_like(out_gemma4)
    out_gemma4.backward(grad_output)

    x_shared = x.detach().requires_grad_(True)
    out_shared = resolve_op("rms_norm", "unweighted", "eager").wrapper(x_shared, eps=eps)
    out_shared.backward(grad_output)

    torch.testing.assert_close(x_gemma4.grad, x_shared.grad, rtol=0, atol=0)


def _fused_matches_eager(
    variant: str,
    impl: str,
    device: str,
    dtype: torch.dtype,
    *,
    atol: float,
    rtol: float,
    grad_atol: float | None = None,
    grad_rtol: float | None = None,
    cast_fp32: bool = False,
) -> None:
    eager = resolve_op("rms_norm", variant, "eager").wrapper
    other = resolve_op("rms_norm", variant, impl).wrapper
    torch.manual_seed(0)
    hidden = 128
    base_x = torch.randn(2, 16, hidden, device=device, dtype=dtype)
    base_w = _fused_weight(variant, hidden, device, dtype)
    eps = 1e-6
    if grad_atol is None:
        grad_atol = atol
    if grad_rtol is None:
        grad_rtol = rtol

    x_e, w_e = make_grad_leaves(base_x, base_w)
    x_o, w_o = make_grad_leaves(base_x, base_w)
    out_e = eager(x_e, w_e, eps=eps)
    out_o = other(x_o, w_o, eps=eps)
    left, right = (out_e.float(), out_o.float()) if cast_fp32 else (out_e, out_o)
    assert torch.allclose(left, right, atol=atol, rtol=rtol)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=grad_atol, rtol=grad_rtol)
    assert torch.allclose(w_e.grad, w_o.grad, atol=grad_atol, rtol=grad_rtol)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger RMSNorm needs a GPU")
@pytest.mark.parametrize("variant", ["standard", "deepseek_v4", "offset"])
def test_liger_matches_eager(variant: str):
    pytest.importorskip("liger_kernel")
    fp32_affine = variant in {"deepseek_v4", "offset"}
    _fused_matches_eager(
        variant,
        "liger_kernel",
        "cuda",
        torch.bfloat16,
        atol=RMS_FUSED_QWEN35_ATOL if fp32_affine else RMS_FUSED_ATOL,
        rtol=RMS_FUSED_QWEN35_RTOL if fp32_affine else RMS_FUSED_RTOL,
        grad_atol=RMS_FUSED_GRAD_ATOL,
        grad_rtol=RMS_FUSED_GRAD_RTOL,
        cast_fp32=fp32_affine,
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger RMSNorm needs a GPU")
def test_unweighted_liger_matches_eager():
    pytest.importorskip("liger_kernel")
    eager = resolve_op("rms_norm", "unweighted", "eager").wrapper
    other = resolve_op("rms_norm", "unweighted", "liger_kernel").wrapper
    torch.manual_seed(0)
    base_x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    eps = 1e-6

    x_e = base_x.detach().requires_grad_(True)
    x_o = base_x.detach().requires_grad_(True)
    out_e = eager(x_e, eps=eps)
    out_o = other(x_o, eps=eps)
    assert torch.allclose(out_e, out_o, atol=RMS_UNWEIGHTED_ATOL, rtol=RMS_UNWEIGHTED_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=RMS_FUSED_GRAD_ATOL, rtol=RMS_FUSED_GRAD_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="triton RMSNorm needs a GPU")
def test_triton_matches_eager():
    pytest.importorskip("triton")
    _fused_matches_eager(
        "standard",
        "triton",
        "cuda",
        torch.bfloat16,
        atol=RMS_TRITON_ATOL,
        rtol=RMS_TRITON_RTOL,
        grad_atol=RMS_TRITON_GRAD_ATOL,
        grad_rtol=RMS_TRITON_GRAD_RTOL,
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="triton RMSNorm needs a GPU")
def test_triton_fused_backward_edge_cases():
    """Verify non-contiguous inputs, >MAX_FUSED_COLS fallback, create_graph, and batch invariance."""
    pytest.importorskip("triton")
    from veomni.ops.kernels.rms_norm.standard.triton import MAX_FUSED_COLS

    triton_op = resolve_op("rms_norm", "standard", "triton").wrapper
    eps = 1e-6
    torch.manual_seed(0)

    # Non-contiguous strided slice (odd hidden=153) & > MAX_FUSED_COLS fallback
    for base, slc in (
        (torch.randn(2, 16, 306, device="cuda", dtype=torch.bfloat16), lambda t: t[..., ::2]),
        (torch.randn(4, MAX_FUSED_COLS + 64, device="cuda", dtype=torch.bfloat16), lambda t: t),
    ):
        xt = slc(base.clone()).detach().requires_grad_()
        xr = slc(base.clone()).detach().requires_grad_()
        w = torch.randn(xt.shape[-1], device="cuda", dtype=torch.bfloat16)
        go = torch.randn_like(xt)
        (wt,), (wr,) = make_grad_leaves(w), make_grad_leaves(w)
        yt, yr = triton_op(xt, wt, eps=eps), _deepseek_v4_reference(xr, wr, eps)
        torch.testing.assert_close(yt, yr, atol=RMS_TRITON_ATOL, rtol=RMS_TRITON_RTOL)
        yt.backward(go)
        yr.backward(go)
        torch.testing.assert_close(xt.grad, xr.grad, atol=RMS_TRITON_GRAD_ATOL, rtol=RMS_TRITON_GRAD_RTOL)
        torch.testing.assert_close(wt.grad, wr.grad, atol=RMS_TRITON_GRAD_ATOL, rtol=RMS_TRITON_GRAD_RTOL)

    # Higher-order autograd (create_graph=True) falls back to differentiable backward
    x32 = torch.randn(4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    w32 = torch.randn(64, device="cuda", dtype=torch.float32, requires_grad=True)
    gx, gw = torch.autograd.grad(triton_op(x32, w32, eps=eps), (x32, w32), torch.ones_like(x32), create_graph=True)
    d2x, d2w = torch.autograd.grad(gx.sum() + gw.sum(), (x32, w32))
    assert d2x.shape == x32.shape and d2w.shape == w32.shape

    # Batch invariance: whole batch vs split chunks must be bitwise identical for fwd & grad_input
    x_full = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    w_full = torch.randn(512, device="cuda", dtype=torch.bfloat16)
    go_full = torch.randn_like(x_full)
    xf, wf = make_grad_leaves(x_full, w_full)
    yf = triton_op(xf, wf, eps=eps)
    yf.backward(go_full)
    ys, gxs = [], []
    for xc, goc in zip(x_full.split((3, 5)), go_full.split((3, 5))):
        xl, wl = make_grad_leaves(xc, w_full)
        yc = triton_op(xl, wl, eps=eps)
        yc.backward(goc)
        ys.append(yc)
        gxs.append(xl.grad)
    assert torch.equal(yf, torch.cat(ys)) and torch.equal(xf.grad, torch.cat(gxs))


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
@pytest.mark.parametrize("variant", ["standard", "offset", "deepseek_v4"])
def test_npu_matches_eager(variant: str):
    _fused_matches_eager(
        variant,
        "torch_npu",
        "npu",
        torch.bfloat16,
        atol=RMS_NPU_ATOL,
        rtol=RMS_NPU_RTOL,
        grad_atol=RMS_NPU_GRAD_ATOL,
        grad_rtol=RMS_NPU_GRAD_RTOL,
        cast_fp32=variant in {"offset", "deepseek_v4"},
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
@pytest.mark.parametrize(
    ("x_dtype", "w_dtype"),
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
    ],
    ids=["fp32x_bf16w", "bf16x_fp32w", "fp16x_fp32w"],
)
def test_npu_deepseek_v4_mixed_precision_dtype_matrix(x_dtype: torch.dtype, w_dtype: torch.dtype):
    """Mixed activation/weight pairs match eager with correct gradient dtypes.

    The fp32 activation with bf16 weight pair is the FSDP2 mixed-precision regression
    and also covers a non-contiguous activation; the other rows cover the native
    bf16/fp16 combinations. The adapter casts ``weight`` to fp32 before calling
    ``npu_rms_norm``, matching the eager fp32-affine contract, and returns gradients
    in the original activation/weight dtypes.
    """
    torch.manual_seed(11)
    eps = 1e-6
    base_x = torch.randn(2, 16, 128, device="npu", dtype=x_dtype)
    if x_dtype == torch.float32:
        base_x = base_x.transpose(0, 1)
        assert not base_x.is_contiguous()
    base_w = torch.randn(128, device="npu", dtype=w_dtype) * 0.1 + 1.0
    eager = resolve_op("rms_norm", "deepseek_v4", "eager").wrapper
    other = resolve_op("rms_norm", "deepseek_v4", "torch_npu").wrapper

    x_e, w_e = make_grad_leaves(base_x, base_w)
    x_o, w_o = make_grad_leaves(base_x, base_w)
    out_e = eager(x_e, w_e, eps=eps)
    out_o = other(x_o, w_o, eps=eps)
    assert out_o.dtype == x_dtype
    assert out_o.shape == out_e.shape
    atol, rtol = (RMS_NPU_FP32_ATOL, RMS_NPU_FP32_RTOL) if x_dtype == torch.float32 else (RMS_NPU_ATOL, RMS_NPU_RTOL)
    torch.testing.assert_close(out_o.float(), out_e.float(), atol=atol, rtol=rtol)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    grad_atol, grad_rtol = (
        (RMS_NPU_FP32_ATOL, RMS_NPU_FP32_RTOL) if x_dtype == torch.float32 else (RMS_NPU_GRAD_ATOL, RMS_NPU_GRAD_RTOL)
    )
    torch.testing.assert_close(x_o.grad.float(), x_e.grad.float(), atol=grad_atol, rtol=grad_rtol)
    assert x_o.grad.dtype == x_dtype
    assert w_o.grad.dtype == w_dtype
    torch.testing.assert_close(w_o.grad.float(), w_e.grad.float(), atol=grad_atol, rtol=grad_rtol)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
def test_npu_standard_matches_eager_fp32():
    _fused_matches_eager(
        "standard",
        "torch_npu",
        "npu",
        torch.float32,
        atol=RMS_NPU_FP32_ATOL,
        rtol=RMS_NPU_FP32_RTOL,
    )


def _npu_forward_only(variant: str, x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    eager = resolve_op("rms_norm", variant, "eager").wrapper
    other = resolve_op("rms_norm", variant, "torch_npu").wrapper
    return eager(x, weight, eps=eps), other(x, weight, eps=eps)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
@pytest.mark.parametrize(
    "hidden,dtype,atol",
    [
        (256, torch.bfloat16, RMS_NPU_BF16_DIM256_ATOL),
        (1024, torch.bfloat16, RMS_NPU_BF16_DIM1024_ATOL),
        (2048, torch.bfloat16, RMS_NPU_BF16_DIM2048_ATOL),
        (256, torch.float16, RMS_NPU_FP16_DIM256_ATOL),
        (1024, torch.float16, RMS_NPU_FP16_DIM1024_ATOL),
        (2048, torch.float16, RMS_NPU_FP16_DIM2048_ATOL),
    ],
)
def test_npu_standard_production_shape(hidden: int, dtype: torch.dtype, atol: float):
    torch.manual_seed(0)
    x = torch.randn(2, 64, hidden, device="npu", dtype=dtype)
    w = torch.randn(hidden, device="npu", dtype=dtype)
    out_e, out_o = _npu_forward_only("standard", x, w, 1e-6)
    assert torch.allclose(out_e, out_o, atol=atol, rtol=atol)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
@pytest.mark.parametrize(
    "hidden,atol",
    [
        (512, RMS_NPU_BF16_DIM512_ATOL),
        (1024, RMS_NPU_BF16_DIM1024_ATOL),
    ],
)
def test_npu_offset_production_shape(hidden: int, atol: float):
    torch.manual_seed(1)
    x = torch.randn(2, 32, hidden, device="npu", dtype=torch.bfloat16)
    w = torch.zeros(hidden, device="npu", dtype=torch.bfloat16)
    w = w + 0.01 * torch.randn_like(w)
    out_e, out_o = _npu_forward_only("offset", x, w, 1e-6)
    assert torch.allclose(out_e.float(), out_o.float(), atol=atol, rtol=atol)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
def test_npu_standard_zero_input_keeps_zero():
    x = torch.zeros(1, 4, 64, device="npu", dtype=torch.float32)
    w = torch.randn(64, device="npu", dtype=torch.float32)
    out_e, out_o = _npu_forward_only("standard", x, w, 1e-6)
    assert torch.allclose(out_e, out_o, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    assert out_o.abs().max().item() < 1e-5


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
def test_npu_standard_uniform_weight_matches_eager():
    torch.manual_seed(42)
    x = torch.randn(2, 8, 128, device="npu", dtype=torch.float32)
    w = torch.ones(128, device="npu", dtype=torch.float32)
    out_e, out_o = _npu_forward_only("standard", x, w, 1e-6)
    assert torch.allclose(out_e, out_o, atol=1e-5, rtol=1e-5)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
@pytest.mark.parametrize("eps", [1e-3, 1e-5, 1e-8])
def test_npu_standard_eps_matches_eager(eps: float):
    torch.manual_seed(2)
    x = torch.randn(1, 4, 64, device="npu", dtype=torch.float32)
    w = torch.randn(64, device="npu", dtype=torch.float32)
    out_e, out_o = _npu_forward_only("standard", x, w, eps)
    assert torch.allclose(out_e, out_o, atol=1e-5, rtol=1e-5)


def _qwen4_grouped_offset(x: Tensor, weight: Tensor, eps: float, group_size: int) -> Tensor:
    grouped = x.float().reshape(*x.shape[:-1], -1, group_size)
    output = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + eps)
    return (output.flatten(-2) * (1.0 + weight.float())).type_as(x)


def test_weighted_omitted_group_size_matches_explicit_none():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, dtype=torch.float32)
    weight = torch.randn(64, dtype=torch.float32)
    eps = 1e-6
    op = resolve_op("rms_norm", "standard", "eager").wrapper

    x_omit, w_omit = make_grad_leaves(x, weight)
    x_none, w_none = make_grad_leaves(x, weight)
    out_omit = op(x_omit, w_omit, eps=eps)
    out_none = op(x_none, w_none, eps=eps, group_size=None)
    assert torch.equal(out_omit, out_none)

    grad_output = torch.randn_like(out_omit)
    omit_grads = torch.autograd.grad(out_omit, (x_omit, w_omit), grad_outputs=grad_output)
    none_grads = torch.autograd.grad(out_none, (x_none, w_none), grad_outputs=grad_output)
    assert torch.equal(omit_grads[0], none_grads[0])
    assert torch.equal(omit_grads[1], none_grads[1])


def test_unweighted_omitted_group_size_matches_explicit_none():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, dtype=torch.float32)
    eps = 1e-6
    op = resolve_op("rms_norm", "unweighted", "eager").wrapper

    x_omit = x.detach().requires_grad_(True)
    x_none = x.detach().requires_grad_(True)
    out_omit = op(x_omit, eps=eps)
    out_none = op(x_none, eps=eps, group_size=None)
    assert torch.equal(out_omit, out_none)

    grad_output = torch.randn_like(out_omit)
    (grad_omit,) = torch.autograd.grad(out_omit, x_omit, grad_outputs=grad_output)
    (grad_none,) = torch.autograd.grad(out_none, x_none, grad_outputs=grad_output)
    assert torch.equal(grad_omit, grad_none)


def test_weighted_grouped_matches_reshaped_ungrouped():
    torch.manual_seed(1)
    group_size = 16
    x = torch.randn(2, 8, 64, dtype=torch.float32)
    weight = torch.randn(64, dtype=torch.float32)
    eps = 1e-6
    op = resolve_op("rms_norm", "standard", "eager").wrapper

    x_grouped, w_grouped = make_grad_leaves(x, weight)
    out_grouped = op(x_grouped, w_grouped, eps=eps, group_size=group_size)

    x_manual, w_manual = make_grad_leaves(x, weight)
    out_manual = op(
        x_manual.reshape(*x.shape[:-1], -1, group_size),
        w_manual.reshape(-1, group_size),
        eps=eps,
    ).reshape(x.shape)
    assert torch.equal(out_grouped, out_manual)

    grad_output = torch.randn_like(out_grouped)
    grouped_grads = torch.autograd.grad(out_grouped, (x_grouped, w_grouped), grad_outputs=grad_output)
    manual_grads = torch.autograd.grad(out_manual, (x_manual, w_manual), grad_outputs=grad_output)
    assert torch.equal(grouped_grads[0], manual_grads[0])
    assert torch.equal(grouped_grads[1], manual_grads[1])


def test_unweighted_grouped_matches_reshaped_ungrouped():
    torch.manual_seed(1)
    group_size = 16
    x = torch.randn(2, 8, 64, dtype=torch.float32)
    eps = 1e-6
    op = resolve_op("rms_norm", "unweighted", "eager").wrapper

    x_grouped = x.detach().requires_grad_(True)
    out_grouped = op(x_grouped, eps=eps, group_size=group_size)

    x_manual = x.detach().requires_grad_(True)
    out_manual = op(x_manual.reshape(*x.shape[:-1], -1, group_size), eps=eps).reshape(x.shape)
    assert torch.equal(out_grouped, out_manual)

    grad_output = torch.randn_like(out_grouped)
    (grad_grouped,) = torch.autograd.grad(out_grouped, x_grouped, grad_outputs=grad_output)
    (grad_manual,) = torch.autograd.grad(out_manual, x_manual, grad_outputs=grad_output)
    assert torch.equal(grad_grouped, grad_manual)


def test_grouped_offset_matches_qwen4_formula():
    torch.manual_seed(2)
    group_size = 16
    x = torch.randn(2, 4, 64, dtype=torch.float32, requires_grad=True)
    weight = torch.zeros(64, dtype=torch.float32)
    weight = (weight + 0.01 * torch.randn_like(weight)).detach().requires_grad_(True)
    eps = 1e-6

    x_ref, w_ref = make_grad_leaves(x, weight)
    out_ref = _qwen4_grouped_offset(x_ref, w_ref, eps, group_size)
    x_op, w_op = make_grad_leaves(x, weight)
    out_op = resolve_op("rms_norm", "offset", "eager").wrapper(x_op, w_op, eps=eps, group_size=group_size)
    assert torch.equal(out_op, out_ref)

    grad_output = torch.randn_like(out_op)
    ref_grads = torch.autograd.grad(out_ref, (x_ref, w_ref), grad_outputs=grad_output)
    op_grads = torch.autograd.grad(out_op, (x_op, w_op), grad_outputs=grad_output)
    torch.testing.assert_close(op_grads[0], ref_grads[0], atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.equal(op_grads[1], ref_grads[1])


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU RMSNorm needs NPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_grouped_offset_ple_norm_npu(dtype):
    torch.manual_seed(247)
    x = torch.randn(1, 15, 10240, device="npu", dtype=dtype, requires_grad=True)
    w = torch.randn(10240, device="npu", dtype=dtype, requires_grad=True)
    op = resolve_op("rms_norm", "offset", "torch_npu").wrapper
    actual = op(x, w, eps=1e-6, group_size=2560)
    expected = _qwen4_grouped_offset(x, w, eps=1e-6, group_size=2560)
    dy = torch.randn_like(actual)
    rtol, atol = (0.015, 0.025) if dtype == torch.bfloat16 else (0.0001, 0.0001)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    for a, b in zip(torch.autograd.grad(actual, (x, w), dy), torch.autograd.grad(expected, (x, w), dy), strict=True):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


def test_group_size_rejects_indivisible_last_dim():
    x = torch.randn(2, 8, 64)
    weight = torch.randn(64)
    with pytest.raises(ValueError, match="divisible by group_size"):
        resolve_op("rms_norm", "standard", "eager").wrapper(x, weight, eps=1e-6, group_size=12)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger RMSNorm needs a GPU")
@pytest.mark.parametrize("variant", ["standard", "offset"])
def test_liger_grouped_delegates_to_eager(variant: str):
    """Fused rows accept ``group_size`` and delegate to eager reshape math."""
    pytest.importorskip("liger_kernel")
    eager = resolve_op("rms_norm", variant, "eager").wrapper
    other = resolve_op("rms_norm", variant, "liger_kernel").wrapper
    torch.manual_seed(0)
    group_size = 16
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    weight = _fused_weight(variant, 64, "cuda", torch.bfloat16)
    eps = 1e-6

    x_e, w_e = make_grad_leaves(x, weight)
    x_o, w_o = make_grad_leaves(x, weight)
    out_e = eager(x_e, w_e, eps=eps, group_size=group_size)
    out_o = other(x_o, w_o, eps=eps, group_size=group_size)
    assert torch.equal(out_e, out_o)

    grad_output = torch.randn_like(out_e)
    out_e.backward(grad_output)
    out_o.backward(grad_output)
    assert torch.equal(x_e.grad, x_o.grad)
    assert torch.equal(w_e.grad, w_o.grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not (IS_NPU_AVAILABLE and torch.npu.is_available()), reason="Frozen-weight fused RMSNorm requires a visible NPU"
)
@pytest.mark.parametrize("variant", ["standard", "offset", "deepseek_v4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("strided_grad", [False, True], ids=["contiguous-grad", "strided-grad"])
def test_npu_frozen_weight_backward(variant: str, dtype: torch.dtype, strided_grad: bool, monkeypatch):
    """Frozen affine weights must not block input gradients through fused NPU RMSNorm."""
    import torch_npu

    generator = torch.Generator().manual_seed(73)
    shape = (2, 8, 128)
    x = torch.randn(shape, generator=generator).to(device="npu", dtype=dtype).requires_grad_(True)
    weight = (0.1 * torch.randn(shape[-1], generator=generator)).to(device="npu", dtype=dtype)
    if variant == "standard":
        weight = weight + 1.0
    weight_before = weight.clone()
    x_ref = x.detach().clone().requires_grad_(True)
    eps = 1e-6

    # An independent autograd formula, not the adapter's handwritten backward.
    normalized = x_ref.float() * torch.rsqrt(x_ref.float().square().mean(-1, keepdim=True) + eps)
    if variant == "standard":
        expected = weight * normalized.to(dtype)
    elif variant == "deepseek_v4":
        expected = (weight.float() * normalized).to(dtype)
    else:
        expected = ((1.0 + weight.float()) * normalized).to(dtype)

    calls = []
    real_forward = torch_npu.npu_rms_norm
    real_backward = torch_npu.npu_rms_norm_backward

    def traced_forward(*args, **kwargs):
        calls.append("forward")
        return real_forward(*args, **kwargs)

    def traced_backward(*args, **kwargs):
        calls.append("backward")
        return real_backward(*args, **kwargs)

    # Spies delegate to the actual vendor kernels; no mock numerical output.
    monkeypatch.setattr(torch_npu, "npu_rms_norm", traced_forward)
    monkeypatch.setattr(torch_npu, "npu_rms_norm_backward", traced_backward)
    actual = resolve_op("rms_norm", variant, "torch_npu").wrapper(x, weight, eps=eps)
    assert actual.device == x.device
    assert actual.dtype == dtype
    assert actual.shape == x.shape
    assert torch.isfinite(actual).all()
    atol, rtol = (RMS_NPU_FP32_ATOL, RMS_NPU_FP32_RTOL) if dtype == torch.float32 else (RMS_NPU_ATOL, RMS_NPU_RTOL)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    grad = torch.randn((*shape[:-1], shape[-1] * 2), generator=generator).to(device="npu", dtype=dtype)[..., ::2]
    if not strided_grad:
        grad = grad.contiguous()
    assert grad.is_contiguous() != strided_grad
    actual.backward(grad)
    expected.backward(grad)
    assert calls == ["forward", "backward"]
    assert x.grad is not None and x_ref.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad) > 0
    grad_atol, grad_rtol = (atol, rtol) if dtype == torch.float32 else (RMS_NPU_GRAD_ATOL, RMS_NPU_GRAD_RTOL)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=grad_atol, rtol=grad_rtol)
    assert not weight.requires_grad
    assert weight.grad is None
    torch.testing.assert_close(weight, weight_before, atol=0, rtol=0)


def test_standard_fused_rms_norm_accepts_cpu_tensors(monkeypatch):
    """Host-default fused rows must keep CPU activations on the eager pair."""

    def reject_fused(*args, **kwargs):
        raise AssertionError("fused RMSNorm ran on a CPU tensor")

    try:
        import liger_kernel.ops.rms_norm as liger_rms_norm
    except ImportError:
        liger_rms_norm = None
    else:
        monkeypatch.setattr(liger_rms_norm, "rms_norm_forward", reject_fused)
        monkeypatch.setattr(liger_rms_norm, "rms_norm_backward", reject_fused)

    try:
        import torch_npu
    except ImportError:
        torch_npu = None
    else:
        monkeypatch.setattr(torch_npu, "npu_rms_norm", reject_fused)
        monkeypatch.setattr(torch_npu, "npu_rms_norm_backward", reject_fused)

    x = torch.randn(2, 8)
    weight = torch.randn(8)
    eps = 1e-6
    grad = torch.randn_like(x)
    reference, reference_saved = standard_eager.forward(x, weight, eps=eps)
    reference_grads = standard_eager.backward(grad, reference_saved)

    for fused in (standard_liger, standard_npu):
        output, saved = fused.forward(x, weight, eps=eps)
        grads = fused.backward(grad, saved)
        torch.testing.assert_close(output, reference)
        torch.testing.assert_close(grads[0], reference_grads[0])
        torch.testing.assert_close(grads[1], reference_grads[1])

    empty = torch.empty(0, 8)
    for fused in (standard_liger, standard_npu):
        output, saved = fused.forward(empty, weight, eps=eps)
        grads = fused.backward(torch.empty_like(output), saved)
        assert output.shape == empty.shape
        assert grads[0].shape == empty.shape
        assert grads[1].shape == weight.shape


@pytest.mark.parametrize(
    ("fused", "eager"),
    (
        (offset_npu, offset_eager),
        (deepseek_v4_npu, deepseek_v4_eager),
    ),
)
def test_host_default_torch_npu_rms_norm_accepts_cpu_tensors(monkeypatch, fused, eager):
    """Offset and DeepSeek-V4 NPU defaults must keep CPU activations on eager."""

    def reject_fused(*args, **kwargs):
        raise AssertionError("fused RMSNorm ran on a CPU tensor")

    try:
        import torch_npu
    except ImportError:
        pass
    else:
        monkeypatch.setattr(torch_npu, "npu_rms_norm", reject_fused)
        monkeypatch.setattr(torch_npu, "npu_rms_norm_backward", reject_fused)

    x = torch.randn(2, 8)
    weight = torch.randn(8)
    eps = 1e-6
    grad = torch.randn_like(x)
    reference, reference_saved = eager.forward(x, weight, eps=eps)
    reference_grads = eager.backward(grad, reference_saved)
    output, saved = fused.forward(x, weight, eps=eps)
    grads = fused.backward(grad, saved)
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(grads[0], reference_grads[0])
    torch.testing.assert_close(grads[1], reference_grads[1])

    empty = torch.empty(0, 8)
    output, saved = fused.forward(empty, weight, eps=eps)
    grads = fused.backward(torch.empty_like(output), saved)
    assert output.shape == empty.shape
    assert grads[0].shape == empty.shape
    assert grads[1].shape == weight.shape


@pytest.mark.parametrize(
    ("variant", "base_variant"),
    (("residual_add", "standard"), ("residual_add_offset", "offset")),
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_residual_add_eager_matches_unfused(variant: str, base_variant: str, dtype: torch.dtype):
    """Eager residual_add variants match unfused add + RMSNorm for both outputs and all three grads."""
    torch.manual_seed(0)
    eps = 1e-6
    x = torch.randn(2, 16, 64, dtype=dtype)
    residual = torch.randn(2, 16, 64, dtype=dtype)
    weight = _fused_weight(base_variant, 64, "cpu", dtype)

    x_ref, r_ref, w_ref = make_grad_leaves(x, residual, weight)
    s_ref = r_ref + x_ref
    y_ref = resolve_op("rms_norm", base_variant, "eager").wrapper(s_ref, w_ref, eps=eps)

    x_op, r_op, w_op = make_grad_leaves(x, residual, weight)
    y_op, s_op = resolve_op("rms_norm", variant, "eager").wrapper(x_op, r_op, w_op, eps=eps)

    torch.testing.assert_close(y_op.float(), y_ref.float(), atol=EAGER_ATOL, rtol=EAGER_RTOL)
    torch.testing.assert_close(s_op.float(), s_ref.float(), atol=0.0, rtol=0.0)

    grad_y = torch.randn_like(y_op)
    grad_s = torch.randn_like(s_op)
    ref_grads = torch.autograd.grad((y_ref, s_ref), (x_ref, r_ref, w_ref), (grad_y, grad_s))
    op_grads = torch.autograd.grad((y_op, s_op), (x_op, r_op, w_op), (grad_y, grad_s))
    for actual, expected in zip(op_grads, ref_grads, strict=True):
        torch.testing.assert_close(actual.float(), expected.float(), atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused add RMSNorm needs a GPU")
@pytest.mark.parametrize("variant", ["residual_add", "residual_add_offset"])
def test_residual_add_liger_matches_eager(variant: str):
    """Liger fused add + RMSNorm matches eager on forward, full backward, and single-output backward."""
    pytest.importorskip("liger_kernel")
    eager = resolve_op("rms_norm", variant, "eager").wrapper
    fused = resolve_op("rms_norm", variant, "liger_kernel").wrapper
    torch.manual_seed(0)
    base_variant = "offset" if variant == "residual_add_offset" else "standard"
    x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    weight = _fused_weight(base_variant, 128, "cuda", torch.bfloat16)
    eps = 1e-6

    x_e, r_e, w_e = make_grad_leaves(x, residual, weight)
    x_f, r_f, w_f = make_grad_leaves(x, residual, weight)
    y_e, s_e = eager(x_e, r_e, w_e, eps=eps)
    y_f, s_f = fused(x_f, r_f, w_f, eps=eps)
    atol, rtol = (
        (RMS_FUSED_QWEN35_ATOL, RMS_FUSED_QWEN35_RTOL)
        if variant == "residual_add_offset"
        else (RMS_FUSED_ATOL, RMS_FUSED_RTOL)
    )
    torch.testing.assert_close(y_f.float(), y_e.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(s_f, s_e, atol=0.0, rtol=0.0)

    grad_y = torch.randn_like(y_e)
    grad_s = torch.randn_like(s_e)
    e_grads = torch.autograd.grad((y_e, s_e), (x_e, r_e, w_e), (grad_y, grad_s))
    f_grads = torch.autograd.grad((y_f, s_f), (x_f, r_f, w_f), (grad_y, grad_s))
    for actual, expected in zip(f_grads, e_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=RMS_FUSED_GRAD_ATOL, rtol=RMS_FUSED_GRAD_RTOL)

    # Single-output backward (grad_s is None) must not fail when callers only differentiate normed output.
    x_only, r_only, w_only = make_grad_leaves(x, residual, weight)
    y_only, _ = fused(x_only, r_only, w_only, eps=eps)
    y_only.backward(grad_y)
    assert x_only.grad is not None and r_only.grad is not None and w_only.grad is not None


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="triton fused add RMSNorm needs a GPU")
def test_residual_add_triton_matches_eager():
    """Triton fused add + RMSNorm matches eager on forward, full backward, and single-output backward."""
    pytest.importorskip("triton")
    eager = resolve_op("rms_norm", "residual_add", "eager").wrapper
    fused = resolve_op("rms_norm", "residual_add", "triton").wrapper
    torch.manual_seed(0)
    x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    weight = _fused_weight("standard", 128, "cuda", torch.bfloat16)
    eps = 1e-6

    x_e, r_e, w_e = make_grad_leaves(x, residual, weight)
    x_f, r_f, w_f = make_grad_leaves(x, residual, weight)
    y_e, s_e = eager(x_e, r_e, w_e, eps=eps)
    y_f, s_f = fused(x_f, r_f, w_f, eps=eps)
    torch.testing.assert_close(y_f, y_e, atol=RMS_TRITON_ATOL, rtol=RMS_TRITON_RTOL)
    torch.testing.assert_close(s_f, s_e, atol=0.0, rtol=0.0)

    grad_y = torch.randn_like(y_e)
    grad_s = torch.randn_like(s_e)
    e_grads = torch.autograd.grad((y_e, s_e), (x_e, r_e, w_e), (grad_y, grad_s))
    f_grads = torch.autograd.grad((y_f, s_f), (x_f, r_f, w_f), (grad_y, grad_s))
    for actual, expected in zip(f_grads, e_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=RMS_TRITON_GRAD_ATOL, rtol=RMS_TRITON_GRAD_RTOL)

    x_only, r_only, w_only = make_grad_leaves(x, residual, weight)
    y_only, _ = fused(x_only, r_only, w_only, eps=eps)
    y_only.backward(grad_y)
    assert x_only.grad is not None and r_only.grad is not None and w_only.grad is not None


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU residual_add RMSNorm needs NPU")
@pytest.mark.parametrize("variant", ["residual_add", "residual_add_offset"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_residual_add_npu_matches_eager(variant: str, dtype: torch.dtype, monkeypatch):
    """NPU fused npu_add_rms_norm variants match eager on forward, full backward, and single-output backward."""
    import torch_npu

    calls: list[str] = []
    real_add_rms_norm = torch_npu.npu_add_rms_norm

    def traced_add_rms_norm(*args, **kwargs):
        calls.append("npu_add_rms_norm")
        return real_add_rms_norm(*args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_add_rms_norm", traced_add_rms_norm)

    eager = resolve_op("rms_norm", variant, "eager").wrapper
    fused = resolve_op("rms_norm", variant, "torch_npu").wrapper
    torch.manual_seed(0)
    base_variant = "offset" if variant == "residual_add_offset" else "standard"
    x = torch.randn(2, 16, 128, device="npu", dtype=dtype)
    residual = torch.randn(2, 16, 128, device="npu", dtype=dtype)
    weight = _fused_weight(base_variant, 128, "npu", dtype)
    eps = 1e-6

    x_e, r_e, w_e = make_grad_leaves(x, residual, weight)
    x_f, r_f, w_f = make_grad_leaves(x, residual, weight)
    y_e, s_e = eager(x_e, r_e, w_e, eps=eps)
    y_f, s_f = fused(x_f, r_f, w_f, eps=eps)
    assert calls == ["npu_add_rms_norm"]
    atol, rtol = (RMS_NPU_FP32_ATOL, RMS_NPU_FP32_RTOL) if dtype == torch.float32 else (RMS_NPU_ATOL, RMS_NPU_RTOL)
    grad_atol, grad_rtol = (atol, rtol) if dtype == torch.float32 else (RMS_NPU_GRAD_ATOL, RMS_NPU_GRAD_RTOL)
    torch.testing.assert_close(y_f.float(), y_e.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(s_f, s_e, atol=0.0, rtol=0.0)

    grad_y = torch.randn_like(y_e)
    grad_s = torch.randn_like(s_e)
    e_grads = torch.autograd.grad((y_e, s_e), (x_e, r_e, w_e), (grad_y, grad_s))
    f_grads = torch.autograd.grad((y_f, s_f), (x_f, r_f, w_f), (grad_y, grad_s))
    for actual, expected in zip(f_grads, e_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=grad_atol, rtol=grad_rtol)

    x_only, r_only, w_only = make_grad_leaves(x, residual, weight)
    y_only, _ = fused(x_only, r_only, w_only, eps=eps)
    y_only.backward(grad_y)
    assert x_only.grad is not None and r_only.grad is not None and w_only.grad is not None


@pytest.mark.parametrize(
    ("fused", "eager"),
    (
        (residual_add_liger, residual_add_eager),
        (residual_add_triton, residual_add_eager),
        (residual_add_npu, residual_add_eager),
        (residual_add_offset_liger, residual_add_offset_eager),
        (residual_add_offset_npu, residual_add_offset_eager),
    ),
)
def test_residual_add_fused_accepts_cpu_and_empty_tensors(monkeypatch, fused, eager):
    """Fused residual_add rows keep CPU and empty activations on eager."""

    def reject_fused(*args, **kwargs):
        raise AssertionError("fused add RMSNorm ran on CPU or empty tensor")

    try:
        import liger_kernel.ops.fused_add_rms_norm as liger_add_rms
    except ImportError:
        pass
    else:
        monkeypatch.setattr(liger_add_rms, "fused_add_rms_norm_forward", reject_fused)
        monkeypatch.setattr(liger_add_rms, "fused_add_rms_norm_backward", reject_fused)

    try:
        import torch_npu
    except ImportError:
        pass
    else:
        monkeypatch.setattr(torch_npu, "npu_add_rms_norm", reject_fused, raising=False)
        monkeypatch.setattr(torch_npu, "npu_rms_norm", reject_fused)
        monkeypatch.setattr(torch_npu, "npu_rms_norm_backward", reject_fused)

    x = torch.randn(2, 8)
    residual = torch.randn(2, 8)
    weight = torch.randn(8)
    eps = 1e-6
    grad_y = torch.randn_like(x)
    grad_s = torch.randn_like(x)
    ref_out, ref_saved = eager.forward(x, residual, weight, eps=eps)
    ref_grads = eager.backward((grad_y, grad_s), ref_saved)
    out, saved = fused.forward(x, residual, weight, eps=eps)
    grads = fused.backward((grad_y, grad_s), saved)
    torch.testing.assert_close(out[0], ref_out[0])
    torch.testing.assert_close(out[1], ref_out[1])
    for actual, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, expected)

    empty = torch.empty(0, 8)
    out, saved = fused.forward(empty, empty, weight, eps=eps)
    grads = fused.backward((torch.empty_like(out[0]), torch.empty_like(out[1])), saved)
    assert out[0].shape == empty.shape and out[1].shape == empty.shape
    assert grads[0].shape == empty.shape and grads[1].shape == empty.shape and grads[2].shape == weight.shape


@pytest.mark.parametrize(
    ("variant", "base_variant"),
    (("residual_add", "standard"), ("residual_add_offset", "offset")),
)
def test_residual_add_grouped_matches_unfused(variant: str, base_variant: str):
    """residual_add variants support group_size (including via OpsSelection kwargs)."""
    from veomni.ops import OpsSelection, VeomniOp

    torch.manual_seed(3)
    group_size = 16
    eps = 1e-6
    x = torch.randn(2, 8, 64, dtype=torch.float32)
    residual = torch.randn(2, 8, 64, dtype=torch.float32)
    weight = _fused_weight(base_variant, 64, "cpu", torch.float32)

    x_ref, r_ref, w_ref = make_grad_leaves(x, residual, weight)
    s_ref = r_ref + x_ref
    y_ref = resolve_op("rms_norm", base_variant, "eager").wrapper(s_ref, w_ref, eps=eps, group_size=group_size)

    op = VeomniOp("rms_norm", variant, OpsSelection(name="eager", kwargs={"group_size": group_size}))
    x_op, r_op, w_op = make_grad_leaves(x, residual, weight)
    y_op, s_op = op(x_op, r_op, w_op, eps=eps)

    torch.testing.assert_close(y_op, y_ref, atol=EAGER_ATOL, rtol=EAGER_RTOL)
    assert torch.equal(s_op, s_ref)

    grad_y = torch.randn_like(y_op)
    grad_s = torch.randn_like(s_op)
    ref_grads = torch.autograd.grad((y_ref, s_ref), (x_ref, r_ref, w_ref), (grad_y, grad_s))
    op_grads = torch.autograd.grad((y_op, s_op), (x_op, r_op, w_op), (grad_y, grad_s))
    for actual, expected in zip(op_grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger fused add RMSNorm needs a GPU")
@pytest.mark.parametrize("fused", (residual_add_liger, residual_add_offset_liger))
def test_residual_add_liger_supports_seven_tuple_num_stages(monkeypatch, fused):
    """Liger >= 0.8 returns 7 values (with num_stages) and expects num_stages in backward."""
    liger_add_rms = pytest.importorskip("liger_kernel.ops.fused_add_rms_norm")
    real_fwd = liger_add_rms.fused_add_rms_norm_forward
    real_bwd = liger_add_rms.fused_add_rms_norm_backward
    native_seven = False
    expected_num_stages: list[int] = []
    seen_num_stages: list[int] = []

    def fake_fwd_v08(*args):
        nonlocal native_seven
        out = real_fwd(*args)
        if len(out) == 7:
            native_seven = True
            expected_num_stages.append(out[5])
            return out
        y, s, rstd, block_size, num_warps, casting_mode = out
        expected_num_stages.append(3)
        return y, s, rstd, block_size, num_warps, 3, casting_mode

    def fake_bwd_v08(dy, ds, s, w, rstd, offset, casting_mode, block_size, num_warps, num_stages, in_place):
        seen_num_stages.append(num_stages)
        if native_seven:
            return real_bwd(dy, ds, s, w, rstd, offset, casting_mode, block_size, num_warps, num_stages, in_place)
        return real_bwd(dy, ds, s, w, rstd, offset, casting_mode, block_size, num_warps, in_place)

    monkeypatch.setattr(liger_add_rms, "fused_add_rms_norm_forward", fake_fwd_v08)
    monkeypatch.setattr(liger_add_rms, "fused_add_rms_norm_backward", fake_bwd_v08)

    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    (y, s), saved = fused.forward(x, residual, weight, eps=1e-6)
    grads = fused.backward((torch.randn_like(y), torch.randn_like(s)), saved)
    assert seen_num_stages == expected_num_stages
    assert grads[0].shape == x.shape and grads[1].shape == residual.shape and grads[2].shape == weight.shape


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="deepinfer RMSNorm Triton kernels require CUDA")
def test_deepseek_v4_and_unweighted_rms_norm_deepinfer():
    """``deepinfer`` weighted and unweighted RMSNorm match eager and reject autograd."""
    pytest.importorskip("triton")
    torch.manual_seed(0)
    x = torch.randn(2, 5, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    w_eager = resolve_op("rms_norm", "deepseek_v4", "eager").wrapper
    w_di = resolve_op("rms_norm", "deepseek_v4", "deepinfer").wrapper
    u_eager = resolve_op("rms_norm", "unweighted", "eager").wrapper
    u_di = resolve_op("rms_norm", "unweighted", "deepinfer").wrapper

    with torch.no_grad():
        torch.testing.assert_close(w_di(x, w, eps=1e-6), w_eager(x, w, eps=1e-6), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(
            w_di(x, w, eps=1e-6, fuse_fp8_quant=True), w_eager(x, w, eps=1e-6), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(u_di(x, eps=1e-6), u_eager(x, eps=1e-6), atol=1e-2, rtol=1e-2)

    x_grad = x.detach().clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        w_di(x_grad, w, eps=1e-6)
    with pytest.raises(RuntimeError, match="inference-only"):
        u_di(x_grad, eps=1e-6)
    with pytest.raises(ValueError, match="group_size"):
        w_di(x, w, eps=1e-6, group_size=4)
    with pytest.raises(ValueError, match="group_size"):
        u_di(x, eps=1e-6, group_size=4)
