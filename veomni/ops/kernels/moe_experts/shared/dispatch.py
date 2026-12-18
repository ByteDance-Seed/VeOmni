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

"""Triton dispatch primitives: expert histogram, gather, weighted gather, and scatter."""

import torch
import triton
import triton.language as tl

from .....utils.device import get_torch_device, is_moe_kernel_supported, is_nvidia_cuda_device


_DTYPE_TO_TL = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@triton.jit
def load_with_pred_1d(ptr, skip_boundary_check: tl.constexpr, mask: tl.tensor, other=0):
    """Masked 1D load. Skip the mask when the block is aligned."""
    if not skip_boundary_check:
        return tl.load(ptr, mask, other=other)
    return tl.load(ptr)


@triton.jit
def store_with_pred_1d(ptr, value, skip_boundary_check: tl.constexpr, mask: tl.tensor):
    """Masked 1D store. Skip the mask when the block is aligned."""
    if not skip_boundary_check:
        tl.store(ptr, value, mask)
    else:
        tl.store(ptr, value)


@triton.heuristics(values={"BLOCK_ALIGNED": lambda args: args["num_elts"] % args["BLOCK_SIZE"] == 0})
@triton.jit
def _expert_histogram_kernel(
    out_ptr,
    x_ptr,
    num_elts,
    num_bins,
    NUM_BINS_LAST_UNUSED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ALIGNED: tl.constexpr,
):
    """Count expert ids into ``out_ptr`` with a spare bin for out-of-range reads."""
    pid = tl.program_id(0)

    in_off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    data = load_with_pred_1d(x_ptr + in_off, BLOCK_ALIGNED, in_off < num_elts, NUM_BINS_LAST_UNUSED - 1).to(tl.int32)

    tl.device_assert(
        data < num_bins or data == NUM_BINS_LAST_UNUSED - 1,
        "Out-of-bound element found.",
    )
    count = tl.histogram(data, NUM_BINS_LAST_UNUSED)

    out_off = tl.arange(0, NUM_BINS_LAST_UNUSED)
    tl.atomic_add(out_ptr + out_off, count, mask=out_off < num_bins, sem="relaxed")


def expert_histogram(input: torch.Tensor, num_bins: int) -> torch.Tensor:
    """Returns histogram of `input`, with bin width 1. Note that for each individual `num_bins`,
    a separate Triton kernel is generated (mostly). So if `num_bins` varies between calls, you
    probably should go for some other histogram method.
    """

    assert is_moe_kernel_supported(input.device)
    assert input.dtype == torch.int32 or input.dtype == torch.int64
    assert input.numel() < (1 << 31) - 1, "Too many elements."
    flattened = input.flatten().contiguous()

    # An extra slot is needed, our kernel uses the extra slot to handle possible OoO reads.
    # Wastes a lot of slots but hopefully the kernel can still saturate memory B/W.
    NUM_BINS_LAST_UNUSED = triton.next_power_of_2(num_bins + 1)
    out = torch.zeros([num_bins], dtype=torch.int32, device=input.device)

    BLOCK_SIZE = 1024
    num_elts = flattened.numel()
    grid = (triton.cdiv(num_elts, BLOCK_SIZE),)
    with get_torch_device().device(input.device):
        _expert_histogram_kernel[grid](
            out_ptr=out,
            x_ptr=flattened,
            num_elts=num_elts,
            num_bins=num_bins,
            NUM_BINS_LAST_UNUSED=NUM_BINS_LAST_UNUSED,
            BLOCK_SIZE=BLOCK_SIZE,
        )

    return out[:num_bins]


@triton.heuristics(
    values={
        "N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0,
        "STRIDE_XN_IS_1": lambda args: args["STRIDE_XN"] == 1,
        "STRIDE_ON_IS_1": lambda args: args["STRIDE_ON"] == 1,
    }
)
@triton.jit
def _moe_gather_kernel(
    X,
    W,
    Y,
    index,
    num_elts_in,
    num_elts_out,
    N: tl.constexpr,  # hidden size
    TOPK: tl.constexpr,
    STRIDE_XM,
    STRIDE_XN,
    STRIDE_WM,
    STRIDE_WN,
    STRIDE_OM,
    STRIDE_ON,
    STRIDE_IM,
    STRIDE_IN,
    HAS_W: tl.constexpr,
    PRODUCT_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    STRIDE_XN_IS_1: tl.constexpr,
    STRIDE_ON_IS_1: tl.constexpr,
):
    r"""Gather top-k scattered rows and reduce per token in FP32.

    When ``HAS_W`` is True, each gathered row is multiplied by its routing
    weight and rounded in ``PRODUCT_DTYPE`` before FP32 accumulation to match
    the staged rounding of unfused ``x * scattered_weights`` + ``moe_gather``.
    """
    pid_m = tl.program_id(axis=0).to(tl.int64)
    block_idx = tl.program_id(axis=1).to(tl.int64)
    n = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    n_offset_x = n if STRIDE_XN_IS_1 else n * STRIDE_XN
    n_offset_o = n if STRIDE_ON_IS_1 else n * STRIDE_ON

    y = tl.zeros([BLOCK_N], dtype=tl.float32)
    for i in tl.static_range(TOPK):
        x_index = tl.load(index + pid_m * STRIDE_IM + i * STRIDE_IN).to(tl.int64)
        tl.device_assert((x_index >= 0) & (x_index < num_elts_in), "Input OOB")
        x = load_with_pred_1d(
            X + x_index * STRIDE_XM + n_offset_x,
            N_ALIGNED,
            mask=n < N,
            other=0,
        )
        if HAS_W:
            w = tl.load(W + pid_m * STRIDE_WM + i * STRIDE_WN).to(tl.float32)
            y += (x.to(tl.float32) * w).to(PRODUCT_DTYPE).to(tl.float32)
        else:
            y += x

    tl.device_assert(pid_m < num_elts_out, "Output OOB")
    out_ptrs = Y + pid_m * STRIDE_OM + n_offset_o
    if HAS_W:
        store_with_pred_1d(out_ptrs, y.to(OUT_DTYPE), N_ALIGNED, mask=n < N)
    else:
        store_with_pred_1d(out_ptrs, y, N_ALIGNED, mask=n < N)


def moe_gather(x: torch.Tensor, index: torch.Tensor, out_dtype=None):
    """Reduce top-k scattered rows back to one row per token."""
    assert is_moe_kernel_supported(x.device) and is_moe_kernel_supported(index.device)
    M, topk = index.shape
    assert x.shape[0] == M * topk
    N = x.shape[1]

    assert x.device == index.device, f"x.device = {x.device}, index.device = {index.device}"

    out_dtype = out_dtype or x.dtype
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=out_dtype, device=x.device)

    out = torch.empty(M, N, dtype=out_dtype, device=x.device)

    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa
    with get_torch_device().device(x.device):
        _moe_gather_kernel[grid](
            x,
            x,
            out,
            index,
            num_elts_in=M * topk,
            num_elts_out=M,
            N=N,
            TOPK=topk,
            STRIDE_XM=x.stride(0),
            STRIDE_XN=x.stride(1),
            STRIDE_WM=0,
            STRIDE_WN=0,
            STRIDE_OM=out.stride(0),
            STRIDE_ON=out.stride(1),
            STRIDE_IM=index.stride(0),
            STRIDE_IN=index.stride(1),
            HAS_W=False,
            PRODUCT_DTYPE=tl.float32,
            OUT_DTYPE=tl.float32,
            BLOCK_N=1024,
        )

    return out


@triton.heuristics(values={"N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0})
@triton.jit
def _moe_add_gather_kernel(
    X,
    Y,
    Z,
    index,
    num_elts_in,
    num_elts_out,
    N: tl.constexpr,  # hidden size
    TOPK: tl.constexpr,
    STRIDE_XM: tl.constexpr,
    STRIDE_XN: tl.constexpr,
    STRIDE_YM: tl.constexpr,
    STRIDE_YN: tl.constexpr,
    STRIDE_OM: tl.constexpr,
    STRIDE_ON: tl.constexpr,
    STRIDE_IM: tl.constexpr,
    STRIDE_IN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_ALIGNED: tl.constexpr,
):
    r"""
    X: m * topk x n
    Y: m * topk x n
    Z: m x n
    index: m x topk

    code:
        repeated-(X + Y): m * topk x n -> reduce(sum_over_topk) -> m x n
        Z: Z[arange(m)] = sum_over_topk(repeated-(X+Y)[arange(m) * topk])
    """
    pid_m = tl.program_id(axis=0)  # m
    block_idx = tl.program_id(axis=1)

    n = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    z = tl.zeros([BLOCK_N], dtype=tl.float32)
    for i in tl.static_range(TOPK):
        x_index = tl.load(index + pid_m * STRIDE_IM + i * STRIDE_IN)
        tl.device_assert(x_index < num_elts_in, "Input OOB")
        x = load_with_pred_1d(X + x_index * STRIDE_XM + n * STRIDE_XN, N_ALIGNED, mask=n < N, other=0)
        y = load_with_pred_1d(Y + x_index * STRIDE_YM + n * STRIDE_YN, N_ALIGNED, mask=n < N, other=0)
        z += x + y

    # save one line
    tl.device_assert(pid_m < num_elts_out, "Output OOB")
    Z = Z + pid_m * STRIDE_OM + n * STRIDE_ON  # noqa
    store_with_pred_1d(Z, z, N_ALIGNED, mask=n < N)


def moe_add_gather(x: torch.Tensor, y: torch.Tensor, index: torch.Tensor, out_dtype=None):
    """Gather-sum ``x + y`` using the same top-k index as ``moe_gather``."""
    assert (
        is_moe_kernel_supported(x.device)
        and is_moe_kernel_supported(y.device)
        and is_moe_kernel_supported(index.device)
    )
    assert x.shape == y.shape
    assert x.dtype == y.dtype
    M, topk = index.shape
    assert x.shape[0] == M * topk
    N = x.shape[1]

    assert x.device == y.device, f"x.device = {x.device}, y.device = {y.device}"
    assert x.device == index.device, f"x.device = {x.device}, index.device = {index.device}"

    out_dtype = out_dtype or x.dtype
    out = torch.empty(M, N, dtype=out_dtype, device=x.device)

    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa
    with get_torch_device().device(x.device):
        _moe_add_gather_kernel[grid](
            x,
            y,
            out,
            index,
            num_elts_in=M * topk,
            num_elts_out=M,
            N=N,
            TOPK=topk,
            STRIDE_XM=x.stride(0),
            STRIDE_XN=x.stride(1),
            STRIDE_YM=y.stride(0),
            STRIDE_YN=y.stride(1),
            STRIDE_OM=out.stride(0),
            STRIDE_ON=out.stride(1),
            STRIDE_IM=index.stride(0),
            STRIDE_IN=index.stride(1),
            BLOCK_N=1024,
        )

    return out


@triton.heuristics(values={"N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0})
@triton.jit
def _moe_scatter_kernel(
    X,
    O,  # noqa
    index,
    num_elts_in,
    num_elts_out,
    N: tl.constexpr,  # hidden size
    TOPK: tl.constexpr,
    STRIDE_XM: tl.constexpr,
    STRIDE_XN: tl.constexpr,
    STRIDE_OM: tl.constexpr,
    STRIDE_ON: tl.constexpr,
    STRIDE_IM: tl.constexpr,
    STRIDE_IN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_ALIGNED: tl.constexpr,
):
    r"""
    X: m x n
    O: m * topk x n
    index: m x topk

    code:
        X: m x n -> repeat -> m x topk x n -> m * topk x n
            X[arange(m) * topk] = X[arange(m)]

        O[index] = X
            O[index[arange(m) * topk]] = X[arange(m) * topk]
    """

    pid_m = tl.program_id(axis=0)  # m
    block_idx = tl.program_id(axis=1)
    n = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)

    tl.device_assert(pid_m < num_elts_in, "Input OOB.")
    X = X + pid_m * STRIDE_XM + n * STRIDE_XN
    x = load_with_pred_1d(X, N_ALIGNED, mask=n < N, other=0)

    for i in tl.static_range(TOPK):
        o_index = tl.load(index + pid_m * STRIDE_IM + i * STRIDE_IN)
        tl.device_assert(o_index < num_elts_out, "Output OOB.")
        tmp_index = o_index.to(tl.int64) * STRIDE_OM
        # tl.device_print("tmp_index", tmp_index)
        out = O + tmp_index + n * STRIDE_ON

        # save one line
        store_with_pred_1d(out, x, N_ALIGNED, mask=n < N)


def moe_scatter(x: torch.Tensor, index: torch.Tensor, out_dtype=None):
    """Expand tokens into the expert-sorted top-k buffer.

    ``index`` must be a permutation of ``range(x.shape[0] * index.shape[1])``.
    Production callers build it with ``compute_expert_scatter_index``; the
    invariant is validated there in tests to keep this hot path asynchronous.
    """
    assert is_moe_kernel_supported(x.device) and is_moe_kernel_supported(index.device)
    assert x.shape[0] == index.shape[0]

    assert x.device == index.device, f"x.device = {x.device}, index.device = {index.device}"

    M, N = x.shape
    topk = index.shape[1]
    out_dtype = out_dtype or x.dtype
    out = torch.empty(M * topk, N, dtype=out_dtype, device=x.device)

    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa
    with get_torch_device().device(x.device):
        _moe_scatter_kernel[grid](
            x,
            out,
            index,
            num_elts_in=M,
            num_elts_out=M * topk,
            N=N,
            TOPK=topk,
            STRIDE_XM=x.stride(0),
            STRIDE_XN=x.stride(1),
            STRIDE_OM=out.stride(0),
            STRIDE_ON=out.stride(1),
            STRIDE_IM=index.stride(0),
            STRIDE_IN=index.stride(1),
            BLOCK_N=1024,
        )

    return out


def moe_weighted_gather(
    x: torch.Tensor,
    weights: torch.Tensor,
    index: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather top-k scattered rows, apply routing weights, and reduce per token.

    Preserves the exact staged product rounding of ``x * scattered_weights``
    followed by FP32 accumulation across top-k slots without materializing a
    ``[tokens * topk, hidden]`` intermediate tensor on NVIDIA CUDA (bit-exact
    with unfused ``moe_gather(x * scattered_weights, index)``).

    Unlike :mod:`.unpermute_triton` (which handles variable-multiplicity EP
    routes via ``sort`` + ``searchsorted``), non-EP routing always forms a
    fixed ``[M, topk]`` dense permutation, so this helper dispatches directly
    to :func:`_moe_gather_kernel` with ``HAS_W=True`` and zero sorting overhead.
    Non-NVIDIA backends (ROCm, MLU, Intel XPU) retain the unfused ``moe_gather`` fallback.
    """
    assert (
        is_moe_kernel_supported(x.device)
        and is_moe_kernel_supported(weights.device)
        and is_moe_kernel_supported(index.device)
    )
    assert x.ndim == 2 and weights.ndim == 2 and index.ndim == 2
    assert weights.shape == index.shape
    M, topk = index.shape
    assert x.shape[0] == M * topk
    N = x.shape[1]
    assert x.device == weights.device == index.device
    assert x.dtype in _DTYPE_TO_TL and weights.dtype in _DTYPE_TO_TL

    product_dtype = torch.promote_types(x.dtype, weights.dtype)
    out_dtype = out_dtype or product_dtype
    assert out_dtype in _DTYPE_TO_TL
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=out_dtype, device=x.device)

    if not is_nvidia_cuda_device(x.device):
        reshaped_weights = weights.reshape(-1, 1)
        scattered_weights = torch.empty_like(reshaped_weights)
        scattered_weights[index.flatten()] = reshaped_weights
        return moe_gather(x * scattered_weights, index, out_dtype=out_dtype)

    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    with get_torch_device().device(x.device):
        _moe_gather_kernel[grid](
            x,
            weights,
            out,
            index,
            num_elts_in=M * topk,
            num_elts_out=M,
            N=N,
            TOPK=topk,
            STRIDE_XM=x.stride(0),
            STRIDE_XN=x.stride(1),
            STRIDE_WM=weights.stride(0),
            STRIDE_WN=weights.stride(1),
            STRIDE_OM=out.stride(0),
            STRIDE_ON=out.stride(1),
            STRIDE_IM=index.stride(0),
            STRIDE_IN=index.stride(1),
            HAS_W=True,
            PRODUCT_DTYPE=_DTYPE_TO_TL[product_dtype],
            OUT_DTYPE=_DTYPE_TO_TL[out_dtype],
            BLOCK_N=1024,
            enable_fp_fusion=False,
        )

    return out


@triton.heuristics(
    values={
        "N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0,
        "DY_STRIDE_N_IS_1": lambda args: args["STRIDE_DYN"] == 1,
        "X_STRIDE_N_IS_1": lambda args: args["STRIDE_XN"] == 1,
    }
)
@triton.jit
def _moe_weighted_gather_backward_kernel(
    DY,
    X,
    W,
    index,
    DX,
    DW,
    num_elts_out,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE_DYM,
    STRIDE_DYN,
    STRIDE_XM,
    STRIDE_XN,
    STRIDE_WM,
    STRIDE_WN,
    STRIDE_IM,
    STRIDE_IN,
    STRIDE_DXM,
    STRIDE_DWM,
    STRIDE_DWN,
    GRAD_X_DTYPE: tl.constexpr,
    PROD_W_DTYPE: tl.constexpr,
    NEED_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    DY_STRIDE_N_IS_1: tl.constexpr,
    X_STRIDE_N_IS_1: tl.constexpr,
):
    """Compute scattered ``grad_fc2_output`` and ``grad_gate_weights`` in one pass.

    Uses a 1-D grid of ``M * TOPK`` CTAs looping over hidden chunks of size
    ``BLOCK_N`` so ``dw`` reduces in FP32 registers without cross-CTA atomics
    or register spilling at large hidden sizes.
    """
    pid = tl.program_id(axis=0).to(tl.int64)
    pid_m = pid // TOPK
    pid_k = pid % TOPK

    row = tl.load(index + pid_m * STRIDE_IM + pid_k * STRIDE_IN).to(tl.int64)
    tl.device_assert((row >= 0) & (row < num_elts_out), "Output OOB")
    w = tl.load(W + pid_m * STRIDE_WM + pid_k * STRIDE_WN).to(tl.float32)

    dy_row_ptr = DY + pid_m * STRIDE_DYM
    x_row_ptr = X + row * STRIDE_XM
    dx_row_ptr = DX + row * STRIDE_DXM

    dw_acc = tl.zeros((), dtype=tl.float32)
    for col_start in tl.range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        dy_col_off = cols if DY_STRIDE_N_IS_1 else cols.to(tl.int64) * STRIDE_DYN
        g = load_with_pred_1d(dy_row_ptr + dy_col_off, N_ALIGNED, mask=mask, other=0).to(tl.float32)
        store_with_pred_1d(dx_row_ptr + cols, (g * w).to(GRAD_X_DTYPE), N_ALIGNED, mask=mask)

        if NEED_W:
            x_col_off = cols if X_STRIDE_N_IS_1 else cols.to(tl.int64) * STRIDE_XN
            x = load_with_pred_1d(x_row_ptr + x_col_off, N_ALIGNED, mask=mask, other=0).to(tl.float32)
            prod = (x * g).to(PROD_W_DTYPE).to(tl.float32)
            if not N_ALIGNED:
                prod = tl.where(mask, prod, 0.0)
            dw_acc += tl.sum(prod, axis=0)

    if NEED_W:
        tl.store(DW + pid_m * STRIDE_DWM + pid_k * STRIDE_DWN, dw_acc.to(PROD_W_DTYPE))


def moe_weighted_gather_backward(
    grad_output: torch.Tensor,
    fc2_output: torch.Tensor,
    weights: torch.Tensor,
    index: torch.Tensor,
    *,
    need_weights_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused backward for :func:`moe_weighted_gather`.

    Produces ``grad_fc2_output`` and optionally ``grad_gate_weights`` directly
    from ``grad_output`` without materializing an intermediate unweighted
    ``[tokens * topk, hidden]`` scattered gradient buffer on NVIDIA CUDA.
    ``grad_fc2_output`` is bit-exact with unfused ``moe_scatter * scattered_weights``.
    Separately, ``grad_gate_weights`` preserves per-element ``prod_w_dtype``
    product rounding but reduces across ``BLOCK_N`` chunks in FP32; because
    floating-point reduction order differs from a single ``torch.sum``, results
    can differ (especially under cancellation) with no fixed ULP bound.
    Non-NVIDIA backends (ROCm, MLU) retain the unfused ``moe_scatter`` fallback.
    """
    assert (
        is_moe_kernel_supported(grad_output.device)
        and is_moe_kernel_supported(fc2_output.device)
        and is_moe_kernel_supported(weights.device)
        and is_moe_kernel_supported(index.device)
    )
    assert grad_output.ndim == 2 and fc2_output.ndim == 2
    assert weights.ndim == 2 and index.ndim == 2
    assert weights.shape == index.shape
    M, topk = index.shape
    N = grad_output.shape[1]
    assert grad_output.shape[0] == M and fc2_output.shape == (M * topk, N)
    assert grad_output.device == fc2_output.device == weights.device == index.device
    assert grad_output.dtype in _DTYPE_TO_TL and fc2_output.dtype in _DTYPE_TO_TL and weights.dtype in _DTYPE_TO_TL

    grad_fc2_dtype = torch.promote_types(grad_output.dtype, weights.dtype)
    prod_w_dtype = torch.promote_types(fc2_output.dtype, grad_output.dtype)
    if M == 0:
        grad_fc2 = torch.empty((0, N), dtype=grad_fc2_dtype, device=grad_output.device)
        grad_weights = (
            torch.empty((0, topk), dtype=prod_w_dtype, device=grad_output.device) if need_weights_grad else None
        )
        return grad_fc2, grad_weights
    if N == 0:
        grad_fc2 = torch.empty((M * topk, 0), dtype=grad_fc2_dtype, device=grad_output.device)
        grad_weights = (
            torch.zeros((M, topk), dtype=prod_w_dtype, device=grad_output.device) if need_weights_grad else None
        )
        return grad_fc2, grad_weights

    if not is_nvidia_cuda_device(grad_output.device):
        reshaped_weights = weights.reshape(-1, 1)
        scattered_weights = torch.empty_like(reshaped_weights)
        scattered_weights[index.flatten()] = reshaped_weights
        grad_unweighted = moe_scatter(grad_output, index)
        grad_fc2 = grad_unweighted * scattered_weights
        grad_weights = (
            torch.sum(fc2_output * grad_unweighted, dim=-1)[index.flatten()].reshape(weights.shape)
            if need_weights_grad
            else None
        )
        return grad_fc2, grad_weights

    grad_fc2 = torch.empty((M * topk, N), dtype=grad_fc2_dtype, device=grad_output.device)
    grad_weights = torch.empty((M, topk), dtype=prod_w_dtype, device=grad_output.device) if need_weights_grad else None
    dw_ptr = (
        grad_weights if grad_weights is not None else torch.empty((1,), dtype=prod_w_dtype, device=grad_output.device)
    )
    block_n = min(1024, max(128, triton.next_power_of_2(N)))
    num_warps = 4 if block_n <= 512 else 8
    with get_torch_device().device(grad_output.device):
        _moe_weighted_gather_backward_kernel[(M * topk,)](
            grad_output,
            fc2_output,
            weights,
            index,
            grad_fc2,
            dw_ptr,
            num_elts_out=M * topk,
            N=N,
            TOPK=topk,
            STRIDE_DYM=grad_output.stride(0),
            STRIDE_DYN=grad_output.stride(1),
            STRIDE_XM=fc2_output.stride(0),
            STRIDE_XN=fc2_output.stride(1),
            STRIDE_WM=weights.stride(0),
            STRIDE_WN=weights.stride(1),
            STRIDE_IM=index.stride(0),
            STRIDE_IN=index.stride(1),
            STRIDE_DXM=grad_fc2.stride(0),
            STRIDE_DWM=grad_weights.stride(0) if grad_weights is not None else 0,
            STRIDE_DWN=grad_weights.stride(1) if grad_weights is not None else 0,
            GRAD_X_DTYPE=_DTYPE_TO_TL[grad_fc2_dtype],
            PROD_W_DTYPE=_DTYPE_TO_TL[prod_w_dtype],
            NEED_W=need_weights_grad,
            BLOCK_N=block_n,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )

    return grad_fc2, grad_weights
