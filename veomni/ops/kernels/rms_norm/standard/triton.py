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

"""standard RMSNorm Triton impl (batch-invariant row reduction).

When ``hidden <= MAX_FUSED_COLS``, forward loads each row once into registers
and normalizes in place (single-pass), and backward runs a fused per-row Triton
kernel for ``grad_input`` plus deterministic ``prod.sum(0)`` for ``grad_weight``.
Each program still owns one full row with launch config depending only on
``BLOCK_SIZE``, preserving batch-invariant / deterministic reductions. Larger
hidden sizes (and ``create_graph=True`` backward calls) fall back to the
streaming two-pass forward and PyTorch backward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ....triton_cache import cached_triton_kernel
from ..group import apply_group_size_fallback_weighted
from . import eager as _eager


# Largest hidden dim handled by the single-pass / fused-backward path.
# 8192 covers shipped LLM hidden sizes (<= 7168) while staying clear of the
# 16384 register-file cliff (512 threads * 128 regs = 65536 on sm_70+ GPUs).
MAX_FUSED_COLS = 8192


@cached_triton_kernel
def _rms_norm_kernel_single_pass():
    """Compile and cache the single-pass Triton RMSNorm forward kernel."""
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        input_ptr,
        weight_ptr,
        output_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Single-pass per-row RMSNorm: load once, reduce, normalize in registers."""
        row_idx = tl.program_id(0).to(tl.int64)
        row_start_ptr = input_ptr + row_idx * input_row_stride
        output_row_start_ptr = output_ptr + row_idx * output_row_stride

        col_idx = tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        vals_f32 = vals.to(tl.float32)

        sum_sq = tl.sum(vals_f32 * vals_f32, axis=0)
        inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)

        w = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
        out = vals_f32 * inv_rms * w.to(tl.float32)
        tl.store(output_row_start_ptr + col_idx, out.to(vals.dtype), mask=mask)

    return kernel


@cached_triton_kernel
def _rms_norm_kernel():
    """Compile and cache the streaming two-pass Triton RMSNorm fallback kernel."""
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        input_ptr,
        weight_ptr,
        output_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Per-row RMSNorm: reduce sum-of-squares, then scale by weight."""
        row_idx = tl.program_id(0).to(tl.int64)
        row_start_ptr = input_ptr + row_idx * input_row_stride
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        sum_sq = tl.zeros([1], dtype=tl.float32)

        for col_offset in range(0, n_cols, BLOCK_SIZE):
            col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
            mask = col_idx < n_cols
            vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
            vals_f32 = vals.to(tl.float32)
            sum_sq += tl.sum(tl.where(mask, vals_f32 * vals_f32, 0.0))

        inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)
        for col_offset in range(0, n_cols, BLOCK_SIZE):
            col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
            mask = col_idx < n_cols
            vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
            w = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
            out = vals.to(tl.float32) * inv_rms * w.to(tl.float32)
            tl.store(output_row_start_ptr + col_idx, out.to(vals.dtype), mask=mask)

    return kernel


@cached_triton_kernel
def _rms_norm_bwd_kernel():
    """Compile and cache the single-pass fused Triton RMSNorm backward kernel."""
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        input_ptr,
        grad_output_ptr,
        weight_ptr,
        grad_input_ptr,
        prod_ptr,
        input_row_stride,
        grad_output_row_stride,
        grad_input_row_stride,
        prod_row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Single-pass per-row RMSNorm backward for ``grad_input`` and ``grad_output * normed``."""
        row_idx = tl.program_id(0).to(tl.int64)
        x_ptr = input_ptr + row_idx * input_row_stride
        go_ptr = grad_output_ptr + row_idx * grad_output_row_stride

        col_idx = tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols

        x = tl.load(x_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + col_idx, mask=mask, other=0.0).to(tl.float32)

        sum_sq = tl.sum(x * x, axis=0)
        inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)
        normed = x * inv_rms

        prod = go * normed
        tl.store(prod_ptr + row_idx * prod_row_stride + col_idx, prod, mask=mask)

        d = go * w
        mean_dn = tl.sum(d * normed, axis=0) / n_cols
        grad_input = inv_rms * (d - normed * mean_dn)
        tl.store(
            grad_input_ptr + row_idx * grad_input_row_stride + col_idx,
            grad_input.to(grad_input_ptr.dtype.element_ty),
            mask=mask,
        )

    return kernel


def _num_warps_for(block_size: int) -> int:
    # Portable heuristic depending ONLY on ``block_size`` (never on row count)
    # so per-row reductions remain batch-invariant across batch sizes.
    if block_size <= 2048:
        return 4
    if block_size <= 4096:
        return 8
    return 16


def _rms_norm_forward(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Launch the row-wise Triton RMSNorm and restore ``x``'s original shape."""
    import triton

    original_shape = x.shape
    input_2d = x.reshape(-1, x.shape[-1]).contiguous()
    weight = weight.contiguous()
    n_rows, n_cols = input_2d.shape
    output = torch.empty_like(input_2d)

    if n_cols <= MAX_FUSED_COLS:
        block_size = triton.next_power_of_2(n_cols)
        _rms_norm_kernel_single_pass()[(n_rows,)](
            input_2d,
            weight,
            output,
            input_2d.stride(0),
            output.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps_for(block_size),
        )
    else:
        _rms_norm_kernel()[(n_rows,)](
            input_2d,
            weight,
            output,
            input_2d.stride(0),
            output.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=1024,
        )
    return output.reshape(original_shape)


def _rms_norm_backward(x: Tensor, weight: Tensor, grad_output: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Launch the fused per-row Triton RMSNorm backward for ``n_cols <= MAX_FUSED_COLS``."""
    import triton

    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    go2d = grad_output.reshape(-1, x.shape[-1]).contiguous()
    weight_c = weight.contiguous()
    assert x2d.stride(1) == 1 and go2d.stride(1) == 1

    n_rows, n_cols = x2d.shape
    grad_input = torch.empty_like(x2d)
    prod = torch.empty((n_rows, n_cols), device=x2d.device, dtype=torch.float32)
    block_size = triton.next_power_of_2(n_cols)

    _rms_norm_bwd_kernel()[(n_rows,)](
        x2d,
        go2d,
        weight_c,
        grad_input,
        prod,
        x2d.stride(0),
        go2d.stride(0),
        grad_input.stride(0),
        prod.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=_num_warps_for(block_size),
    )
    grad_weight = prod.sum(0).to(weight.dtype)
    return grad_input.reshape(orig_shape), grad_weight


@dataclass(frozen=True)
class _Meta:
    """Whether the empty-tensor path ran, plus ``eps`` for the eager fallback."""

    empty: bool
    eps: float


def forward(x: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """Triton affine RMSNorm (offset 0). Reduction is batch-invariant per row.

    Empty ``x`` falls back to the eager pair. Backward recomputes ``rstd``
    from the saved ``x`` rather than storing it.
    """
    if x.numel() == 0:
        output, saved = _eager.forward(x, weight, eps=eps)
        return output, SavedState(saved.tensors, _Meta(True, eps))

    output = _rms_norm_forward(x, weight, eps)
    return output, SavedState((x, weight), _Meta(False, eps))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
    """Return ``(grad_x, grad_weight)``.

    Uses the fused Triton backward when ``hidden <= MAX_FUSED_COLS`` and higher-
    order autograd is not active; otherwise falls back to the differentiable
    PyTorch backward (and eager for empty inputs).
    """
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, weight = saved.tensors
    if meta.empty:
        return _eager.backward(grad_output, SavedState((x, weight), _eager._Meta(True, meta.eps)))

    if not torch.is_grad_enabled() and x.shape[-1] <= MAX_FUSED_COLS:
        return _rms_norm_backward(x, weight, grad_output, meta.eps)

    input_f32 = x.float()
    inv_rms = torch.rsqrt(input_f32.pow(2).mean(-1, keepdim=True) + meta.eps)
    normed = input_f32 * inv_rms
    grad_weight = (grad_output.float() * normed).reshape(-1, x.shape[-1]).sum(0).to(weight.dtype)
    d = grad_output.float() * weight.float()
    grad_input = (inv_rms * (d - normed * (d * normed).mean(-1, keepdim=True))).to(x.dtype)
    return grad_input, grad_weight


forward, backward = apply_group_size_fallback_weighted(forward, backward, _eager.forward, _eager.backward)
