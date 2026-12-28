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

"""Fused residual-add + standard RMSNorm Triton impl (batch-invariant row reduction)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ....triton_cache import cached_triton_kernel
from ..group import apply_group_size_fallback_residual_add
from . import eager as _eager


@cached_triton_kernel
def _fused_add_rms_norm_kernel():
    """Compile and cache the Triton fused residual-add + RMSNorm kernel."""
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        input_ptr,
        residual_ptr,
        weight_ptr,
        output_ptr,
        sum_ptr,
        input_row_stride,
        residual_row_stride,
        output_row_stride,
        sum_row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Per-row fused ``s = residual + x`` followed by RMSNorm."""
        row_idx = tl.program_id(0).to(tl.int64)
        input_row_start = input_ptr + row_idx * input_row_stride
        residual_row_start = residual_ptr + row_idx * residual_row_stride
        output_row_start = output_ptr + row_idx * output_row_stride
        sum_row_start = sum_ptr + row_idx * sum_row_stride
        sum_sq = tl.zeros([1], dtype=tl.float32)

        for col_offset in range(0, n_cols, BLOCK_SIZE):
            col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
            mask = col_idx < n_cols
            x_vals = tl.load(input_row_start + col_idx, mask=mask, other=0.0)
            r_vals = tl.load(residual_row_start + col_idx, mask=mask, other=0.0)
            s_vals = (r_vals.to(tl.float32) + x_vals.to(tl.float32)).to(x_vals.dtype)
            tl.store(sum_row_start + col_idx, s_vals, mask=mask)
            s_f32 = s_vals.to(tl.float32)
            sum_sq += tl.sum(tl.where(mask, s_f32 * s_f32, 0.0))

        inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)
        for col_offset in range(0, n_cols, BLOCK_SIZE):
            col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
            mask = col_idx < n_cols
            s_vals = tl.load(sum_row_start + col_idx, mask=mask, other=0.0)
            w = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
            out = s_vals.to(tl.float32) * inv_rms * w.to(tl.float32)
            tl.store(output_row_start + col_idx, out.to(s_vals.dtype), mask=mask)

    return kernel


def _fused_add_rms_norm_forward(x: Tensor, residual: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Launch the row-wise Triton fused add + RMSNorm and restore ``x``'s shape."""
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    r_2d = residual.reshape(-1, residual.shape[-1]).contiguous()
    n_rows, n_cols = x_2d.shape
    output = torch.empty_like(x_2d)
    sum_out = torch.empty_like(x_2d)

    original_shape = x.shape
    weight = weight.contiguous()

    _fused_add_rms_norm_kernel()[(n_rows,)](
        x_2d,
        r_2d,
        weight,
        output,
        sum_out,
        x_2d.stride(0),
        r_2d.stride(0),
        output.stride(0),
        sum_out.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=1024,
    )
    return output.reshape(original_shape), sum_out.reshape(original_shape)


@dataclass(frozen=True)
class _Meta:
    """Saved fallback flag, ``eps``, and input shapes/dtypes for backward."""

    empty: bool
    eps: float
    x_shape: tuple[int, ...]
    residual_shape: tuple[int, ...]
    x_dtype: torch.dtype
    residual_dtype: torch.dtype
    use_eager: bool = False


def _eager_fallback(
    x: Tensor, residual: Tensor, weight: Tensor, eps: float
) -> tuple[tuple[Tensor, Tensor], SavedState]:
    """Run the eager pair and preserve its saved tensors for backward."""
    outputs, saved = _eager.forward(x, residual, weight, eps=eps)
    eager_meta = saved.metadata
    assert isinstance(eager_meta, _eager._Meta)
    return outputs, SavedState(
        saved.tensors,
        _Meta(
            empty=eager_meta.empty,
            eps=eps,
            x_shape=eager_meta.x_shape,
            residual_shape=eager_meta.residual_shape,
            x_dtype=eager_meta.x_dtype,
            residual_dtype=eager_meta.residual_dtype,
            use_eager=True,
        ),
    )


def forward(x: Tensor, residual: Tensor, weight: Tensor, *, eps: float) -> tuple[tuple[Tensor, Tensor], SavedState]:
    """Triton fused residual-add + standard RMSNorm (offset 0, batch-invariant per row).

    Empty, non-CUDA, or mismatched-shape/dtype/device inputs fall back to the
    eager pair. Backward recomputes ``inv_rms`` from the saved ``s = residual + x``.
    """
    if (
        x.numel() == 0
        or not x.is_cuda
        or residual.device != x.device
        or x.shape != residual.shape
        or x.dtype != residual.dtype
    ):
        return _eager_fallback(x, residual, weight, eps)

    output, s = _fused_add_rms_norm_forward(x, residual, weight, eps)
    meta = _Meta(
        empty=False,
        eps=eps,
        x_shape=tuple(x.shape),
        residual_shape=tuple(residual.shape),
        x_dtype=x.dtype,
        residual_dtype=residual.dtype,
        use_eager=False,
    )
    return (output, s), SavedState((s, weight), meta)


def backward(grad_outputs: tuple[Tensor | None, Tensor | None], saved: SavedState) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(grad_x, grad_residual, grad_weight)`` for ``(output, s)``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if meta.use_eager:
        eager_meta = _eager._Meta(
            empty=meta.empty,
            eps=meta.eps,
            x_shape=meta.x_shape,
            residual_shape=meta.residual_shape,
            x_dtype=meta.x_dtype,
            residual_dtype=meta.residual_dtype,
        )
        return _eager.backward(grad_outputs, SavedState(saved.tensors, eager_meta))

    s, weight = saved.tensors
    grad_output, grad_s_out = grad_outputs
    if grad_output is None:
        grad_s = torch.zeros_like(s) if grad_s_out is None else grad_s_out
        grad_weight = torch.zeros_like(weight)
    else:
        s_f32 = s.float()
        inv_rms = torch.rsqrt(s_f32.pow(2).mean(-1, keepdim=True) + meta.eps)
        normed = s_f32 * inv_rms
        grad_weight = (grad_output.float() * normed).reshape(-1, s.shape[-1]).sum(0).to(weight.dtype)
        d = grad_output.float() * weight.float()
        grad_s = (inv_rms * (d - normed * (d * normed).mean(-1, keepdim=True))).to(s.dtype)
        if grad_s_out is not None:
            grad_s = grad_s + grad_s_out

    return grad_s, grad_s, grad_weight


forward, backward = apply_group_size_fallback_residual_add(forward, backward, _eager.forward, _eager.backward)
