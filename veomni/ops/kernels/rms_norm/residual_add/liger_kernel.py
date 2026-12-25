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

"""Fused residual-add + standard RMSNorm Liger adapter (offset 0, llama casting)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_fallback_residual_add
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Launch knobs for ``fused_add_rms_norm_backward`` or eager fallback metadata."""

    casting_mode: int
    block_size: int
    num_warps: int
    num_stages: int | None = None
    eager_meta: _eager._Meta | None = None


def _eager_fallback(
    x: Tensor, residual: Tensor, weight: Tensor, eps: float
) -> tuple[tuple[Tensor, Tensor], SavedState]:
    """Run the eager pair and preserve its saved state for backward."""
    outputs, saved = _eager.forward(x, residual, weight, eps=eps)
    eager_meta = saved.metadata
    assert isinstance(eager_meta, _eager._Meta)
    return outputs, SavedState(saved.tensors, _Meta(0, 0, 0, eager_meta=eager_meta))


def forward(x: Tensor, residual: Tensor, weight: Tensor, *, eps: float) -> tuple[tuple[Tensor, Tensor], SavedState]:
    """Liger fused residual-add + standard RMSNorm (offset 0, llama casting).

    Empty inputs, non-CUDA/MLU tensors, and mismatched ``x``/``residual``
    shapes, dtypes, or devices fall back to the eager pair so host-selected
    default rows stay safe on CPU activations and broadcast/mixed-dtype inputs.
    Supports both 6-tuple (Liger <= 0.7) and 7-tuple (Liger >= 0.8, with
    ``num_stages``) forward/backward signatures.
    """
    if (
        x.numel() == 0
        or residual.numel() == 0
        or not (x.is_cuda or x.device.type == "mlu")
        or x.shape != residual.shape
        or x.dtype != residual.dtype
        or x.device != residual.device
    ):
        return _eager_fallback(x, residual, weight, eps)

    from liger_kernel.ops.fused_add_rms_norm import fused_add_rms_norm_forward

    weight_c = weight.contiguous()
    fwd_out = fused_add_rms_norm_forward(
        x.contiguous(),
        residual.contiguous(),
        weight_c,
        eps,
        0.0,
        "llama",
    )
    if len(fwd_out) == 7:
        output, updated_residual, rstd, block_size, num_warps, num_stages, casting_mode = fwd_out
    else:
        output, updated_residual, rstd, block_size, num_warps, casting_mode = fwd_out
        num_stages = None
    return (output, updated_residual), SavedState(
        (updated_residual, weight_c, rstd),
        _Meta(casting_mode, block_size, num_warps, num_stages=num_stages),
    )


def backward(grad_outputs: tuple[Tensor | None, Tensor | None], saved: SavedState) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(grad_x, grad_residual, grad_weight)`` matching positional inputs."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if meta.eager_meta is not None:
        return _eager.backward(grad_outputs, SavedState(saved.tensors, meta.eager_meta))

    updated_residual, weight, rstd = saved.tensors
    grad_output, grad_s_out = grad_outputs
    if grad_output is None:
        if grad_s_out is None:
            return torch.zeros_like(updated_residual), torch.zeros_like(updated_residual), torch.zeros_like(weight)
        return grad_s_out, grad_s_out, torch.zeros_like(weight)

    from liger_kernel.ops.fused_add_rms_norm import fused_add_rms_norm_backward

    grad_s_in = torch.zeros_like(updated_residual) if grad_s_out is None else grad_s_out.contiguous()
    if meta.num_stages is not None:
        return fused_add_rms_norm_backward(
            grad_output.contiguous(),
            grad_s_in,
            updated_residual,
            weight,
            rstd,
            0.0,
            meta.casting_mode,
            meta.block_size,
            meta.num_warps,
            meta.num_stages,
            False,
        )
    return fused_add_rms_norm_backward(
        grad_output.contiguous(),
        grad_s_in,
        updated_residual,
        weight,
        rstd,
        0.0,
        meta.casting_mode,
        meta.block_size,
        meta.num_warps,
        False,
    )


forward, backward = apply_group_size_fallback_residual_add(forward, backward, _eager.forward, _eager.backward)
