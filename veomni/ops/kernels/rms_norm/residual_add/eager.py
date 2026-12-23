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

"""Fused residual-add + standard RMSNorm eager math (offset 0, llama-style cast)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_residual_add


@dataclass(frozen=True)
class _Meta:
    """Saved shape, dtype, and empty-tensor metadata for backward."""

    empty: bool
    eps: float
    x_shape: tuple[int, ...]
    residual_shape: tuple[int, ...]
    x_dtype: torch.dtype
    residual_dtype: torch.dtype


def forward(x: Tensor, residual: Tensor, weight: Tensor, *, eps: float) -> tuple[tuple[Tensor, Tensor], SavedState]:
    """Compute ``s = residual + x`` and standard affine RMSNorm of ``s``.

    Returns ``((output, s), SavedState)`` where ``output`` matches
    ``standard`` RMSNorm (offset 0, llama-style cast) applied to ``s``.
    Empty inputs skip the reduction and return ``(s * weight, s)``.
    """
    s = residual + x
    meta = _Meta(
        empty=s.numel() == 0,
        eps=eps,
        x_shape=tuple(x.shape),
        residual_shape=tuple(residual.shape),
        x_dtype=x.dtype,
        residual_dtype=residual.dtype,
    )
    if meta.empty:
        return (s * weight, s), SavedState((s, weight), meta)

    s_f = s.float()
    rstd = torch.rsqrt(s_f.square().mean(dim=-1, keepdim=True) + eps)
    output = weight * (s_f * rstd).to(s.dtype)
    return (output, s), SavedState((s, weight, rstd), meta)


def backward(grad_outputs: tuple[Tensor | None, Tensor | None], saved: SavedState) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(grad_x, grad_residual, grad_weight)`` for ``(output, s)``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    s, weight, *optional_rstd = saved.tensors
    grad_output, grad_s_out = grad_outputs
    if meta.empty:
        return (
            torch.zeros(meta.x_shape, device=s.device, dtype=meta.x_dtype),
            torch.zeros(meta.residual_shape, device=s.device, dtype=meta.residual_dtype),
            torch.zeros_like(weight),
        )

    if grad_output is None:
        grad_s = torch.zeros_like(s) if grad_s_out is None else grad_s_out
        grad_weight = torch.zeros_like(weight)
    else:
        (rstd,) = optional_rstd
        s_f = s.float()
        n = s.shape[-1]
        scaled_grad = (grad_output * weight).float()
        grad_weight = (grad_output * (s_f * rstd).to(s.dtype)).sum_to_size(weight.shape).to(weight.dtype)
        grad_s = (rstd * scaled_grad - (rstd.pow(3) / n) * s_f * (scaled_grad * s_f).sum(dim=-1, keepdim=True)).to(
            s.dtype
        )
        if grad_s_out is not None:
            grad_s = grad_s + grad_s_out

    grad_x = grad_s.sum_to_size(meta.x_shape).to(meta.x_dtype)
    grad_residual = grad_s.sum_to_size(meta.residual_shape).to(meta.residual_dtype)
    return grad_x, grad_residual, grad_weight


forward, backward = apply_group_size_residual_add(forward, backward)
