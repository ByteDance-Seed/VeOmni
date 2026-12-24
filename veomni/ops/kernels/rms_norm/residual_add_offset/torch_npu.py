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

"""Fused residual-add + offset RMSNorm torch_npu adapter (scale is 1 + weight)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_fallback_residual_add
from . import eager as _eager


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
    """NPU fused residual-add + offset RMSNorm. The affine scale is ``1 + weight``.

    Uses ``torch_npu.npu_add_rms_norm`` when ``x``, ``residual``, and
    ``scale = 1.0 + weight`` share shape/dtype on NPU. When ``scale`` has a
    different dtype (e.g., caller-cast fp32 weight with bf16 activations),
    falls back to ``residual + x`` followed by ``torch_npu.npu_rms_norm`` to
    match ``offset/torch_npu``. Empty or non-NPU activations fall back to eager.
    """
    if x.numel() == 0 or residual.numel() == 0 or x.device.type != "npu" or residual.device != x.device:
        return _eager_fallback(x, residual, weight, eps)

    import torch_npu

    scale = (1.0 + weight).contiguous()
    if x.shape == residual.shape and x.dtype == residual.dtype and x.dtype == scale.dtype:
        output, rstd, s = torch_npu.npu_add_rms_norm(residual.contiguous(), x.contiguous(), scale, eps)
    else:
        s = residual + x
        output, rstd = torch_npu.npu_rms_norm(s, scale, eps)

    meta = _Meta(
        empty=False,
        eps=eps,
        x_shape=tuple(x.shape),
        residual_shape=tuple(residual.shape),
        x_dtype=x.dtype,
        residual_dtype=residual.dtype,
        use_eager=False,
    )
    return (output, s), SavedState((s, weight, rstd), meta)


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

    s, weight, rstd = saved.tensors
    grad_output, grad_s_out = grad_outputs
    if grad_output is None:
        grad_s = torch.zeros_like(s) if grad_s_out is None else grad_s_out
        grad_weight = torch.zeros_like(weight)
    else:
        import torch_npu

        scale = (1.0 + weight).contiguous()
        grad_s, grad_weight = torch_npu.npu_rms_norm_backward(grad_output.contiguous(), s, scale, rstd)
        if grad_s_out is not None:
            grad_s = grad_s + grad_s_out

    grad_x = grad_s.sum_to_size(meta.x_shape).to(meta.x_dtype)
    grad_residual = grad_s.sum_to_size(meta.residual_shape).to(meta.residual_dtype)
    return grad_x, grad_residual, grad_weight


forward, backward = apply_group_size_fallback_residual_add(forward, backward, _eager.forward, _eager.backward)
