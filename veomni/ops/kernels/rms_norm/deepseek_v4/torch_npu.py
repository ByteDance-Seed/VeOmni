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

"""DeepSeek-V4 RMSNorm torch_npu adapter."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_fallback_weighted
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Eager-fallback state and the dtype the fused kernel ran in."""

    empty: bool
    eps: float
    use_eager: bool = False
    work_dtype: torch.dtype | None = None


def _eager_fallback(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, SavedState]:
    """Run the eager pair and keep its saved tensors for backward."""
    output, saved = _eager.forward(x, weight, eps=eps)
    eager_meta = saved.metadata
    assert isinstance(eager_meta, _eager._Meta)
    return output, SavedState(saved.tensors, _Meta(eager_meta.empty, eps, use_eager=True))


def _work_dtype(x: Tensor, weight: Tensor) -> torch.dtype:
    """Return a dtype ``aclnnRmsNorm`` accepts without changing eager math.

    Same-dtype inputs keep their native fused path. Mixed inputs run in fp32,
    matching the eager row's ``x.float()`` and ``weight.float()`` contract;
    casting fp32 weights down to an activation dtype would lose that contract.
    """
    if x.dtype == weight.dtype:
        return x.dtype
    return torch.float32


def forward(x: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """NPU fused affine RMSNorm (offset 0).

    Empty ``x``, and tensors that are not on NPU, fall back to the eager
    pair. Mixed ``x``/``weight`` dtypes run in fp32, matching the eager
    row's fp32 affine contract; the output is cast back to ``x.dtype``.
    The row is chosen from the host, so a CPU activation on an NPU machine
    must not enter ``npu_rms_norm``. Otherwise saves ``(x, weight, rstd)``.
    """
    if x.numel() == 0 or x.device.type != "npu":
        return _eager_fallback(x, weight, eps)

    import torch_npu

    work_dtype = _work_dtype(x, weight)
    x_work = x if x.dtype == work_dtype else x.to(work_dtype)
    weight_work = weight if weight.dtype == work_dtype else weight.to(work_dtype)
    output, rstd = torch_npu.npu_rms_norm(x_work, weight_work, eps)
    return output.to(x.dtype), SavedState((x, weight, rstd), _Meta(False, eps, work_dtype=work_dtype))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
    """Return ``(grad_x, grad_weight)`` in the original input dtypes."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, weight, *optional_rstd = saved.tensors
    if meta.use_eager:
        return _eager.backward(grad_output, SavedState(saved.tensors, _eager._Meta(meta.empty, meta.eps)))

    import torch_npu

    assert meta.work_dtype is not None
    x_work = x if x.dtype == meta.work_dtype else x.to(meta.work_dtype)
    weight_work = weight if weight.dtype == meta.work_dtype else weight.to(meta.work_dtype)
    grad_work = grad_output if grad_output.dtype == meta.work_dtype else grad_output.to(meta.work_dtype)
    (rstd,) = optional_rstd
    grad_x, grad_weight = torch_npu.npu_rms_norm_backward(
        grad_work.contiguous(),
        x_work,
        weight_work,
        rstd,
    )
    return grad_x.to(x.dtype), grad_weight.to(weight.dtype)


forward, backward = apply_group_size_fallback_weighted(forward, backward, _eager.forward, _eager.backward)
