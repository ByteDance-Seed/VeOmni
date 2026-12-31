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

from .....utils import logging
from ....registry import SavedState
from ..group import apply_group_size_fallback_weighted
from . import eager as _eager


logger = logging.get_logger(__name__)
_FUSED_X_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))


@dataclass(frozen=True)
class _Meta:
    """Whether the eager path ran, plus ``eps`` for that fallback."""

    empty: bool
    eps: float
    use_eager: bool = False


def _eager_fallback(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, SavedState]:
    """Run the eager pair and keep its saved tensors for backward."""
    output, saved = _eager.forward(x, weight, eps=eps)
    eager_meta = saved.metadata
    assert isinstance(eager_meta, _eager._Meta)
    return output, SavedState(saved.tensors, _Meta(eager_meta.empty, eps, use_eager=True))


def forward(x: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """NPU fused affine RMSNorm (offset 0) with an fp32 affine scale.

    The kernel's fp32-affine path accepts fp16/bf16/fp32 activations with an
    fp32 gamma; casting ``weight`` to fp32 selects that row and matches the eager
    contract (``x.float()`` normalized, multiplied by ``weight.float()``, cast
    back), including the FSDP2 mixed-precision pair ``x=fp32, weight=bf16`` that
    used to raise ``161002``. Empty inputs, non-NPU tensors, and unsupported
    activation dtypes fall back to the eager pair. Otherwise saves
    ``(x, weight, weight_compute, rstd)``.
    """
    if x.numel() == 0 or x.device.type != "npu" or x.dtype not in _FUSED_X_DTYPES:
        if x.numel() and x.device.type == "npu":
            logger.warning_once(f"rms_norm/deepseek_v4 torch_npu falls back to eager for x dtype {x.dtype}")
        return _eager_fallback(x, weight, eps)

    import torch_npu

    x_compute = x if x.is_contiguous() else x.contiguous()
    weight_compute = weight.float().contiguous()
    output, rstd = torch_npu.npu_rms_norm(x_compute, weight_compute, eps)
    return output, SavedState((x_compute, weight, weight_compute, rstd), _Meta(False, eps))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
    """Return ``(grad_x, grad_weight)`` with the same fp32 affine scale."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, weight, *optional = saved.tensors
    if meta.use_eager:
        return _eager.backward(grad_output, SavedState(saved.tensors, _eager._Meta(meta.empty, meta.eps)))

    import torch_npu

    weight_compute, rstd = optional
    grad_x, grad_weight = torch_npu.npu_rms_norm_backward(grad_output.contiguous(), x, weight_compute, rstd)
    return grad_x.to(dtype=x.dtype), grad_weight.to(dtype=weight.dtype)


forward, backward = apply_group_size_fallback_weighted(forward, backward, _eager.forward, _eager.backward)
