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

"""unweighted RMSNorm torch_npu adapter."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_unweighted
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Whether the eager fallback ran, plus ``eps`` for backward."""

    empty: bool
    eps: float
    use_eager: bool = False


@lru_cache(maxsize=16)
def _unit_weight(dim: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Cache a constant unit affine weight for ``torch_npu.npu_rms_norm``."""
    with torch.inference_mode(False):
        return torch.ones(dim, dtype=dtype, device=device)


def _eager_fallback(x: Tensor, eps: float) -> tuple[Tensor, SavedState]:
    """Run the eager pair and keep its saved tensors for backward."""
    output, saved = _eager.forward(x, eps=eps)
    eager_meta = saved.metadata
    assert isinstance(eager_meta, _eager._Meta)
    return output, SavedState(saved.tensors, _Meta(eager_meta.empty, eps, use_eager=True))


def forward(x: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """NPU fused unweighted RMSNorm via ``torch_npu.npu_rms_norm`` with unit weight."""
    if x.numel() == 0 or x.device.type != "npu":
        return _eager_fallback(x, eps)

    import torch_npu

    weight = _unit_weight(x.shape[-1], x.dtype, x.device)
    output, rstd = torch_npu.npu_rms_norm(x, weight, eps)
    return output, SavedState((x, weight, rstd), _Meta(False, eps))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor]:
    """Return ``(grad_x,)`` via ``torch_npu.npu_rms_norm_backward``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if meta.use_eager:
        return _eager.backward(grad_output, SavedState(saved.tensors, _eager._Meta(meta.empty, meta.eps)))

    import torch_npu

    x, weight, rstd = saved.tensors
    grad_x, _ = torch_npu.npu_rms_norm_backward(grad_output.contiguous(), x, weight, rstd)
    return (grad_x,)


forward, backward = apply_group_size_unweighted(forward, backward)
