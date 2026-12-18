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

"""DeepSeek-V4 RMSNorm Liger adapter (offset 0, gemma casting)."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_fallback_weighted
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Empty flag plus the Liger launch knobs needed by ``rms_norm_backward``."""

    empty: bool
    casting_mode: int
    block_size: int
    num_warps: int
    eps: float


def forward(x: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """Liger fused RMSNorm with an fp32 affine multiply and offset 0."""
    if x.numel() == 0:
        output, saved = _eager.forward(x, weight, eps=eps)
        return output, SavedState(saved.tensors, _Meta(True, 0, 0, 0, eps))

    from liger_kernel.ops.rms_norm import rms_norm_forward

    output, saved_x, rstd, block_size, num_warps, casting_mode = rms_norm_forward(
        x.contiguous(),
        weight.contiguous(),
        eps,
        0.0,
        "gemma",
        None,
    )
    return output, SavedState(
        (saved_x, weight.contiguous(), rstd),
        _Meta(False, casting_mode, block_size, num_warps, eps),
    )


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
    """Return ``(grad_x, grad_weight)``. Empty inputs reuse eager backward."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, weight, *optional_rstd = saved.tensors
    if meta.empty:
        return _eager.backward(grad_output, SavedState((x, weight), _eager._Meta(True, meta.eps)))

    from liger_kernel.ops.rms_norm import rms_norm_backward

    (rstd,) = optional_rstd
    return rms_norm_backward(
        grad_output.contiguous(),
        x,
        weight,
        rstd,
        0.0,
        meta.casting_mode,
        meta.block_size,
        meta.num_warps,
        False,
        None,
    )


_grouped_forward, backward = apply_group_size_fallback_weighted(forward, backward, _eager.forward, _eager.backward)


def forward(
    x: Tensor,
    weight: Tensor,
    *,
    eps: float,
    group_size: int | None = None,
    fuse_fp8_quant: bool = False,
) -> tuple[Tensor, SavedState]:
    """Liger DeepSeek-V4 RMSNorm; ignores the ``fuse_fp8_quant`` inference hint."""
    del fuse_fp8_quant
    return _grouped_forward(x, weight, eps=eps, group_size=group_size)
