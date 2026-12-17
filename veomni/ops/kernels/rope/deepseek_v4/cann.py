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

"""Ascend CANN RoPE for DeepSeek-V4 / V4.1 trailing interleaved slice."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .....utils.device import get_torch_device
from ....registry import SavedState
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Metadata saved between CANN forward and orthogonal backward."""

    unsqueeze_dim: int
    nope_dim: int


def _is_npu_tensor(x: Tensor) -> bool:
    return x.device.type == "npu"


def _ops():
    from cann_ops_transformer import ops

    return ops


def _can_use_cann(x: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int) -> bool:
    if (
        x.numel() == 0
        or x.ndim != 4
        or not _is_npu_tensor(x)
        or x.dtype not in (torch.bfloat16, torch.float16)
        or cos.ndim != 3
        or sin.ndim != 3
        or cos.shape != sin.shape
        or cos.requires_grad
        or sin.requires_grad
    ):
        return False
    norm_dim = unsqueeze_dim % x.ndim
    if norm_dim not in (1, 2):
        return False
    seq_dim = 2 if norm_dim == 1 else 1
    if cos.shape[1] != x.shape[seq_dim]:
        return False
    if cos.shape[0] not in (1, x.shape[0]):
        return False
    rope_dim = cos.shape[-1] * 2
    head_dim = x.shape[-1]
    return 0 < rope_dim <= head_dim <= 1024 and head_dim % 2 == 0


@lru_cache(maxsize=16)
def _is_ascend_950(device_index: int | None) -> bool:
    """Return True on Ascend 950 / A5 devices where CANN RoPE requires BSND tables."""
    try:
        name = get_torch_device().get_device_name(device_index)
    except Exception:
        return False
    return "Ascend910_95" in name or "Ascend950" in name


def _expand_cos_sin(
    cos: Tensor,
    sin: Tensor,
    batch_size: int,
    num_heads: int,
    *,
    expand_heads: bool = False,
) -> tuple[Tensor, Tensor]:
    cos_r = cos.repeat_interleave(2, dim=-1).unsqueeze(2).float()
    sin_r = sin.repeat_interleave(2, dim=-1).unsqueeze(2).float()
    target_heads = num_heads if expand_heads else 1
    if (cos_r.shape[0] == 1 and batch_size > 1) or target_heads > 1:
        cos_r = cos_r.expand(batch_size, -1, target_heads, -1)
        sin_r = sin_r.expand(batch_size, -1, target_heads, -1)
    return cos_r.contiguous(), sin_r.contiguous()


def forward(x: Tensor, cos: Tensor, sin: Tensor, *, unsqueeze_dim: int = 1) -> tuple[Tensor, SavedState]:
    """Rotate the trailing interleaved slice of ``x`` via Ascend CANN ``inplace_partial_rotary_mul``.

    Falls back to ``eager.forward`` for non-NPU inputs, unsupported dtypes/shapes,
    or trainable ``cos`` / ``sin`` tables.
    """
    if not _can_use_cann(x, cos, sin, unsqueeze_dim):
        return _eager.forward(x, cos, sin, unsqueeze_dim=unsqueeze_dim)

    norm_dim = unsqueeze_dim % x.ndim
    rope_dim = cos.shape[-1] * 2
    head_dim = x.shape[-1]
    nope_dim = head_dim - rope_dim

    num_heads = x.shape[1] if norm_dim == 1 else x.shape[2]
    cos_r, sin_r = _expand_cos_sin(
        cos,
        sin,
        x.shape[0],
        num_heads,
        expand_heads=_is_ascend_950(x.device.index),
    )
    # Always clone into a fresh contiguous [B, S, H, D] buffer so caller's ``x`` is never mutated.
    if norm_dim == 1:
        out_bsnd = x.transpose(1, 2).clone(memory_format=torch.contiguous_format)
    else:
        out_bsnd = x.clone(memory_format=torch.contiguous_format)

    _ops().inplace_partial_rotary_mul(
        out_bsnd,
        cos_r,
        sin_r,
        rotary_mode="interleave",
        partial_slice=[nope_dim, head_dim],
    )
    out = out_bsnd.transpose(1, 2) if norm_dim == 1 else out_bsnd
    return out, SavedState((cos_r, sin_r), _Meta(norm_dim, nope_dim))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Apply the exact orthogonal inverse rotation (``sin -> -sin``) via CANN."""
    meta = saved.metadata
    if not isinstance(meta, _Meta):
        return _eager.backward(grad_output, saved)
    cos_r, sin_r = saved.tensors
    head_dim = grad_output.shape[-1]
    neg_sin_r = (-sin_r).contiguous()

    if meta.unsqueeze_dim == 1:
        grad_bsnd = grad_output.transpose(1, 2).clone(memory_format=torch.contiguous_format)
    else:
        grad_bsnd = grad_output.clone(memory_format=torch.contiguous_format)

    _ops().inplace_partial_rotary_mul(
        grad_bsnd,
        cos_r,
        neg_sin_r,
        rotary_mode="interleave",
        partial_slice=[meta.nope_dim, head_dim],
    )
    grad_x = grad_bsnd.transpose(1, 2) if meta.unsqueeze_dim == 1 else grad_bsnd
    return grad_x, None, None
