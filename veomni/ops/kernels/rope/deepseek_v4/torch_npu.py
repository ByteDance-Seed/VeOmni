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

"""deepseek_v4 RoPE Ascend CANN adapter (``inplace_partial_rotary_mul``)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Metadata preserved for the NPU partial-RoPE backward."""

    use_eager: bool
    unsqueeze_dim: int
    partial_slice: tuple[int, int]
    eager_meta: _eager._Meta | None = None


def _needs_eager(x: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int) -> bool:
    """Fallback criteria: empty tensors, non-NPU, non-4D, trainable tables, or unsupported layout."""
    if x.numel() == 0 or x.device.type != "npu" or x.ndim != 4:
        return True
    if cos.requires_grad or sin.requires_grad:
        return True
    if unsqueeze_dim not in (1, 2):
        return True
    rope_dim = cos.shape[-1] * 2
    return rope_dim == 0 or rope_dim > x.shape[-1]


def _prepare_tables(cos: Tensor, sin: Tensor, batch: int, seq_len: int) -> tuple[Tensor, Tensor]:
    """Build FP32 interleaved ``[B, S, 1, rope_dim]`` cos/sin tables for CANN."""
    r1 = cos.float().repeat_interleave(2, dim=-1)
    r2 = sin.float().repeat_interleave(2, dim=-1)
    if r1.ndim == 2:
        r1 = r1.unsqueeze(0)
        r2 = r2.unsqueeze(0)
    if r1.ndim == 3:
        r1 = r1.unsqueeze(2)
        r2 = r2.unsqueeze(2)
    if r1.shape[0] == 1 and batch > 1:
        r1 = r1.expand(batch, -1, -1, -1)
        r2 = r2.expand(batch, -1, -1, -1)
    return r1.contiguous(), r2.contiguous()


def forward(x: Tensor, cos: Tensor, sin: Tensor, *, unsqueeze_dim: int = 1) -> tuple[Tensor, SavedState]:
    """Rotate the trailing interleaved slice of ``x`` using CANN ``inplace_partial_rotary_mul``.

    Supports ``[B, H, S, D]`` (``unsqueeze_dim=1``) and ``[B, S, H, D]``
    (``unsqueeze_dim=2``) layouts on Ascend NPU. Uses FP32 cos/sin tables to
    match the eager reference bit-for-bit on both forward and backward.
    """
    if _needs_eager(x, cos, sin, unsqueeze_dim):
        out, saved = _eager.forward(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
        return out, SavedState(saved.tensors, _Meta(True, unsqueeze_dim, (0, 0), saved.metadata))

    import cann_ops_transformer  # noqa: F401 — registers torch.ops.cann_ops_transformer

    rope_dim = cos.shape[-1] * 2
    head_dim = x.shape[-1]
    partial_slice = (head_dim - rope_dim, head_dim)

    x_bsnd = (
        x.transpose(1, 2).clone(memory_format=torch.contiguous_format)
        if unsqueeze_dim == 1
        else x.clone(memory_format=torch.contiguous_format)
    )
    batch, seq_len = x_bsnd.shape[:2]
    r1, r2 = _prepare_tables(cos, sin, batch, seq_len)

    torch.ops.cann_ops_transformer.inplace_partial_rotary_mul(
        x_bsnd,
        r1,
        r2,
        rotary_mode="interleave",
        partial_slice=list(partial_slice),
    )
    out = x_bsnd.transpose(1, 2) if unsqueeze_dim == 1 else x_bsnd
    return out, SavedState((r1, r2), _Meta(False, unsqueeze_dim, partial_slice))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Compute ``grad_x`` via CANN ``inplace_partial_rotary_mul_backward``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if meta.use_eager:
        return _eager.backward(grad_output, SavedState(saved.tensors, meta.eager_meta))

    import cann_ops_transformer  # noqa: F401

    r1, r2 = saved.tensors
    gx_bsnd = (
        grad_output.transpose(1, 2).clone(memory_format=torch.contiguous_format)
        if meta.unsqueeze_dim == 1
        else grad_output.clone(memory_format=torch.contiguous_format)
    )
    torch.ops.cann_ops_transformer.inplace_partial_rotary_mul_backward(
        gx_bsnd,
        r1,
        r2,
        rotary_mode="interleave",
        partial_slice=list(meta.partial_slice),
    )
    grad_x = gx_bsnd.transpose(1, 2) if meta.unsqueeze_dim == 1 else gx_bsnd
    return grad_x, None, None
