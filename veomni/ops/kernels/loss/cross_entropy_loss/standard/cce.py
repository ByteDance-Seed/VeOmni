# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""VeOmni raw pair for vocabulary-tiled BF16 cross entropy on Ascend."""

from __future__ import annotations

import torch
from torch import Tensor

from .....registry import SavedState
from .eager import _needs_input_grad


def forward(
    hidden: Tensor,
    labels: Tensor,
    weight: Tensor,
    *,
    ignore_index: int = -100,
    num_items_in_batch: int | Tensor | None = None,
    grad_enabled: bool | None = None,
) -> tuple[Tensor, SavedState]:
    """Project only supervised rows and stream the vocabulary in 8192-column tiles."""
    from . import _cce_npu

    if weight.numel() == 0:
        raise RuntimeError("cce requires a nonempty ``weight`` (fused-linear path)")
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("Ascend CCE requires BF16 hidden states and weights")
    if weight.ndim != 2 or hidden.shape[-1] != weight.shape[1]:
        raise ValueError("Ascend CCE expects hidden states and a [vocab, hidden] weight")
    x = hidden.reshape(-1, hidden.shape[-1])
    target = labels.flatten()
    if target.dtype != torch.long or target.numel() != x.shape[0]:
        raise ValueError("Ascend CCE expects one int64 label per token")
    keep = target != ignore_index
    has_invalid = (keep & ((target < 0) | (target >= weight.shape[0]))).any()
    # An invalid batch selects no rows. Inspect the device flag only on the empty path.
    valid = torch.nonzero(keep & ~has_invalid).flatten()
    if valid.numel() == 0 and bool(has_invalid):
        raise IndexError("Target out of bounds for the vocabulary")
    target = target.index_select(0, valid)
    rows = x.index_select(0, valid)
    denom = target.numel() if num_items_in_batch is None else num_items_in_batch
    denom = torch.as_tensor(denom, device=x.device, dtype=torch.float32).reshape(())
    denom = torch.where(denom == 0, 1.0, denom)
    if target.numel():
        loss, lse = _cce_npu.forward(rows, weight, target, 8192, ignore_index)
    else:
        loss = x.new_zeros((), dtype=torch.float32)
        lse = x.new_empty((0,), dtype=torch.float32)
    enabled = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    metadata = (hidden.shape, ignore_index, _needs_input_grad(hidden, enabled), _needs_input_grad(weight, enabled))
    return loss / denom, SavedState((rows, weight, target, lse, valid, denom), metadata)


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, None, Tensor | None]:
    """Scatter compact row gradients and apply the original scalar loss reduction."""
    from . import _cce_npu

    rows, weight, target, lse, valid, denom = saved.tensors
    shape, ignore_index, dx_needed, dw_needed = saved.metadata
    dx = rows.new_zeros(shape) if dx_needed else None
    if not target.numel():
        return dx, None, torch.zeros_like(weight) if dw_needed else None
    factor = grad_output / denom
    dh, dw = _cce_npu.backward(
        rows, weight, target, lse, 8192, ignore_index, factor=factor, dx_needed=dx_needed, dw_needed=dw_needed
    )
    if dx is not None:
        dx.view(-1, shape[-1]).index_copy_(0, valid, dh)
    return dx, None, dw.mul_(factor) if dw_needed else None
