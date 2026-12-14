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

"""Per-token weighted cross-entropy chunked fused linear + CE implementation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .....registry import SavedState
from ..standard.eager import _grad_and_value, _needs_input_grad
from .eager import _Meta, flatten_weighted_tokens, weighted_cross_entropy_from_logits


def _weighted_ce_chunk_func(
    hidden_chunk: Tensor,
    weight: Tensor,
    label_chunk: Tensor,
    weight_chunk: Tensor,
    ignore_index: int,
    softcapping: float | None,
    num_samples: int | Tensor | None,
) -> Tensor:
    """Project one flattened token chunk with ``F.linear`` and compute weighted CE."""
    logits = F.linear(hidden_chunk, weight)
    return weighted_cross_entropy_from_logits(
        logits,
        label_chunk,
        weight_chunk,
        ignore_index=ignore_index,
        softcapping=softcapping,
        num_samples=num_samples,
    )


def forward(
    hidden: Tensor,
    labels: Tensor,
    weight: Tensor,
    loss_weight: Tensor,
    *,
    ignore_index: int = -100,
    softcapping: float | None = None,
    num_samples: int | Tensor | None = None,
    chunk_size: int = 1024,
    grad_enabled: bool | None = None,
) -> tuple[Tensor, SavedState]:
    """Chunked fused linear + per-token weighted CE. ``weight`` must be present.

    Flattens leading token axes, splits into slices of ``chunk_size`` tokens,
    runs ``torch.func.grad_and_value`` (suspending outer saved-tensor hooks for
    sync activation offload compatibility) on ``F.linear`` plus optional
    ``softcapping`` and weighted CE, and accumulates loss and parameter
    gradients without materializing full ``[T, V]`` logits.
    """
    if weight.numel() == 0:
        raise RuntimeError("chunk_loss requires a nonempty ``weight`` (fused-linear path)")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    compute_grads = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    hidden_needs_grad = _needs_input_grad(hidden, compute_grads)
    weight_needs_grad = _needs_input_grad(weight, compute_grads)

    hidden_flat, labels_flat, weight_flat = flatten_weighted_tokens(hidden, labels, loss_weight)
    if hidden_flat.numel() == 0 or labels_flat.numel() == 0:
        loss = (
            hidden_flat.float().sum() * 0.0
            if hidden_flat.numel()
            else torch.zeros((), device=hidden.device, dtype=torch.float32)
        )
        return loss, SavedState(
            (
                torch.zeros_like(hidden) if hidden_needs_grad else hidden.new_empty(0),
                torch.zeros_like(weight) if weight_needs_grad else weight.new_empty(0),
            ),
            _Meta(True, hidden_needs_grad, weight_needs_grad),
        )

    hidden_chunks = hidden_flat.split(chunk_size, dim=0)
    label_chunks = labels_flat.split(chunk_size, dim=0)
    weight_chunks = weight_flat.split(chunk_size, dim=0)

    accumulated_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    if not (hidden_needs_grad or weight_needs_grad):
        for hidden_chunk, label_chunk, weight_chunk in zip(hidden_chunks, label_chunks, weight_chunks, strict=True):
            accumulated_loss = accumulated_loss + _weighted_ce_chunk_func(
                hidden_chunk, weight, label_chunk, weight_chunk, ignore_index, softcapping, num_samples
            )
        return accumulated_loss, SavedState(
            (hidden.new_empty(0), weight.new_empty(0)),
            _Meta(True, False, False),
        )

    argnums = tuple(idx for idx, flag in ((0, hidden_needs_grad), (1, weight_needs_grad)) if flag)
    grad_hidden_flat = torch.empty_like(hidden_flat) if hidden_needs_grad else None
    grad_weight_dtype = torch.float32 if weight.dtype in (torch.float16, torch.bfloat16) else weight.dtype
    grad_weight = (
        torch.zeros(weight.shape, dtype=grad_weight_dtype, device=weight.device) if weight_needs_grad else None
    )
    grad_hidden_chunks = (
        grad_hidden_flat.split(chunk_size, dim=0) if grad_hidden_flat is not None else (None,) * len(hidden_chunks)
    )

    for hidden_chunk, label_chunk, weight_chunk, grad_hidden_chunk in zip(
        hidden_chunks, label_chunks, weight_chunks, grad_hidden_chunks, strict=True
    ):
        grads, chunk_loss = _grad_and_value(
            _weighted_ce_chunk_func,
            argnums,
            hidden_chunk,
            weight,
            label_chunk,
            weight_chunk,
            ignore_index,
            softcapping,
            num_samples,
        )
        accumulated_loss = accumulated_loss + chunk_loss
        grad_iter = iter(grads)
        if hidden_needs_grad and grad_hidden_chunk is not None:
            grad_hidden_chunk.copy_(next(grad_iter))
        if weight_needs_grad and grad_weight is not None:
            grad_weight.add_(next(grad_iter))

    grad_hidden = grad_hidden_flat.view_as(hidden) if grad_hidden_flat is not None else hidden.new_empty(0)
    return accumulated_loss, SavedState(
        (
            grad_hidden,
            grad_weight.to(weight.dtype) if grad_weight is not None else weight.new_empty(0),
        ),
        _Meta(True, hidden_needs_grad, weight_needs_grad),
    )


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, None, Tensor | None, None]:
    """Return ``(grad_hidden, None, grad_weight, None)``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    grad_hidden, grad_weight = saved.tensors
    return (
        grad_hidden * grad_output if meta.hidden_needs_grad else None,
        None,
        grad_weight * grad_output if meta.weight_needs_grad else None,
        None,
    )
