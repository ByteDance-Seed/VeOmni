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

"""Per-token weighted cross-entropy eager math (no label shift)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .....registry import SavedState
from ..standard.eager import _grad_and_value, _needs_input_grad, flatten_tokens


@dataclass(frozen=True)
class _Meta:
    """Whether ``weight`` was a real projection matrix, and which grads to keep."""

    has_weight: bool
    hidden_needs_grad: bool = True
    weight_needs_grad: bool = True


def flatten_weighted_tokens(hidden: Tensor, labels: Tensor, loss_weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Flatten leading dims to ``[tokens, dim]``, ``[tokens]``, ``[tokens]``."""
    hidden_flat, labels_flat = flatten_tokens(hidden, labels)
    weight_flat = loss_weight.reshape(-1)
    if weight_flat.shape[0] != labels_flat.shape[0]:
        raise ValueError(f"loss_weight count {weight_flat.shape[0]} != labels {labels_flat.shape[0]}")
    return hidden_flat, labels_flat, weight_flat


def weighted_cross_entropy_from_logits(
    logits: Tensor,
    labels: Tensor,
    loss_weight: Tensor,
    *,
    ignore_index: int,
    softcapping: float | None,
    num_samples: int | Tensor | None,
) -> Tensor:
    """Compute per-token weighted CE over non-ignored positions without shifting.

    Every position where ``labels != ignore_index`` contributes
    ``loss_weight[i] * CE(logits[i], labels[i])``; ignored positions contribute
    zero and carry zero gradient without a host-device sync. When
    ``num_samples`` is provided, divides the weighted sum by
    ``max(num_samples, 1)``; otherwise returns the weighted sum.
    """
    logits_f = logits.float()
    if labels.numel() == 0:
        return logits_f.sum() * 0.0
    if softcapping is not None:
        logits_f = torch.tanh(logits_f / softcapping) * softcapping
    labels_dev = labels.to(device=logits_f.device)
    weights_f = loss_weight.to(dtype=torch.float32, device=logits_f.device).masked_fill(
        labels_dev == ignore_index, 0.0
    )
    per_token = F.cross_entropy(logits_f, labels_dev, ignore_index=ignore_index, reduction="none")
    loss = (per_token * weights_f).sum()
    if num_samples is not None:
        if isinstance(num_samples, Tensor):
            denominator = num_samples.to(dtype=loss.dtype, device=loss.device)
            denominator = torch.where(denominator <= 0, torch.ones_like(denominator), denominator)
        else:
            denominator = 1 if num_samples <= 0 else num_samples
        return loss / denominator
    return loss


def _loss_hidden_weight(
    hidden: Tensor,
    weight: Tensor,
    labels: Tensor,
    loss_weight: Tensor,
    ignore_index: int,
    softcapping: float | None,
    num_samples: int | Tensor | None,
) -> Tensor:
    """Project ``hidden`` with ``F.linear`` then apply weighted cross-entropy."""
    hidden_flat, labels_flat, weight_flat = flatten_weighted_tokens(hidden, labels, loss_weight)
    logits = F.linear(hidden_flat, weight)
    return weighted_cross_entropy_from_logits(
        logits,
        labels_flat,
        weight_flat,
        ignore_index=ignore_index,
        softcapping=softcapping,
        num_samples=num_samples,
    )


def _loss_logits(
    hidden: Tensor,
    labels: Tensor,
    loss_weight: Tensor,
    ignore_index: int,
    softcapping: float | None,
    num_samples: int | Tensor | None,
) -> Tensor:
    """Weighted token CE when ``hidden`` is already logits."""
    hidden_flat, labels_flat, weight_flat = flatten_weighted_tokens(hidden, labels, loss_weight)
    return weighted_cross_entropy_from_logits(
        hidden_flat,
        labels_flat,
        weight_flat,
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
    grad_enabled: bool | None = None,
) -> tuple[Tensor, SavedState]:
    """Per-token weighted CE. Empty ``weight`` means ``hidden`` is already logits.

    ``labels`` and ``loss_weight`` are non-differentiable per-token metadata.
    When ``num_samples`` is ``None`` the op returns the weighted sum; when
    provided it divides by ``max(num_samples, 1)``. Label shift and cross-rank
    reduction stay in the caller.
    """
    has_weight = weight.numel() > 0
    compute_grads = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    hidden_needs_grad = _needs_input_grad(hidden, compute_grads)
    weight_needs_grad = has_weight and _needs_input_grad(weight, compute_grads)

    if hidden.numel() == 0 or labels.numel() == 0:
        loss = (
            hidden.float().sum() * 0.0
            if hidden.numel()
            else torch.zeros((), device=hidden.device, dtype=torch.float32)
        )
        if has_weight:
            return loss, SavedState(
                (
                    torch.zeros_like(hidden) if hidden_needs_grad else hidden.new_empty(0),
                    torch.zeros_like(weight) if weight_needs_grad else weight.new_empty(0),
                ),
                _Meta(True, hidden_needs_grad, weight_needs_grad),
            )
        return loss, SavedState(
            (torch.zeros_like(hidden) if hidden_needs_grad else hidden.new_empty(0),),
            _Meta(False, hidden_needs_grad, False),
        )

    if has_weight:
        argnums = tuple(idx for idx, flag in ((0, hidden_needs_grad), (1, weight_needs_grad)) if flag)
        grad_hidden: Tensor | None = None
        grad_weight: Tensor | None = None
        if argnums:
            grads, loss = _grad_and_value(
                _loss_hidden_weight,
                argnums,
                hidden,
                weight,
                labels,
                loss_weight,
                ignore_index,
                softcapping,
                num_samples,
            )
            grad_iter = iter(grads)
            if hidden_needs_grad:
                grad_hidden = next(grad_iter)
            if weight_needs_grad:
                grad_weight = next(grad_iter)
        else:
            loss = _loss_hidden_weight(hidden, weight, labels, loss_weight, ignore_index, softcapping, num_samples)
        return loss, SavedState(
            (
                grad_hidden if grad_hidden is not None else hidden.new_empty(0),
                grad_weight if grad_weight is not None else weight.new_empty(0),
            ),
            _Meta(True, hidden_needs_grad, weight_needs_grad),
        )

    if hidden_needs_grad:
        (grad_hidden,), loss = _grad_and_value(
            _loss_logits,
            (0,),
            hidden,
            labels,
            loss_weight,
            ignore_index,
            softcapping,
            num_samples,
        )
    else:
        loss = _loss_logits(hidden, labels, loss_weight, ignore_index, softcapping, num_samples)
        grad_hidden = None
    return loss, SavedState(
        (grad_hidden if grad_hidden is not None else hidden.new_empty(0),),
        _Meta(False, hidden_needs_grad, False),
    )


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, None, Tensor | None, None]:
    """Return ``(grad_hidden, None, grad_weight_or_None, None)``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    if meta.has_weight:
        grad_hidden, grad_weight = saved.tensors
        return (
            grad_hidden * grad_output if meta.hidden_needs_grad else None,
            None,
            grad_weight * grad_output if meta.weight_needs_grad else None,
            None,
        )
    (grad_hidden,) = saved.tensors
    return (grad_hidden * grad_output if meta.hidden_needs_grad else None), None, None, None
