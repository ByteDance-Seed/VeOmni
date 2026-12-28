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

"""Optional last-dim grouping for RMSNorm variants.

Each kernel module rebinds its exported ``forward`` / ``backward`` through
these helpers so callers always see a ``group_size`` keyword. ``None``
forwards to the raw pair unchanged, including ``SavedState``.

Eager pairs reshape the last dim and keep the original math. Fused pairs
that require a 1D weight delegate grouped calls to the eager pair.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ...registry import SavedState


@dataclass(frozen=True)
class GroupedState:
    """Outer metadata when ``group_size`` reshaped the last dim."""

    x_shape: tuple[int, ...]
    weight_shape: tuple[int, ...] | None
    inner: Any


@dataclass(frozen=True)
class GroupedResidualAddState:
    """Outer metadata when ``group_size`` reshaped residual-add RMSNorm inputs."""

    x_shape: tuple[int, ...]
    residual_shape: tuple[int, ...]
    weight_shape: tuple[int, ...]
    sum_shape: tuple[int, ...]
    grouped_shape: tuple[int, ...]
    x_dtype: torch.dtype
    residual_dtype: torch.dtype
    inner: Any


def group_last_dim(tensor: Tensor, group_size: int) -> Tensor:
    """Tile ``tensor``'s last dim into ``(..., n_groups, group_size)``."""
    last = tensor.shape[-1]
    if last % group_size != 0:
        raise ValueError(f"last dim ({last}) must be divisible by group_size ({group_size})")
    return tensor.reshape(*tensor.shape[:-1], last // group_size, group_size)


def apply_group_size_weighted(
    raw_forward: Callable[..., tuple[Tensor, SavedState]],
    raw_backward: Callable[..., tuple[Tensor, Tensor]],
) -> tuple[Callable[..., tuple[Tensor, SavedState]], Callable[..., tuple[Tensor, Tensor]]]:
    """Add optional ``group_size`` around a weighted RMSNorm pair.

    ``group_size is None`` calls the raw pair unchanged, including SavedState.
    """

    def forward(x: Tensor, weight: Tensor, *, eps: float, group_size: int | None = None) -> tuple[Tensor, SavedState]:
        if group_size is None:
            return raw_forward(x, weight, eps=eps)
        output, saved = raw_forward(group_last_dim(x, group_size), group_last_dim(weight, group_size), eps=eps)
        return output.reshape(x.shape), SavedState(
            saved.tensors, GroupedState(tuple(x.shape), tuple(weight.shape), saved.metadata)
        )

    def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
        meta = saved.metadata
        if not isinstance(meta, GroupedState):
            return raw_backward(grad_output, saved)
        grad_x, grad_weight = raw_backward(
            grad_output.reshape(saved.tensors[0].shape), SavedState(saved.tensors, meta.inner)
        )
        return grad_x.reshape(meta.x_shape), grad_weight.reshape(meta.weight_shape)

    return forward, backward


def apply_group_size_fallback_weighted(
    raw_forward: Callable[..., tuple[Tensor, SavedState]],
    raw_backward: Callable[..., tuple[Tensor, Tensor]],
    fallback_forward: Callable[..., tuple[Tensor, SavedState]],
    fallback_backward: Callable[..., tuple[Tensor, Tensor]],
) -> tuple[Callable[..., tuple[Tensor, SavedState]], Callable[..., tuple[Tensor, Tensor]]]:
    """Expose ``group_size`` on a fused pair that cannot reshape its weight.

    ``group_size is None`` keeps the fused pair. Otherwise the already
    group-aware eager pair runs.
    """

    def forward(x: Tensor, weight: Tensor, *, eps: float, group_size: int | None = None) -> tuple[Tensor, SavedState]:
        if group_size is None:
            return raw_forward(x, weight, eps=eps)
        return fallback_forward(x, weight, eps=eps, group_size=group_size)

    def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor]:
        if isinstance(saved.metadata, GroupedState):
            return fallback_backward(grad_output, saved)
        return raw_backward(grad_output, saved)

    return forward, backward


def apply_group_size_unweighted(
    raw_forward: Callable[..., tuple[Tensor, SavedState]],
    raw_backward: Callable[..., tuple[Tensor]],
) -> tuple[Callable[..., tuple[Tensor, SavedState]], Callable[..., tuple[Tensor]]]:
    """Add optional ``group_size`` around an unweighted RMSNorm pair."""

    def forward(x: Tensor, *, eps: float, group_size: int | None = None) -> tuple[Tensor, SavedState]:
        if group_size is None:
            return raw_forward(x, eps=eps)
        output, saved = raw_forward(group_last_dim(x, group_size), eps=eps)
        return output.reshape(x.shape), SavedState(saved.tensors, GroupedState(tuple(x.shape), None, saved.metadata))

    def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor]:
        meta = saved.metadata
        if not isinstance(meta, GroupedState):
            return raw_backward(grad_output, saved)
        (grad_x,) = raw_backward(grad_output.reshape(saved.tensors[0].shape), SavedState(saved.tensors, meta.inner))
        return (grad_x.reshape(meta.x_shape),)

    return forward, backward


def apply_group_size_residual_add(
    raw_forward: Callable[..., tuple[tuple[Tensor, Tensor], SavedState]],
    raw_backward: Callable[..., tuple[Tensor, Tensor, Tensor]],
) -> tuple[
    Callable[..., tuple[tuple[Tensor, Tensor], SavedState]],
    Callable[..., tuple[Tensor, Tensor, Tensor]],
]:
    """Add optional ``group_size`` around a residual-add RMSNorm pair.

    ``group_size is None`` calls the raw pair unchanged, including SavedState.
    """

    def forward(
        x: Tensor,
        residual: Tensor,
        weight: Tensor,
        *,
        eps: float,
        group_size: int | None = None,
    ) -> tuple[tuple[Tensor, Tensor], SavedState]:
        if group_size is None:
            return raw_forward(x, residual, weight, eps=eps)
        sum_dtype = torch.result_type(x, residual)
        x_b, residual_b = torch.broadcast_tensors(x.to(sum_dtype), residual.to(sum_dtype))
        sum_shape = tuple(x_b.shape)
        x_g = group_last_dim(x_b, group_size)
        r_g = group_last_dim(residual_b, group_size)
        w_g = group_last_dim(weight, group_size)
        (output, s), saved = raw_forward(x_g, r_g, w_g, eps=eps)
        meta = GroupedResidualAddState(
            x_shape=tuple(x.shape),
            residual_shape=tuple(residual.shape),
            weight_shape=tuple(weight.shape),
            sum_shape=sum_shape,
            grouped_shape=tuple(x_g.shape),
            x_dtype=x.dtype,
            residual_dtype=residual.dtype,
            inner=saved.metadata,
        )
        return (output.reshape(sum_shape), s.reshape(sum_shape)), SavedState(saved.tensors, meta)

    def backward(
        grad_outputs: tuple[Tensor | None, Tensor | None], saved: SavedState
    ) -> tuple[Tensor, Tensor, Tensor]:
        meta = saved.metadata
        if not isinstance(meta, GroupedResidualAddState):
            return raw_backward(grad_outputs, saved)
        grad_output, grad_s_out = grad_outputs
        g_out = None if grad_output is None else grad_output.reshape(meta.grouped_shape)
        g_s = None if grad_s_out is None else grad_s_out.reshape(meta.grouped_shape)
        grad_x, grad_residual, grad_weight = raw_backward((g_out, g_s), SavedState(saved.tensors, meta.inner))
        return (
            grad_x.reshape(meta.sum_shape).sum_to_size(meta.x_shape).to(meta.x_dtype),
            grad_residual.reshape(meta.sum_shape).sum_to_size(meta.residual_shape).to(meta.residual_dtype),
            grad_weight.reshape(meta.weight_shape),
        )

    return forward, backward


def apply_group_size_fallback_residual_add(
    raw_forward: Callable[..., tuple[tuple[Tensor, Tensor], SavedState]],
    raw_backward: Callable[..., tuple[Tensor, Tensor, Tensor]],
    fallback_forward: Callable[..., tuple[tuple[Tensor, Tensor], SavedState]],
    fallback_backward: Callable[..., tuple[Tensor, Tensor, Tensor]],
) -> tuple[
    Callable[..., tuple[tuple[Tensor, Tensor], SavedState]],
    Callable[..., tuple[Tensor, Tensor, Tensor]],
]:
    """Expose ``group_size`` on a fused residual-add pair by delegating to eager."""

    def forward(
        x: Tensor,
        residual: Tensor,
        weight: Tensor,
        *,
        eps: float,
        group_size: int | None = None,
    ) -> tuple[tuple[Tensor, Tensor], SavedState]:
        if group_size is None:
            return raw_forward(x, residual, weight, eps=eps)
        return fallback_forward(x, residual, weight, eps=eps, group_size=group_size)

    def backward(
        grad_outputs: tuple[Tensor | None, Tensor | None], saved: SavedState
    ) -> tuple[Tensor, Tensor, Tensor]:
        if isinstance(saved.metadata, GroupedResidualAddState):
            return fallback_backward(grad_outputs, saved)
        return raw_backward(grad_outputs, saved)

    return forward, backward
