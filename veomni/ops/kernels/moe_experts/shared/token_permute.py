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

"""Paired MoE token permutation and weighted unpermutation on ``[N, top_k]`` indices.

Unlike the ``routing_map`` path in :mod:`veomni.distributed.moe.moe_utils`,
these kernels operate directly on ``selected_experts`` (``[N, top_k]``) and
``routing_weights`` (``[N, top_k]``) without materializing 3-D one-hot masks or
dense ``[N, num_experts]`` weight tables. Every ``(token, slot)`` entry maps to
one permuted row (so repeated expert slots from hash routing are preserved as
separate rows and summed back during unpermute), matching ``torch.bincount``
per-expert counts and ``torch_npu.npu_moe_token_{permute,unpermute}``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _validate_permute_inputs(tokens: Tensor, indices: Tensor) -> None:
    if tokens.ndim != 2 or indices.ndim != 2:
        raise ValueError(
            f"moe_token_permute expects 2-D tokens [N, H] and indices [N, K], "
            f"got {tuple(tokens.shape)} and {tuple(indices.shape)}."
        )
    if tokens.shape[0] != indices.shape[0]:
        raise ValueError(
            f"moe_token_permute token count mismatch: tokens has {tokens.shape[0]}, indices has {indices.shape[0]}."
        )


def _validate_unpermute_inputs(permuted_tokens: Tensor, row_ids_map: Tensor, probs: Tensor) -> None:
    if permuted_tokens.ndim != 2 or row_ids_map.ndim != 1 or probs.ndim != 2:
        raise ValueError(
            f"moe_token_unpermute expects permuted_tokens [N*K, H], row_ids_map [N*K], and probs [N, K], "
            f"got {tuple(permuted_tokens.shape)}, {tuple(row_ids_map.shape)}, and {tuple(probs.shape)}."
        )
    expected_rows = probs.numel()
    if permuted_tokens.shape[0] != expected_rows or row_ids_map.numel() != expected_rows:
        raise ValueError(
            f"moe_token_unpermute row count mismatch: expected {expected_rows} from probs {tuple(probs.shape)}, "
            f"got permuted_tokens={permuted_tokens.shape[0]} and row_ids_map={row_ids_map.numel()}."
        )


def permute_eager(tokens: Tensor, indices: Tensor) -> tuple[Tensor, Tensor]:
    """Group ``tokens`` rows by ascending expert id and return ``(permuted_tokens, row_ids_map)``.

    ``row_ids_map`` is the inverse permutation of length ``N * top_k`` mapping
    each flattened ``(token, slot)`` entry to its row position in
    ``permuted_tokens``.
    """
    _validate_permute_inputs(tokens, indices)
    num_tokens, top_k = indices.shape
    if num_tokens == 0 or top_k == 0:
        empty_idx = tokens.new_empty((0,), dtype=torch.long)
        return tokens.index_select(0, empty_idx), indices.new_empty((0,), dtype=torch.int32)

    flat_indices = indices.reshape(-1)
    order = torch.argsort(flat_indices, stable=True)
    source_tokens = torch.div(order, top_k, rounding_mode="floor")
    permuted_tokens = tokens.index_select(0, source_tokens)

    row_ids_map = torch.empty(order.numel(), device=order.device, dtype=torch.int32)
    row_ids_map[order] = torch.arange(order.numel(), device=order.device, dtype=torch.int32)
    return permuted_tokens, row_ids_map


def permute_torch_npu(tokens: Tensor, indices: Tensor) -> tuple[Tensor, Tensor]:
    """Permute tokens on Ascend NPU via ``torch_npu.npu_moe_token_permute``."""
    import torch_npu

    _validate_permute_inputs(tokens, indices)
    num_tokens, top_k = indices.shape
    if num_tokens == 0 or top_k == 0:
        empty_idx = tokens.new_empty((0,), dtype=torch.long)
        return tokens.index_select(0, empty_idx), indices.new_empty((0,), dtype=torch.int32)

    return torch_npu.npu_moe_token_permute(tokens, indices.to(torch.int32))


def unpermute_eager(permuted_tokens: Tensor, row_ids_map: Tensor, probs: Tensor) -> Tensor:
    """Invert :func:`permute_eager` and weight-sum each token's ``top_k`` slots in FP32."""
    _validate_unpermute_inputs(permuted_tokens, row_ids_map, probs)
    num_tokens, top_k = probs.shape
    hidden_dim = permuted_tokens.shape[1]
    if num_tokens == 0 or top_k == 0:
        zeros = permuted_tokens.new_zeros((num_tokens, hidden_dim))
        return zeros + permuted_tokens.sum() * 0 + probs.to(permuted_tokens.dtype).sum() * 0

    gathered = permuted_tokens.index_select(0, row_ids_map.to(torch.long)).view(num_tokens, top_k, hidden_dim)
    weighted = gathered * probs.unsqueeze(-1)
    return weighted.float().sum(dim=1).to(permuted_tokens.dtype)


def unpermute_torch_npu(permuted_tokens: Tensor, row_ids_map: Tensor, probs: Tensor) -> Tensor:
    """Invert :func:`permute_torch_npu` on Ascend NPU via ``torch_npu.npu_moe_token_unpermute``."""
    import torch_npu

    _validate_unpermute_inputs(permuted_tokens, row_ids_map, probs)
    num_tokens, top_k = probs.shape
    if num_tokens == 0 or top_k == 0:
        zeros = permuted_tokens.new_zeros((num_tokens, permuted_tokens.shape[1]))
        return zeros + permuted_tokens.sum() * 0 + probs.to(permuted_tokens.dtype).sum() * 0

    if probs.dtype != permuted_tokens.dtype:
        probs = probs.to(dtype=permuted_tokens.dtype)
    return torch_npu.npu_moe_token_unpermute(permuted_tokens, row_ids_map, probs=probs)
