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

"""Paired MoE EP token permutation and weighted unpermutation ops.

Both implementations expose a single ``(tokens, selected_experts)`` /
``(permuted_tokens, mapping, routing_weights)`` contract so
:mod:`veomni.distributed.moe.moe_layer` dispatches token permute and unpermute
through ``VeomniOp`` without backend branching:

- ``eager`` delegates to :mod:`veomni.distributed.moe.moe_utils`
  (``routing_map``-based deduplicated permute + deterministic ``moe_unpermute``
  which uses Triton on NVIDIA CUDA and pure PyTorch elsewhere).
- ``torch_npu`` calls ``torch_npu.npu_moe_token_permute`` and
  ``torch_npu.npu_moe_token_unpermute`` directly on ``[N, top_k]`` indices
  without materializing 3-D ``one_hot`` masks or dense ``[N, E]`` weight tables.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .....distributed.moe.moe_utils import generate_weights_idx, permute, unpermute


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


def _validate_npu_unpermute_inputs(permuted_tokens: Tensor, row_ids_map: Tensor, probs: Tensor) -> None:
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


def build_routing_map(indices: Tensor, num_experts: int) -> Tensor:
    """Build the 2-D ``[num_experts, num_tokens]`` routing map without a 3-D one-hot.

    Equivalent to ``F.one_hot(indices, num_classes=num_experts).permute(2, 1, 0).sum(dim=1)``,
    including repeated expert slots from hash routing, while allocating one 2-D
    ``int32`` tensor instead of a ``[num_tokens, top_k, num_experts]`` ``int64`` mask.
    """
    idx = indices.transpose(0, 1).contiguous()
    routing_map = torch.zeros((num_experts, indices.shape[0]), dtype=torch.int32, device=indices.device)
    routing_map.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
    return routing_map


def permute_eager(
    tokens: Tensor,
    indices: Tensor | None = None,
    *,
    expert_mask: Tensor | None = None,
    routing_map: Tensor | None = None,
    num_experts: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Permute tokens using the ``routing_map`` path in :mod:`veomni.distributed.moe.moe_utils`."""
    if expert_mask is not None:
        if tokens.ndim != 2:
            raise ValueError(f"moe_token_permute expects 2-D tokens [N, H], got {tuple(tokens.shape)}.")
        routing_width = expert_mask.shape[1]
        if routing_map is None:
            routing_map = expert_mask.sum(dim=1)
    elif routing_map is not None:
        if tokens.ndim != 2:
            raise ValueError(f"moe_token_permute expects 2-D tokens [N, H], got {tuple(tokens.shape)}.")
        if indices is None:
            raise ValueError("moe_token_permute(eager) requires indices to validate routing_map.")
        routing_width = indices.shape[1]
    else:
        if indices is None or num_experts is None:
            raise ValueError(
                "moe_token_permute(eager) requires expert_mask, routing_map, or both indices and num_experts."
            )
        _validate_permute_inputs(tokens, indices)
        routing_map = build_routing_map(indices, num_experts)
        routing_width = indices.shape[1]

    # Passing the routing width validates that the routed entry count stays within
    # ``[num_tokens, num_tokens * top_k]`` (allowing repeated hash-routing slots)
    # before entering the EP all-to-all collectives.
    permuted_tokens, mapping = permute(tokens, routing_map, routing_width)
    return permuted_tokens, mapping, routing_map


def permute_torch_npu(
    tokens: Tensor,
    indices: Tensor,
    *,
    expert_mask: Tensor | None = None,
    num_experts: int | None = None,
) -> tuple[Tensor, Tensor, None]:
    """Permute tokens on Ascend NPU via ``torch_npu.npu_moe_token_permute``."""
    import torch_npu

    del expert_mask, num_experts
    _validate_permute_inputs(tokens, indices)
    num_tokens, top_k = indices.shape
    if num_tokens == 0 or top_k == 0:
        empty_idx = tokens.new_empty((0,), dtype=torch.long)
        return tokens.index_select(0, empty_idx), indices.new_empty((0,), dtype=torch.int32), None

    permuted_tokens, row_ids_map = torch_npu.npu_moe_token_permute(tokens, indices.to(torch.int32))
    return permuted_tokens, row_ids_map, None


def unpermute_eager(
    permuted_tokens: Tensor,
    mapping: Tensor,
    probs: Tensor,
    *,
    selected_experts: Tensor | None = None,
    routing_map: Tensor | None = None,
    num_experts: int | None = None,
) -> Tensor:
    """Invert :func:`permute_eager` via :func:`veomni.distributed.moe.moe_utils.unpermute`."""
    if selected_experts is None or num_experts is None:
        raise ValueError("moe_token_unpermute(eager) requires selected_experts and num_experts.")
    if routing_map is None:
        routing_map = build_routing_map(selected_experts, num_experts)

    weights_idx = generate_weights_idx(probs, selected_experts, num_experts)
    return unpermute(
        permuted_tokens,
        weights_idx,
        torch.Size((probs.shape[0], permuted_tokens.shape[1])),
        mapping,
        routing_map,
        selected_experts.shape[-1],
    )


def unpermute_torch_npu(
    permuted_tokens: Tensor,
    mapping: Tensor,
    probs: Tensor,
    *,
    selected_experts: Tensor | None = None,
    routing_map: Tensor | None = None,
    num_experts: int | None = None,
) -> Tensor:
    """Invert :func:`permute_torch_npu` on Ascend NPU via ``torch_npu.npu_moe_token_unpermute``."""
    import torch_npu

    del selected_experts, routing_map, num_experts
    _validate_npu_unpermute_inputs(permuted_tokens, mapping, probs)
    num_tokens, top_k = probs.shape
    if num_tokens == 0 or top_k == 0:
        zeros = permuted_tokens.new_zeros((num_tokens, permuted_tokens.shape[1]))
        return zeros + permuted_tokens.sum() * 0 + probs.to(permuted_tokens.dtype).sum() * 0

    if probs.dtype != permuted_tokens.dtype:
        probs = probs.to(dtype=permuted_tokens.dtype)
    return torch_npu.npu_moe_token_unpermute(permuted_tokens, mapping, probs=probs)
