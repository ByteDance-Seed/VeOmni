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

"""HF-style modeling helper around a tensor-native load-balancing op."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from veomni.distributed.parallel_state import get_parallel_state


GateLogits = Tensor | tuple[Tensor, ...] | None


def load_balancing_loss(
    gate_logits: GateLogits,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: Tensor | None = None,
    *,
    op: Callable,
) -> Tensor | int:
    """Adapt HF per-layer router logits to the unified ``[N, E]`` op.

    Return integer ``0`` when ``gate_logits`` is ``None`` or is not a tuple.
    Otherwise concatenate the per-layer logits, validate ``num_experts`` when
    provided, and pass the attention mask (an empty tensor when absent) to
    ``op``. Under sequence parallelism a full-length ``[B, S]`` mask is first
    narrowed to the shard the router logits cover. Backend selection stays on
    the instance-local ``op`` handle.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    concatenated = torch.cat(
        [layer.reshape(-1, layer.shape[-1]) for layer in gate_logits],
        dim=0,
    ).contiguous()
    if num_experts is not None and concatenated.shape[-1] != num_experts:
        raise ValueError(f"gate_logits last dim ({concatenated.shape[-1]}) != num_experts ({num_experts})")

    # SequenceParallelCollator shards the tokens but keeps ``attention_mask`` at
    # full length, so take the same shard of the mask as of the router logits.
    parallel_state = get_parallel_state()
    if parallel_state.sp_enabled and attention_mask is not None and attention_mask.ndim == 2:
        rows_per_layer = gate_logits[0].numel() // gate_logits[0].shape[-1]
        if attention_mask.numel() == rows_per_layer * parallel_state.sp_size:
            chunk = attention_mask.shape[-1] // parallel_state.sp_size
            attention_mask = attention_mask.narrow(-1, parallel_state.sp_rank * chunk, chunk)

    mask = attention_mask if attention_mask is not None else concatenated.new_empty(0)
    return op(concatenated, mask, top_k=top_k)
