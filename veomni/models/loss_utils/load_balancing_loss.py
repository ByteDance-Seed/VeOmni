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

from ...distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ...distributed.sequence_parallel.data import _GatherConcatSP


GateLogits = Tensor | tuple[Tensor, ...] | None


def _full_sequence(
    gate_logits: tuple[Tensor, ...], attention_mask: Tensor | None, tail_padding_length: int
) -> tuple[tuple[Tensor, ...], Tensor | None]:
    """Router logits (and mask) over the whole sequence under Ulysses SP.

    The balancing term is a product of two batch-level means, so averaging its
    per-rank values does not give its value over the whole sequence: every rank
    gathers the full rows first and drops the whole tail pad, as the SeedOmni
    ``qwen3omni`` LLM module does. ``tail_padding_length`` is the collator's total
    tail pad (``pad_to_length`` padding plus the SP pad), so the tail is sliced
    off after the gather rather than removed modulo the SP size. The collator
    gives every rank a shard of the same length, so the gather has a fixed shape
    and reads nothing back to the host. The mask may cover the full sequence or
    only this rank's shard.
    """
    if not is_parallel_state_initialized() or not get_parallel_state().sp_enabled:
        return gate_logits, attention_mask
    group = get_parallel_state().sp_group
    sp_size = get_parallel_state().sp_size
    batch = attention_mask.shape[0] if attention_mask is not None and attention_mask.ndim == 2 else 1
    layers = tuple(layer.reshape(batch, -1, layer.shape[-1]) for layer in gate_logits)
    shard_len = layers[0].shape[1]
    full_len = shard_len * sp_size - tail_padding_length
    lengths = (shard_len,) * sp_size
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape[-1] == shard_len:
        attention_mask = _GatherConcatSP.apply(group, attention_mask, 1, lengths)
    # Backward sums the gradient over the SP group, as gather_outputs does.
    layers = tuple(_GatherConcatSP.apply(group, layer, 1, lengths)[:, :full_len] for layer in layers)
    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask[:, :full_len]
    return tuple(layer.reshape(-1, layer.shape[-1]) for layer in layers), attention_mask


def load_balancing_loss(
    gate_logits: GateLogits,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: Tensor | None = None,
    *,
    op: Callable,
    gather_sequence_parallel: bool = False,
    tail_padding_length: int = 0,
) -> Tensor | int:
    """Adapt HF per-layer router logits to the unified ``[N, E]`` op.

    Return integer ``0`` when ``gate_logits`` is ``None`` or is not a tuple.
    Otherwise concatenate the per-layer logits, validate ``num_experts`` when
    provided, and pass the attention mask (an empty tensor when absent) to
    ``op``. Backend selection stays on the instance-local ``op`` handle.
    Callers that pass this rank's Ulysses shard set ``gather_sequence_parallel``
    so the logits are gathered over the SP group first; ``tail_padding_length``
    is the collator's total tail pad (``tail_padding_length_host``).
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    if gather_sequence_parallel:
        gate_logits, attention_mask = _full_sequence(gate_logits, attention_mask, tail_padding_length)

    concatenated = torch.cat(
        [layer.reshape(-1, layer.shape[-1]) for layer in gate_logits],
        dim=0,
    ).contiguous()
    if num_experts is not None and concatenated.shape[-1] != num_experts:
        raise ValueError(f"gate_logits last dim ({concatenated.shape[-1]}) != num_experts ({num_experts})")

    mask = attention_mask if attention_mask is not None else concatenated.new_empty(0)
    return op(concatenated, mask, top_k=top_k)
