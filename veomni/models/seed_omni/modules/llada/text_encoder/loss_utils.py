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

"""Shared dLLM loss, sample-counting, and Ulysses SP reduction utilities for SeedOmni modules."""

from __future__ import annotations

from typing import Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ......distributed.parallel_state import get_parallel_state
from ......utils.constants import IGNORE_INDEX


#: Maximum ``logits.numel()`` per vocab chunk before switching to chunked CE.
_DEFAULT_MAX_LOGIT_ELEMENTS_PER_CHUNK = 16_777_216


def dllm_masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_weight: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    num_samples: int | None = None,
    reduction: Literal["mean", "sum"] = "mean",
    max_logit_elements_per_chunk: int = _DEFAULT_MAX_LOGIT_ELEMENTS_PER_CHUNK,
) -> torch.Tensor:
    """Weighted cross-entropy over masked dLLM positions without shifting.

    Unlike autoregressive causal LM loss, a discrete diffusion LM predicts token
    ``i`` from position ``i`` directly. Positions where ``labels == ignore_index``
    contribute zero; every other position contributes ``loss_weight[i] * CE(logits[i], labels[i])``.
    When ``logits`` is large (e.g. 262k vocab), chunks along the token axis to avoid
    materializing a full-batch FP32 logits buffer.
    """
    vocab = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab)
    flat_labels = labels.reshape(-1)
    flat_weight = loss_weight.reshape(-1).to(dtype=torch.float32, device=logits.device)

    valid = flat_labels != ignore_index
    if not bool(valid.any()):
        return flat_logits[:1].float().sum() * 0.0

    sel_logits = flat_logits[valid]
    sel_labels = flat_labels[valid]
    sel_weight = flat_weight[valid]

    num_valid = int(sel_logits.shape[0])
    chunk_tokens = max(1, int(max_logit_elements_per_chunk) // max(vocab, 1))
    if num_valid <= chunk_tokens:
        per_token_ce = F.cross_entropy(sel_logits.float(), sel_labels, reduction="none")
        weighted_sum = (per_token_ce * sel_weight).sum()
    else:
        weighted_sum = None
        for start in range(0, num_valid, chunk_tokens):
            end = min(start + chunk_tokens, num_valid)
            ce_chunk = F.cross_entropy(sel_logits[start:end].float(), sel_labels[start:end], reduction="none")
            term = (ce_chunk * sel_weight[start:end]).sum()
            weighted_sum = term if weighted_sum is None else (weighted_sum + term)
        assert weighted_sum is not None

    if reduction == "sum":
        return weighted_sum
    if reduction == "mean":
        denom = num_samples if num_samples is not None else (logits.shape[0] if logits.ndim >= 2 else 1)
        return weighted_sum / max(int(denom), 1)
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def count_supervised_samples(micro_batch: dict[str, torch.Tensor]) -> int:
    """Count supervised samples in one packed or padded micro-batch."""
    marker = micro_batch.get("answer_mask", micro_batch["loss_weight"])
    position_ids = micro_batch.get("position_ids")
    if position_ids is not None and position_ids.dim() == 3:
        position_ids = position_ids[:, 0, :]
    if position_ids is None or position_ids.shape != marker.shape:
        return int((marker.sum(dim=-1) > 0).sum())
    count = 0
    for row_positions, row_weight in zip(position_ids, marker):
        starts = row_positions == 0
        starts[0] = True
        segment_ids = starts.cumsum(dim=0) - 1
        per_segment = torch.zeros(int(segment_ids[-1]) + 1, dtype=torch.float64, device=row_weight.device)
        per_segment.index_add_(0, segment_ids, row_weight.to(torch.float64))
        count += int((per_segment > 0).sum())
    return count


def dllm_micro_batch_mean_loss(local_weighted_sum: torch.Tensor, local_num_samples: int) -> torch.Tensor:
    """Per-micro-batch sample mean for dLLM masked CE.

    Returns ``local_weighted_sum / local_num_samples`` when ``local_num_samples > 0``,
    or a graph-connected zero when no sample in the micro-batch is supervised.
    """
    if local_num_samples <= 0:
        return local_weighted_sum * 0.0
    return local_weighted_sum / int(local_num_samples)


class SumOverShards(torch.autograd.Function):
    """Report the whole SP group's sum; scale backward by ``sp_size`` to cancel FSDP averaging."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group, sp_size: int) -> torch.Tensor:
        ctx.sp_size = sp_size
        total = tensor.detach().clone()
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
        return total

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.sp_size, None, None


def sum_over_ulysses_shards(tensor: torch.Tensor) -> torch.Tensor:
    """``SumOverShards`` over the Ulysses group; identity when Ulysses is off."""
    state = get_parallel_state()
    if not state.ulysses_enabled:
        return tensor
    return SumOverShards.apply(tensor, state.ulysses_group, state.ulysses_size)


__all__ = [
    "SumOverShards",
    "count_supervised_samples",
    "dllm_masked_cross_entropy",
    "dllm_micro_batch_mean_loss",
    "sum_over_ulysses_shards",
]
