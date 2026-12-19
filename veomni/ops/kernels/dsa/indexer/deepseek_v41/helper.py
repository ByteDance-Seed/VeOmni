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

"""Shared two-stage candidate-block and top-k helpers for the DeepSeek-V4.1 indexer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _use_npu_topk_workaround(scores: Tensor) -> bool:
    return scores.device.type == "npu"


def topk_mask_value(scores: Tensor) -> float:
    """Sentinel value used to mask unreachable scores before ``topk``.

    Ascend NPU ``TopKV2`` can fail with error 507035 on sparse rows containing
    ``-inf``; using ``finfo.min`` keeps the ranking finite on NPU while
    preserving ``-inf`` on other backends.
    """
    return float(torch.finfo(scores.dtype).min) if _use_npu_topk_workaround(scores) else -torch.inf


def select_candidate_blocks(
    scores: Tensor,
    range_ends: Tensor,
    topk_blocks: int,
    block_size: int,
    *,
    return_block_mask: bool = False,
) -> Tensor:
    """Select the top ``topk_blocks`` candidate blocks per query (always keeping the latest block)."""
    on_npu = _use_npu_topk_workaround(scores)
    mask_value = topk_mask_value(scores)
    width = scores.shape[-1]
    pad_w = -width % block_size
    padded = F.pad(scores, (0, pad_w), value=mask_value) if pad_w else scores
    block_scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = block_scores.shape[-1]

    last = (range_ends.to(torch.long) - 1) // block_size
    block_ids = torch.arange(num_blocks, device=scores.device)
    if on_npu:
        # Callers may still mark unreachable entries with -inf; clamp on the
        # reduced block scores so TopKV2 never sees non-finite inputs on NPU.
        block_scores = block_scores.clamp_min(mask_value)
    pin_value = float(torch.finfo(scores.dtype).max) if on_npu else torch.inf
    block_scores = block_scores.masked_fill((block_ids == last.unsqueeze(-1)) & (block_scores > mask_value), pin_value)

    if on_npu:
        # Ascend TopKV2 can raise 507035 at the right-hand masked boundary on
        # long rows; append two sentinel tail blocks and slice them back off.
        block_scores = F.pad(block_scores, (0, 2), value=mask_value)
    top = block_scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(block_scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > mask_value)
    keep = keep[..., :num_blocks]
    if return_block_mask:
        return keep
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def mask_scores_by_candidates(
    scores: Tensor,
    candidates: Tensor,
    block_size: int,
    *,
    inplace: bool = False,
    mask_value: float = -torch.inf,
) -> Tensor:
    """Mask out entries outside the selected ``candidates`` block/token mask with ``mask_value``."""
    width = scores.shape[-1]
    if candidates.shape[-1] == width:
        return scores.masked_fill_(~candidates, mask_value) if inplace else scores.masked_fill(~candidates, mask_value)
    num_blocks = candidates.shape[-1]
    if width == num_blocks * block_size:
        target = scores if inplace else scores.clone()
        target.view(*scores.shape[:-1], num_blocks, block_size).masked_fill_(~candidates.unsqueeze(-1), mask_value)
        return target
    expanded = candidates.repeat_interleave(block_size, dim=-1)[..., :width]
    return scores.masked_fill_(~expanded, mask_value) if inplace else scores.masked_fill(~expanded, mask_value)


def select_topk_from_scores(
    scores: Tensor,
    range_starts: Tensor,
    range_ends: Tensor,
    topk: int,
    *,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    is_candidate_source: bool = False,
    candidates: Tensor | None = None,
    inplace_mask: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Run optional two-stage candidate filtering and sorted top-k selection on ``scores[B, S, C]``."""
    on_npu = _use_npu_topk_workaround(scores)
    mask_value = topk_mask_value(scores)
    emitted: Tensor | None = None
    ranked = scores
    if is_candidate_source:
        emitted = select_candidate_blocks(
            scores,
            range_ends,
            candidate_topk_blocks,
            candidate_block_size,
            return_block_mask=True,
        )
    elif candidates is not None:
        ranked = mask_scores_by_candidates(
            scores,
            candidates,
            candidate_block_size,
            inplace=inplace_mask,
            mask_value=mask_value,
        )
    if on_npu:
        # Guard callers that pass -inf-masked scores directly so Ascend TopKV2
        # never receives non-finite -inf inputs on NPU.
        ranked = ranked.clamp_min(mask_value)

    topk_res = ranked.topk(topk, dim=-1, sorted=False)
    selected, order = topk_res.indices.sort(dim=-1)
    reachable = (selected >= range_starts.view(1, -1, 1)) & (selected < range_ends.view(1, -1, 1))
    if candidates is not None:
        gathered_values = topk_res.values.gather(-1, order)
        reachable = reachable & torch.isfinite(gathered_values) & (gathered_values > mask_value)
    topk_idxs = selected.to(torch.int32).masked_fill(~reachable, -1)
    return selected, reachable, topk_idxs, emitted
