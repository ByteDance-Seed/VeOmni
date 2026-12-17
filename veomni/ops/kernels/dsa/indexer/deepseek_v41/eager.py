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

"""DeepSeek-V4.1 sparse-attention indexer eager implementation."""

from __future__ import annotations

import torch
from torch import Tensor

from .helper import select_topk_from_scores


INDEXER_QUERY_CHUNK = 256


def wrapper(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    range_starts: Tensor,
    range_ends: Tensor,
    topk: int,
    *,
    return_scores: bool = False,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    is_candidate_source: bool = False,
    candidates: Tensor | None = None,
    compress_ratio: int | None = None,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
    query_offset: int = 0,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Run DeepSeek-V4.1 two-stage sparse indexer in pure PyTorch."""
    del compress_ratio, packed_sequence_slices, query_offset
    batch, seq_len = query.shape[:2]
    compressed_len = index_k.shape[1]
    topk = min(topk, compressed_len)
    device = query.device

    if compressed_len == 0 or topk == 0:
        topk_idxs = torch.empty((batch, seq_len, 0), dtype=torch.int32, device=device)
        student = torch.empty((batch, seq_len, 0), dtype=torch.float32, device=device) if return_scores else None
        emitted = torch.empty((batch, seq_len, 0), dtype=torch.bool, device=device) if is_candidate_source else None
        return topk_idxs, student, emitted

    cols = torch.arange(compressed_len, device=device)
    visible = (cols >= range_starts.unsqueeze(1)) & (cols < range_ends.unsqueeze(1))

    with torch.no_grad():
        scores = torch.empty(batch, seq_len, compressed_len, device=device, dtype=torch.float32)
        for begin in range(0, seq_len, INDEXER_QUERY_CHUNK):
            end = min(begin + INDEXER_QUERY_CHUNK, seq_len)
            chunk = torch.einsum("bshd,btd->bsht", query[:, begin:end], index_k)
            chunk = (chunk.float().relu() * weights[:, begin:end].float().unsqueeze(-1)).sum(dim=2)
            scores[:, begin:end] = chunk.masked_fill(~visible[begin:end], -torch.inf)

        selected, reachable, topk_idxs, emitted_candidates = select_topk_from_scores(
            scores,
            range_starts,
            range_ends,
            topk,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=is_candidate_source,
            candidates=candidates,
            inplace_mask=True,
        )
        del scores

    if not return_scores:
        return topk_idxs, None, emitted_candidates

    student_chunks = []
    for begin in range(0, seq_len, INDEXER_QUERY_CHUNK):
        end = min(begin + INDEXER_QUERY_CHUNK, seq_len)
        sel_chunk = selected[:, begin:end]
        k_sel = index_k.gather(1, sel_chunk.reshape(batch, -1, 1).expand(-1, -1, index_k.size(-1))).unflatten(
            1, (end - begin, topk)
        )
        q_chunk = query[:, begin:end]
        w_chunk = weights[:, begin:end].float().unsqueeze(-1)
        s_chunk = (torch.einsum("bshd,bskd->bshk", q_chunk, k_sel).float().relu() * w_chunk).sum(dim=2)
        student_chunks.append(s_chunk)
    student = torch.cat(student_chunks, dim=1).masked_fill(~reachable, -torch.inf)
    return topk_idxs, student, emitted_candidates
