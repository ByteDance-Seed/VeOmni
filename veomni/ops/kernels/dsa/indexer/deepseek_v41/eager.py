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
from torch.utils.checkpoint import checkpoint

from .helper import select_topk_from_scores, topk_mask_value


INDEXER_QUERY_CHUNK = 256
INDEXER_KEY_CHUNK = 4096


def _selected_student_scores(
    q: Tensor,
    index_k: Tensor,
    head_weights: Tensor,
    selected: Tensor,
    reachable: Tensor,
) -> Tensor:
    batch = q.shape[0]
    width = index_k.shape[1]
    offset = torch.arange(batch, device=q.device).view(-1, 1, 1) * width
    gathered = index_k.reshape(batch * width, -1).index_select(0, (selected + offset).flatten())
    gathered = gathered.reshape(*selected.shape, index_k.shape[-1]).to(q.dtype)
    per_head = torch.einsum("bshd,bskd->bshk", q, gathered).float().relu()
    return (per_head * head_weights.float().unsqueeze(-1)).sum(dim=2).masked_fill(~reachable, -torch.inf)


def _bounded_indexer(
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
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Memory-bounded two-stage indexer that chunks over queries and keys.

    Avoids materializing the full ``[B, S, C]`` score tensor and checkpoints
    per-chunk student scoring during training so 256k-context Ascend NPU runs
    stay within device HBM limits.
    """
    batch, seq_len = query.shape[:2]
    width = index_k.shape[1]
    device = query.device

    output = torch.empty((batch, seq_len, topk), dtype=torch.int32, device=device)
    emitted: Tensor | None = None
    if is_candidate_source:
        num_blocks = (width + candidate_block_size - 1) // candidate_block_size
        emitted = torch.empty((batch, seq_len, num_blocks), dtype=torch.bool, device=device)
    students: list[Tensor] = []
    # Accumulate differentiable index_k gradients across query chunks in FP32
    # while casting gathered rows back to ``query.dtype`` to preserve scoring.
    index_k_student = (
        index_k.float() if return_scores and torch.is_grad_enabled() and index_k.dtype != torch.float32 else index_k
    )

    for begin in range(0, seq_len, INDEXER_QUERY_CHUNK):
        end = min(begin + INDEXER_QUERY_CHUNK, seq_len)
        rows = slice(begin, end)
        q_chunk = query[:, rows]
        w_chunk = weights[:, rows]
        lo, hi = range_starts[rows], range_ends[rows]
        with torch.no_grad():
            scores = torch.empty((batch, end - begin, width), dtype=torch.float32, device=device)
            mask_value = topk_mask_value(scores)
            for col in range(0, width, INDEXER_KEY_CHUNK):
                col_end = min(col + INDEXER_KEY_CHUNK, width)
                pos = torch.arange(col, col_end, device=device)
                valid = (pos >= lo.unsqueeze(1)) & (pos < hi.unsqueeze(1))
                per_head = torch.einsum("bshd,btd->bsht", q_chunk, index_k[:, col:col_end]).float().relu()
                scores[:, :, col:col_end] = (
                    (per_head * w_chunk.float().unsqueeze(-1)).sum(dim=2).masked_fill(~valid, mask_value)
                )
                del per_head
            chunk_candidates = None if candidates is None else candidates[:, rows]
            selected, reachable, topk_chunk, emitted_chunk = select_topk_from_scores(
                scores,
                lo,
                hi,
                topk,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                is_candidate_source=is_candidate_source,
                candidates=chunk_candidates,
                inplace_mask=True,
            )
            output[:, rows] = topk_chunk
            if emitted is not None and emitted_chunk is not None:
                emitted[:, rows] = emitted_chunk
            del scores
        if return_scores:
            if torch.is_grad_enabled():
                student_chunk = checkpoint(
                    _selected_student_scores,
                    q_chunk,
                    index_k_student,
                    w_chunk,
                    selected,
                    reachable,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                student_chunk = _selected_student_scores(q_chunk, index_k_student, w_chunk, selected, reachable)
            students.append(student_chunk)

    return output, (torch.cat(students, dim=1) if return_scores else None), emitted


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

    if seq_len == 0 or compressed_len == 0 or topk == 0:
        topk_width = 0 if compressed_len == 0 or topk == 0 else topk
        topk_idxs = torch.empty((batch, seq_len, topk_width), dtype=torch.int32, device=device)
        student = (
            torch.empty((batch, seq_len, topk_width), dtype=torch.float32, device=device) if return_scores else None
        )
        if is_candidate_source:
            num_blocks = (
                0
                if compressed_len == 0 or topk == 0 or candidate_block_size <= 0
                else (compressed_len + candidate_block_size - 1) // candidate_block_size
            )
            emitted = torch.empty((batch, seq_len, num_blocks), dtype=torch.bool, device=device)
        else:
            emitted = None
        return topk_idxs, student, emitted

    if device.type == "npu":
        return _bounded_indexer(
            query,
            index_k,
            weights,
            range_starts,
            range_ends,
            topk,
            return_scores=return_scores,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=is_candidate_source,
            candidates=candidates,
        )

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
