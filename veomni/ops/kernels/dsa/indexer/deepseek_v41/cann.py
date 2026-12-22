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

"""DeepSeek-V4.1 sparse-attention indexer on Ascend CANN (``cann_ops_transformer``).

Uses ``cann_ops_transformer.ops.lightning_indexer`` (v2) for both
``compress_ratio=2`` (layers 2..19) and ``compress_ratio=1`` (layers 20..39)
across BSND single-sequence, TND packed-sequence, and context-parallel prefix
layouts. For two-stage candidate-block layers, CANN runs whenever the entire
compressed table fits within ``candidate_topk_blocks * candidate_block_size``
(16,384 compressed tokens at default DeepSeek-V4.1 settings), where every causally
visible block is retained. When ``return_scores=True`` (indexer KL loss), the
``O(S * K)`` differentiable student scores are computed only over the CANN
selected ``topk_idxs``, avoiding the ``O(S^2)`` dense score matrix.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from . import eager as _eager


_SEGMENT_CAUSAL_MASK_MODE = 3
_STUDENT_QUERY_CHUNK = 256


def _ops():
    from cann_ops_transformer import ops

    return ops


@lru_cache(maxsize=16)
def _bsnd_plan(
    num_heads: int,
    head_dim: int,
    top_k: int,
    batch: int,
    seq_len: int,
    compressed_len: int,
    compress_ratio: int,
    query_offset: int,
    device: torch.device,
) -> tuple[Tensor | None, Tensor]:
    """Cache CANN ``lightning_indexer`` BSND residual tensor and metadata."""
    residual = (
        torch.full((batch,), (query_offset + seq_len) % compress_ratio, dtype=torch.int32, device=device)
        if compress_ratio > 1
        else None
    )
    metadata = _ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        top_k,
        cmp_residual_k=residual,
        batch_size=batch,
        max_seqlen_q=seq_len,
        max_seqlen_k=compressed_len,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
    )
    return residual, metadata


@lru_cache(maxsize=16)
def _tnd_plan(
    q_lengths: tuple[int, ...],
    kv_lengths: tuple[int, ...],
    compress_ratio: int,
    num_heads: int,
    head_dim: int,
    top_k: int,
    device: torch.device,
) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
    """Cache CANN ``lightning_indexer`` TND boundaries, residual, and metadata."""
    compressed = [kv_len // compress_ratio for kv_len in kv_lengths]
    cu_seqlens_q = torch.tensor([0, *accumulate(q_lengths)], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, *accumulate(compressed)], dtype=torch.int32, device=device)
    residual = (
        torch.tensor([kv_len % compress_ratio for kv_len in kv_lengths], dtype=torch.int32, device=device)
        if compress_ratio > 1
        else None
    )
    metadata = _ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        top_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cmp_residual_k=residual,
        batch_size=len(q_lengths),
        max_seqlen_q=max(q_lengths),
        max_seqlen_k=max(compressed),
        layout_q="TND",
        layout_k="TND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
    )
    return residual, cu_seqlens_q, cu_seqlens_k, metadata


def _select_bsnd(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    width: int,
    compress_ratio: int,
    query_offset: int,
) -> Tensor:
    """Run CANN ``lightning_indexer`` on a single-segment sequence or CP shard."""
    batch, seq_len, num_heads, head_dim = query.shape
    prefix_len = (query_offset + seq_len) // compress_ratio
    if prefix_len == 0:
        return query.new_full((batch, seq_len, width), -1, dtype=torch.int32)

    top_k = min(width, prefix_len)
    residual, metadata = _bsnd_plan(
        num_heads,
        head_dim,
        top_k,
        batch,
        seq_len,
        prefix_len,
        compress_ratio,
        query_offset,
        query.device,
    )
    k_in = index_k[:, :prefix_len].to(torch.bfloat16).clone(memory_format=torch.contiguous_format).unsqueeze(2)
    indices, _ = _ops().lightning_indexer(
        query.to(torch.bfloat16).contiguous(),
        k_in,
        weights.float().contiguous(),
        top_k,
        cmp_residual_k=residual,
        metadata=metadata,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
        return_value=0,
    )
    indices = indices.reshape(batch, seq_len, top_k).to(torch.int32)
    if top_k < width:
        indices = F.pad(indices, (0, width - top_k), value=-1)
    return indices


def _select_packed_tnd(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    width: int,
    compress_ratio: int,
    slices: tuple[tuple[int, int], ...],
    query_offset: int,
) -> Tensor:
    """Run CANN ``lightning_indexer`` in TND layout over packed segments (with optional CP)."""
    batch, seq_len, num_heads, head_dim = query.shape
    compressed_starts: list[int] = []
    cursor = 0
    for start, end in slices:
        compressed_starts.append(cursor)
        cursor += (end - start) // compress_ratio

    intersecting = [
        (start, max(start, query_offset), min(end, query_offset + seq_len), cmp_start)
        for (start, end), cmp_start in zip(slices, compressed_starts)
        if max(start, query_offset) < min(end, query_offset + seq_len)
    ]
    q_lengths = tuple(last - first for _, first, last, _ in intersecting)
    kv_lengths = tuple(last - start for start, _, last, _ in intersecting)
    compressed_counts = [kv_len // compress_ratio for kv_len in kv_lengths]
    total_cmp = sum(compressed_counts)
    if total_cmp == 0:
        return query.new_full((batch, seq_len, width), -1, dtype=torch.int32)

    if len(intersecting) == 1:
        seg_start, first, last, cmp_start = intersecting[0]
        local_offset = first - seg_start
        seg_prefix = (last - seg_start) // compress_ratio
        local_k = index_k[:, cmp_start : cmp_start + seg_prefix]
        indices = _select_bsnd(query, local_k, weights, width, compress_ratio, local_offset)
        if cmp_start != 0:
            indices = torch.where(indices >= 0, indices + cmp_start, indices)
        return indices

    top_k = min(width, max(compressed_counts))
    residual, cu_seqlens_q, cu_seqlens_k, metadata = _tnd_plan(
        q_lengths,
        kv_lengths,
        compress_ratio,
        num_heads,
        head_dim,
        top_k,
        query.device,
    )
    k_start = intersecting[0][3]
    k_in = (
        index_k[0, k_start : k_start + total_cmp]
        .to(torch.bfloat16)
        .clone(memory_format=torch.contiguous_format)
        .unsqueeze(1)
    )
    indices, _ = _ops().lightning_indexer(
        query[0].to(torch.bfloat16).contiguous(),
        k_in,
        weights[0].float().contiguous(),
        top_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cmp_residual_k=residual,
        metadata=metadata,
        layout_q="TND",
        layout_k="TND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
        return_value=0,
    )
    indices = indices.reshape(batch, seq_len, top_k).to(torch.int32)
    table_starts = torch.repeat_interleave(
        torch.tensor([item[3] for item in intersecting], dtype=torch.int32, device=query.device),
        torch.tensor(q_lengths, dtype=torch.long, device=query.device),
        output_size=seq_len,
    )
    indices = torch.where(indices >= 0, indices + table_starts.view(1, -1, 1), indices)
    if top_k < width:
        indices = F.pad(indices, (0, width - top_k), value=-1)
    return indices


def _compute_student_scores(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    topk_idxs: Tensor,
) -> Tensor:
    """Compute differentiable student logits over the CANN-selected ``topk_idxs``.

    Checkpoints each query chunk when gradients are enabled so gathered keys and
    per-head score intermediates stay bounded to ``_STUDENT_QUERY_CHUNK`` queries.
    """
    seq_len = topk_idxs.shape[1]
    reachable = topk_idxs >= 0
    safe = topk_idxs.clamp(min=0).long()
    grad_enabled = torch.is_grad_enabled()
    index_k_student = index_k.float() if grad_enabled and index_k.dtype != torch.float32 else index_k
    student_chunks = []
    for begin in range(0, seq_len, _STUDENT_QUERY_CHUNK):
        end = min(begin + _STUDENT_QUERY_CHUNK, seq_len)
        q_chunk = query[:, begin:end]
        w_chunk = weights[:, begin:end]
        sel_chunk = safe[:, begin:end]
        reach_chunk = reachable[:, begin:end]
        if grad_enabled:
            s_chunk = checkpoint(
                _eager._selected_student_scores,
                q_chunk,
                index_k_student,
                w_chunk,
                sel_chunk,
                reach_chunk,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            s_chunk = _eager._selected_student_scores(q_chunk, index_k_student, w_chunk, sel_chunk, reach_chunk)
        student_chunks.append(s_chunk)
    return torch.cat(student_chunks, dim=1)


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
    """Select compressed-KV entries for DeepSeek-V4.1 using CANN ``lightning_indexer``."""
    batch, seq_len = query.shape[:2]
    compressed_len = index_k.shape[1]
    width = min(topk, compressed_len)
    device = query.device

    if compressed_len == 0 or width == 0:
        topk_idxs = torch.empty((batch, seq_len, 0), dtype=torch.int32, device=device)
        student = torch.empty((batch, seq_len, 0), dtype=torch.float32, device=device) if return_scores else None
        emitted = torch.empty((batch, seq_len, 0), dtype=torch.bool, device=device) if is_candidate_source else None
        return topk_idxs, student, emitted

    num_blocks = (compressed_len + candidate_block_size - 1) // candidate_block_size if candidate_block_size > 0 else 0
    needs_two_stage_pruning = (
        (is_candidate_source or candidates is not None)
        and candidate_block_size > 0
        and candidate_topk_blocks > 0
        and num_blocks > candidate_topk_blocks
    )
    use_packed = packed_sequence_slices is not None and len(packed_sequence_slices) > 1
    can_use_cann = (
        device.type == "npu"
        and compress_ratio is not None
        and compress_ratio >= 1
        and not needs_two_stage_pruning
        and (not use_packed or batch == 1)
    )
    if can_use_cann and not use_packed:
        expected_cmp = (query_offset + seq_len) // compress_ratio
        if compressed_len < expected_cmp:
            can_use_cann = False

    if not can_use_cann:
        return _eager.wrapper(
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

    with torch.no_grad():
        if use_packed:
            assert packed_sequence_slices is not None
            slices = tuple((int(s), int(e)) for s, e in packed_sequence_slices)
            topk_idxs = _select_packed_tnd(query, index_k, weights, width, compress_ratio, slices, query_offset)
        else:
            topk_idxs = _select_bsnd(query, index_k, weights, width, compress_ratio, query_offset)

        emitted: Tensor | None = None
        if is_candidate_source:
            block_ids = torch.arange(num_blocks, device=device, dtype=torch.int32)
            b_start = block_ids * candidate_block_size
            b_end = b_start + candidate_block_size
            emitted = (
                ((b_end > range_starts.unsqueeze(-1)) & (b_start < range_ends.unsqueeze(-1)))
                .unsqueeze(0)
                .expand(batch, -1, -1)
            )

    student = _compute_student_scores(query, index_k, weights, topk_idxs) if return_scores else None
    return topk_idxs, student, emitted
