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

"""DeepSeek-V4.1 sparse-attention indexer TileLang adapter (SM90+)."""

from __future__ import annotations

import torch
from torch import Tensor

from . import eager as _eager
from .helper import select_topk_from_scores


class _V41TileLangIndexerStudentFunction(torch.autograd.Function):
    """Differentiable student-score bridge using TileLang ``batched_indexer_bwd``."""

    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        index_k: Tensor,
        weights_fp32: Tensor,
        topk_idxs: Tensor,
        range_starts: Tensor,
        range_ends: Tensor,
        student_scores: Tensor,
    ) -> Tensor:
        """Pass forward student scores through and save transposed tensors for TileLang backward."""
        q_sbhd = query.transpose(0, 1).contiguous()
        k_sbd = index_k.transpose(0, 1).contiguous()
        w_sbh = weights_fp32.transpose(0, 1).contiguous()
        ctx.save_for_backward(q_sbhd, k_sbd, w_sbh, topk_idxs, range_starts, range_ends)
        return student_scores

    @staticmethod
    def backward(ctx, grad_student: Tensor):
        """Compute ``(grad_q, grad_k, grad_w)`` via TileLang ``batched_indexer_bwd``."""
        from ...vendor.tilelang_indexer_bwd import batched_indexer_bwd

        q_sbhd, k_sbd, w_sbh, topk_idxs, range_starts, range_ends = ctx.saved_tensors
        grad_q_sbhd, grad_w_sbh, grad_k_sbd = batched_indexer_bwd(
            q_sbhd,
            w_sbh,
            k_sbd,
            topk_idxs,
            grad_student.contiguous(),
            cu_seqlen_ks=range_starts,
            cu_seqlen_ke=range_ends,
        )
        return (
            grad_q_sbhd.transpose(0, 1).contiguous(),
            grad_k_sbd.transpose(0, 1).to(q_sbhd.dtype).contiguous(),
            grad_w_sbh.transpose(0, 1).contiguous(),
            None,
            None,
            None,
            None,
        )


def _concat_chunks(chunks: list[Tensor]) -> Tensor:
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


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
    """Run DeepSeek-V4.1 sparse indexer using TileLang forward and backward kernels.

    Falls back to eager math when inputs are not CUDA BF16 or outside TileLang
    head-count / head-dim constraints.
    """
    del compress_ratio, packed_sequence_slices, query_offset
    _batch, seq_len, n_heads, head_dim = query.shape
    compressed_len = index_k.shape[1]
    topk = min(topk, compressed_len)

    if not (
        query.is_cuda
        and query.dtype == torch.bfloat16
        and index_k.dtype == torch.bfloat16
        and compressed_len > 0
        and topk > 0
        and n_heads <= 64
        and n_heads % 8 == 0
        and head_dim >= 32
    ):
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

    from ...vendor import tilelang_indexer_fwd as _tilelang_indexer_fwd  # noqa: F401

    weights_fp32 = weights.float()
    tl_chunk = 1024 if compressed_len > 32768 else seq_len
    idx_chunks: list[Tensor] = []
    student_chunks: list[Tensor] = []
    cand_chunks: list[Tensor] = []

    with torch.no_grad():
        q_sbhd = query.detach().transpose(0, 1).contiguous()
        k_sbd = index_k.detach().transpose(0, 1).contiguous()
        w_sbh = weights_fp32.detach().transpose(0, 1).contiguous()
        for begin in range(0, seq_len, tl_chunk):
            end = min(begin + tl_chunk, seq_len)
            rs_chunk = range_starts[begin:end]
            re_chunk = range_ends[begin:end]
            scores_chunk = torch.ops.DSA.lighting_indexer_fwd(
                q_sbhd[begin:end], k_sbd, w_sbh[begin:end], rs_chunk, re_chunk
            )
            sel_chunk, reach_chunk, idx_chunk, cand_chunk = select_topk_from_scores(
                scores_chunk,
                rs_chunk,
                re_chunk,
                topk,
                candidate_block_size=candidate_block_size,
                candidate_topk_blocks=candidate_topk_blocks,
                is_candidate_source=is_candidate_source,
                candidates=None if candidates is None else candidates[:, begin:end],
                inplace_mask=not return_scores,
            )
            idx_chunks.append(idx_chunk)
            if return_scores:
                student_chunks.append(scores_chunk.gather(-1, sel_chunk).masked_fill(~reach_chunk, -torch.inf))
            if cand_chunk is not None:
                cand_chunks.append(cand_chunk)
            del scores_chunk, sel_chunk, reach_chunk

    topk_idxs = _concat_chunks(idx_chunks)
    emitted_candidates = _concat_chunks(cand_chunks) if is_candidate_source else None
    if not return_scores:
        return topk_idxs, None, emitted_candidates

    student = _V41TileLangIndexerStudentFunction.apply(
        query,
        index_k,
        weights_fp32,
        topk_idxs,
        range_starts,
        range_ends,
        _concat_chunks(student_chunks),
    )
    return topk_idxs, student, emitted_candidates
