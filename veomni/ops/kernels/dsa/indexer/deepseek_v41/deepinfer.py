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

"""DeepSeek-V4.1 compressed-history DSA indexer inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from ......utils.device import IS_CUDA_AVAILABLE, get_torch_device
from ......utils.import_utils import is_package_available
from . import eager
from .helper import select_topk_from_scores


_HAS_TRITON = is_package_available("triton")
_SUPPORTED_N_HEADS = (16, 32, 64)
_SUPPORTED_HEAD_DIMS = (64, 128)


def wrapper(
    query: Tensor,
    index_k: Tensor,
    weights: Tensor,
    range_starts: Tensor,
    range_ends: Tensor,
    index_topk: int,
    *,
    return_scores: bool = False,
    candidate_block_size: int = 0,
    candidate_topk_blocks: int = 0,
    is_candidate_source: bool = False,
    candidates: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Run inference-only DeepSeek-V4.1 DSA indexer with Triton ReLU-weighted scoring."""
    op_label = "dsa_indexer/deepseek_v41/deepinfer"
    if torch.is_grad_enabled() and (query.requires_grad or index_k.requires_grad or weights.requires_grad):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")
    if return_scores:
        raise ValueError(f"{op_label} does not support return_scores=True; select 'tilelang' or 'eager'.")

    batch, seq_len, n_heads, head_dim = query.shape
    num_keys = int(index_k.shape[1])
    topk = min(index_topk, num_keys)

    if seq_len == 0 or num_keys <= 0 or topk <= 0:
        topk_width = 0 if num_keys <= 0 or topk <= 0 else topk
        topk_idxs = torch.empty((batch, seq_len, topk_width), dtype=torch.int32, device=query.device)
        if is_candidate_source:
            num_blocks = (
                0
                if num_keys <= 0 or topk <= 0 or candidate_block_size <= 0
                else (num_keys + candidate_block_size - 1) // candidate_block_size
            )
            emitted = torch.empty((batch, seq_len, num_blocks), dtype=torch.bool, device=query.device)
        else:
            emitted = None
        return topk_idxs, None, emitted

    if not IS_CUDA_AVAILABLE or not _HAS_TRITON:
        raise RuntimeError(f"{op_label} requires CUDA and Triton; select 'eager' when unavailable.")
    if not query.is_cuda or not index_k.is_cuda:
        raise ValueError(
            f"{op_label} requires CUDA tensors; got query={query.device}, index_k={index_k.device}. Use 'eager'."
        )
    if query.dtype != torch.bfloat16 or index_k.dtype != torch.bfloat16:
        raise ValueError(
            f"{op_label} requires bfloat16 query/index_k, got query={query.dtype}, index_k={index_k.dtype}. "
            "Select 'eager' for other dtypes."
        )
    if n_heads not in _SUPPORTED_N_HEADS or head_dim not in _SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"{op_label} supports n_heads in {_SUPPORTED_N_HEADS} and head_dim in {_SUPPORTED_HEAD_DIMS}, "
            f"got n_heads={n_heads}, head_dim={head_dim}. Select 'eager' for other geometries."
        )

    import triton

    from ._deepinfer_triton import _triton_indexer_score_kernel

    rs = range_starts.to(device=query.device, dtype=torch.int32).contiguous()
    re = range_ends.to(device=query.device, dtype=torch.int32).contiguous()
    k_c = index_k.contiguous()
    q_chunk_size = eager.INDEXER_QUERY_CHUNK
    block_n = 64

    def _run_chunk(
        q_c: Tensor,
        w_c: Tensor,
        rs_c: Tensor,
        re_c: Tensor,
        cand_c: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        chunk_len = q_c.shape[1]
        scores = torch.empty((batch, chunk_len, num_keys), dtype=torch.float32, device=query.device)
        if batch * chunk_len > 0:
            grid = (batch * chunk_len, triton.cdiv(num_keys, block_n))
            with get_torch_device().device(query.device):
                _triton_indexer_score_kernel[grid](
                    q_c.contiguous(),
                    k_c,
                    w_c.contiguous(),
                    scores,
                    rs_c.contiguous(),
                    re_c.contiguous(),
                    chunk_len,
                    num_keys,
                    H=n_heads,
                    D=head_dim,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
        _, _, chunk_topk, chunk_emitted = select_topk_from_scores(
            scores,
            rs_c,
            re_c,
            topk,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=is_candidate_source,
            candidates=cand_c,
            inplace_mask=True,
        )
        return chunk_topk, chunk_emitted

    if seq_len <= q_chunk_size:
        topk_idxs, emitted = _run_chunk(query, weights, rs, re, candidates)
        return topk_idxs, None, emitted

    topk_chunks: list[Tensor] = []
    emitted_chunks: list[Tensor] = []
    for begin in range(0, seq_len, q_chunk_size):
        end = min(begin + q_chunk_size, seq_len)
        cand_c = None if candidates is None else candidates[:, begin:end]
        chunk_topk, chunk_emitted = _run_chunk(
            query[:, begin:end],
            weights[:, begin:end],
            rs[begin:end],
            re[begin:end],
            cand_c,
        )
        topk_chunks.append(chunk_topk)
        if chunk_emitted is not None:
            emitted_chunks.append(chunk_emitted)
    topk_idxs = torch.cat(topk_chunks, dim=1)
    emitted = torch.cat(emitted_chunks, dim=1) if emitted_chunks else None
    return topk_idxs, None, emitted
