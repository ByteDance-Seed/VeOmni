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

    batch, seq_len, n_heads, head_dim = query.shape
    num_keys = int(index_k.shape[1])
    topk = min(index_topk, num_keys)

    if (
        return_scores
        or not IS_CUDA_AVAILABLE
        or not _HAS_TRITON
        or not query.is_cuda
        or query.dtype != torch.bfloat16
        or index_k.dtype != torch.bfloat16
        or num_keys <= 0
        or topk <= 0
        or n_heads not in (16, 32, 64)
        or head_dim not in (64, 128)
    ):
        return eager.wrapper(
            query,
            index_k,
            weights,
            range_starts,
            range_ends,
            index_topk,
            return_scores=return_scores,
            candidate_block_size=candidate_block_size,
            candidate_topk_blocks=candidate_topk_blocks,
            is_candidate_source=is_candidate_source,
            candidates=candidates,
        )

    import triton

    from ._deepinfer_triton import _triton_indexer_score_kernel

    rs = range_starts.to(device=query.device, dtype=torch.int32).contiguous()
    re = range_ends.to(device=query.device, dtype=torch.int32).contiguous()
    scores = torch.empty((batch, seq_len, num_keys), dtype=torch.float32, device=query.device)
    if batch * seq_len > 0:
        block_n = 64
        grid = (batch * seq_len, triton.cdiv(num_keys, block_n))
        with get_torch_device().device(query.device):
            _triton_indexer_score_kernel[grid](
                query.contiguous(),
                index_k.contiguous(),
                weights.contiguous(),
                scores,
                rs,
                re,
                seq_len,
                num_keys,
                H=n_heads,
                D=head_dim,
                BLOCK_N=block_n,
                num_warps=4,
            )

    _, _, topk_idxs, emitted = select_topk_from_scores(
        scores,
        rs,
        re,
        topk,
        candidate_block_size=candidate_block_size,
        candidate_topk_blocks=candidate_topk_blocks,
        is_candidate_source=is_candidate_source,
        candidates=candidates,
        inplace_mask=True,
    )
    return topk_idxs, None, emitted
