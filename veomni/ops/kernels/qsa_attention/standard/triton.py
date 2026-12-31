# Copyright 2026 ByteDance Ltd. and/or its affiliates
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

"""VeOmni QSA training adapter for AMD ROCm."""

import torch
from torch import Tensor

from .....utils import logging
from . import eager


logger = logging.get_logger(__name__)


def wrapper(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selected_indices: Tensor,
    *,
    scaling: float,
    dropout: float = 0.0,
    attention_mask: Tensor | None = None,
    block_size: int = 1,
    cu_seqlens: Tensor | None = None,
    sp_size: int = 1,
) -> tuple[Tensor, Tensor | None]:
    """Apply BF16 QSA to BHSD inputs, returning BSHD and no attention weights.

    By default ``selected_indices[B,S,K]`` contains global token IDs with
    -1 padding, just like TileLang. The Qwen indexer may instead pass complete
    packed block IDs with an explicit ``block_size``; only that form appends
    the partial causal block. Valid IDs must be unique within each row.
    """
    if attention_mask is not None:
        raise ValueError("Triton QSA requires no attention_mask")
    if block_size == 1 and cu_seqlens is not None:
        raise ValueError("Token selections already encode packed boundaries")
    if dropout and block_size == 1:
        logger.warning_once("Triton QSA has no dropout path; falling back to eager QSA.")
        return eager.wrapper(query, key, value, selected_indices, scaling=scaling, dropout=dropout)
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Triton QSA requires rank-4 inputs and matching key/value shapes")
    batch, heads, rows, dim = query.shape
    if key.size(0) != batch or key.size(-1) != dim or min(batch, heads, rows, key.size(1), key.size(2)) < 1:
        raise ValueError("Triton QSA requires nonempty Q/K/V with matching batch and head dimensions")
    if heads % key.size(1) or heads // key.size(1) > 64:
        raise ValueError("Query heads must be divisible by KV heads with at most 64 heads per group")
    if dim not in (16, 32, 64, 128, 256):
        raise ValueError("Triton QSA requires a power-of-two head dim from 16 to 256")
    if any(x.dtype != torch.bfloat16 for x in (query, key, value)):
        raise TypeError("Triton QSA requires bfloat16 query, key and value")
    if selected_indices.ndim != 3 or selected_indices.shape[:2] != (batch, rows):
        raise ValueError("Triton QSA requires selected_indices with shape [batch, query length, topk]")
    if selected_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("Triton QSA requires int32 or int64 selected_indices")
    if any(t.device != query.device for t in (key, value, selected_indices)):
        raise ValueError("Triton QSA requires colocated inputs")
    if not query.is_cuda or torch.version.hip is None:
        raise ValueError("Triton QSA requires an AMD ROCm GPU")
    if block_size != 1:
        if block_size not in (2, 4) or batch != 1 or rows != key.size(2) or dropout:
            raise ValueError("Packed QSA needs one full sequence, block size 2 or 4 and zero dropout")
        if cu_seqlens is None:
            # Construct [0, rows] on device without a synchronous host copy.
            cu_seqlens = torch.arange(0, rows + 1, rows, device=query.device, dtype=torch.int32)
        if cu_seqlens.device != query.device or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise ValueError("Expected flat packed QSA boundaries on the query device")
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise TypeError("Packed QSA requires integer boundaries")
        torch._assert_async(
            (cu_seqlens[0] == 0) & (cu_seqlens[-1] == rows) & (cu_seqlens[1:] >= cu_seqlens[:-1]).all(),
            "Invalid packed QSA boundaries",
        )
        cu_seqlens = cu_seqlens.int().contiguous()

    # Packed int32 IDs are filtered against the segment in the kernel. Check
    # int64 before narrowing and avoid allocating a full [B, S, K] mask.
    if selected_indices.numel() and (block_size == 1 or selected_indices.dtype == torch.int64):
        low, high = torch.aminmax(selected_indices)
        torch._assert_async((low >= -1) & (high < key.size(2)), "Invalid QSA index")

    from ..vendor.triton_qsa import qsa_attention

    return qsa_attention(query, key, value, selected_indices, cu_seqlens, block_size, scaling, sp_size), None
