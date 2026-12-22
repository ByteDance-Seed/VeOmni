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

"""DeepSeek-V4 sparse attention with MLU FlashMLA."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ...sparse_indices import CompressedCandidates, build_sparse_attention_indices


class _SparseAttention(torch.autograd.Function):
    """Connect the two FlashMLA entry points to PyTorch autograd."""

    @staticmethod
    def forward(ctx, q, kv, ids, sink, scale):
        """Keep FlashMLA's original LSE for its backward call."""
        from flash_mla import flash_mla_sparse_fwd

        out, _, lse = flash_mla_sparse_fwd(q, kv, ids, scale, 512, sink)
        ctx.save_for_backward(q, kv, ids, sink, out, lse)
        ctx.scale = scale
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, dout, _):
        """Delegate query, shared KV and sink gradients to FlashMLA."""
        from flash_mla import sparse_attention_backward_wrapper

        q, kv, ids, sink, out, lse = ctx.saved_tensors
        grads = sparse_attention_backward_wrapper(q, kv, out, dout.contiguous(), lse, sink, ids, ctx.scale)
        return grads["dq"], grads["dkv"], None, grads["d_sink"], None


def wrapper(
    q: Tensor,
    ori_kv: Tensor,
    cmp_kv: Tensor | None,
    attn_sink: Tensor,
    position_ids: Tensor,
    *,
    sliding_window: int,
    compress_ratio: int,
    candidates: CompressedCandidates | None = None,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
    query_offset: int = 0,
    attention_mask: Tensor | None = None,
    sm_scale: float | None = None,
    return_lse: bool = False,
    dropout: float = 0.0,
    return_attn_weights: bool = False,
    topk_idxs: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run sparse MQA on MLU, preserving repeated candidate slots and empty rows."""
    if dropout or return_attn_weights:
        raise ValueError("flashmla_mlu requires dropout=0 and does not support output_attentions=True.")
    if q.shape[0] != 1 or q.shape[2:] != (64, 512) or q.dtype != torch.bfloat16:
        raise ValueError("flashmla_mlu requires BF16 queries with shape [1, S, 64, 512].")
    kv = ori_kv if cmp_kv is None else torch.cat((ori_kv, cmp_kv), dim=1)
    if kv.shape[0] != 1 or kv.shape[-1] != 512 or kv.dtype != q.dtype or not kv.shape[1]:
        raise ValueError("flashmla_mlu requires nonempty BF16 KV with shape [1, T, 512].")
    if topk_idxs is None:
        topk_idxs = build_sparse_attention_indices(
            position_ids=position_ids,
            sliding_window=sliding_window,
            kv_len=ori_kv.shape[1],
            compressed_len=0 if cmp_kv is None else cmp_kv.shape[1],
            candidates=candidates,
            query_offset=query_offset,
            attention_mask=attention_mask,
        )
    if not topk_idxs.shape[-1] or topk_idxs.shape[:2] != q.shape[:2]:
        raise ValueError("flashmla_mlu requires a nonempty candidate list per query.")
    ids = topk_idxs[0].int()
    ids = torch.where((ids >= 0) & (ids < kv.shape[1]), ids, -1)
    # FlashMLA backward only visits as many candidate slots as there are KV rows.
    if ids.shape[-1] > kv.shape[1]:
        kv = F.pad(kv, (0, 0, 0, ids.shape[-1] - kv.shape[1]))
    valid = (ids >= 0).any(-1, keepdim=True)
    # FlashMLA backward needs one valid key even for rows with zero gradient.
    ids[:, :1] = torch.where(valid, ids[:, :1], 0)
    sink = attn_sink.float().contiguous()
    scale = q.shape[-1] ** -0.5 if sm_scale is None else sm_scale
    out, lse = _SparseAttention.apply(
        q[0].contiguous(), kv[0, :, None].contiguous(), ids[:, None].contiguous(), sink, scale
    )
    out = out.masked_fill(~valid[:, :, None], 0)[None]
    if not return_lse:
        return out
    folded = torch.where(valid, torch.logaddexp(lse, sink.detach()), sink.detach())
    return out, folded[None] * math.log2(math.e)
