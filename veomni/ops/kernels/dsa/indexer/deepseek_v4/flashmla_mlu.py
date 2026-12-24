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

"""DeepSeek-V4 Lightning Indexer with MLU FlashMLA."""

from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import Tensor

from ...topk import mask_unselectable_topk_indices


@torch.no_grad()
def wrapper(
    index_q: Tensor,
    index_k: Tensor,
    weights: Tensor,
    compress_ratio: int,
    topk: int,
    topk_indices: Tensor | None = None,
    cu_seqlen_ks: Tensor | None = None,
    cu_seqlen_ke: Tensor | None = None,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
    position_ids: Tensor | None = None,
    require_score_grad: bool = False,
) -> tuple[Tensor, Tensor]:
    """Select global compressed keys for full prefill or a shard of its queries."""
    if require_score_grad:
        raise NotImplementedError("flashmla_mlu does not support dsa_indexer_loss.")
    if topk_indices is not None:
        raise NotImplementedError("flashmla_mlu selects its own top-k indices.")
    if (cu_seqlen_ks is None) != (cu_seqlen_ke is None):
        raise ValueError("cu_seqlen_ks and cu_seqlen_ke must be provided together.")
    if cu_seqlen_ks is None and packed_sequence_slices and len(packed_sequence_slices) > 1:
        raise ValueError("Packed flashmla_mlu inputs require compressed causal ranges.")
    seq_len, batch, heads, dim = index_q.shape
    if cu_seqlen_ks is not None and (cu_seqlen_ks.shape != (seq_len,) or cu_seqlen_ke.shape != (seq_len,)):
        raise ValueError("flashmla_mlu requires one compressed key range per query.")
    if batch != 1 or heads not in (32, 64) or dim != 128:
        raise ValueError("flashmla_mlu requires B=1, H=32 or 64 and D=128.")
    if index_q.dtype != torch.bfloat16 or index_k.dtype != index_q.dtype:
        raise ValueError("flashmla_mlu requires BF16 indexer queries and keys.")
    width = min(topk, index_k.shape[0])
    if not width:
        shape = (batch, seq_len, 0)
        return index_q.new_empty(shape, dtype=torch.float32), index_q.new_empty(shape, dtype=torch.int32)
    if not 1 <= width <= 2048:
        raise ValueError("flashmla_mlu requires top-k in [1, 2048].")

    from flash_mla import indexer_forward_wrapper, indexer_top_k_wrapper

    q, k = index_q.transpose(0, 1).contiguous(), index_k.transpose(0, 1).contiguous()
    # Undo the model's FP32 scaling before restoring BF16 to preserve top-k selection.
    scale = heads**-0.5 * dim**-0.5
    w = (weights.transpose(0, 1).float() / scale).to(q.dtype).contiguous()
    pos = torch.arange(seq_len, device=q.device, dtype=torch.int32)
    slices = packed_sequence_slices
    sharded = cu_seqlen_ks is not None and (not slices or slices[-1][1] > seq_len)
    if sharded:
        # Ulysses partitions Q and its ranges, but keeps global K and packed boundaries.
        # FlashMLA aligns its causal mask to the right. Pad K so even row zero
        # can see every real key, then restrict top-k to each global [start, end).
        pad = (seq_len + compress_ratio - 1) // compress_ratio
        padded_k = F.pad(k, (0, 0, 0, pad))
        logits = indexer_forward_wrapper(q, padded_k.unsqueeze(2), w, ratio=compress_ratio, sm_scale=scale).scores[0]
        columns = torch.arange(logits.shape[1], device=q.device, dtype=torch.int32)
        logits.masked_fill_(columns < cu_seqlen_ks[:, None], -torch.inf)
        lengths = cu_seqlen_ke.clamp(0, k.shape[1])
    elif cu_seqlen_ks is None:
        if k.shape[1] != seq_len // compress_ratio or (
            position_ids is not None and not torch.equal(position_ids, pos[None])
        ):
            raise ValueError("flashmla_mlu requires full prefill with canonical positions.")
        lengths = (pos + 1) // compress_ratio
        logits = indexer_forward_wrapper(q, k.unsqueeze(2), w, ratio=compress_ratio, sm_scale=scale).scores[0]
    else:
        if (
            not slices
            or slices[-1][1] != seq_len
            or any(a != (slices[i - 1][1] if i else 0) or a >= b for i, (a, b) in enumerate(slices))
        ):
            raise ValueError("flashmla_mlu requires contiguous packed prefill slices covering all queries.")
        sizes = [b - a for a, b in slices]
        offsets = list(accumulate((n // compress_ratio for n in sizes), initial=0))
        if offsets[-1] != k.shape[1]:
            raise ValueError("Inconsistent packed compressed lengths.")
        cu_q = pos.new_tensor([0] + [b for _, b in slices])
        cu_k = pos.new_tensor(offsets)
        segment = torch.bucketize(pos, cu_q[1:], right=True)
        lengths = (pos - cu_q[segment] + 1) // compress_ratio
        if not torch.equal(cu_seqlen_ks, cu_k[segment]) or not torch.equal(cu_seqlen_ke, cu_seqlen_ks + lengths):
            raise ValueError("flashmla_mlu requires causal ranges matching the packed samples.")
        logits = indexer_forward_wrapper(
            q[0],
            k[0, :, None],
            w[0],
            ratio=compress_ratio,
            sm_scale=scale,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max(sizes),
            max_seqlen_k=max(sizes) // compress_ratio,
        ).scores

    size = min(width, logits.shape[1])
    selected = indexer_top_k_wrapper(logits, lengths.int(), size)
    ids = selected.indices
    if sharded:
        # A short range can leave masked prefix slots in the top-k result.
        ids = mask_unselectable_topk_indices(selected["values"], ids)
    elif cu_seqlen_ks is not None:
        ids = torch.where(ids >= 0, ids + cu_seqlen_ks[:, None].int(), -1)
    values = selected["values"].masked_fill(ids < 0, -torch.inf)
    if size < width:
        ids = F.pad(ids, (0, width - size), value=-1)
        values = F.pad(values, (0, width - size), value=-torch.inf)
    return values[None], ids[None]
