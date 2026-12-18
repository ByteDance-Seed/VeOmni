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

"""GLM-5.3-Flash k-pool indexer selection, eager reference.

``Glm5NextTextIndexer`` does not score single keys: it groups keys into pools of
``index_kpool`` tokens, scores the pools, keeps the best
``index_topk // index_kpool`` of them, re-expands those pools into raw token
indices and finally appends the tokens of the incomplete trailing pool.

This row owns the *selection* stage only. The caller has already built

* ``pool_keys``    ``[B, P, D]``   -- one weighted-average key per complete pool,
* ``pool_indices`` ``[B, P, k]``   -- the absolute token ids of each complete pool,
* ``pool_valid``   ``[B, P]``      -- whether the pool has all ``k`` tokens,
* ``visible_tokens`` ``[B, S, kv_len]`` -- causal + padding visibility mask,
* ``valid_keys``   ``[B, kv_len]`` -- per-key padding mask (``first_key`` source),
* ``weights_raw``  ``[B, S, H]``   -- ``weights_proj`` output *before* the

``1/sqrt(H)`` head scaling, which this row applies.

The returned width is ``index_topk + index_kpool - 1`` when the incomplete tail
is appended and ``index_topk`` otherwise, matching
``Glm5NextTextIndexer.forward``. Unselectable entries are ``-1``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _append_visible_tail(
    topk_indices: Tensor,
    visible_tokens: Tensor,
    valid_keys: Tensor,
    index_kpool: int,
) -> Tensor:
    """Append the current incomplete pool as raw token indices. See the model docs."""
    if (max_tail_width := index_kpool - 1) == 0:
        return topk_indices

    batch_size, _, kv_length = visible_tokens.shape
    device = visible_tokens.device

    first_key = torch.where(
        valid_keys.any(-1),
        valid_keys.long().argmax(-1),
        torch.full((batch_size,), kv_length, dtype=torch.long, device=device),
    )
    visible_count = visible_tokens.sum(-1, dtype=torch.long)
    tail_count = visible_count.remainder(index_kpool)
    tail_offsets = torch.arange(max_tail_width, device=device)

    tail_start = first_key[:, None] + visible_count - tail_count
    tail_indices = tail_start[..., None] + tail_offsets

    tail_valid = (tail_offsets[None, None, :] < tail_count[..., None]) & tail_indices.lt(kv_length)

    kv_idx = tail_indices.clamp(0, kv_length - 1)
    tail_visible = visible_tokens.gather(dim=-1, index=kv_idx)

    tail_indices = tail_indices.masked_fill(~(tail_valid & tail_visible), -1)
    return torch.cat([topk_indices, tail_indices], dim=-1)


def wrapper(
    q: Tensor,
    pool_keys: Tensor,
    pool_indices: Tensor,
    pool_valid: Tensor,
    weights_raw: Tensor,
    visible_tokens: Tensor,
    valid_keys: Tensor,
    attention_mask: Tensor,
    *,
    index_topk: int,
    index_kpool: int,
    sm_scale: float,
    always_tail: bool,
    attention_mask_is_all_ones: bool | None = None,
    pool_layout_is_canonical: bool | None = None,
) -> Tensor:
    """Score the k-pools, take the top ``index_topk // index_kpool`` and expand them.

    ``q`` is ``[B, S, H, D]``, ``pool_keys`` ``[B, P, D]``, ``pool_indices``
    ``[B, P, index_kpool]``, ``pool_valid`` ``[B, P]``, ``weights_raw``
    ``[B, S, H]``, ``visible_tokens`` ``[B, S, kv_len]``, ``valid_keys``
    ``[B, kv_len]`` and ``attention_mask`` ``[B, S]``. Returns ``[B, S, W]``
    ``torch.int32``, ``W = index_topk (+ index_kpool - 1)``.

    ``attention_mask_is_all_ones`` / ``pool_layout_is_canonical`` are the
    host-side hints the fused sibling row consumes; the eager math already has
    the tensors and ignores them.
    """
    del attention_mask_is_all_ones, pool_layout_is_canonical
    batch_size, seq_len = q.shape[:2]
    kv_len = visible_tokens.shape[-1]

    # Score across pools, not on a per token basis. [B, S, H, P]
    scores = torch.matmul(q.float(), pool_keys.transpose(-1, -2).float().unsqueeze(1))
    scores = F.relu(scores * sm_scale)

    # Weight per head and sum across heads: [B, S, 1, H] @ [B, S, H, P] -> [B, S, P]
    heads = q.shape[2]
    weights = weights_raw.float() * (heads**-0.5)
    index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)

    # A pool is selectable only if its final token is visible to the query.
    pool_end = pool_indices[..., -1].clamp(0, kv_len - 1)
    pool_visible = visible_tokens.gather(
        dim=-1,
        index=pool_end[:, None, :].expand(batch_size, seq_len, -1),
    )
    valid_candidates = pool_visible & pool_valid[:, None]

    index_scores = index_scores.masked_fill(~valid_candidates, torch.finfo(index_scores.dtype).min)

    select_k = min(index_topk // index_kpool, index_scores.shape[-1])

    selected = index_scores.topk(select_k, dim=-1).indices
    batch_idx = torch.arange(batch_size, device=q.device)[:, None, None]

    selected_valid = valid_candidates.gather(-1, selected)
    selected_indices = pool_indices[batch_idx, selected]

    # Convert selected pools back into raw tokens: [B, S, K, k] -> [B, S, K * k]
    topk_indices = selected_indices.flatten(-2)
    topk_indices = topk_indices.masked_fill(
        ~selected_valid[..., None].expand_as(selected_indices).flatten(-2),
        -1,
    )

    output_width = index_topk
    if always_tail:
        topk_indices = _append_visible_tail(topk_indices, visible_tokens, valid_keys, index_kpool)
        output_width += index_kpool - 1  # expanded tail size maximum

    # Pad so we fill up with invalid entries instead of gathered selections.
    topk_indices = F.pad(topk_indices, (0, output_width - topk_indices.shape[-1]), value=-1)
    topk_indices = topk_indices[..., :output_width]
    topk_indices = topk_indices.masked_fill(~attention_mask[..., None], -1)

    return topk_indices.to(torch.int32)
