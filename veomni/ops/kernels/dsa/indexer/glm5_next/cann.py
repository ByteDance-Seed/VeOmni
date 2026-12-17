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

"""GLM-5.3-Flash k-pool indexer selection on Ascend CANN.

``cann_ops_transformer`` ships ``pool_key_indexer``: one fused kernel that
scores pools of keys, applies the causal mask, takes the top ``topk //
pool_size`` pools, expands them back to token ids and appends the sequence's
incomplete tail. The pool half is exactly the stage this row owns, so the row is
a call plus two translations:

* GLM's ``weights_proj`` output is stored *before* the ``1/sqrt(H)`` head
  scaling (the eager row applies it); ``pool_key_indexer`` applies it itself, so
  the raw weights go in.
* the tail is **not** taken from the kernel. GLM appends the *current* pool's
  visible tokens per query row -- for query 0 that is token 0 -- while the kernel
  appends only the sequence's last incomplete pool, which is empty for every row
  before it. So the row keeps the kernel's ``index_topk`` pool slots and rebuilds
  the tail with ``eager._append_visible_tail``, which also keeps one
  implementation of the tail. Verified token-set-exact per row against the eager
  row on 910B3.

Why this row exists at all: the eager selection materialises the
``[B, S, H, S/index_kpool]`` fp32 score tensor, i.e. ``32*S^2`` bytes. At the
checkpoint widths (H=32, D=128, kpool=4, topk=2048) that is 1.5 / 6.1 / 24.1 GB
at S=4096 / 8192 / 16384, which is what blocks 32K training. The fused kernel
peaks at 0.12 / 0.18 / 0.31 GB (measured on 910B3; the single-op selection stage
is 2.96x / 3.16x at S=2048 / 4096 on CANN 9.3.0 B086).

Not every call is expressible: the kernel pools from token 0 and maps query row
``i`` onto pool row ``i`` (``mask_mode=3``). GLM's pooling starts at the first
valid token, so left padding and a non-empty indexer cache fall back to the
eager row, which stays the numerical reference.
"""

from __future__ import annotations

import torch
from torch import Tensor

from . import eager


# The kernel's tiling only accepts these; anything else falls back to eager.
_SUPPORTED_HEAD_DIMS = frozenset({128, 512})
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})

_OP = None


def _pool_key_indexer():
    global _OP
    if _OP is None:
        from cann_ops_transformer.ops.attention.pool_key_indexer.pool_key_indexer import (
            pool_key_indexer,
        )

        _OP = pool_key_indexer
    return _OP


def _fallback_reason(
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
) -> str | None:
    """Return why the fused path cannot run, or ``None`` when it can."""
    del weights_raw  # any dtype is accepted; the kernel takes the query's
    batch_size, seq_len = q.shape[:2]
    if not always_tail:
        return "index_kpool_always_select_tail is off"
    if q.shape[-1] not in _SUPPORTED_HEAD_DIMS:
        return f"index_head_dim={q.shape[-1]} is not in {sorted(_SUPPORTED_HEAD_DIMS)}"
    if abs(sm_scale - q.shape[-1] ** -0.5) > 1e-12:
        return f"sm_scale={sm_scale} is not head_dim**-0.5; the kernel hard-codes it"
    if index_kpool < 2 or index_topk % index_kpool:
        return "index_topk is not a multiple of index_kpool"
    if q.dtype not in _SUPPORTED_DTYPES:
        return f"q dtype {q.dtype} is not bf16/fp16"
    # Pooling must start at token 0 and the visibility mask must be plain causal.
    if visible_tokens.shape[-1] != seq_len:
        return "indexer cache is non-empty (kv_len != q_len)"
    if not bool(attention_mask.all()) or not bool(valid_keys.all()):
        return "sequence has padding"
    num_pools = pool_keys.shape[1]
    if num_pools < index_topk // index_kpool:
        return f"only {num_pools} complete pools, need {index_topk // index_kpool}"
    if not bool(pool_valid.all()):
        return "an incomplete pool survived pooling"
    expected = torch.arange(num_pools * index_kpool, device=pool_indices.device)
    expected = expected.view(1, num_pools, index_kpool).expand(batch_size, num_pools, index_kpool)
    if not torch.equal(pool_indices, expected):
        return "pool_indices are not the contiguous 0-based layout"
    return None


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
) -> Tensor:
    """Fused k-pool selection; falls back to the eager row when out of contract.

    The arguments and the return value are ``eager.wrapper``'s. ``sm_scale`` is
    unused here because ``pool_key_indexer`` hard-codes ``D**-0.5``; the guard
    below keeps that honest.
    """
    reason = _fallback_reason(
        q,
        pool_keys,
        pool_indices,
        pool_valid,
        weights_raw,
        visible_tokens,
        valid_keys,
        attention_mask,
        index_topk=index_topk,
        index_kpool=index_kpool,
        sm_scale=sm_scale,
        always_tail=always_tail,
    )
    if reason is not None:
        return eager.wrapper(
            q,
            pool_keys,
            pool_indices,
            pool_valid,
            weights_raw,
            visible_tokens,
            valid_keys,
            attention_mask,
            index_topk=index_topk,
            index_kpool=index_kpool,
            sm_scale=sm_scale,
            always_tail=always_tail,
        )

    batch_size, seq_len = q.shape[:2]
    tail = torch.full(
        (batch_size,),
        seq_len % index_kpool,
        dtype=torch.int64,
        device=q.device,
    )
    indices, _ = _pool_key_indexer()(
        q,
        pool_keys.unsqueeze(2),
        weights_raw.to(q.dtype),
        tail,
        layout_q="BSND",
        layout_k="BSND",
        topk=index_topk,
        pool_size=index_kpool,
        mask_mode=3,
        quant_mode=-1,
        return_value=False,
        sparse_indices_mode=0,
    )
    # ``indices`` is ``[expanded pools | the trailing incomplete pool]``. GLM's
    # tail is per query row -- it appends the *current* pool's visible tokens,
    # which for query 0 is token 0 itself -- while the kernel only appends the
    # sequence's last incomplete pool. So keep the pool half and rebuild the
    # tail with the eager helper to stay identical to the reference.
    pools = indices[..., :index_topk].to(torch.int64)
    output_width = index_topk + index_kpool - 1 if always_tail else index_topk
    out = eager._append_visible_tail(pools, visible_tokens, valid_keys, index_kpool)
    out = out[..., :output_width]
    return out.masked_fill(~attention_mask[..., None], -1).to(torch.int32)
