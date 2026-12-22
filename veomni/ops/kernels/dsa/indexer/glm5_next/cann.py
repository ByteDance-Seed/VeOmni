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
valid token, so left padding, a non-empty indexer cache and other out-of-contract
shapes raise an explicit ``ValueError`` pointing at
``dsa_indexer_implementation='eager'`` instead of silently falling back.

When ``seq_len < index_topk`` (fewer complete pools than the top-k capacity) the
fused contract selects every visible complete pool unconditionally. That case is
handled host-side in ``O(S * K)`` by building the causal ``{0..row}`` token sets
directly, without quadratic scoring or calling the kernel.
"""

from __future__ import annotations

import torch
from torch import Tensor

from . import eager


# The kernel's tiling only accepts these; anything else is refused.
_SUPPORTED_HEAD_DIMS = frozenset({128, 512})
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})

_OP = None


def _cann_ops():
    """Return the public ``cann_ops_transformer.ops`` namespace.

    CANN releases moved the op subpackages between versions; importing the
    top-level ``ops`` namespace keeps this row working across both the flat
    and tree layouts (for example CANN 9.1 and 9.3).
    """
    try:
        from cann_ops_transformer import ops
    except ImportError as exc:
        raise ImportError(
            "cann GLM k-pool indexer requires the cann_ops_transformer package; "
            "use dsa_indexer_implementation='eager' instead."
        ) from exc
    return ops


def is_available() -> bool:
    """Return whether the installed CANN exposes the ``pool_key_indexer`` op."""
    try:
        ops = _cann_ops()
    except (ImportError, AttributeError):
        return False
    return callable(getattr(ops, "pool_key_indexer", None))


def _pool_key_indexer():
    global _OP
    if _OP is None:
        ops = _cann_ops()
        kernel = getattr(ops, "pool_key_indexer", None)
        if not callable(kernel):
            raise ImportError(
                "cann GLM k-pool indexer requires the cann_ops_transformer pool_key_indexer op "
                "(validated on CANN 9.3.0 weekly B086); use dsa_indexer_implementation='eager' instead."
            )
        _OP = kernel
    return _OP


def _usable_pool_count(pool_keys: Tensor, visible_tokens: Tensor, index_kpool: int) -> int:
    """Return the number of complete pools the fused kernel should score.

    The model pools with ``ceil(kv_len / kpool)`` entries and marks a trailing
    partial pool invalid; its tokens are appended by the tail helper instead.
    Excluding that structural trailing pool here lets the common non-multiple
    sequence length use the fused row without inspecting device values.
    """
    kv_len = visible_tokens.shape[-1]
    num_pools = pool_keys.shape[1]
    complete_pools = kv_len // index_kpool
    if kv_len % index_kpool and num_pools == complete_pools + 1:
        return complete_pools
    return num_pools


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
    attention_mask_is_all_ones: bool | None = None,
    pool_layout_is_canonical: bool | None = None,
) -> str | None:
    """Return why the fused path cannot run, or ``None`` when it can.

    ``attention_mask_is_all_ones`` is the host-side padding flag propagated from
    the model boundary / collator. ``pool_layout_is_canonical`` is the separate
    host-side guarantee (passed by the model) that ``pool_valid`` is complete and
    ``pool_indices`` follow the contiguous zero-based layout. Skipping the
    value-based pool checks requires that explicit layout flag; the mask hint
    alone never bypasses them. Callers that omit a hint fall back to inspecting
    the tensors for validation.
    """
    del weights_raw  # any dtype is accepted; the kernel takes the query's
    batch_size, seq_len = q.shape[:2]
    if not always_tail:
        return "index_kpool_always_select_tail is off"
    if q.shape[-1] not in _SUPPORTED_HEAD_DIMS:
        return f"index_head_dim={q.shape[-1]} is not in {sorted(_SUPPORTED_HEAD_DIMS)}"
    if abs(sm_scale - q.shape[-1] ** -0.5) > 1e-12:
        return f"sm_scale={sm_scale} is not head_dim**-0.5; the kernel hard-codes it"
    if index_kpool < 2:
        return "index_kpool must be at least 2"
    if index_topk <= 0:
        return "index_topk must be positive"
    if index_topk % index_kpool:
        return "index_topk is not a multiple of index_kpool"
    if q.dtype not in _SUPPORTED_DTYPES:
        return f"q dtype {q.dtype} is not bf16/fp16"
    # Pooling must start at token 0 and the visibility mask must be plain causal.
    if visible_tokens.shape[-1] != seq_len:
        return "indexer cache is non-empty (kv_len != q_len)"
    if attention_mask_is_all_ones is None:
        if not bool(attention_mask.all()) or not bool(valid_keys.all()):
            return "sequence has padding"
    elif not attention_mask_is_all_ones:
        return "sequence has padding"
    usable_pools = _usable_pool_count(pool_keys, visible_tokens, index_kpool)
    if usable_pools != seq_len // index_kpool:
        return f"only {usable_pools} complete pools for {seq_len} tokens, expected {seq_len // index_kpool}"
    if pool_layout_is_canonical is not True:
        if not bool(pool_valid[:, :usable_pools].all()):
            return "an incomplete pool survived pooling"
        expected = torch.arange(usable_pools * index_kpool, device=pool_indices.device)
        expected = expected.view(1, usable_pools, index_kpool).expand(batch_size, usable_pools, index_kpool)
        if not torch.equal(pool_indices[:, :usable_pools], expected):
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
    attention_mask_is_all_ones: bool | None = None,
    pool_layout_is_canonical: bool | None = None,
) -> Tensor:
    """Fused k-pool selection; refuses out-of-contract calls explicitly.

    The arguments and the return value are ``eager.wrapper``'s. ``sm_scale`` is
    unused here because ``pool_key_indexer`` hard-codes ``D**-0.5``; the guard
    below keeps that honest. An unsupported call raises ``ValueError`` naming
    the eager alternative instead of silently falling back.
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
        attention_mask_is_all_ones=attention_mask_is_all_ones,
        pool_layout_is_canonical=pool_layout_is_canonical,
    )
    if reason is not None:
        raise ValueError(f"cann glm5_next dsa_indexer cannot run: {reason}; use dsa_indexer_implementation='eager'.")

    batch_size, seq_len = q.shape[:2]
    usable_pools = _usable_pool_count(pool_keys, visible_tokens, index_kpool)
    output_width = index_topk + index_kpool - 1
    if usable_pools < index_topk // index_kpool:
        # Every visible complete pool is selected when the sequence is shorter
        # than the top-k capacity; the causal token set is {0..row} under the
        # fused unpadded/uncached/always-tail contract, so no scoring or kernel
        # call is needed.
        tokens = torch.arange(seq_len, dtype=torch.int32, device=q.device).view(1, 1, seq_len)
        rows = torch.arange(seq_len, dtype=torch.int32, device=q.device).view(1, seq_len, 1)
        out = torch.full((batch_size, seq_len, output_width), -1, dtype=torch.int32, device=q.device)
        out[:, :, :seq_len] = tokens.masked_fill(tokens > rows, -1)
        return out.masked_fill(~attention_mask[..., None], -1)

    tail = torch.full(
        (batch_size,),
        seq_len % index_kpool,
        dtype=torch.int64,
        device=q.device,
    )
    # Size-1 batch dims keep the sliced parent stride even through `.contiguous()`,
    # but the kernel checks axis-0 stride; clone in contiguous format forces it.
    # Cast to the query dtype: under autocast / fp32 LayerNorm, pool_keys follows
    # k_norm's dtype while q follows wq_b's.
    pool_keys_k = pool_keys[:, :usable_pools].to(q.dtype).clone(memory_format=torch.contiguous_format).unsqueeze(2)
    indices, _ = _pool_key_indexer()(
        q.contiguous(),
        pool_keys_k,
        weights_raw.to(q.dtype).contiguous(),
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
    out = eager._append_visible_tail(pools, visible_tokens, valid_keys, index_kpool)
    out = out[..., :output_width]
    return out.masked_fill(~attention_mask[..., None], -1).to(torch.int32)
