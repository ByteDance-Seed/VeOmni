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

"""GLM sparse MLA on Ascend CANN (``cann_ops_transformer`` sparse FlashMLA).

The operator consumes an explicit candidate list per query row and, in the
``ori_mask_mode=0`` configuration, applies no mask of its own: every listed
index is visible. GLM's indexer already decides *which* positions are visible,
so this row is a layout translation -- but not an identity: the indexer emits
the selected k-pools in score order, as ``index_topk`` pool slots with ``-1``
wherever a pool was not selected, and appends the incomplete tail pool last.
The operator instead reads the **first** ``ori_topk_length`` entries as the
live set, so ``_canonical_indices`` rewrites each row to ascending live indices
with ``-1`` in the tail. Skipping that rewrite is not a small numerical
deviation: it makes the operator read ``-1`` as an index and return NaN
(measured at S=512).

Why packed TND and not BSND
---------------------------
Measured on CANN 9.3.0 / 910B3: with ``has_ori_kv=True`` the BSND path
*requires* ``ori_mask_mode=4`` and ``ori_win_left=127``, i.e. it hard-codes a
causal 128-key sliding window and rejects ``(-1, -1)``. That cannot represent
the model's unrestricted selection: against the eager fp32 golden it gives
``max_abs=1.2`` / ``cos=0.881``. The TND path accepts ``ori_mask_mode=0`` with
``(-1, -1)`` and matches the golden (``cos=0.999998``).

So this row always runs TND, with document boundaries taken from
``packed_sequence_slices`` (supplied by the collator for packed batches). A
batch element that is not packed becomes one TND document of its own. The
vendor helper is bypassed because it only takes the TND path for *more than
one* slice, whereas a single-document TND call is valid here.

Contract requirements, checked instead of silently degraded:

* ``qk_rope_head_dim == 0`` (true for the shipped checkpoint). The operator has
  no fused RoPE; a nonzero value is refused rather than dropped.
* no dense mask, no dropout, no inference cache, no attention weights.
* single shared KV head, head dim 512.

Backward is a ``torch.autograd.Function`` over ``sparse_flash_mla_grad``, the
same TND wiring validated against the eager golden; the operator registers no
autograd kernel itself.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache

import torch
from torch import Tensor


_HEAD_DIM = 512  # kv_lora_rank; the operator rejects anything else
_ORI_MASK_MODE = 0  # no window, no implicit causality: the index list decides
_NO_BOUNDARY = -1
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})

_CANN = None


def _cann():
    """Import ``cann_ops_transformer``'s public ops namespace lazily."""
    global _CANN
    if _CANN is None:
        try:
            from cann_ops_transformer import ops
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise ImportError(
                "cann GLM sparse attention requires the cann_ops_transformer package; "
                "use the eager implementation instead."
            ) from exc
        _CANN = ops
    return _CANN


@lru_cache(maxsize=1)
def _supports_sparse_index_rows() -> bool:
    """Return whether this CANN exposes the TND sparse-row FlashMLA contract.

    GLM needs ``ori_mask_mode=0`` with per-row ``ori_topk_length`` so the index
    list is the only visibility source. CANN 9.1 ships the flat
    ``ops/sparse_flash_mla.py``: on A2/A3 it accepts only ``ori_mask_mode=4``
    (a fixed sliding window) and reserves ``ori_topk_length``. The tree-layout
    op (validated on CANN 9.3.0 weekly B086) supports the sparse-row contract.
    """
    try:
        return importlib.util.find_spec("cann_ops_transformer.ops.attention") is not None
    except (ImportError, AttributeError, ValueError):
        return False


def is_available() -> bool:
    """Return whether the installed CANN exposes the GLM sparse FlashMLA contract."""
    try:
        ops = _cann()
    except (ImportError, AttributeError):
        return False
    if not all(
        callable(getattr(ops, name, None))
        for name in (
            "sparse_flash_mla_metadata",
            "sparse_flash_mla",
            "sparse_flash_mla_grad_metadata",
            "sparse_flash_mla_grad",
        )
    ):
        return False
    return _supports_sparse_index_rows()


def _metadata_dict(lengths: Tensor, cu: Tensor, topk: int, max_len: int) -> dict:
    return dict(
        ori_topk_length=lengths,
        max_seqlen_cmp_kv=0,
        # The sparse-row contract (ori_mask_mode=0 + ori_topk_length) selects
        # the per-row sparse list with ``ori_topk=topk``. CANN 9.1's flat op on
        # A2/A3 reserves ori_topk and only accepts the sliding-window mode 4;
        # see ``_supports_sparse_index_rows``.
        ori_topk=topk,
        cmp_topk=0,
        cmp_ratio=1,
        ori_mask_mode=_ORI_MASK_MODE,
        cmp_mask_mode=0,
        ori_win_left=_NO_BOUNDARY,
        ori_win_right=_NO_BOUNDARY,
        layout_q="TND",
        layout_kv="TND",
        has_ori_kv=True,
        has_cmp_kv=False,
        cu_seqlens_q=cu,
        cu_seqlens_ori_kv=cu,
        batch_size=cu.numel() - 1,
        max_seqlen_q=max_len,
        max_seqlen_ori_kv=max_len,
    )


class _SparseFlashMla(torch.autograd.Function):
    """Explicit TND forward/backward over ``sparse_flash_mla``."""

    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        kv: Tensor,
        idx: Tensor,
        lengths: Tensor,
        cu: Tensor,
        max_len: int,
        scale: float,
    ) -> Tensor:
        """Run the forward kernel over canonical TND inputs and keep its context."""
        ops = _cann()
        heads = q.shape[1]
        meta = ops.sparse_flash_mla_metadata(
            heads, 1, _HEAD_DIM, **_metadata_dict(lengths, cu, idx.shape[-1], max_len)
        )
        sinks = torch.full((heads,), float("-inf"), dtype=torch.float32, device=q.device)
        out, lse = ops.sparse_flash_mla(
            q,
            ori_kv=kv,
            ori_sparse_indices=idx,
            sinks=sinks,
            cu_seqlens_q=cu,
            cu_seqlens_ori_kv=cu,
            ori_topk_length=lengths,
            metadata=meta,
            softmax_scale=scale,
            cmp_ratio=1,
            ori_mask_mode=_ORI_MASK_MODE,
            cmp_mask_mode=0,
            ori_win_left=_NO_BOUNDARY,
            ori_win_right=_NO_BOUNDARY,
            layout_q="TND",
            layout_kv="TND",
            topk_value_mode=1,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(q, kv, idx, lengths, out, lse, sinks, cu)
        ctx.max_len = max_len
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout: Tensor):
        """Run the gradient kernel against the saved forward context."""
        ops = _cann()
        q, kv, idx, lengths, out, lse, sinks, cu = ctx.saved_tensors
        heads = q.shape[1]
        grad_meta = ops.sparse_flash_mla_grad_metadata(
            heads, 1, _HEAD_DIM, **_metadata_dict(lengths, cu, idx.shape[-1], ctx.max_len)
        )
        dq, dkv, *_ = ops.sparse_flash_mla_grad(
            q,
            dout.contiguous(),
            out,
            lse,
            ori_kv=kv,
            ori_sparse_indices=idx,
            ori_topk_length=lengths,
            sinks=sinks,
            cu_seqlens_q=cu,
            cu_seqlens_ori_kv=cu,
            metadata=grad_meta,
            softmax_scale=ctx.scale,
            cmp_ratio=1,
            ori_mask_mode=_ORI_MASK_MODE,
            cmp_mask_mode=0,
            ori_win_left=_NO_BOUNDARY,
            ori_win_right=_NO_BOUNDARY,
            layout_q="TND",
            layout_kv="TND",
        )
        return dq, dkv, None, None, None, None, None


def _document_bounds(batch: int, seq_len: int, packed_sequence_slices) -> list[tuple[int, int]]:
    """Flatten ``[B, S]`` into TND slices, honouring the collator's packing."""
    if packed_sequence_slices is None:
        return [(b * seq_len, (b + 1) * seq_len) for b in range(batch)]
    slices = [(int(start), int(end)) for start, end in packed_sequence_slices]
    total = batch * seq_len
    if not slices:
        raise ValueError("cann GLM sparse attention got an empty packed_sequence_slices.")
    if any(end <= start for start, end in slices):
        raise ValueError(f"cann GLM sparse attention got an empty packed slice: {slices}.")
    if slices[0][0] != 0 or slices[-1][1] != total:
        raise ValueError(
            "cann GLM sparse attention needs packed_sequence_slices to span the whole packed sequence; "
            f"got start={slices[0][0]} end={slices[-1][1]} for {total} tokens."
        )
    if any(slices[i][1] != slices[i + 1][0] for i in range(len(slices) - 1)):
        raise ValueError(f"cann GLM sparse attention got non-contiguous packed slices: {slices}.")
    return slices


def _canonical_indices(indices: Tensor) -> Tensor:
    """Rewrite GLM's index rows into the layout the operator actually reads.

    ``indices`` is ``[T, K]`` with ``-1`` for unused slots and document-local
    values. The operator takes the **first** ``ori_topk_length`` entries of a row
    as the live set, while GLM's indexer emits ``index_topk`` k-pool slots
    (``-1`` wherever a pool was not selected) followed by the incomplete tail
    pool, with the pools in score order. On a 512-token document every pool slot
    is ``-1``, so the live indices start at offset 2048: 384 of 512 rows would
    carry a ``-1`` inside the live prefix and the layer comes back NaN.

    Softmax over the selected set does not depend on its order, so sorting the
    live indices and pushing ``-1`` to the tail is a pure relabelling -- and it
    is the layout validated against the eager golden on CANN 9.3.0 / 910B3.

    The sort runs in **float32, not in the index dtype**. On Ascend, ``sort`` over
    int32/int64 is two orders of magnitude slower than over float32: measured on
    910B3 / CANN 9.3.0, ``[2048, 2048]`` costs 110 ms as int32 and 0.23 ms as
    float32, at every index width (2048 .. 2080), so it is the dtype and not the
    alignment. This one line *was* the cost of the wrapper: at S=512 the call
    took 52.6 ms of which 48.4 ms was this sort, against 3.4 ms of kernel.
    Sorting in float32 made the same call 3.7 ms. Every index is below
    ``2**24`` (``seq_len`` is far smaller), so the round trip is exact, and the
    sentinel is ``finfo(float32).max`` -- above every index and a value an index
    cannot take. ``-1.0`` is exactly representable in float32, so the sorted
    sentinels become ``-1`` in the same pass as the int32 cast.
    """
    sentinel = torch.finfo(torch.float32).max
    keyed = indices.to(torch.float32).masked_fill(indices < 0, sentinel)
    keyed = keyed.sort(dim=-1).values
    return keyed.masked_fill(keyed >= sentinel, -1.0).to(torch.int32)


def wrapper(
    q_pe: Tensor,
    k_pe: Tensor,
    kv_cache: Tensor,
    q_nope_absorbed: Tensor,
    topk_indices: Tensor,
    *,
    softmax_scale: float | None = None,
    attention_mask: Tensor | None = None,
    use_cache: bool = False,
    training: bool = False,
    attention_dropout: float = 0.0,
    return_attn_weights: bool = False,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
) -> Tensor:
    """Run CANN sparse FlashMLA over GLM's absorbed MLA latents.

    ``q_nope_absorbed`` is ``[B, S, H, 512]`` and ``kv_cache`` the MQA
    ``[B, S, 1, 512]`` latent; ``topk_indices`` is ``[B, S, K]`` with ``-1`` for
    unused slots in any order (``_canonical_indices`` normalises the layout).
    ``packed_sequence_slices`` carries the document boundaries of a packed batch
    and must span the whole ``[B, S]`` grid. Returns ``[B, S, H, 512]``.
    """
    rope_q, rope_k = q_pe.shape[-1], k_pe.shape[-1]
    if rope_q or rope_k:
        raise ValueError(
            "cann GLM sparse attention has no fused RoPE and cannot consume q_pe/k_pe: "
            f"got q_pe {tuple(q_pe.shape)} and k_pe {tuple(k_pe.shape)}. "
            "The operator expects qk_rope_head_dim=0; use the eager implementation."
        )
    if return_attn_weights:
        raise ValueError("cann GLM sparse attention does not return attention weights; use the eager implementation.")
    if use_cache:
        raise ValueError(
            "cann GLM sparse attention does not support an inference KV cache; use the eager implementation."
        )
    if attention_mask is not None:
        raise ValueError(
            "cann GLM sparse attention takes no dense mask: causality and document isolation must already "
            "be encoded in topk_indices. A surviving mask means padding or a custom mask, which requires "
            "the eager implementation."
        )
    if training and attention_dropout:
        raise ValueError("cann GLM sparse attention requires attention_dropout=0.")

    if not isinstance(q_nope_absorbed, Tensor) or q_nope_absorbed.dim() != 4:
        raise ValueError(
            "cann GLM sparse attention expects q_nope_absorbed [B, S, H, 512]; "
            f"got shape {tuple(q_nope_absorbed.shape) if isinstance(q_nope_absorbed, Tensor) else type(q_nope_absorbed).__name__}."
        )
    if not isinstance(kv_cache, Tensor) or kv_cache.dim() != 4:
        raise ValueError(
            "cann GLM sparse attention expects kv_cache [B, S, 1, 512]; "
            f"got shape {tuple(kv_cache.shape) if isinstance(kv_cache, Tensor) else type(kv_cache).__name__}."
        )
    batch, seq_len, heads, head_dim = q_nope_absorbed.shape
    if head_dim != _HEAD_DIM:
        raise ValueError(f"cann GLM sparse attention expects head dim {_HEAD_DIM}, got {head_dim}.")
    if kv_cache.shape[0] != batch:
        raise ValueError(f"cann GLM sparse attention expects kv_cache batch {batch}, got {kv_cache.shape[0]}.")
    if kv_cache.shape[1] != seq_len:
        raise ValueError(
            "cann GLM sparse attention requires one KV row per query row; "
            f"got {seq_len} queries over {kv_cache.shape[1]} rows."
        )
    if kv_cache.shape[2] != 1:
        raise ValueError(f"cann GLM sparse attention expects a single shared KV head, got {kv_cache.shape[2]}.")
    if kv_cache.shape[3] != _HEAD_DIM:
        raise ValueError(f"cann GLM sparse attention expects kv_cache head dim {_HEAD_DIM}, got {kv_cache.shape[3]}.")
    if q_nope_absorbed.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"cann GLM sparse attention requires q_nope_absorbed bf16/fp16, got {q_nope_absorbed.dtype}.")
    if kv_cache.dtype != q_nope_absorbed.dtype:
        raise ValueError(
            "cann GLM sparse attention requires q_nope_absorbed and kv_cache to share a dtype; "
            f"got {q_nope_absorbed.dtype} and {kv_cache.dtype}."
        )
    if q_pe.dim() != 4 or tuple(q_pe.shape) != (batch, seq_len, heads, rope_q):
        raise ValueError(
            f"cann GLM sparse attention expects q_pe [{batch}, {seq_len}, {heads}, {rope_q}], got {tuple(q_pe.shape)}."
        )
    if k_pe.dim() != 4 or tuple(k_pe.shape) != (batch, seq_len, 1, rope_k):
        raise ValueError(
            f"cann GLM sparse attention expects k_pe [{batch}, {seq_len}, 1, {rope_k}], got {tuple(k_pe.shape)}."
        )
    if not _supports_sparse_index_rows():
        raise RuntimeError(
            "cann GLM sparse attention requires a CANN build with TND sparse FlashMLA "
            "(ori_mask_mode=0 + ori_topk_length; validated on CANN 9.3.0 weekly B086). "
            "CANN 9.1 only supports ori_mask_mode=4 on A2/A3; "
            "use dsa_attention_implementation='eager' or upgrade CANN."
        )

    indices = topk_indices
    if indices.dim() == 4:
        if indices.shape[2] != 1:
            raise ValueError(f"cann GLM sparse attention expects one index head, got {indices.shape[2]}.")
        indices = indices.squeeze(2)
    if indices.dim() != 3 or indices.shape[0] != batch or indices.shape[1] != seq_len:
        raise ValueError(
            f"cann GLM sparse attention expects topk_indices [B, S, K] matching {batch}x{seq_len}, "
            f"got {tuple(topk_indices.shape)}."
        )
    indices = indices.reshape(batch * seq_len, -1)
    if indices.dtype != torch.int32:
        indices = indices.to(torch.int32)
    indices = _canonical_indices(indices)

    slices = _document_bounds(batch, seq_len, packed_sequence_slices)
    device = q_nope_absorbed.device
    boundaries = torch.tensor([0, *[end for _, end in slices]], dtype=torch.int32, device=device)
    max_len = max(end - start for start, end in slices)

    q = q_nope_absorbed.reshape(batch * seq_len, heads, head_dim).contiguous()
    kv = kv_cache.reshape(batch * seq_len, 1, head_dim).contiguous()
    idx = indices.unsqueeze(1).contiguous()  # TND wants [T, 1, K]
    # TND metadata wants [T, 1]; idx is [T, 1, K], so sum over the last axis.
    lengths = idx.ge(0).sum(-1, dtype=torch.int32)
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale

    out = _SparseFlashMla.apply(q, kv, idx, lengths, boundaries, max_len, scale)
    return out.reshape(batch, seq_len, heads, head_dim)
