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

"""DeepSeek-V4 lighting indexer on Ascend CANN (``cann_ops_transformer``).

The ``dsa_indexer`` / ``deepseek_v4`` contract takes SBHD operands and returns
``(scores, indices)``. CANN reads BSND, or TND for a packed batch, and returns
``(indices, values)``. The model passes SBHD views of BSND tensors, so the
transposes below hand CANN the original storage without a copy.

CANN encodes visibility as a mask mode instead of per-query ranges. Mode 3
lets query row ``t`` see compressed entries ``[0, (t + 1) // compress_ratio)``,
which is the contract's default when ``cu_seqlen_ks`` / ``cu_seqlen_ke`` are
absent and, per packed segment, the ranges those segments imply when their
positions restart at 0. The kernel numbers a query row from
``kv_len - q_len``, where ``kv_len`` is the *pre-compression* length it
reconstructs as ``compressed_len * compress_ratio + cmp_residual_k``. Context
parallelism exploits that inference instead of an offset input it does not
have: see ``_select_context_parallel``, and ``_select_packed_context_parallel``
for the packed shards, which hand one TND call per-segment KV lengths longer
than their query segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import Tensor

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized


_SEGMENT_CAUSAL_MASK_MODE = 3


def _ops():
    from cann_ops_transformer import ops

    return ops


@lru_cache(maxsize=8)
def _causal_plan(
    num_heads: int,
    head_dim: int,
    top_k: int,
    batch: int,
    seq_len: int,
    compressed_len: int,
    compress_ratio: int,
    query_offset: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    # CANN takes the pre-compression remainder, not the compressed length. It
    # reconstructs ``kv_len`` as ``compressed_len * ratio + remainder`` and numbers
    # the first query row ``kv_len - seq_len``, so this is what lifts a shard onto
    # its global rows; off the context-parallel path the offset is zero.
    residual = torch.full((batch,), (query_offset + seq_len) % compress_ratio, dtype=torch.int32, device=device)
    metadata = _ops().lightning_indexer_metadata(
        num_heads,
        1,
        head_dim,
        top_k,
        cmp_residual_k=residual,
        batch_size=batch,
        max_seqlen_q=seq_len,
        max_seqlen_k=compressed_len,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
    )
    return residual, metadata


@dataclass(frozen=True)
class _PackedPlan:
    """TND metadata and the per-query ranges one set of packed boundaries implies."""

    compressed_len: int
    top_k: int
    range_starts: Tensor
    range_ends: Tensor
    cu_seqlens_q: Tensor
    cu_seqlens_k: Tensor
    residual: Tensor
    metadata: Tensor | None


@lru_cache(maxsize=8)
def _packed_ranges(
    slices: tuple[tuple[int, int], ...],
    compress_ratio: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, int]:
    """The causal range of every packed query row and the packed table width."""
    lengths = [end - start for start, end in slices]
    compressed = [length // compress_ratio for length in lengths]
    seq_len = slices[-1][1]
    repeats = torch.tensor(lengths, dtype=torch.long, device=device)
    segment_q = torch.repeat_interleave(
        torch.tensor([0, *accumulate(lengths)][:-1], dtype=torch.int32, device=device),
        repeats,
        output_size=seq_len,
    )
    range_starts = torch.repeat_interleave(
        torch.tensor([0, *accumulate(compressed)][:-1], dtype=torch.int32, device=device),
        repeats,
        output_size=seq_len,
    )
    rows = torch.arange(seq_len, dtype=torch.int32, device=device)
    return range_starts, range_starts + (rows - segment_q + 1) // compress_ratio, sum(compressed)


@lru_cache(maxsize=8)
def _tnd_plan(
    q_lengths: tuple[int, ...],
    kv_lengths: tuple[int, ...],
    compress_ratio: int,
    num_heads: int,
    head_dim: int,
    top_k: int,
    device: torch.device,
    needs_metadata: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """The TND boundaries one call's segments imply, and the metadata serving them.

    ``kv_lengths`` are pre-compression, so a segment may be longer than its query
    segment: that prefix is what a context-parallel shard adds. The kernel
    reconstructs ``kv_len = compressed_len * ratio + cmp_residual_k`` and numbers
    the segment's first query at ``kv_len - q_len``, which lands on its row
    inside the sample.
    """
    compressed = [kv_len // compress_ratio for kv_len in kv_lengths]
    cu_seqlens_q = torch.tensor([0, *accumulate(q_lengths)], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, *accumulate(compressed)], dtype=torch.int32, device=device)
    residual = torch.tensor([kv_len % compress_ratio for kv_len in kv_lengths], dtype=torch.int32, device=device)
    metadata = None
    if needs_metadata:
        metadata = _ops().lightning_indexer_metadata(
            num_heads,
            1,
            head_dim,
            top_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cmp_residual_k=residual,
            batch_size=len(q_lengths),
            max_seqlen_q=max(q_lengths),
            max_seqlen_k=max(compressed),
            layout_q="TND",
            layout_k="TND",
            mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
            cmp_ratio=compress_ratio,
        )
    return residual, cu_seqlens_q, cu_seqlens_k, metadata


@lru_cache(maxsize=8)
def _packed_plan(
    slices: tuple[tuple[int, int], ...],
    compress_ratio: int,
    num_heads: int,
    head_dim: int,
    width: int,
    device: torch.device,
) -> _PackedPlan:
    """Build TND metadata and the ranges it implies from host-side boundaries only."""
    lengths = [end - start for start, end in slices]
    compressed = [length // compress_ratio for length in lengths]
    top_k = min(width, max(compressed))
    # A single packed segment runs the causal row, which needs no metadata.
    residual, cu_seqlens_q, cu_seqlens_k, metadata = _tnd_plan(
        tuple(lengths), tuple(lengths), compress_ratio, num_heads, head_dim, top_k, device, len(slices) > 1
    )
    range_starts, range_ends, compressed_len = _packed_ranges(slices, compress_ratio, device)
    return _PackedPlan(
        compressed_len=compressed_len,
        top_k=top_k,
        range_starts=range_starts,
        range_ends=range_ends,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        residual=residual,
        metadata=metadata,
    )


def _select_causal(q: Tensor, k: Tensor, weights: Tensor, top_k: int, compress_ratio: int) -> tuple[Tensor, Tensor]:
    batch, seq_len, num_heads, head_dim = q.shape
    compressed_len = k.shape[1]
    if compressed_len != seq_len // compress_ratio:
        raise ValueError(
            "dsa_indexer deepseek_v4 cann derives causal visibility from the query row and needs "
            f"seq_len // compress_ratio compressed entries; got {compressed_len} for seq_len={seq_len}, "
            f"compress_ratio={compress_ratio}"
        )
    residual, metadata = _causal_plan(
        num_heads, head_dim, top_k, batch, seq_len, compressed_len, compress_ratio, 0, q.device
    )
    indices, values = _ops().lightning_indexer(
        q.to(torch.bfloat16).contiguous(),
        k.to(torch.bfloat16).unsqueeze(2).contiguous(),
        weights.float().contiguous(),
        top_k,
        cmp_residual_k=residual,
        metadata=metadata,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
        return_value=1,
    )
    return indices.reshape(batch, seq_len, top_k), values.reshape(batch, seq_len, top_k)


def _context_parallel_offset(local_seq_len: int) -> int | None:
    """This rank's first global query row, or ``None`` when CP is off.

    ``None`` keeps every other caller of the explicit-range path -- Ulysses,
    decode, non-canonical positions -- on the refusal ``_select_packed`` already
    raises, because none of them shards contiguous ``cp_rank * L`` blocks.
    """
    if not is_parallel_state_initialized():
        return None
    parallel_state = get_parallel_state()
    if not parallel_state.cp_enabled or parallel_state.ulysses_enabled:
        return None
    return parallel_state.cp_rank * local_seq_len


@lru_cache(maxsize=8)
def _context_parallel_range_ends(seq_len: int, query_offset: int, compress_ratio: int, device: torch.device) -> Tensor:
    """The ends canonical global position ids imply for a shard's query rows.

    Cached because the tensor is rebuilt otherwise on every layer, not because
    validating against it can be skipped: ``_select_context_parallel`` compares
    the caller's ranges with it on every call.
    """
    return ((query_offset + torch.arange(seq_len, device=device) + 1) // compress_ratio).to(torch.int32)


def _select_context_parallel(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    width: int,
    compress_ratio: int,
    query_offset: int,
    cu_seqlen_ks: Tensor,
    cu_seqlen_ke: Tensor,
) -> tuple[Tensor, Tensor]:
    """Select with CANN over the replicated compressed table from one CP shard.

    A CP rank owns queries ``[query_offset, query_offset + q_len)`` while the
    compressed table is all-gathered and global. The kernel has no offset input
    and numbers a query row from ``kv_len - q_len``, so the adapter narrows the
    table to the prefix this shard's last query can see,
    ``(query_offset + q_len) // compress_ratio`` rows, and passes the remainder
    of *that prefix* as ``cmp_residual_k``. The kernel then reconstructs
    ``kv_len = query_offset + q_len`` and starts numbering at ``query_offset``,
    which is exactly the global row of the local first query, so query ``t``
    sees ``[0, (query_offset + t + 1) // compress_ratio)``. Causal selection
    never reads past the last local query, so nothing is recomputed and no
    padding rows are scored; the narrowing is a slice of the gathered buffer, so
    only the canonical copy the operands need shrinks with it.
    """
    batch, seq_len, num_heads, head_dim = q.shape
    prefix_len = (query_offset + seq_len) // compress_ratio
    # A range table of the wrong width would be compared under broadcasting: a
    # zero-row shard of it compares equal to nothing and ``.all()`` then reports
    # agreement, while a batch axis would compare every query with row 0.
    for name, ranges in (("cu_seqlen_ks", cu_seqlen_ks), ("cu_seqlen_ke", cu_seqlen_ke)):
        if ranges.numel() != seq_len or ranges.shape[-1] != seq_len:
            raise ValueError(
                f"dsa_indexer deepseek_v4 cann under context parallelism needs one {name} per local "
                f"query row; got shape {tuple(ranges.shape)} for seq_len={seq_len}"
            )
    # The kernel never receives these ranges: it re-derives visibility from the
    # geometry, so a caller whose ranges disagree would be masked canonically
    # instead of refused. Every call therefore compares them with the ends the
    # global position ids imply; only that expected tensor is cached, because the
    # shard geometry is fixed at launch.
    expected_ends = _context_parallel_range_ends(seq_len, query_offset, compress_ratio, q.device)
    if not bool(((cu_seqlen_ks == 0) & (cu_seqlen_ke == expected_ends)).all()):
        raise ValueError(
            "dsa_indexer deepseek_v4 cann under context parallelism masks each local query from its "
            "global row, so cu_seqlen_ks/cu_seqlen_ke must be the ranges canonical global position_ids "
            f"imply for query rows [{query_offset}, {query_offset + seq_len}); use the eager or tilelang "
            "implementation otherwise"
        )
    if prefix_len == 0:
        empty = (batch, seq_len, 0)
        return q.new_empty(empty, dtype=torch.float32), q.new_empty(empty, dtype=torch.int32)
    top_k = min(width, prefix_len)
    residual, metadata = _causal_plan(
        num_heads,
        head_dim,
        top_k,
        batch,
        seq_len,
        prefix_len,
        compress_ratio,
        query_offset,
        q.device,
    )
    indices, values = _ops().lightning_indexer(
        q.to(torch.bfloat16).contiguous(),
        # ``contiguous()`` is a no-op on this narrowed prefix: torch ignores the
        # strides of the size-1 batch dimension, so the view keeps the gathered
        # buffer's leading stride and offset. The kernel compares strides
        # numerically, so the prefix is materialized into a canonical buffer.
        k[:, :prefix_len].to(torch.bfloat16).clone(memory_format=torch.contiguous_format).unsqueeze(2),
        weights.float().contiguous(),
        top_k,
        cmp_residual_k=residual,
        metadata=metadata,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
        return_value=1,
    )
    return indices.reshape(batch, seq_len, top_k), values.reshape(batch, seq_len, top_k)


def _select_packed(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    width: int,
    compress_ratio: int,
    cu_seqlen_ks: Tensor,
    cu_seqlen_ke: Tensor,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None,
) -> tuple[Tensor, Tensor]:
    batch, seq_len, num_heads, head_dim = q.shape
    if packed_sequence_slices is None:
        raise ValueError(
            "dsa_indexer deepseek_v4 cann takes query visibility from the query row or from "
            "packed_sequence_slices; explicit cu_seqlen_ks/cu_seqlen_ke without slices (Ulysses "
            "parallelism, decode, non-canonical position_ids) needs the eager or tilelang implementation"
        )
    slices = tuple((int(start), int(end)) for start, end in packed_sequence_slices)
    if batch != 1 or not slices or slices[0][0] != 0 or slices[-1][1] != seq_len:
        raise ValueError(
            "dsa_indexer deepseek_v4 cann needs batch size 1 and packed_sequence_slices spanning all "
            f"{seq_len} query rows; got batch={batch}, slices={slices}. A Ulysses shard keeps the "
            "packed slices global while holding one shard of the queries, so a packed Ulysses run "
            "needs the eager or tilelang implementation"
        )
    if cu_seqlen_ks.shape != (seq_len,) or cu_seqlen_ke.shape != (seq_len,):
        raise ValueError(
            f"Packed indexer ranges must have shape ({seq_len},), got "
            f"{tuple(cu_seqlen_ks.shape)} and {tuple(cu_seqlen_ke.shape)}"
        )
    plan = _packed_plan(slices, compress_ratio, num_heads, head_dim, width, q.device)
    if plan.compressed_len != k.shape[1]:
        raise ValueError(f"packed_sequence_slices imply {plan.compressed_len} compressed entries, got {k.shape[1]}")
    # Positions are not part of the contract; this is the one check that syncs with the host.
    if not bool(((cu_seqlen_ks == plan.range_starts) & (cu_seqlen_ke == plan.range_ends)).all()):
        raise ValueError(
            "dsa_indexer deepseek_v4 cann masks every packed segment causally from its first row, so "
            "cu_seqlen_ks/cu_seqlen_ke must be the ranges packed_sequence_slices imply (position_ids "
            "restarting at 0 in every segment); use the eager or tilelang implementation otherwise"
        )
    if plan.metadata is None:
        return _select_causal(q, k, weights, width, compress_ratio)

    indices, values = _ops().lightning_indexer(
        q[0].to(torch.bfloat16).contiguous(),
        k[0].to(torch.bfloat16).unsqueeze(1).contiguous(),
        weights[0].float().contiguous(),
        plan.top_k,
        cu_seqlens_q=plan.cu_seqlens_q,
        cu_seqlens_k=plan.cu_seqlens_k,
        cmp_residual_k=plan.residual,
        metadata=plan.metadata,
        layout_q="TND",
        layout_k="TND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
        return_value=1,
    )
    indices = indices.reshape(1, seq_len, plan.top_k)
    # TND indices address each segment's own compressed rows; the contract addresses
    # the packed buffer. ``output_idx_offset`` would do this on the device, but the
    # supported Atlas products reject it.
    indices = torch.where(indices >= 0, indices + plan.range_starts.view(1, -1, 1), indices)
    return indices, values.reshape(1, seq_len, plan.top_k)


def _select_packed_context_parallel(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    width: int,
    compress_ratio: int,
    query_offset: int,
    cu_seqlen_ks: Tensor,
    cu_seqlen_ke: Tensor,
    packed_sequence_slices: tuple[tuple[int, int], ...],
) -> tuple[Tensor, Tensor]:
    """Select with CANN over the replicated packed table from one CP shard.

    A CP rank owns queries ``[query_offset, query_offset + q_len)`` while the
    packed compressed table is all-gathered and global, so a packed sample may
    start before the shard. The kernel numbers a query row at ``kv_len - q_len``
    of its segment and reconstructs ``kv_len`` per segment, so every intersecting
    sample is handed to one TND call as a query segment plus the KV prefix rows
    its queries still see: it then numbers each segment's first local query at
    its row inside the sample, which restores the packed causal range. The
    samples a shard intersects own one contiguous run of the gathered table, and
    only the two boundary samples are truncated, so nothing needs reordering.
    """
    batch, seq_len, num_heads, head_dim = q.shape
    if batch != 1:
        raise ValueError(
            "dsa_indexer deepseek_v4 cann serves a packed context-parallel shard with one TND call, "
            f"which needs batch size 1; got batch={batch}"
        )
    if cu_seqlen_ks.shape != (seq_len,) or cu_seqlen_ke.shape != (seq_len,):
        raise ValueError(
            f"Packed indexer ranges must have shape ({seq_len},), got "
            f"{tuple(cu_seqlen_ks.shape)} and {tuple(cu_seqlen_ke.shape)}"
        )
    slices = tuple((int(start), int(end)) for start, end in packed_sequence_slices)
    range_starts, range_ends, compressed_len = _packed_ranges(slices, compress_ratio, q.device)
    if compressed_len != k.shape[1]:
        raise ValueError(f"packed_sequence_slices imply {compressed_len} compressed entries, got {k.shape[1]}")
    # The compressed table is replicated, so the ranges stay global and must be
    # the ones the rows this shard owns imply. A rank whose ranges were built
    # for another shard would still run, and mask from the wrong origin.
    if not bool(
        (
            (cu_seqlen_ks == range_starts[query_offset : query_offset + seq_len])
            & (cu_seqlen_ke == range_ends[query_offset : query_offset + seq_len])
        ).all()
    ):
        raise ValueError(
            "dsa_indexer deepseek_v4 cann masks every packed sample causally from its first row, so "
            "cu_seqlen_ks/cu_seqlen_ke must be the global ranges the local query rows' samples imply; "
            "use the eager or tilelang implementation otherwise"
        )

    compressed_starts: list[int] = []
    compressed_rows = 0
    for start, end in slices:
        compressed_starts.append(compressed_rows)
        compressed_rows += (end - start) // compress_ratio

    # Slices span the whole global sequence and this shard is a contiguous window of
    # it, so the samples below cover every local query row and their compressed rows
    # are gap-free.
    intersecting = [
        (start, max(start, query_offset), min(end, query_offset + seq_len), compressed_start)
        for (start, end), compressed_start in zip(slices, compressed_starts)
        if max(start, query_offset) < min(end, query_offset + seq_len)
    ]
    q_lengths = [last - first for _, first, last, _ in intersecting]
    kv_lengths = [last - start for start, _, last, _ in intersecting]
    compressed = [kv_len // compress_ratio for kv_len in kv_lengths]
    total = sum(compressed)
    if total == 0:
        # No compressed row is causally visible anywhere in this shard (every
        # intersecting sample is narrower than the rate or only its head falls
        # here): every selectable slot stays -1 / -inf, and the wrapper's padding
        # stays the single owner of the output width.
        empty = (batch, seq_len, 0)
        return q.new_empty(empty, dtype=torch.int32), q.new_empty(empty, dtype=torch.float32)
    top_k = min(width, max(compressed))
    residual, cu_seqlens_q, cu_seqlens_k, metadata = _tnd_plan(
        tuple(q_lengths), tuple(kv_lengths), compress_ratio, num_heads, head_dim, top_k, q.device, True
    )
    indices, values = _ops().lightning_indexer(
        q[0].to(torch.bfloat16).contiguous(),
        # The kernel rejects views: this narrowed table keeps the gathered buffer's
        # storage offset and row stride, which ``contiguous()`` leaves alone because
        # torch ignores the strides of size-1 dimensions. Materialize it instead.
        k[0, intersecting[0][3] : intersecting[0][3] + total]
        .to(torch.bfloat16)
        .clone(memory_format=torch.contiguous_format)
        .unsqueeze(1),
        weights[0].float().contiguous(),
        top_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cmp_residual_k=residual,
        metadata=metadata,
        layout_q="TND",
        layout_k="TND",
        mask_mode=_SEGMENT_CAUSAL_MASK_MODE,
        cmp_ratio=compress_ratio,
        return_value=1,
    )
    indices = indices.reshape(batch, seq_len, top_k)
    # TND selection addresses each segment's own compressed rows; the contract
    # addresses the packed table, so every row is lifted onto its own sample's
    # first compressed row. ``output_idx_offset`` would do this on the device, but
    # the supported Atlas products reject it.
    table_starts = torch.repeat_interleave(
        torch.tensor([item[3] for item in intersecting], dtype=torch.int32, device=q.device),
        torch.tensor(q_lengths, dtype=torch.long, device=q.device),
        output_size=seq_len,
    )
    indices = torch.where(indices >= 0, indices + table_starts.view(1, -1, 1), indices)
    return indices, values.reshape(batch, seq_len, top_k)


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
    positions_are_canonical: bool | None = None,
    require_score_grad: bool = False,
) -> tuple[Tensor, Tensor]:
    """Select compressed-KV entries with the CANN Lightning Indexer.

    ``index_q`` is ``[S, B, H, D]``, ``index_k`` is ``[S_kv, B, D]``,
    ``weights`` is ``[S, B, H]``, in any strides. Returns scores and indices
    with shape ``[B, S, min(topk, S_kv)]``. Unselectable slots hold index -1
    and score ``-inf``. The kernel is forward-only, so scores carry no gradient.
    Without cu_seqlen ranges it selects by query row. Pass
    ``positions_are_canonical=True`` only when ``position_ids`` is ``0..S-1``.
    """
    if require_score_grad:
        raise NotImplementedError(
            "dsa_indexer_loss is not implemented for the 'cann' dsa_indexer backend: "
            "the CANN Lightning Indexer is forward-only and does not backpropagate through "
            "per-slot scores. Set dsa_indexer_loss: false under model.model_config."
        )
    if topk_indices is not None:
        raise NotImplementedError(
            "dsa_indexer deepseek_v4 cann selects its own top-k; scoring supplied topk_indices "
            "needs the eager or tilelang implementation"
        )
    if (cu_seqlen_ks is None) != (cu_seqlen_ke is None):
        raise ValueError("cu_seqlen_ks and cu_seqlen_ke must be provided together")

    seq_len, batch = index_q.shape[:2]
    # Row-causal selection assumes positions 0..S-1. Comparing ``position_ids``
    # here would sync every CSA layer. The caller declares that layout instead.
    if cu_seqlen_ks is None and position_ids is not None and positions_are_canonical is not True:
        raise ValueError(
            "dsa_indexer deepseek_v4 cann selects by query row when no cu_seqlen ranges are given, "
            "so non-canonical position_ids need the eager or tilelang implementation. "
            "Pass positions_are_canonical=True only when position_ids is 0..S-1."
        )
    compressed_len = index_k.shape[0]
    q = index_q.transpose(0, 1)
    k = index_k.transpose(0, 1)
    w = weights.transpose(0, 1)
    if compressed_len == 0:
        empty = (batch, seq_len, 0)
        return q.new_empty(empty, dtype=torch.float32), q.new_empty(empty, dtype=torch.int32)

    width = min(topk, compressed_len)
    if cu_seqlen_ks is None:
        indices, values = _select_causal(q, k, w, width, compress_ratio)
    else:
        # Context parallelism supplies global ranges over its local query shard.
        # A packed CP shard also keeps global slices: they become the segment
        # boundaries of one TND call, whose KV segments carry the prefix rows
        # their queries still see. Everything else with explicit ranges falls
        # through to the packed path, which refuses the shapes it cannot express.
        query_offset = _context_parallel_offset(seq_len)
        if query_offset is not None and packed_sequence_slices is not None:
            indices, values = _select_packed_context_parallel(
                q, k, w, width, compress_ratio, query_offset, cu_seqlen_ks, cu_seqlen_ke, packed_sequence_slices
            )
        elif query_offset is not None:
            indices, values = _select_context_parallel(
                q, k, w, width, compress_ratio, query_offset, cu_seqlen_ks, cu_seqlen_ke
            )
        else:
            indices, values = _select_packed(
                q, k, w, width, compress_ratio, cu_seqlen_ks, cu_seqlen_ke, packed_sequence_slices
            )

    indices = indices.to(torch.int32)
    scores = values.float().masked_fill(indices < 0, float("-inf"))
    # TND caps K at the longest segment's compressed length.
    if indices.shape[-1] < width:
        pad = width - indices.shape[-1]
        indices = F.pad(indices, (0, pad), value=-1)
        scores = F.pad(scores, (0, pad), value=float("-inf"))
    return scores, indices
