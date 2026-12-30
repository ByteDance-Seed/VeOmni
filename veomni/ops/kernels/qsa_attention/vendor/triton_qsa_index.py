# Copyright 2025-2026 RadixArk, Inc.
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

# Adapted from RadixArk/miles (Apache-2.0), miles/kernels/attention/qsa/block_index.py
# at 843a78aa1c1d8921a704f3c0e7455799c28b716f. Modified for VeOmni: ROCm
# scheduling, compact token and block selections, and FP32 saved output.
# Miles NOTICE: This product includes software developed from Slime
# (https://github.com/THUDM/slime), Copyright 2025 Zhipu AI, licensed under
# the Apache License, Version 2.0.

"""Deterministic forward and reverse tile lists for ROCm QSA.

The query list holds each selected block once per query tile, with a bit per
query. The reverse list holds each query once per key tile, with a bit per
block. Prefix popcounts give entries their rank without sorting pairs.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor


_SCAN_CHUNK = 1024


class BlockIndex(NamedTuple):
    """Tensor-only metadata, so checkpointing and saved tensor hooks see all state."""

    q_offsets: Tensor
    q_key_start: Tensor
    q_bits: Tensor
    q_order: Tensor
    k_offsets: Tensor
    k_query: Tensor
    k_bits: Tensor
    block_start: Tensor
    block_len: Tensor


@triton.jit
def _seq_blocks_kernel(CU, FIRST_BLOCK, n_seqs, RATIO: tl.constexpr, CH: tl.constexpr):
    """FIRST_BLOCK[s]: blocks of the sequences before s, for s = 0 .. n_seqs (the last is the batch's count)."""
    total = 0
    tl.store(FIRST_BLOCK, 0)
    for start in range(0, n_seqs, CH):
        seq = start + tl.arange(0, CH)
        mask = seq < n_seqs
        length = tl.load(CU + seq + 1, mask=mask, other=0) - tl.load(CU + seq, mask=mask, other=0)
        n_blocks = (length + RATIO - 1) // RATIO
        tl.store(FIRST_BLOCK + seq + 1, total + tl.cumsum(n_blocks, 0), mask=mask)
        total += tl.sum(n_blocks, 0)


@triton.jit
def _count_not_above(ARR, value, n, n_steps):
    """Per lane, how many of the ascending ``ARR[0 .. n)`` are <= ``value`` (binary search)."""
    lo = tl.zeros_like(value)
    hi = lo + n
    for _ in range(n_steps):
        active = lo < hi
        mid = (lo + hi) // 2
        not_above = tl.load(ARR + mid, mask=active, other=0) <= value
        lo = tl.where(active & not_above, mid + 1, lo)
        hi = tl.where(active & ~not_above, mid, hi)
    return lo


@triton.jit
def _grid_kernel(
    CU,
    FIRST_BLOCK,
    BLOCK_START,
    BLOCK_LEN,
    TAIL,
    ROW_FIRST,
    ROW_WHOLE,
    n_seqs,
    n_queries,
    block_cap,
    n_steps,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Map queries to their causal blocks and blocks to their packed token spans."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    last_seq = tl.maximum(n_seqs - 1, 0)
    row_mask = offs < n_queries
    seq = _count_not_above(CU + 1, offs, n_seqs, n_steps)
    seq = tl.minimum(seq, last_seq)
    pos = offs - tl.load(CU + seq, mask=row_mask, other=0)
    first = tl.load(FIRST_BLOCK + seq, mask=row_mask, other=0)
    tl.store(TAIL + offs, tl.where((pos + 1) % RATIO != 0, first + pos // RATIO, -1), mask=row_mask)
    tl.store(ROW_FIRST + offs, first, mask=row_mask)
    tl.store(ROW_WHOLE + offs, (pos + 1) // RATIO, mask=row_mask)
    block_mask = offs < block_cap
    seq = _count_not_above(FIRST_BLOCK + 1, offs, n_seqs, n_steps)
    real = block_mask & (seq < n_seqs)
    seq = tl.minimum(seq, last_seq)
    start = tl.load(CU + seq, mask=block_mask, other=0)
    start += (offs - tl.load(FIRST_BLOCK + seq, mask=block_mask, other=0)) * RATIO
    end = tl.load(CU + seq + 1, mask=block_mask, other=0)
    tl.store(BLOCK_START + offs, tl.where(real, start, 0), mask=block_mask)
    tl.store(BLOCK_LEN + offs, tl.where(real, tl.minimum(end - start, RATIO), 0), mask=block_mask)


@triton.jit
def _span_bits(lo, hi, base, width: tl.constexpr):
    """Bits ``[lo, hi) - base`` of a ``width``-bit word starting at ``base``, as int32."""
    one = tl.full(lo.shape, 1, tl.int64)
    start = tl.minimum(tl.maximum(lo - base, 0), width).to(tl.int64)
    end = tl.minimum(tl.maximum(hi - base, 0), width).to(tl.int64)
    return (((one << end) - 1) & ~((one << start) - 1)).to(tl.int32)


@triton.jit
def _selectable(block, first, whole):
    """Ids a query may select: the whole blocks of its own sequence before it. Any other id is ignored."""
    return (block >= first) & (block < first + whole)


# The row stride alone does not guarantee alignment for vectorized loads.
@triton.jit(do_not_specialize=["stride_b"])
def _mark_kernel(
    BLOCKS,
    TAIL,
    ROW_FIRST,
    ROW_WHOLE,
    QMAP,
    KMAP,
    DENSE,
    stride_b,
    q_words,
    k_words,
    K: tl.constexpr,
    KP: tl.constexpr,
    WP: tl.constexpr,
    QT: tl.constexpr,
    NUK: tl.constexpr,
):
    """Mark selected (query tile, block) and (key tile, query) pairs."""
    query = tl.program_id(0)
    offs = tl.arange(0, KP)
    block = tl.load(BLOCKS + query.to(tl.int64) * stride_b + offs, mask=offs < K, other=-1)
    q_row = QMAP + (query // QT).to(tl.int64) * q_words
    k_bit = 1 << (query % 32)
    k_word = query // 32
    if TAIL is not None:
        first = tl.load(ROW_FIRST + query)
        whole = tl.load(ROW_WHOLE + query)
        valid = _selectable(block, first, whole)
        # The indexer returns distinct IDs, so a full prefix is a single range.
        dense = tl.sum(valid.to(tl.int32), 0) == whole
        tl.store(DENSE + query, dense.to(tl.int8))
        tail = tl.load(TAIL + query)
        end = first + whole + (tail >= 0).to(tl.int32)  # a dense row attends blocks [first, end)
        if dense:
            word = first // 32 + tl.arange(0, WP)
            bits = _span_bits(first, end, word * 32, 32)
            tl.atomic_or(q_row + word, bits, mask=bits != 0, sem="relaxed")
            for kt0 in range(first // NUK, (end - 1) // NUK + 1, KP):
                kt = kt0 + offs
                kt_mask = kt <= (end - 1) // NUK
                tl.atomic_or(KMAP + kt.to(tl.int64) * k_words + k_word, k_bit, mask=kt_mask, sem="relaxed")
            return
        if tail >= 0:
            tl.atomic_or(q_row + tail // 32, 1 << (tail % 32), sem="relaxed")
            tl.atomic_or(KMAP + (tail // NUK).to(tl.int64) * k_words + k_word, k_bit, sem="relaxed")
    else:
        valid = block >= 0
    block = tl.where(valid, block, 0)
    tl.atomic_or(q_row + block // 32, 1 << (block % 32), mask=valid, sem="relaxed")
    tl.atomic_or(KMAP + (block // NUK).to(tl.int64) * k_words + k_word, k_bit, mask=valid, sem="relaxed")


@triton.jit
def _popc(word):
    """Set bits of each int32 lane, in bit arithmetic: ROCm's libdevice has no popc."""
    x = word.to(tl.uint32, bitcast=True)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24).to(tl.int32)


@triton.jit
def _rank_row(MAP, BEFORE, COUNT, row, width, CH: tl.constexpr):
    base = row.to(tl.int64) * width
    total = 0
    for start in range(0, width, CH):
        offs = start + tl.arange(0, CH)
        ones = _popc(tl.load(MAP + base + offs, mask=offs < width, other=0))
        tl.store(BEFORE + base + offs, total + tl.cumsum(ones, 0) - ones, mask=offs < width)
        total += tl.sum(ones, 0)
    tl.store(COUNT + row, total)


@triton.jit
def _rank_kernel(QMAP, Q_BEFORE, Q_COUNT, KMAP, K_BEFORE, K_COUNT, n_q_tiles, q_words, k_words, CH: tl.constexpr):
    """Per bitmap row (query tiles, then key tiles): set bits in the words before each word, and in the row."""
    row = tl.program_id(0)
    if row < n_q_tiles:
        _rank_row(QMAP, Q_BEFORE, Q_COUNT, row, q_words, CH)
    else:
        _rank_row(KMAP, K_BEFORE, K_COUNT, row - n_q_tiles, k_words, CH)


@triton.jit
def _offsets(COUNT, OFFSETS, n, CH: tl.constexpr):
    tl.store(OFFSETS, 0)
    total = 0
    for start in range(0, n, CH):
        offs = start + tl.arange(0, CH)
        count = tl.load(COUNT + offs, mask=offs < n, other=0)
        tl.store(OFFSETS + offs + 1, total + tl.cumsum(count, 0), mask=offs < n)
        total += tl.sum(count, 0)


@triton.jit
def _offsets_kernel(Q_COUNT, Q_OFFSETS, K_COUNT, K_OFFSETS, n_q_tiles, n_k_tiles, CH: tl.constexpr):
    _offsets(Q_COUNT, Q_OFFSETS, n_q_tiles, CH)
    _offsets(K_COUNT, K_OFFSETS, n_k_tiles, CH)


@triton.jit
def _rank_in(MAP, BEFORE, OFFSETS, row, bit, words, mask):
    """Position of bit ``bit`` of row ``row`` in its CSR list: the set bits before it in the row's bitmap."""
    at = row.to(tl.int64) * words + bit // 32
    below = ((tl.full(bit.shape, 1, tl.int64) << (bit % 32)) - 1).to(tl.int32)
    word = tl.load(MAP + at, mask=mask, other=0)
    rank = tl.load(BEFORE + at, mask=mask, other=0) + _popc(word & below)
    return tl.load(OFFSETS + row, mask=mask, other=0) + rank


@triton.jit
def _fill_query_side(block, query, BLOCK_START, QMAP, Q_BEFORE, Q_OFFSETS, Q_KEY_START, Q_BITS, q_words, QT):
    valid = block >= 0
    block = tl.where(valid, block, 0)
    pos = _rank_in(QMAP, Q_BEFORE, Q_OFFSETS, query // QT + tl.zeros_like(block), block, q_words, valid)
    # Every contributor ORs the same key start (or query on the reverse
    # side) into a zeroed entry, but contributes a different mask bit.
    tl.atomic_or(Q_BITS + pos, 1 << (query % QT), mask=valid, sem="relaxed")
    start = tl.load(BLOCK_START + block, mask=valid, other=0)
    tl.atomic_or(Q_KEY_START + pos, start, mask=valid, sem="relaxed")


@triton.jit
def _fill_key_side(block, query, KMAP, K_BEFORE, K_OFFSETS, K_QUERY, K_BITS, k_words, NUK):
    valid = block >= 0
    block = tl.where(valid, block, 0)
    pos = _rank_in(KMAP, K_BEFORE, K_OFFSETS, block // NUK, query + tl.zeros_like(block), k_words, valid)
    tl.atomic_or(K_BITS + pos, 1 << (block % NUK), mask=valid, sem="relaxed")
    tl.atomic_or(K_QUERY + pos, query + tl.zeros_like(block), mask=valid, sem="relaxed")


@triton.jit(do_not_specialize=["stride_b"])  # as _mark_kernel
def _fill_kernel(
    BLOCKS,
    TAIL,
    ROW_FIRST,
    ROW_WHOLE,
    DENSE,
    BLOCK_START,
    QMAP,
    Q_BEFORE,
    Q_OFFSETS,
    Q_KEY_START,
    Q_BITS,
    KMAP,
    K_BEFORE,
    K_OFFSETS,
    K_QUERY,
    K_BITS,
    stride_b,
    n_queries,
    q_words,
    k_words,
    K: tl.constexpr,
    KP: tl.constexpr,
    QT: tl.constexpr,
    QTP: tl.constexpr,
    NUK: tl.constexpr,
):
    """Fill both lists. A single leader writes a tile of dense rows in one sequence."""
    query = tl.program_id(0)
    offs = tl.arange(0, KP)
    block = tl.load(BLOCKS + query.to(tl.int64) * stride_b + offs, mask=offs < K, other=-1)
    q_lists = (BLOCK_START, QMAP, Q_BEFORE, Q_OFFSETS, Q_KEY_START, Q_BITS, q_words, QT)
    k_lists = (KMAP, K_BEFORE, K_OFFSETS, K_QUERY, K_BITS, k_words, NUK)
    if TAIL is None:
        _fill_query_side(block, query, *q_lists)
        _fill_key_side(block, query, *k_lists)
    else:
        first = tl.load(ROW_FIRST + query)
        whole = tl.load(ROW_WHOLE + query)
        tail = tl.load(TAIL + query)
        end = first + whole + (tail >= 0).to(tl.int32)
        dense = tl.load(DENSE + query) != 0
        block = tl.where(_selectable(block, first, whole), block, -1)
        tail_lane = tl.where(offs == 0, tail, -1)
        # the query tile: dense rows of one sequence?
        tile = query // QT
        slot = tl.arange(0, QTP)
        row = tile * QT + slot
        row_mask = (slot < QT) & (row < n_queries)
        row_dense = tl.load(DENSE + row, mask=row_mask, other=0) != 0
        row_first = tl.load(ROW_FIRST + row, mask=row_mask, other=-1)
        row_end = row_first + tl.load(ROW_WHOLE + row, mask=row_mask, other=0)
        row_end += (tl.load(TAIL + row, mask=row_mask, other=-1) >= 0).to(tl.int32)
        tile_dense = tl.sum((row_mask & ~(row_dense & (row_first == first))).to(tl.int32), 0) == 0
        if tile_dense:
            if query % QT == 0:
                for e0 in range(0, tl.max(tl.where(row_mask, row_end - first, 0), 0), KP):
                    e = e0 + offs
                    covered = row_mask[None, :] & (e[:, None] < (row_end - first)[None, :])
                    bits = tl.sum(covered.to(tl.int32) << slot[None, :], 1)
                    pos = tl.load(Q_OFFSETS + tile) + e
                    tl.store(Q_BITS + pos, bits, mask=bits != 0)
                    tl.store(
                        Q_KEY_START + pos, tl.load(BLOCK_START + first + e, mask=bits != 0, other=0), mask=bits != 0
                    )
        else:
            if dense:
                for b0 in range(first, end, KP):
                    _fill_query_side(tl.where(b0 + offs < end, b0 + offs, -1), query, *q_lists)
            else:
                _fill_query_side(block, query, *q_lists)
                if tail >= 0:
                    _fill_query_side(tail_lane, query, *q_lists)
        if dense:
            for kt0 in range(first // NUK, (end - 1) // NUK + 1, KP):
                kt = kt0 + offs
                kt_mask = kt <= (end - 1) // NUK
                pos = _rank_in(KMAP, K_BEFORE, K_OFFSETS, kt, query + tl.zeros_like(kt), k_words, kt_mask)
                tl.store(K_BITS + pos, _span_bits(first, end, kt * NUK, NUK), mask=kt_mask)
                tl.store(K_QUERY + pos, query + tl.zeros_like(kt), mask=kt_mask)
        else:
            _fill_key_side(block, query, *k_lists)
            if tail >= 0:
                _fill_key_side(tail_lane, query, *k_lists)


def _block_grid(cu: Tensor, n_queries: int, block_cap: int, ratio: int):
    n_seqs = cu.numel() - 1
    first_block = cu.new_empty(n_seqs + 1)
    _seq_blocks_kernel[(1,)](cu, first_block, n_seqs, RATIO=ratio, CH=_SCAN_CHUNK)
    # Only the spans survive until backward; keep the row scratch separate.
    start, length = cu.new_empty((2, block_cap))
    tail, first, whole = cu.new_empty((3, n_queries))
    _grid_kernel[(triton.cdiv(max(n_queries, block_cap), _SCAN_CHUNK),)](
        cu,
        first_block,
        start,
        length,
        tail,
        first,
        whole,
        n_seqs,
        n_queries,
        block_cap,
        n_seqs.bit_length(),
        RATIO=ratio,
        BLOCK=_SCAN_CHUNK,
    )
    return start, length, tail, first, whole


def build_index(blocks, n_keys, cu, ratio, query_tile, key_tile):
    """Index token ids (ratio 1) or complete packed blocks plus their causal tails."""
    n, width = blocks.shape
    packed = ratio != 1
    cap = (n_keys + (ratio - 1) * (cu.numel() - 1)) // ratio if packed else n_keys
    nq, nk = triton.cdiv(n, query_tile), triton.cdiv(cap, key_tile)
    # Bound allocations from shapes; reading the actual list lengths back to
    # the host would synchronize every layer. Offsets bound all kernel reads.
    pairs = n * (width + int(packed))
    q_cap, k_cap = min(nq * cap, pairs), min(nk * n, pairs)
    if max(q_cap, k_cap) >= 2**31:
        raise ValueError("QSA tile lists exceed int32 offsets")
    if packed:
        start, length, tail, first, whole = _block_grid(cu, n, cap, ratio)
        dense = blocks.new_empty(n, dtype=torch.int8)
    else:
        # Token IDs already encode visibility, including noncausal rows.
        start = torch.arange(n_keys, dtype=torch.int32, device=blocks.device)
        length = blocks.new_ones(n_keys)
        tail = first = whole = dense = None

    # One bitmap per direction, then a prefix scan for each tile's CSR list.
    qw, kw = triton.cdiv(cap, 32), triton.cdiv(n, 32)
    sizes = (nq * qw, nk * kw)
    qmap, kmap = blocks.new_zeros(sum(sizes)).split(sizes)
    padded = triton.next_power_of_2(max(width, 1))
    _mark_kernel[(n,)](
        blocks,
        tail,
        first,
        whole,
        qmap,
        kmap,
        dense,
        blocks.stride(0),
        qw,
        kw,
        K=width,
        KP=padded,
        WP=triton.next_power_of_2(width // 32 + 3),
        QT=query_tile,
        NUK=key_tile,
    )
    q_before, k_before = blocks.new_empty(sum(sizes)).split(sizes)
    q_count, k_count = blocks.new_empty(nq + nk).split((nq, nk))
    _rank_kernel[(nq + nk,)](qmap, q_before, q_count, kmap, k_before, k_count, nq, qw, kw, CH=_SCAN_CHUNK)
    order = torch.argsort(q_count, descending=True, stable=True).int()
    q_offsets, k_offsets = blocks.new_empty(nq + nk + 2).split((nq + 1, nk + 1))
    _offsets_kernel[(1,)](q_count, q_offsets, k_count, k_offsets, nq, nk, CH=_SCAN_CHUNK)

    lists = blocks.new_zeros(2 * (q_cap + k_cap))
    q_start, k_query, q_bits, k_bits = lists.split((q_cap, k_cap, q_cap, k_cap))
    _fill_kernel[(n,)](
        blocks,
        tail,
        first,
        whole,
        dense,
        start,
        qmap,
        q_before,
        q_offsets,
        q_start,
        q_bits,
        kmap,
        k_before,
        k_offsets,
        k_query,
        k_bits,
        blocks.stride(0),
        n,
        qw,
        kw,
        K=width,
        KP=padded,
        QT=query_tile,
        QTP=triton.next_power_of_2(query_tile),
        NUK=key_tile,
    )
    return BlockIndex(q_offsets, q_start, q_bits, order, k_offsets, k_query, k_bits, start, length)
