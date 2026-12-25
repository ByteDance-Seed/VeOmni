# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Pack both orientations of a native MXFP8 FSDP shard in one pass."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rceil(bits, axis: tl.constexpr):
    # Positive FP32 bit patterns sort by magnitude, with NaNs above infinity.
    peak = tl.max(bits, axis)
    # For a BF16 maximum m * 2**e, ceil(log2(maximum / 448)) is
    # e - 8 plus one iff m > 1.75. The exponent bias carries through.
    exponent = (peak >> 23) - 8 + ((peak & 0x7FFFFF) > 0x600000).to(tl.int32)
    exponent = tl.maximum(exponent, 0)
    exponent = tl.where(peak == 0x7F800000, 254, exponent)
    exponent = tl.where(peak > 0x7F800000, 255, exponent)
    # Match torchao's zero-exponent and non-finite reciprocal rules.
    inverse = tl.where(exponent == 0, 1.0, tl.exp2(127.0 - exponent))
    # exp2 can flush the subnormal reciprocal for an infinite block maximum.
    inverse = tl.where(exponent == 254, 2.0**-127, inverse)
    return exponent, tl.where(exponent == 255, float("nan"), inverse)


@triton.jit
def _pack(X, Row, RowScale, Col, ColScale, width, BLOCK: tl.constexpr):
    # Hook registration guarantees complete blocks in both dimensions.
    tile = tl.program_id(0)
    rows = (tile // (width // BLOCK)).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    cols = tile % (width // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    offsets = rows[:, None] * width + cols[None, :]
    x = tl.load(X + offsets).to(tl.bfloat16).to(tl.float32)
    bits = tl.abs(x).to(tl.int32, bitcast=True)
    row_scale, row_inv = _rceil(bits, 1)
    col_scale, col_inv = _rceil(bits, 0)
    tl.store(RowScale + rows * (width // BLOCK) + tile % (width // BLOCK), row_scale)
    tl.store(ColScale + (tile // (width // BLOCK)).to(tl.int64) * width + cols, col_scale)
    tl.store(Row + offsets, tl.clamp(x * row_inv[:, None], -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL))
    tl.store(Col + offsets, tl.clamp(x * col_inv[None, :], -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL))


def pack_mxfp8(local: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return contiguous uint8 data and scales per orientation for a validated SM100+ shard."""
    rows, cols = local.shape
    block = 32
    row = torch.empty_like(local, dtype=torch.float8_e4m3fn)
    col = torch.empty_like(row)
    row_scale = local.new_empty((rows, cols // block), dtype=torch.uint8)
    col_scale = local.new_empty((rows // block, cols), dtype=torch.uint8)
    _pack[(local.numel() // (block * block),)](local, row, row_scale, col, col_scale, cols, block, num_warps=1)
    return row.view(torch.uint8), row_scale, col.view(torch.uint8), col_scale
