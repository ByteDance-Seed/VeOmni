# Copyright 2026 Huawei Technologies Co., Ltd.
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
#
# Adapted from Ascend/MindSpeed-MM 19d10789, mindspeed_mm/fsdp/ops/addcmul/addcmul_triton.py.
"""Tiled HC injection for Ascend A3 with optional hidden and gate gradients."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _inject_forward(
    res_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    HIDDEN: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    rr = tl.arange(0, BLOCK_ROWS)
    hh = tl.arange(0, BLOCK_COLS)
    groups = tl.arange(0, BLOCK_GROUPS)
    TILES: tl.constexpr = triton.cdiv(HIDDEN, BLOCK_COLS)
    for task in range(tl.program_id(0), tl.cdiv(rows, BLOCK_ROWS) * TILES, tl.num_programs(0)):
        row = (task // TILES).to(tl.int64) * BLOCK_ROWS + rr
        col = (task % TILES) * BLOCK_COLS + hh
        x = tl.load(
            x_ptr + row[:, None] * HIDDEN + col[None, :], (row[:, None] < rows) & (col[None, :] < HIDDEN), other=0
        ).to(tl.float32)
        w = tl.load(
            w_ptr + row[:, None] * GROUPS + groups[None, :],
            (row[:, None] < rows) & (groups[None, :] < GROUPS),
            other=0,
        ).to(tl.float32)
        offsets = (row[:, None, None] * GROUPS + groups[None, :, None]) * HIDDEN + col[None, None, :]
        mask = (row[:, None, None] < rows) & (groups[None, :, None] < GROUPS) & (col[None, None, :] < HIDDEN)
        residual = tl.load(res_ptr + offsets, mask, other=0).to(tl.float32)
        product = (x[:, None, :] * w[:, :, None]).to(x_ptr.dtype.element_ty).to(tl.float32)
        tl.store(out_ptr + offsets, residual + product, mask)


@triton.jit(do_not_specialize=["rows"])
def _inject_backward(
    grad_ptr,
    x_ptr,
    w_ptr,
    dx_ptr,
    dw_ptr,
    rows,
    HIDDEN: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
):
    rr = tl.arange(0, BLOCK_ROWS)
    hh = tl.arange(0, BLOCK_COLS)
    TILES: tl.constexpr = triton.cdiv(HIDDEN, BLOCK_COLS)
    for task in range(tl.program_id(0), tl.cdiv(rows, BLOCK_ROWS) * TILES, tl.num_programs(0)):
        row = (task // TILES).to(tl.int64) * BLOCK_ROWS + rr
        tile = task % TILES
        col = tile * BLOCK_COLS + hh
        mask = (row[:, None] < rows) & (col[None, :] < HIDDEN)
        if NEED_W:
            x = tl.load(x_ptr + row[:, None] * HIDDEN + col[None, :], mask, other=0).to(tl.float32)
        if NEED_X:
            dx = tl.full((BLOCK_ROWS, BLOCK_COLS), 0, tl.float32)
        for group in tl.static_range(GROUPS):
            if NEED_X:
                w = tl.load(w_ptr + row * GROUPS + group, row < rows, other=0).to(tl.float32)
            grad = tl.load(grad_ptr + (row[:, None] * GROUPS + group) * HIDDEN + col[None, :], mask, other=0).to(
                tl.float32
            )
            # Match the input-dtype products that eager autograd reduces in FP32.
            if NEED_X:
                dx += (grad * w[:, None]).to(x_ptr.dtype.element_ty).to(tl.float32)
            if NEED_W:
                product = (grad * x).to(x_ptr.dtype.element_ty).to(tl.float32)
                tl.store(dw_ptr + (row * GROUPS + group) * TILES + tile, tl.sum(product, axis=1), row < rows)
        if NEED_X:
            tl.store(dx_ptr + row[:, None] * HIDDEN + col[None, :], dx, mask)


@triton.jit(do_not_specialize=["count"])
def _reduce_gate_grad(partials, dw_ptr, count, TILES: tl.constexpr, BLOCK: tl.constexpr, STEP: tl.constexpr):
    rr = tl.arange(0, BLOCK)
    tt = tl.arange(0, STEP)
    for start in range(tl.program_id(0) * BLOCK, count, tl.num_programs(0) * BLOCK):
        row = start.to(tl.int64) + rr
        acc = tl.full((BLOCK, STEP), 0, tl.float32)
        for tile in range(triton.cdiv(TILES, STEP)):
            part = tile * STEP + tt
            mask = (row[:, None] < count) & (part[None, :] < TILES)
            acc += tl.load(partials + row[:, None] * TILES + part[None, :], mask, other=0)
        tl.store(dw_ptr + row, tl.sum(acc, axis=1), row < count)


def _a3_forward(residual, x, w, out, cores):
    rows, hidden = x.shape
    groups = w.shape[-1]
    block_groups = triton.next_power_of_2(groups)
    block_cols = min(256 if block_groups == 16 else 512, triton.next_power_of_2(hidden))
    budget = 4096 if block_groups == 16 else 8192
    block_rows = min(16, budget // (block_groups * block_cols))
    grid = min(cores, triton.cdiv(rows, block_rows) * triton.cdiv(hidden, block_cols))
    _inject_forward[(grid,)](
        residual,
        x,
        w,
        out,
        rows,
        hidden,
        groups,
        block_rows,
        block_cols,
        block_groups,
        num_stages=2,
        multibuffer=True,
        enable_fp_fusion=False,
    )


def _a3_backward(grad, x, w, dx, dw, cores, need_x, need_w):
    rows, hidden = x.shape
    groups = w.shape[-1]
    # Bound live intermediates for the 192 KiB unified buffer on A3.
    block_cols = min(4096 if groups <= 4 else 1024, triton.next_power_of_2(hidden))
    block_rows = min(8, (8192 if groups <= 4 else 4096) // block_cols)
    tiles = triton.cdiv(hidden, block_cols)
    grid = min(cores, triton.cdiv(rows, block_rows) * tiles)
    # Qwen4-Exp (C=4, H=2560) writes dw directly in the main backward kernel.
    reduce_dw = need_w and tiles > 1
    partials = torch.empty((w.numel(), tiles), device=x.device, dtype=torch.float32) if reduce_dw else dw
    options = dict(num_stages=1, multibuffer=False, enable_fp_fusion=False)
    _inject_backward[(grid,)](
        grad,
        x,
        w,
        dx,
        partials,
        rows,
        hidden,
        groups,
        block_rows,
        block_cols,
        need_x,
        need_w,
        **options,
    )
    if reduce_dw:
        grid = min(cores, triton.cdiv(w.numel(), 128))
        _reduce_gate_grad[(grid,)](
            partials, dw, w.numel(), tiles, 128, min(32, triton.next_power_of_2(tiles)), **options
        )
