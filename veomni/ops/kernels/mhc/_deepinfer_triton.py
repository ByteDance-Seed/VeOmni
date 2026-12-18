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

"""Lazy-imported Triton kernels for ``mhc`` ``deepinfer`` rows."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _triton_unweighted_rmsnorm_fp32_out_kernel(
    X_ptr,
    Y_ptr,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(mean_sq + EPS)
    tl.store(Y_ptr + row * D + offs, x * rstd, mask=mask)


@triton.jit
def _triton_mhc_mix_sinkhorn_kernel(
    Raw_ptr,
    Base_ptr,
    Scale_ptr,
    Pre_ptr,
    Post_ptr,
    Comb_ptr,
    HC: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    HC_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    mix: tl.constexpr = (2 + HC) * HC
    s0 = tl.load(Scale_ptr + 0).to(tl.float32)
    s1 = tl.load(Scale_ptr + 1).to(tl.float32)
    s2 = tl.load(Scale_ptr + 2).to(tl.float32)

    i = tl.arange(0, HC)
    r_pre = tl.load(Raw_ptr + row * mix + i).to(tl.float32)
    b_pre = tl.load(Base_ptr + i).to(tl.float32)
    pre = tl.sigmoid(r_pre * s0 + b_pre) + HC_EPS
    tl.store(Pre_ptr + row * HC + i, pre)

    r_post = tl.load(Raw_ptr + row * mix + HC + i).to(tl.float32)
    b_post = tl.load(Base_ptr + HC + i).to(tl.float32)
    post = tl.sigmoid(r_post * s1 + b_post) * POST_MULT
    tl.store(Post_ptr + row * HC + i, post)

    ii = tl.arange(0, HC)[:, None]
    jj = tl.arange(0, HC)[None, :]
    c_off = 2 * HC + ii * HC + jj
    r_c = tl.load(Raw_ptr + row * mix + c_off).to(tl.float32)
    b_c = tl.load(Base_ptr + c_off).to(tl.float32)
    logits = r_c * s2 + b_c
    logits = logits - tl.max(logits, axis=1, keep_dims=True)
    comb = tl.exp(logits)
    comb = comb / tl.sum(comb, axis=1, keep_dims=True) + HC_EPS
    comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + HC_EPS)
    for _ in tl.static_range(SINKHORN_ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1, keep_dims=True) + HC_EPS)
        comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + HC_EPS)
    tl.store(Comb_ptr + row * (HC * HC) + ii * HC + jj, comb)


@triton.jit
def _triton_mhc_collapse4_kernel(
    X_ptr,
    Pre_ptr,
    Out_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    p0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)
    base = row * (4 * D)
    x0 = tl.load(X_ptr + base + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(X_ptr + base + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X_ptr + base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
    x3 = tl.load(X_ptr + base + 3 * D + offs, mask=mask, other=0.0).to(tl.float32)
    acc = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3
    tl.store(Out_ptr + row * D + offs, acc, mask=mask)


@triton.jit
def _triton_mhc_expand4_kernel(
    Out_sub_ptr,
    Res_ptr,
    Post_ptr,
    Comb_ptr,
    Out_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    base = row * (4 * D)
    o = tl.load(Out_sub_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    r0 = tl.load(Res_ptr + base + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
    r1 = tl.load(Res_ptr + base + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
    r2 = tl.load(Res_ptr + base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
    r3 = tl.load(Res_ptr + base + 3 * D + offs, mask=mask, other=0.0).to(tl.float32)
    p0 = tl.load(Post_ptr + row * 4 + 0).to(tl.float32)
    p1 = tl.load(Post_ptr + row * 4 + 1).to(tl.float32)
    p2 = tl.load(Post_ptr + row * 4 + 2).to(tl.float32)
    p3 = tl.load(Post_ptr + row * 4 + 3).to(tl.float32)
    cb = row * 16
    c00 = tl.load(Comb_ptr + cb + 0).to(tl.float32)
    c01 = tl.load(Comb_ptr + cb + 1).to(tl.float32)
    c02 = tl.load(Comb_ptr + cb + 2).to(tl.float32)
    c03 = tl.load(Comb_ptr + cb + 3).to(tl.float32)
    c10 = tl.load(Comb_ptr + cb + 4).to(tl.float32)
    c11 = tl.load(Comb_ptr + cb + 5).to(tl.float32)
    c12 = tl.load(Comb_ptr + cb + 6).to(tl.float32)
    c13 = tl.load(Comb_ptr + cb + 7).to(tl.float32)
    c20 = tl.load(Comb_ptr + cb + 8).to(tl.float32)
    c21 = tl.load(Comb_ptr + cb + 9).to(tl.float32)
    c22 = tl.load(Comb_ptr + cb + 10).to(tl.float32)
    c23 = tl.load(Comb_ptr + cb + 11).to(tl.float32)
    c30 = tl.load(Comb_ptr + cb + 12).to(tl.float32)
    c31 = tl.load(Comb_ptr + cb + 13).to(tl.float32)
    c32 = tl.load(Comb_ptr + cb + 14).to(tl.float32)
    c33 = tl.load(Comb_ptr + cb + 15).to(tl.float32)
    y0 = c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3 + p0 * o
    y1 = c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3 + p1 * o
    y2 = c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3 + p2 * o
    y3 = c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3 + p3 * o
    tl.store(Out_ptr + base + 0 * D + offs, y0, mask=mask)
    tl.store(Out_ptr + base + 1 * D + offs, y1, mask=mask)
    tl.store(Out_ptr + base + 2 * D + offs, y2, mask=mask)
    tl.store(Out_ptr + base + 3 * D + offs, y3, mask=mask)
