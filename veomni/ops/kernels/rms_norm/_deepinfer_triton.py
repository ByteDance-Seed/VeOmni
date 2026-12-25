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

"""Lazy-imported Triton kernels for ``rms_norm`` ``deepinfer`` rows."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _triton_deepseek_rmsnorm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    x_stride_row,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x = tl.load(X_ptr + row * x_stride_row + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(mean_sq + EPS)
    y = x * rstd * w
    tl.store(Y_ptr + row * D + offs, y, mask=mask)


@triton.jit
def _triton_deepseek_rmsnorm_and_fp8_quant_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    Q_ptr,
    S_u8_ptr,
    S_packed_ptr,
    x_stride_row,
    m_aligned,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_PACKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n_packs: tl.constexpr = D // 128
    pack_idx = tl.arange(0, BLOCK_PACKS).to(tl.int64)
    pack_mask = pack_idx < n_packs
    base = pack_idx[:, None] * 128
    c = tl.arange(0, 32).to(tl.int64)[None, :]

    x0 = tl.load(X_ptr + row * x_stride_row + base + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(X_ptr + row * x_stride_row + base + 32 + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)
    x2 = tl.load(X_ptr + row * x_stride_row + base + 64 + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)
    x3 = tl.load(X_ptr + row * x_stride_row + base + 96 + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)

    sum_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3)
    rstd = tl.math.rsqrt(sum_sq / D + EPS)

    w0 = tl.load(W_ptr + base + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + base + 32 + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + base + 64 + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + base + 96 + c, mask=pack_mask[:, None], other=0.0).to(tl.float32)

    y0 = x0 * rstd * w0
    y1 = x1 * rstd * w1
    y2 = x2 * rstd * w2
    y3 = x3 * rstd * w3

    tl.store(Y_ptr + row * D + base + c, y0, mask=pack_mask[:, None])
    tl.store(Y_ptr + row * D + base + 32 + c, y1, mask=pack_mask[:, None])
    tl.store(Y_ptr + row * D + base + 64 + c, y2, mask=pack_mask[:, None])
    tl.store(Y_ptr + row * D + base + 96 + c, y3, mask=pack_mask[:, None])

    y0_b = y0.to(tl.bfloat16).to(tl.float32)
    y1_b = y1.to(tl.bfloat16).to(tl.float32)
    y2_b = y2.to(tl.bfloat16).to(tl.float32)
    y3_b = y3.to(tl.bfloat16).to(tl.float32)

    amax0 = tl.maximum(tl.max(tl.abs(y0_b), axis=1), 1.0e-4)
    amax1 = tl.maximum(tl.max(tl.abs(y1_b), axis=1), 1.0e-4)
    amax2 = tl.maximum(tl.max(tl.abs(y2_b), axis=1), 1.0e-4)
    amax3 = tl.maximum(tl.max(tl.abs(y3_b), axis=1), 1.0e-4)

    bits0 = (amax0 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    bits1 = (amax1 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    bits2 = (amax2 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    bits3 = (amax3 * (1.0 / 448.0)).to(tl.int32, bitcast=True)

    exp0 = tl.minimum(tl.maximum(((bits0 >> 23) & 0xFF) + ((bits0 & 0x7FFFFF) != 0).to(tl.int32), 1), 254)
    exp1 = tl.minimum(tl.maximum(((bits1 >> 23) & 0xFF) + ((bits1 & 0x7FFFFF) != 0).to(tl.int32), 1), 254)
    exp2 = tl.minimum(tl.maximum(((bits2 >> 23) & 0xFF) + ((bits2 & 0x7FFFFF) != 0).to(tl.int32), 1), 254)
    exp3 = tl.minimum(tl.maximum(((bits3 >> 23) & 0xFF) + ((bits3 & 0x7FFFFF) != 0).to(tl.int32), 1), 254)

    s0 = (exp0 << 23).to(tl.float32, bitcast=True)
    s1 = (exp1 << 23).to(tl.float32, bitcast=True)
    s2 = (exp2 << 23).to(tl.float32, bitcast=True)
    s3 = (exp3 << 23).to(tl.float32, bitcast=True)

    q0 = tl.minimum(tl.maximum(y0_b / s0[:, None], -448.0), 448.0).to(tl.float8e4nv)
    q1 = tl.minimum(tl.maximum(y1_b / s1[:, None], -448.0), 448.0).to(tl.float8e4nv)
    q2 = tl.minimum(tl.maximum(y2_b / s2[:, None], -448.0), 448.0).to(tl.float8e4nv)
    q3 = tl.minimum(tl.maximum(y3_b / s3[:, None], -448.0), 448.0).to(tl.float8e4nv)

    tl.store(Q_ptr + row * D + base + c, q0, mask=pack_mask[:, None])
    tl.store(Q_ptr + row * D + base + 32 + c, q1, mask=pack_mask[:, None])
    tl.store(Q_ptr + row * D + base + 64 + c, q2, mask=pack_mask[:, None])
    tl.store(Q_ptr + row * D + base + 96 + c, q3, mask=pack_mask[:, None])

    s_base = row * (D // 32) + pack_idx * 4
    tl.store(S_u8_ptr + s_base + 0, exp0.to(tl.uint8), mask=pack_mask)
    tl.store(S_u8_ptr + s_base + 1, exp1.to(tl.uint8), mask=pack_mask)
    tl.store(S_u8_ptr + s_base + 2, exp2.to(tl.uint8), mask=pack_mask)
    tl.store(S_u8_ptr + s_base + 3, exp3.to(tl.uint8), mask=pack_mask)

    packed = exp0 | (exp1 << 8) | (exp2 << 16) | (exp3 << 24)
    tl.store(S_packed_ptr + pack_idx * m_aligned + row, packed, mask=pack_mask)


@triton.jit
def _triton_unweighted_rmsnorm_kernel(
    X_ptr,
    Y_ptr,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < D
    x_raw = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(mean_sq + EPS).to(x_raw.dtype)
    tl.store(Y_ptr + row * D + offs, x_raw * rstd, mask=mask)
