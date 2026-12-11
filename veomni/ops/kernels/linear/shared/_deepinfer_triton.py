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

"""Triton kernels for ``deepinfer`` pre-quantized FP8/FP4 inference rows.

Imported lazily by :mod:`.deepinfer` only when running on CUDA with Triton
available, so importing ``veomni`` on hosts without Triton stays free.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _triton_act_quant_ue8m0_kernel(
    X,
    Q,
    S_UE8M0,
    N_BLOCKS,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    offs = (row * N_BLOCKS + col_block) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-4)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.int32, bitcast=True)
    exp_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp_byte = tl.minimum(tl.maximum(exp_byte, 1), 254)
    scale = (exp_byte << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q + offs, q)
    tl.store(S_UE8M0 + row * N_BLOCKS + col_block, exp_byte.to(tl.uint8))


@triton.jit
def _triton_act_quant_packed_ue8m0_kernel(
    X,
    Q,
    S_UE8M0,
    S_PACKED,
    M_ALIGNED,
    N_PACKS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pack_idx = tl.program_id(1).to(tl.int64)
    offs_b = tl.arange(0, 4)[:, None]
    offs_c = tl.arange(0, 32)[None, :]
    col = pack_idx * 128 + offs_b * 32 + offs_c
    D: tl.constexpr = N_PACKS * 128

    x = tl.load(X + row * D + col).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.0e-4)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.int32, bitcast=True)
    exp_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp_byte = tl.minimum(tl.maximum(exp_byte, 1), 254)
    scale = (exp_byte << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q + row * D + col, q)

    N_BLOCKS: tl.constexpr = N_PACKS * 4
    tl.store(S_UE8M0 + row * N_BLOCKS + pack_idx * 4 + tl.arange(0, 4), exp_byte.to(tl.uint8))

    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    packed_i32 = tl.sum(exp_byte.to(tl.uint32) << shifts, axis=0).to(tl.int32)
    tl.store(S_PACKED + pack_idx * M_ALIGNED + row, packed_i32)


@triton.jit
def _triton_clamped_swiglu_kernel(
    X,
    Y,
    SIZE,
    I: tl.constexpr,
    LIMIT: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < SIZE
    source = (offsets // I) * (2 * I) + (offsets % I)
    gate = tl.load(X + source, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X + source + I, mask=mask, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, LIMIT)
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    silu = gate * tl.sigmoid(gate)
    out = (silu.to(Y.dtype.element_ty).to(tl.float32) * up).to(Y.dtype.element_ty)
    tl.store(Y + offsets, out, mask=mask)


@triton.jit
def _triton_clamped_swiglu_and_quant_kernel(
    X,
    Y,
    Q,
    S_UE8M0,
    S_PACKED,
    M_ALIGNED,
    I: tl.constexpr,
    LIMIT: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pack_idx = tl.program_id(1).to(tl.int64)
    offs_b = tl.arange(0, 4)[:, None]
    offs_c = tl.arange(0, 32)[None, :]
    col = pack_idx * 128 + offs_b * 32 + offs_c

    base_in = X + row * (2 * I) + col
    gate = tl.load(base_in).to(tl.float32)
    up = tl.load(base_in + I).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, LIMIT)
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    silu = gate * tl.sigmoid(gate)
    out_typed = (silu.to(Y.dtype.element_ty).to(tl.float32) * up).to(Y.dtype.element_ty)
    tl.store(Y + row * I + col, out_typed)

    y_f = out_typed.to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y_f), axis=1), 1.0e-4)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.to(tl.int32, bitcast=True)
    exp_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp_byte = tl.minimum(tl.maximum(exp_byte, 1), 254)
    scale = (exp_byte << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(y_f / scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q + row * I + col, q)

    N_BLOCKS: tl.constexpr = I // 32
    tl.store(S_UE8M0 + row * N_BLOCKS + pack_idx * 4 + tl.arange(0, 4), exp_byte.to(tl.uint8))

    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    packed_i32 = tl.sum(exp_byte.to(tl.uint32) << shifts, axis=0).to(tl.int32)
    tl.store(S_PACKED + pack_idx * M_ALIGNED + row, packed_i32)


@triton.jit
def _decode_e2m1_to_fp8(nib):
    code = nib & 7
    sign_bit = (nib & 8) << 4
    mag_bits = tl.where(code == 0, 0, tl.where(code == 1, 0x30, (code + 12) << 2))
    return (sign_bit | mag_bits).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _grouped_fp8_fp4_gemm_kernel(
    A_ptr,
    AS_ptr,
    B_ptr,
    BS_ptr,
    C_ptr,
    Cumsum_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    gid = tl.program_id(1).to(tl.int64)
    gtid_start = tl.load(Cumsum_ptr + gid - 1, mask=gid > 0, other=0).to(tl.int64)
    gtid_end = tl.load(Cumsum_ptr + gid).to(tl.int64)
    m_size = gtid_end - gtid_start
    if m_size <= 0:
        return

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n
    if pid_m * BLOCK_M >= m_size:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < m_size
    safe_m = tl.where(mask_m, gtid_start + offs_m, gtid_start)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    safe_n = tl.where(mask_n, offs_n, 0).to(tl.int64)

    K_BLOCKS: tl.constexpr = K // 32
    b_expert_base = B_ptr + gid * N * (K // 2)
    bs_expert_base = BS_ptr + gid * N * K_BLOCKS

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k16 = tl.arange(0, 16)
    offs_k32 = tl.arange(0, 32)

    for kb in range(K_BLOCKS):
        a_ptrs = A_ptr + safe_m[:, None] * K + (kb * 32 + offs_k32[None, :])
        a_fp8 = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)

        as_exp = tl.load(AS_ptr + safe_m * K_BLOCKS + kb, mask=mask_m, other=127).to(tl.int32)
        a_scale = (as_exp << 23).to(tl.float32, bitcast=True)

        b_ptrs = b_expert_base + safe_n[:, None] * (K // 2) + (kb * 16 + offs_k16[None, :])
        b_packed = tl.load(b_ptrs, mask=mask_n[:, None], other=0).to(tl.uint8)
        lo = _decode_e2m1_to_fp8(b_packed & 0x0F)
        hi = _decode_e2m1_to_fp8(b_packed >> 4)
        b_fp8 = tl.join(lo, hi).reshape(BLOCK_N, 32)

        bs_exp = tl.load(bs_expert_base + safe_n * K_BLOCKS + kb, mask=mask_n, other=127).to(tl.int32)
        b_scale = (bs_exp << 23).to(tl.float32, bitcast=True)

        tile_dot = tl.dot(a_fp8, tl.trans(b_fp8))
        acc += tile_dot * a_scale[:, None] * b_scale[None, :]

    c_ptrs = C_ptr + (gtid_start + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _batched_fp8_gemm_kernel(
    A_ptr,
    AS_ptr,
    B_ptr,
    BS_ptr,
    C_ptr,
    M,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    gid = tl.program_id(1).to(tl.int64)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    safe_m = tl.where(mask_m, offs_m, 0).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    safe_n = tl.where(mask_n, offs_n, 0).to(tl.int64)
    n_tile = (pid_n * BLOCK_N) // 32 + tl.arange(0, BLOCK_N) // 32

    K_BLOCKS: tl.constexpr = K // 32
    N_BLOCKS: tl.constexpr = N // 32
    a_group_base = A_ptr + gid * M * K
    as_group_base = AS_ptr + gid * M * K_BLOCKS
    b_group_base = B_ptr + gid * N * K
    bs_group_base = BS_ptr + gid * N_BLOCKS * K_BLOCKS

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k32 = tl.arange(0, 32)

    for kb in range(K_BLOCKS):
        a_ptrs = a_group_base + safe_m[:, None] * K + (kb * 32 + offs_k32[None, :])
        a_fp8 = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)

        as_exp = tl.load(as_group_base + safe_m * K_BLOCKS + kb, mask=mask_m, other=127).to(tl.int32)
        a_scale = (as_exp << 23).to(tl.float32, bitcast=True)

        b_ptrs = b_group_base + safe_n[:, None] * K + (kb * 32 + offs_k32[None, :])
        b_fp8 = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)

        bs_exp = tl.load(bs_group_base + n_tile * K_BLOCKS + kb, mask=mask_n, other=127).to(tl.int32)
        b_scale = (bs_exp << 23).to(tl.float32, bitcast=True)

        tile_dot = tl.dot(a_fp8, tl.trans(b_fp8))
        acc += tile_dot * a_scale[:, None] * b_scale[None, :]

    c_ptrs = C_ptr + offs_m[:, None].to(tl.int64) * (G * N) + gid * N + offs_n[None, :].to(tl.int64)
    tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])
