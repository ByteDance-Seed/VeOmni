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

# Adapted from RadixArk/miles (Apache-2.0), miles/kernels/attention/qsa/block_attention.py
# at 843a78aa1c1d8921a704f3c0e7455799c28b716f. Modified for VeOmni: ROCm
# scheduling, compact token and block selections, and FP32 saved output.
# Miles NOTICE: This product includes software developed from Slime
# (https://github.com/THUDM/slime), Copyright 2025 Zhipu AI, licensed under
# the Apache License, Version 2.0.

"""Block-sparse QSA training on ROCm.

Each program processes the union of selected blocks for a tile of GQA
queries. The reverse lists give each K/V row one writer, without floating
point atomics. Save the normalized FP32 output before rounding to BF16.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor

from veomni.utils.device import get_rocm_gcn_arch, get_torch_device

from .triton_qsa_index import BlockIndex, build_index


_LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class _Plan:
    ratio: int
    query_tile: int
    key_tile: int
    kv_rows: int
    kv_stages: int


def _plan(q, k, width, ratio, sp_size):
    n, heads, dim = q.shape
    kv_heads = k.size(1)
    query_tile = min(32, 64 // (heads // kv_heads))
    # Keep at least 16 key columns for MFMA even on token and toy layouts.
    key_tile, kv_rows, kv_stages = 16 // ratio, 64, 1
    if (
        ratio == 4
        and width == 512
        and dim == 256
        and get_rocm_gcn_arch(q.device) == "gfx942"
        and (heads, kv_heads) in ((24, 2), (6, 1), (3, 1))
    ):
        if n == 4096 or (n == 8192 and heads == 3):
            key_tile = 8
        if heads == 6 and n in (8192, 16384, 32768):
            if sp_size == 4 and get_torch_device().get_device_name(q.device) == "AMD Instinct MI308X":
                kv_rows = 32
            elif n == 32768:
                kv_stages = 3
    return _Plan(ratio, query_tile, key_tile, kv_rows, kv_stages)


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    OUT,
    LSE,
    Q_OFFSETS,
    Q_KEY_START,
    Q_BITS,
    Q_ORDER,
    LAST_KEY,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    stride_os,
    stride_oh,
    n_queries,
    n_keys,
    qk_scale,
    HQ: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NU: tl.constexpr,
    RATIO: tl.constexpr,
):
    tile = tl.load(Q_ORDER + tl.program_id(0))
    kv_head = tl.program_id(1)
    BLOCK_N: tl.constexpr = NU * RATIO
    offs_m = tl.arange(0, BLOCK_M)
    slot = offs_m // G
    head = kv_head * G + offs_m % G
    query = tile * T + slot
    row_mask = (slot < T) & (query < n_queries)
    offs_d = tl.arange(0, D)
    query64 = query[:, None].to(tl.int64)
    q = tl.load(
        Q + query64 * stride_qs + head[:, None] * stride_qh + offs_d[None, :], mask=row_mask[:, None], other=0.0
    )
    last_key = tl.load(LAST_KEY + query, mask=row_mask, other=-1)
    lo = tl.load(Q_OFFSETS + tile)
    hi = tl.load(Q_OFFSETS + tile + 1)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    block_of_n = offs_n // RATIO
    key_in_block = offs_n % RATIO
    for start in range(lo, hi, NU):
        entry = start + block_of_n
        entry_mask = entry < hi
        bits = tl.load(Q_BITS + entry, mask=entry_mask, other=0)
        key = tl.load(Q_KEY_START + entry, mask=entry_mask, other=0) + key_in_block
        key_mask = entry_mask & (key < n_keys)
        key64 = key[:, None].to(tl.int64)
        k = tl.load(K + kv_head * stride_kh + key64 * stride_ks + offs_d[None, :], mask=key_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k))
        allowed = ((bits[None, :] >> slot[:, None]) & 1) != 0
        allowed = allowed & (key[None, :] <= last_key[:, None]) & key_mask[None, :]
        qk = tl.where(allowed, qk * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_use)
        p = tl.math.exp2(qk - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_head * stride_vh + key64 * stride_vs + offs_d[None, :], mask=key_mask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    no_key = l_i == 0.0
    l_safe = tl.where(no_key, 1.0, l_i)
    acc = acc / l_safe[:, None]
    # a row without any key gets output 0 and an infinite LSE, so its backward is 0 too
    lse = tl.where(no_key, float("inf"), m_i + tl.math.log2(l_safe))
    o_ptrs = OUT + query64 * stride_os + head[:, None] * stride_oh + offs_d[None, :]
    tl.store(o_ptrs, acc.to(OUT.dtype.element_ty), mask=row_mask[:, None])
    tl.store(LSE + query.to(tl.int64) * HQ + head, lse, mask=row_mask)


@triton.jit
def _delta_kernel(
    OUT,
    DO,
    DELTA,
    stride_os,
    stride_oh,
    stride_dos,
    stride_doh,
    n_rows,
    HQ: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row_mask = row < n_rows
    query = (row // HQ).to(tl.int64)
    head = row % HQ
    offs_d = tl.arange(0, D)
    o_ptrs = OUT + query[:, None] * stride_os + head[:, None] * stride_oh + offs_d[None, :]
    do_ptrs = DO + query[:, None] * stride_dos + head[:, None] * stride_doh + offs_d[None, :]
    o = tl.load(o_ptrs, mask=row_mask[:, None], other=0.0)
    do = tl.load(do_ptrs, mask=row_mask[:, None], other=0.0)
    tl.store(DELTA + row, tl.sum(o.to(tl.float32) * do.to(tl.float32), 1), mask=row_mask)


@triton.jit
def _dq_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DQ,
    Q_OFFSETS,
    Q_KEY_START,
    Q_BITS,
    Q_ORDER,
    LAST_KEY,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    stride_dos,
    stride_doh,
    stride_dqs,
    stride_dqh,
    n_queries,
    n_keys,
    qk_scale,
    sm_scale,
    HQ: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NU: tl.constexpr,
    RATIO: tl.constexpr,
):
    tile = tl.load(Q_ORDER + tl.program_id(0))
    kv_head = tl.program_id(1)
    BLOCK_N: tl.constexpr = NU * RATIO
    offs_m = tl.arange(0, BLOCK_M)
    slot = offs_m // G
    head = kv_head * G + offs_m % G
    query = tile * T + slot
    row_mask = (slot < T) & (query < n_queries)
    offs_d = tl.arange(0, D)
    query64 = query[:, None].to(tl.int64)
    q = tl.load(
        Q + query64 * stride_qs + head[:, None] * stride_qh + offs_d[None, :], mask=row_mask[:, None], other=0.0
    )
    do_ptrs = DO + query64 * stride_dos + head[:, None] * stride_doh + offs_d[None, :]
    do = tl.load(do_ptrs, mask=row_mask[:, None], other=0.0)
    lse = tl.load(LSE + query.to(tl.int64) * HQ + head, mask=row_mask, other=float("inf"))
    delta = tl.load(DELTA + query.to(tl.int64) * HQ + head, mask=row_mask, other=0.0)
    last_key = tl.load(LAST_KEY + query, mask=row_mask, other=-1)
    lo = tl.load(Q_OFFSETS + tile)
    hi = tl.load(Q_OFFSETS + tile + 1)
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    block_of_n = offs_n // RATIO
    key_in_block = offs_n % RATIO
    for start in range(lo, hi, NU):
        entry = start + block_of_n
        entry_mask = entry < hi
        bits = tl.load(Q_BITS + entry, mask=entry_mask, other=0)
        key = tl.load(Q_KEY_START + entry, mask=entry_mask, other=0) + key_in_block
        key_mask = entry_mask & (key < n_keys)
        key64 = key[:, None].to(tl.int64)
        k = tl.load(K + kv_head * stride_kh + key64 * stride_ks + offs_d[None, :], mask=key_mask[:, None], other=0.0)
        v = tl.load(V + kv_head * stride_vh + key64 * stride_vs + offs_d[None, :], mask=key_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        allowed = ((bits[None, :] >> slot[:, None]) & 1) != 0
        allowed = allowed & (key[None, :] <= last_key[:, None]) & key_mask[None, :]
        p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
    dq_ptrs = DQ + query64 * stride_dqs + head[:, None] * stride_dqh + offs_d[None, :]
    tl.store(dq_ptrs, (dq * sm_scale).to(DQ.dtype.element_ty), mask=row_mask[:, None])


@triton.jit
def _dkdv_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    K_OFFSETS,
    K_QUERY,
    K_BITS,
    BLOCK_START,
    BLOCK_LEN,
    LAST_KEY,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    stride_dos,
    stride_doh,
    stride_dks,
    stride_dkh,
    stride_dvs,
    stride_dvh,
    n_blocks,
    qk_scale,
    sm_scale,
    HQ: tl.constexpr,
    G: tl.constexpr,
    TB: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUK: tl.constexpr,
    RATIO: tl.constexpr,
):
    key_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    BLOCK_N: tl.constexpr = NUK * RATIO
    offs_n = tl.arange(0, BLOCK_N)
    block_of_n = offs_n // RATIO
    key_in_block = offs_n % RATIO
    block = key_tile * NUK + block_of_n
    block_mask = block < n_blocks
    key = tl.load(BLOCK_START + block, mask=block_mask, other=0) + key_in_block
    key_mask = block_mask & (key_in_block < tl.load(BLOCK_LEN + block, mask=block_mask, other=0))
    offs_d = tl.arange(0, D)
    key64 = key[:, None].to(tl.int64)
    k = tl.load(K + kv_head * stride_kh + key64 * stride_ks + offs_d[None, :], mask=key_mask[:, None], other=0.0)
    v = tl.load(V + kv_head * stride_vh + key64 * stride_vs + offs_d[None, :], mask=key_mask[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    lo = tl.load(K_OFFSETS + key_tile)
    hi = tl.load(K_OFFSETS + key_tile + 1)
    offs_m = tl.arange(0, BLOCK_M)
    slot = offs_m // G
    head = kv_head * G + offs_m % G
    for start in range(lo, hi, TB):
        entry = start + slot
        entry_mask = (slot < TB) & (entry < hi)
        query = tl.load(K_QUERY + entry, mask=entry_mask, other=0)
        bits = tl.load(K_BITS + entry, mask=entry_mask, other=0)
        query64 = query[:, None].to(tl.int64)
        q_ptrs = Q + query64 * stride_qs + head[:, None] * stride_qh + offs_d[None, :]
        do_ptrs = DO + query64 * stride_dos + head[:, None] * stride_doh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=entry_mask[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=entry_mask[:, None], other=0.0)
        lse = tl.load(LSE + query.to(tl.int64) * HQ + head, mask=entry_mask, other=float("inf"))
        delta = tl.load(DELTA + query.to(tl.int64) * HQ + head, mask=entry_mask, other=0.0)
        last_key = tl.load(LAST_KEY + query, mask=entry_mask, other=-1)
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        allowed = ((bits[:, None] >> block_of_n[None, :]) & 1) != 0
        allowed = allowed & (key[None, :] <= last_key[:, None]) & key_mask[None, :] & entry_mask[:, None]
        p = tl.where(allowed, tl.math.exp2(qk - lse[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    dk_ptrs = DK + kv_head * stride_dkh + key64 * stride_dks + offs_d[None, :]
    dv_ptrs = DV + kv_head * stride_dvh + key64 * stride_dvs + offs_d[None, :]
    tl.store(dk_ptrs, (dk * sm_scale).to(DK.dtype.element_ty), mask=key_mask[:, None])
    tl.store(dv_ptrs, dv.to(DV.dtype.element_ty), mask=key_mask[:, None])


def _query_rows(plan: _Plan, group: int) -> int:
    return max(16, triton.next_power_of_2(plan.query_tile * group))


def _forward(q: Tensor, k: Tensor, v: Tensor, index: BlockIndex, plan: _Plan, scale: float) -> tuple[Tensor, Tensor]:
    n_queries, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group = num_heads // num_kv_heads
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty(n_queries, num_heads, device=q.device, dtype=torch.float32)
    _fwd_kernel[(index.q_order.numel(), num_kv_heads)](
        q,
        k,
        v,
        out,
        lse,
        index.q_offsets,
        index.q_key_start,
        index.q_bits,
        index.q_order,
        index.last_key,
        *q.stride()[:2],
        *k.stride()[:2],
        *v.stride()[:2],
        *out.stride()[:2],
        n_queries,
        k.shape[0],
        scale * _LOG2E,
        HQ=num_heads,
        G=group,
        T=plan.query_tile,
        D=head_dim,
        BLOCK_M=_query_rows(plan, group),
        RATIO=plan.ratio,
        NU=16 // plan.ratio,
        num_warps=4,
        num_stages=1,
    )
    return out, lse


def _backward_delta(out: Tensor, grad_out: Tensor) -> Tensor:
    n_queries, num_heads, head_dim = out.shape
    delta = torch.empty(n_queries, num_heads, device=out.device, dtype=torch.float32)
    rows_per_program = 32
    _delta_kernel[(triton.cdiv(n_queries * num_heads, rows_per_program),)](
        out,
        grad_out,
        delta,
        *out.stride()[:2],
        *grad_out.stride()[:2],
        n_queries * num_heads,
        HQ=num_heads,
        D=head_dim,
        BLOCK=rows_per_program,
    )
    return delta


def _backward_dq(q, k, v, grad_out, lse, delta, index: BlockIndex, plan: _Plan, scale: float) -> Tensor:
    n_queries, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group = num_heads // num_kv_heads
    grad_q = torch.empty_like(q)
    _dq_kernel[(index.q_order.numel(), num_kv_heads)](
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        grad_q,
        index.q_offsets,
        index.q_key_start,
        index.q_bits,
        index.q_order,
        index.last_key,
        *q.stride()[:2],
        *k.stride()[:2],
        *v.stride()[:2],
        *grad_out.stride()[:2],
        *grad_q.stride()[:2],
        n_queries,
        k.shape[0],
        scale * _LOG2E,
        scale,
        HQ=num_heads,
        G=group,
        T=plan.query_tile,
        D=head_dim,
        BLOCK_M=_query_rows(plan, group),
        RATIO=plan.ratio,
        NU=16 // plan.ratio,
        num_warps=4,
        num_stages=1,
    )
    return grad_q


def _backward_dkdv(
    q, k, v, grad_out, lse, delta, index: BlockIndex, plan: _Plan, scale: float
) -> tuple[Tensor, Tensor]:
    num_heads, head_dim = q.shape[1:]
    num_kv_heads = k.shape[1]
    group = num_heads // num_kv_heads
    rows = plan.kv_rows
    # keys outside every block (rows past the last sequence) get no gradient
    grad_k = torch.zeros_like(k)
    grad_v = torch.zeros_like(v)
    _dkdv_kernel[(index.k_offsets.numel() - 1, num_kv_heads)](
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        grad_k,
        grad_v,
        index.k_offsets,
        index.k_query,
        index.k_bits,
        index.block_start,
        index.block_len,
        index.last_key,
        *q.stride()[:2],
        *k.stride()[:2],
        *v.stride()[:2],
        *grad_out.stride()[:2],
        *grad_k.stride()[:2],
        *grad_v.stride()[:2],
        index.block_start.numel(),
        scale * _LOG2E,
        scale,
        HQ=num_heads,
        G=group,
        TB=rows // group,
        D=head_dim,
        BLOCK_M=rows,
        NUK=plan.key_tile,
        RATIO=plan.ratio,
        num_warps=rows // 16,
        num_stages=plan.kv_stages,
    )
    return grad_k, grad_v


class _SparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, cu, ratio, scale, sp_size):
        with get_torch_device().device(q.device):
            plan = _plan(q, k, ids.size(1), ratio, sp_size)
            index = build_index(ids, k.size(0), cu, ratio, plan.query_tile, plan.key_tile)
            out, lse = _forward(q, k, v, index, plan, scale)
            ctx.save_for_backward(q, k, v, out, lse, *index)
            ctx.plan, ctx.scale = plan, scale
            return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, *metadata = ctx.saved_tensors
        with get_torch_device().device(q.device):
            grad_out = grad_out.contiguous()
            delta = _backward_delta(out, grad_out)
            args = q, k, v, grad_out, lse, delta, BlockIndex(*metadata), ctx.plan, ctx.scale
            dq = _backward_dq(*args)
            dk, dv = _backward_dkdv(*args)
        return dq, dk, dv, None, None, None, None, None


def qsa_attention(query, key, value, indices, cu, ratio, scale, sp_size):
    """Run independent THD batches and return a contiguous BSHD output."""
    outputs = []
    for q, k, v, ids in zip(query, key, value, indices, strict=True):
        q, k, v = (t.transpose(0, 1).contiguous() for t in (q, k, v))
        outputs.append(_SparseAttention.apply(q, k, v, ids.int().contiguous(), cu, ratio, scale, sp_size))
    return outputs[0].unsqueeze(0) if len(outputs) == 1 else torch.stack(outputs)
