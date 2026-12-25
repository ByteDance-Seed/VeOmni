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

"""Lazy-imported Triton kernel for ``dsa_attention`` / ``deepseek_v4`` / ``deepinfer``."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _triton_sparse_mqa_fwd_kernel(
    Q_ptr,
    KV_ptr,
    KV2_ptr,
    Sink_ptr,
    Idx_ptr,
    Out_ptr,
    Lse_ptr,
    S_q,
    q_stride_bs,
    S_kv1,
    S_kv_total,
    kv1_stride_b,
    kv2_stride_b,
    K_len,
    sm_scale,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_KV2: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    b = bs // S_q
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H
    d_offs = tl.arange(0, D).to(tl.int64)

    q_base = bs * q_stride_bs
    q = tl.load(Q_ptr + q_base + h_offs[:, None] * D + d_offs[None, :], mask=h_mask[:, None], other=0.0)

    sink = tl.load(Sink_ptr + h_offs, mask=h_mask, other=-1e9).to(tl.float32)
    m_i = sink
    l_i = tl.full([BLOCK_H], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_H, D], tl.float32)

    idx_base = bs * K_len
    kv1_b_base = b * kv1_stride_b
    kv2_b_base = b * kv2_stride_b

    for k_start in range(0, K_len, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K_len
        idx = tl.load(Idx_ptr + idx_base + k_offs, mask=k_mask, other=-1)
        valid = k_mask & (idx >= 0) & (idx < S_kv_total)
        if HAS_KV2:
            in_kv1 = idx < S_kv1
            safe1 = tl.where(valid & in_kv1, idx, 0).to(tl.int64)
            safe2 = tl.where(valid & (~in_kv1), idx - S_kv1, 0).to(tl.int64)
            kv1 = tl.load(
                KV_ptr + kv1_b_base + safe1[:, None] * D + d_offs[None, :],
                mask=(valid & in_kv1)[:, None],
                other=0.0,
            )
            kv2 = tl.load(
                KV2_ptr + kv2_b_base + safe2[:, None] * D + d_offs[None, :],
                mask=(valid & (~in_kv1))[:, None],
                other=0.0,
            )
            kv = tl.where(in_kv1[:, None], kv1, kv2)
        else:
            safe1 = tl.where(valid, idx, 0).to(tl.int64)
            kv = tl.load(
                KV_ptr + kv1_b_base + safe1[:, None] * D + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            )

        qk = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * sm_scale
        qk = tl.where(valid[None, :], qk, float("-inf"))

        m_blk = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv, out_dtype=tl.float32)
        m_i = m_new

    out = (acc / l_i[:, None]).to(q.dtype)
    out_base = bs * (H * D)
    tl.store(Out_ptr + out_base + h_offs[:, None] * D + d_offs[None, :], out, mask=h_mask[:, None])
    if WRITE_LSE:
        lse = (m_i + tl.log(l_i)) * 1.4426950408889634
        tl.store(Lse_ptr + bs * H + h_offs, lse, mask=h_mask)
