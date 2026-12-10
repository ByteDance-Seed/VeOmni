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

"""Triton and SM100 DeepInfer inference kernels for DeepSeek-V4.1-Flash.

All kernels here are inference-only (``not torch.is_grad_enabled()``) fast paths
for ``deepseek_v41_llm`` and ``deepseek_v41_mtp``. On CPU, non-CUDA devices, or
when Triton / SM100 DeepGEMM are unavailable, callers fall back to the standard
``VeomniOp`` / PyTorch paths in :mod:`modeling`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ......utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability, get_torch_device
from ......utils.import_utils import is_package_available
from ..checkpoint_tensor_converter import SCALE_DTYPE


_HAS_TRITON = is_package_available("triton")
if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_sparse_mqa_fwd_kernel(
        Q_ptr,
        KV_ptr,
        KV2_ptr,
        Sink_ptr,
        Idxs_ptr,
        Out_ptr,
        Lse_ptr,
        S,
        Q_STRIDE_BS,
        S_kv1,
        S_kv_total,
        KV1_STRIDE_B,
        KV2_STRIDE_B,
        K,
        sm_scale,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_KV2: tl.constexpr,
        WRITE_LSE: tl.constexpr,
    ):
        pid_bs = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        b = pid_bs // S

        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        D_HALF: tl.constexpr = D // 2
        offs_d_lo = tl.arange(0, D_HALF)
        offs_d_hi = D_HALF + tl.arange(0, D_HALF)

        q_base = Q_ptr + pid_bs * Q_STRIDE_BS + offs_h[:, None] * D
        q_lo = tl.load(q_base + offs_d_lo[None, :], mask=mask_h[:, None], other=0.0)
        q_hi = tl.load(q_base + offs_d_hi[None, :], mask=mask_h[:, None], other=0.0)

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_H, D_HALF), dtype=tl.float32)
        acc_hi = tl.zeros((BLOCK_H, D_HALF), dtype=tl.float32)

        kv_b_base = KV_ptr + b * KV1_STRIDE_B
        kv2_b_base = KV2_ptr + b * KV2_STRIDE_B
        idxs_bs_base = Idxs_ptr + pid_bs * K
        offs_k = tl.arange(0, BLOCK_K)

        for k_start in range(0, K, BLOCK_K):
            k_pos = k_start + offs_k
            in_k = k_pos < K
            idx = tl.load(idxs_bs_base + k_pos, mask=in_k, other=-1)
            valid = in_k & (idx >= 0) & (idx < S_kv_total)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                if HAS_KV2:
                    use_kv2 = idx >= S_kv1
                    safe_idx1 = tl.where(valid & (~use_kv2), idx, 0).to(tl.int64)
                    safe_idx2 = tl.where(valid & use_kv2, idx - S_kv1, 0).to(tl.int64)
                    kv_ptrs = tl.where(
                        use_kv2[:, None],
                        kv2_b_base + safe_idx2[:, None] * D,
                        kv_b_base + safe_idx1[:, None] * D,
                    )
                else:
                    safe_idx = tl.where(valid, idx, 0).to(tl.int64)
                    kv_ptrs = kv_b_base + safe_idx[:, None] * D
                kv_lo = tl.load(kv_ptrs + offs_d_lo[None, :], mask=valid[:, None], other=0.0)
                kv_hi = tl.load(kv_ptrs + offs_d_hi[None, :], mask=valid[:, None], other=0.0)

                scores = (tl.dot(q_lo, tl.trans(kv_lo)) + tl.dot(q_hi, tl.trans(kv_hi))) * sm_scale
                scores = tl.where(valid[None, :], scores, -float("inf"))

                tile_max = tl.max(scores, axis=1)
                new_m = tl.maximum(m_i, tile_max)
                safe_new_m = tl.where(new_m == -float("inf"), 0.0, new_m)
                safe_old_m = tl.where(m_i == -float("inf"), 0.0, m_i)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(safe_old_m - safe_new_m))
                p = tl.exp(scores - safe_new_m[:, None])

                l_i = l_i * alpha + tl.sum(p, axis=1)
                p_bf16 = p.to(q_lo.dtype)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, kv_lo)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, kv_hi)
                m_i = new_m

        sink = tl.load(Sink_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        final_m = tl.maximum(m_i, sink)
        safe_m_i = tl.where(m_i == -float("inf"), 0.0, m_i)
        alpha_final = tl.where(m_i == -float("inf"), 0.0, tl.exp(safe_m_i - final_m))
        denom = l_i * alpha_final + tl.exp(sink - final_m)
        scale_out = alpha_final / denom

        out_base = Out_ptr + (pid_bs * H + offs_h[:, None]) * D
        tl.store(
            out_base + offs_d_lo[None, :],
            (acc_lo * scale_out[:, None]).to(Out_ptr.dtype.element_ty),
            mask=mask_h[:, None],
        )
        tl.store(
            out_base + offs_d_hi[None, :],
            (acc_hi * scale_out[:, None]).to(Out_ptr.dtype.element_ty),
            mask=mask_h[:, None],
        )

        if WRITE_LSE:
            lse = (final_m + tl.log(denom)) * 1.4426950408889634
            tl.store(Lse_ptr + pid_bs * H + offs_h, lse, mask=mask_h)

    @triton.jit
    def _triton_deepseek_rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        X_STRIDE_ROW,
        EPS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < D
        x = tl.load(X_ptr + row * X_STRIDE_ROW + offs_d, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        y = (w * (x * rstd)).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * D + offs_d, y, mask=mask)

    @triton.jit
    def _triton_deepseek_rmsnorm_and_fp8_quant_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Q_ptr,
        S_UE8M0_ptr,
        S_PACKED_ptr,
        X_STRIDE_ROW,
        M_ALIGNED,
        EPS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_PACKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_p = tl.arange(0, BLOCK_PACKS)[:, None, None]
        offs_b = tl.arange(0, 4)[None, :, None]
        offs_c = tl.arange(0, 32)[None, None, :]
        col = offs_p * 128 + offs_b * 32 + offs_c
        mask_col = col < D

        x = tl.load(X_ptr + row * X_STRIDE_ROW + col, mask=mask_col, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + col, mask=mask_col, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x) / D + EPS)
        y_typed = (w * (x * rstd)).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * D + col, y_typed, mask=mask_col)

        y_f = tl.where(mask_col, y_typed.to(tl.float32), 0.0)
        amax = tl.maximum(tl.max(tl.abs(y_f), axis=2), 1.0e-4)
        scaled = amax * (1.0 / 448.0)
        bits = scaled.to(tl.int32, bitcast=True)
        exp_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp_byte = tl.minimum(tl.maximum(exp_byte, 1), 254)
        scale = (exp_byte << 23).to(tl.float32, bitcast=True)
        q = tl.minimum(tl.maximum(y_f / scale[:, :, None], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Q_ptr + row * D + col, q, mask=mask_col)

        block_idx = tl.arange(0, BLOCK_PACKS)[:, None] * 4 + tl.arange(0, 4)[None, :]
        N_BLOCKS: tl.constexpr = D // 32
        tl.store(
            S_UE8M0_ptr + row * N_BLOCKS + block_idx,
            exp_byte.to(tl.uint8),
            mask=block_idx < N_BLOCKS,
        )

        shifts = (tl.arange(0, 4)[None, :] * 8).to(tl.uint32)
        packed_i32 = tl.sum(exp_byte.to(tl.uint32) << shifts, axis=1).to(tl.int32)
        pack_idx = tl.arange(0, BLOCK_PACKS)
        N_PACKS: tl.constexpr = D // 128
        tl.store(
            S_PACKED_ptr + pack_idx.to(tl.int64) * M_ALIGNED + row,
            packed_i32,
            mask=pack_idx < N_PACKS,
        )

    @triton.jit
    def _triton_unweighted_rmsnorm_kernel(
        X_ptr,
        Y_ptr,
        EPS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < D
        x = tl.load(X_ptr + row * D + offs_d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        y = (x * rstd).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * D + offs_d, y, mask=mask)

    @triton.jit
    def _triton_unweighted_rmsnorm_fp32_out_kernel(
        X_ptr,
        Y_ptr,
        EPS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < D
        x = tl.load(X_ptr + row * D + offs_d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        tl.store(Y_ptr + row * D + offs_d, x * rstd, mask=mask)

    @triton.jit
    def _triton_mhc_mix_sinkhorn_kernel(
        Mixes_ptr,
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
        MIX_DIM: tl.constexpr = (2 + HC) * HC
        row_base = Mixes_ptr + row * MIX_DIM

        pre_scale = tl.load(Scale_ptr + 0).to(tl.float32)
        post_scale = tl.load(Scale_ptr + 1).to(tl.float32)
        comb_scale = tl.load(Scale_ptr + 2).to(tl.float32)

        offs_hc = tl.arange(0, HC)
        pre_w = tl.load(row_base + offs_hc).to(tl.float32)
        pre_b = tl.load(Base_ptr + offs_hc).to(tl.float32)
        pre = tl.sigmoid(pre_w * pre_scale + pre_b) + HC_EPS
        tl.store(Pre_ptr + row * HC + offs_hc, pre)

        post_w = tl.load(row_base + HC + offs_hc).to(tl.float32)
        post_b = tl.load(Base_ptr + HC + offs_hc).to(tl.float32)
        post = POST_MULT * tl.sigmoid(post_w * post_scale + post_b)
        tl.store(Post_ptr + row * HC + offs_hc, post)

        r = tl.arange(0, HC)[:, None]
        c = tl.arange(0, HC)[None, :]
        comb_offs = 2 * HC + r * HC + c
        comb_w = tl.load(row_base + comb_offs).to(tl.float32)
        comb_b = tl.load(Base_ptr + comb_offs).to(tl.float32)
        logits = comb_w * comb_scale + comb_b

        row_max = tl.max(logits, axis=1, keep_dims=True)
        exp_val = tl.exp(logits - row_max)
        comb = exp_val / tl.sum(exp_val, axis=1, keep_dims=True) + HC_EPS
        comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + HC_EPS)
        for _ in range(SINKHORN_ITERS - 1):
            comb = comb / (tl.sum(comb, axis=1, keep_dims=True) + HC_EPS)
            comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + HC_EPS)

        tl.store(Comb_ptr + row * (HC * HC) + r * HC + c, comb)

    @triton.jit
    def _triton_mhc_collapse4_kernel(
        Streams_ptr,
        Pre_ptr,
        Out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        p0 = tl.load(Pre_ptr + row * 4 + 0).to(tl.float32)
        p1 = tl.load(Pre_ptr + row * 4 + 1).to(tl.float32)
        p2 = tl.load(Pre_ptr + row * 4 + 2).to(tl.float32)
        p3 = tl.load(Pre_ptr + row * 4 + 3).to(tl.float32)

        base = Streams_ptr + row * (4 * D) + offs_d
        s0 = tl.load(base + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        s1 = tl.load(base + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        s2 = tl.load(base + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        s3 = tl.load(base + 3 * D, mask=mask_d, other=0.0).to(tl.float32)

        acc = ((p0 * s0 + p1 * s1) + p2 * s2) + p3 * s3
        tl.store(Out_ptr + row * D + offs_d, acc.to(Out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _triton_mhc_expand4_kernel(
        X_ptr,
        Res_ptr,
        Post_ptr,
        Comb_ptr,
        Out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        x = tl.load(X_ptr + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        base_res = Res_ptr + row * (4 * D) + offs_d
        s0 = tl.load(base_res + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
        s1 = tl.load(base_res + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
        s2 = tl.load(base_res + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
        s3 = tl.load(base_res + 3 * D, mask=mask_d, other=0.0).to(tl.float32)

        p0 = tl.load(Post_ptr + row * 4 + 0).to(tl.float32)
        p1 = tl.load(Post_ptr + row * 4 + 1).to(tl.float32)
        p2 = tl.load(Post_ptr + row * 4 + 2).to(tl.float32)
        p3 = tl.load(Post_ptr + row * 4 + 3).to(tl.float32)

        c_base = Comb_ptr + row * 16
        c00 = tl.load(c_base + 0).to(tl.float32)
        c01 = tl.load(c_base + 1).to(tl.float32)
        c02 = tl.load(c_base + 2).to(tl.float32)
        c03 = tl.load(c_base + 3).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)

        o0 = (((c00 * s0 + c10 * s1) + c20 * s2) + c30 * s3) + p0 * x
        o1 = (((c01 * s0 + c11 * s1) + c21 * s2) + c31 * s3) + p1 * x
        o2 = (((c02 * s0 + c12 * s1) + c22 * s2) + c32 * s3) + p2 * x
        o3 = (((c03 * s0 + c13 * s1) + c23 * s2) + c33 * s3) + p3 * x

        base_out = Out_ptr + row * (4 * D) + offs_d
        tl.store(base_out + 0 * D, o0.to(Out_ptr.dtype.element_ty), mask=mask_d)
        tl.store(base_out + 1 * D, o1.to(Out_ptr.dtype.element_ty), mask=mask_d)
        tl.store(base_out + 2 * D, o2.to(Out_ptr.dtype.element_ty), mask=mask_d)
        tl.store(base_out + 3 * D, o3.to(Out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _triton_engram_gate_add_kernel(
        Stream_ptr,
        KV_ptr,
        QKW_ptr,
        TokenMask_ptr,
        Out_ptr,
        EPS: tl.constexpr,
        CLAMP_VAL: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        HC: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_TOKEN_MASK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        s_idx = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        stream = tl.load(Stream_ptr + (row * HC + s_idx) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_TOKEN_MASK:
            active = tl.load(TokenMask_ptr + row).to(tl.int1)
            if not active:
                tl.store(Out_ptr + (row * HC + s_idx) * D + offs_d, stream.to(Out_ptr.dtype.element_ty), mask=mask_d)
                return

        kv_base = KV_ptr + row * ((HC + 1) * D)
        key = tl.load(kv_base + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        val = tl.load(kv_base + HC * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        qkw = tl.load(QKW_ptr + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        rstd_s = tl.rsqrt(tl.sum(stream * stream, axis=0) / D + EPS)
        rstd_k = tl.rsqrt(tl.sum(key * key, axis=0) / D + EPS)
        dot = tl.sum(stream * qkw * key, axis=0) * (rstd_s * rstd_k * INV_SQRT_D)
        sqrt_abs = tl.sqrt(tl.maximum(tl.abs(dot), CLAMP_VAL))
        signed_sqrt = tl.where(dot >= 0.0, sqrt_abs, -sqrt_abs)
        gate = tl.sigmoid(signed_sqrt)
        out = (stream + gate * val).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + (row * HC + s_idx) * D + offs_d, out, mask=mask_d)

    @triton.jit
    def _triton_interleaved_rope_inplace_kernel(
        X_ptr,
        Cos_ptr,
        Sin_ptr,
        STRIDE_M,
        H,
        D: tl.constexpr,
        ROPE_HALF: tl.constexpr,
        CONJUGATE: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        p = tl.arange(0, ROPE_HALF)
        c = tl.load(Cos_ptr + m * ROPE_HALF + p).to(tl.float32)
        s = tl.load(Sin_ptr + m * ROPE_HALF + p).to(tl.float32)
        if CONJUGATE:
            s = -s
        base = X_ptr + m * STRIDE_M + h * D + (D - 2 * ROPE_HALF)
        even = tl.load(base + 2 * p).to(tl.float32)
        odd = tl.load(base + 2 * p + 1).to(tl.float32)
        rot_even = (even * c + (-odd) * s).to(X_ptr.dtype.element_ty)
        rot_odd = (odd * c + even * s).to(X_ptr.dtype.element_ty)
        tl.store(base + 2 * p, rot_even)
        tl.store(base + 2 * p + 1, rot_odd)

    @triton.jit
    def _triton_moe_topk_gate_kernel(
        Logits_ptr,
        Bias_ptr,
        BiasVL_ptr,
        ImageMask_ptr,
        Weights_ptr,
        Indices_ptr,
        E: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TOP_K: tl.constexpr,
        NEXT_POW2_K: tl.constexpr,
        GATE_TEMP: tl.constexpr,
        HAS_TEMP: tl.constexpr,
        HAS_IMAGE_MASK: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        ROUTED_SCALE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E
        l = tl.load(Logits_ptr + row * E + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        if HAS_TEMP:
            l = l / GATE_TEMP
            tl.store(Logits_ptr + row * E + offs_e, l, mask=mask_e)
        softplus = tl.where(l > 20.0, l, tl.log(1.0 + tl.exp(l)))
        scores = tl.where(mask_e, tl.sqrt(softplus), 0.0)

        if HAS_IMAGE_MASK:
            is_img = tl.load(ImageMask_ptr + row).to(tl.int1)
            b = tl.where(
                is_img,
                tl.load(BiasVL_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32),
                tl.load(Bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32),
            )
        else:
            b = tl.load(Bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        biased = tl.where(mask_e, scores + b, -float("inf"))

        w_sum = tl.zeros((), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            best_idx = tl.argmax(biased, axis=0)
            best_unbiased = tl.sum(tl.where(offs_e == best_idx, scores, 0.0), axis=0)
            tl.store(Indices_ptr + row * TOP_K + k, best_idx.to(tl.int64))
            tl.store(Weights_ptr + row * TOP_K + k, best_unbiased)
            w_sum += best_unbiased
            biased = tl.where(offs_e == best_idx, -float("inf"), biased)

        offs_k = tl.arange(0, NEXT_POW2_K)
        mask_k = offs_k < TOP_K
        w_k = tl.load(Weights_ptr + row * TOP_K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        if NORM_TOPK and TOP_K > 1:
            w_k = w_k * (ROUTED_SCALE / (w_sum + 1e-20))
        elif ROUTED_SCALE != 1.0:
            w_k = w_k * ROUTED_SCALE
        tl.store(Weights_ptr + row * TOP_K + offs_k, w_k, mask=mask_k)

    @triton.jit
    def _triton_quant_to_mega_moe_buf_kernel(
        X_ptr,
        Q_ptr,
        S_ROUTED_ptr,
        S_SHARED_ptr,
        SHARED_COL_STRIDE,
        BLOCK_M: tl.constexpr,
        N_PACKS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pack_idx = tl.program_id(1).to(tl.int64)
        offs_b = tl.arange(0, 4)[:, None]
        offs_c = tl.arange(0, 32)[None, :]
        col = pack_idx * 128 + offs_b * 32 + offs_c
        D: tl.constexpr = N_PACKS * 128

        x = tl.load(X_ptr + row * D + col).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.0e-4)
        scaled = amax * (1.0 / 448.0)
        bits = scaled.to(tl.int32, bitcast=True)
        exp_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp_byte = tl.minimum(tl.maximum(exp_byte, 1), 254)
        scale = (exp_byte << 23).to(tl.float32, bitcast=True)
        q = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Q_ptr + row * D + col, q)

        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        packed_i32 = tl.sum(exp_byte.to(tl.uint32) << shifts, axis=0).to(tl.int32)
        tl.store(S_ROUTED_ptr + row * N_PACKS + pack_idx, packed_i32)

        ALIGNED_BM: tl.constexpr = ((BLOCK_M + 127) // 128) * 128
        idx_in_block = row % BLOCK_M
        shared_row = (
            (row // BLOCK_M) * ALIGNED_BM
            + (idx_in_block // 128) * 128
            + (idx_in_block % 32) * 4
            + (idx_in_block % 128) // 32
        )
        tl.store(S_SHARED_ptr + pack_idx * SHARED_COL_STRIDE + shared_row, packed_i32)


class _DummySingleRankGroup:
    def size(self) -> int:
        return 1

    def rank(self) -> int:
        return 0

    def barrier(self) -> None:
        return


_MEGA_MOE_SYM_BUFFERS: dict[tuple[Any, ...], Any] = {}
_SHARED_EXPERT_STREAMS: dict[int, Any] = {}
_IDENTITY_MHC_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_shared_expert_stream(device: torch.device) -> Any:
    torch_device = get_torch_device()
    idx = device.index if device.index is not None else torch_device.current_device()
    stream = _SHARED_EXPERT_STREAMS.get(idx)
    if stream is None:
        with torch_device.device(idx):
            stream = torch_device.Stream(device=device)
        _SHARED_EXPERT_STREAMS[idx] = stream
    return stream


def _get_identity_post_comb(num_tokens: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (num_tokens, device.index or 0)
    cached = _IDENTITY_MHC_CACHE.get(key)
    if cached is None or cached[0].device != device:
        zero_post = torch.zeros((num_tokens, 4, 1), dtype=torch.float32, device=device)
        eye_comb = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).expand(num_tokens, 4, 4).contiguous()
        cached = (zero_post, eye_comb)
        _IDENTITY_MHC_CACHE[key] = cached
    return cached


def try_sm100_mega_mhc(
    hidden_streams: torch.Tensor,
    pre_mix: torch.Tensor,
    hc_module: Any,
    norm_module: nn.Module,
    *,
    post_multiplier: float = 2.0,
    prev_sublayer_out: torch.Tensor | None = None,
    prev_post: torch.Tensor | None = None,
    prev_comb: torch.Tensor | None = None,
    mega_moe_target: tuple[Any, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse ``(optional mhc_expand) + hc + mhc_collapse + RMSNorm + FP8 quant`` via ``deep_gemm.mega_mhc`` on SM100."""
    if (
        torch.is_grad_enabled()
        or not IS_CUDA_AVAILABLE
        or not hidden_streams.is_cuda
        or hidden_streams.dtype != torch.bfloat16
        or get_gpu_compute_capability() != 100
        or hc_module.hc_mult != 4
    ):
        return None
    lead_shape = hidden_streams.shape[:-2]
    d = hidden_streams.shape[-1]
    num_tokens = hidden_streams.numel() // (4 * d)
    if num_tokens == 0 or num_tokens > 32768 or d % 1024 != 0:
        return None
    try:
        import deep_gemm
    except Exception:
        return None

    device = hidden_streams.device
    res_3d = hidden_streams.reshape(num_tokens, 4, d).contiguous()
    if prev_sublayer_out is not None and prev_post is not None and prev_comb is not None:
        x_2d = prev_sublayer_out.reshape(num_tokens, d).contiguous()
        post_3d = prev_post.reshape(num_tokens, 4, 1).contiguous()
        comb_3d = prev_comb.reshape(num_tokens, 4, 4).contiguous()
    else:
        x_2d = res_3d[:, 0, :].contiguous()
        post_3d, comb_3d = _get_identity_post_comb(num_tokens, device)

    prev_mix_3d = pre_mix.reshape(num_tokens, 4, 1).contiguous()
    fn_f, base_f, scale_f = hc_module._get_fp32_params()
    norm_w = norm_module.weight
    if norm_w.dtype != torch.bfloat16 or not norm_w.is_contiguous():
        if norm_w.is_inference():
            norm_w = norm_w.to(torch.bfloat16).contiguous()
        else:
            w_key = (norm_w.data_ptr(), norm_w._version)
            w_cached = norm_module.__dict__.get("_bf16_weight_cache")
            if w_cached is None or w_cached[0] != w_key:
                with torch.inference_mode(False), torch.no_grad():
                    w_cached = (w_key, norm_w.to(torch.bfloat16).contiguous())
                norm_module.__dict__["_bf16_weight_cache"] = w_cached
            norm_w = w_cached[1]

    new_residual = torch.empty_like(res_3d)
    new_prev_mix = torch.empty((num_tokens, 4, 1), dtype=torch.float32, device=device)
    new_post_mix = torch.empty((num_tokens, 4, 1), dtype=torch.float32, device=device)
    new_comb_res_mix = torch.empty((num_tokens, 4, 4), dtype=torch.float32, device=device)
    y_bf16 = torch.empty((num_tokens, d), dtype=torch.bfloat16, device=device)

    y_fp8 = y_gemm_sf = y_routed_sf = y_shared_sf = None
    shared_sf_block_m = 0
    fuse_fp8 = getattr(norm_module, "fuse_fp8_quant", False)
    if mega_moe_target is not None:
        sym_buffer, shared_sf_block_m = mega_moe_target
        y_fp8 = sym_buffer.x[:num_tokens]
        y_routed_sf = sym_buffer.x_sf[:num_tokens]
        y_shared_sf = sym_buffer.shared_l1_acts_sf[:num_tokens]
    elif fuse_fp8:
        y_fp8 = torch.empty((num_tokens, d), dtype=torch.float8_e4m3fn, device=device)
        m_pad = ((num_tokens + 3) // 4) * 4
        s_packed_storage = torch.empty((d // 128, m_pad), dtype=torch.int32, device=device)
        y_gemm_sf = torch.as_strided(s_packed_storage, (num_tokens, d // 128), (1, m_pad))

    with get_torch_device().device(device):
        deep_gemm.mega_mhc(
            x_2d,
            res_3d,
            prev_mix_3d,
            post_3d,
            comb_3d,
            fn=fn_f,
            mix_scales=scale_f,
            mix_bases=base_f,
            hc_mult=4,
            hc_norm_eps=float(hc_module.input_norm.eps),
            hc_pre_eps=float(hc_module.hc_eps),
            hc_post_scale=float(post_multiplier),
            sinkhorn_eps=float(hc_module.hc_eps),
            num_sinkhorn_iters=int(hc_module.hc_sinkhorn_iters),
            rmsnorm_weight=norm_w,
            rmsnorm_eps=float(norm_module.variance_epsilon),
            rmsnorm_scale=1.0,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
            y_fp8=y_fp8,
            y_gemm_sf=y_gemm_sf,
            y_routed_sf=y_routed_sf,
            y_shared_sf=y_shared_sf,
            shared_sf_block_m=shared_sf_block_m,
        )

    y_out = y_bf16.view(*lead_shape, d)
    if mega_moe_target is not None:
        y_out._mega_moe_buf_ready = True
    elif y_fp8 is not None and y_gemm_sf is not None:
        s_holder = torch.empty((0,), dtype=SCALE_DTYPE, device=device)
        s_holder._sm100_sfa_packed = y_gemm_sf
        y_out._fp8_quant_cache = (y_fp8, s_holder)

    return (
        new_residual.view(*lead_shape, 4, d),
        new_prev_mix.view(*lead_shape, 4),
        new_post_mix.view(*lead_shape, 4),
        new_comb_res_mix.view(*lead_shape, 4, 4),
        y_out,
    )
