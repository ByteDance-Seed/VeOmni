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

"""Lazy-imported Triton kernel for ``dsa_indexer`` / ``deepseek_v41`` / ``deepinfer``."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _triton_indexer_score_kernel(
    Q_ptr,
    K_ptr,
    W_ptr,
    Out_ptr,
    RS_ptr,
    RE_ptr,
    S_q,
    N_k,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    b = bs // S_q
    s_idx = bs % S_q
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < N_k

    r_start = tl.load(RS_ptr + s_idx)
    r_end = tl.load(RE_ptr + s_idx)
    vis = n_mask & (n_offs >= r_start) & (n_offs < r_end)

    h_offs = tl.arange(0, H).to(tl.int64)
    d_offs = tl.arange(0, D).to(tl.int64)

    q = tl.load(Q_ptr + bs * (H * D) + h_offs[:, None] * D + d_offs[None, :])
    k = tl.load(K_ptr + b * (N_k * D) + n_offs[:, None] * D + d_offs[None, :], mask=vis[:, None], other=0.0)
    w = tl.load(W_ptr + bs * H + h_offs).to(tl.float32)

    dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32).to(q.dtype).to(tl.float32)
    rel = tl.maximum(dots, 0.0)
    scores = tl.sum(rel * w[:, None], axis=0)
    scores = tl.where(vis, scores, float("-inf"))
    tl.store(Out_ptr + bs * N_k + n_offs, scores, mask=n_mask)
