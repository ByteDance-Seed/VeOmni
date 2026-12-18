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

"""Lazy-imported Triton kernel for ``rope`` / ``deepseek_v4`` / ``deepinfer``."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _triton_interleaved_rope_inplace_kernel(
    X_ptr,
    Cos_ptr,
    Sin_ptr,
    S,
    stride_b,
    stride_s,
    stride_h,
    D: tl.constexpr,
    ROPE_HALF: tl.constexpr,
    CONJUGATE: tl.constexpr,
):
    m_idx = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)
    b_idx = m_idx // S
    s_idx = m_idx - b_idx * S
    offs = tl.arange(0, ROPE_HALF).to(tl.int64)
    cs_base = m_idx * ROPE_HALF
    c = tl.load(Cos_ptr + cs_base + offs).to(tl.float32)
    s = tl.load(Sin_ptr + cs_base + offs).to(tl.float32)
    if CONJUGATE:
        s = -s
    row_base = b_idx * stride_b + s_idx * stride_s + h_idx * stride_h + (D - 2 * ROPE_HALF)
    even_ptr = X_ptr + row_base + 2 * offs
    odd_ptr = even_ptr + 1
    x0 = tl.load(even_ptr).to(tl.float32)
    x1 = tl.load(odd_ptr).to(tl.float32)
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    tl.store(even_ptr, y0)
    tl.store(odd_ptr, y1)
