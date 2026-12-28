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

"""Ascend NPU TileLang kernels for DeepSeek-V4 block-wise FP8 and FP4 quantization."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch

from ...utils.device import get_torch_device
from .scale import resolve_fp4_scale_divisor, resolve_fp8_scale_divisor, validate_fp8_scale_pairing


tilelang.set_log_level("WARNING")

__all__ = [
    "act_quant",
    "fp4_act_quant",
    "fp8_weight_quant",
]

_FP8 = "float8_e4m3fn"
_FP4X2 = "float4_e2m1fnx2"
_E8M0 = "float8_e8m0fnu"
_BF16 = "bfloat16"
_FP32 = "float32"
_UINT8 = "uint8"
_UINT32 = "uint32"

_FP8_MAX = 448.0
_FP8_MIN_AMAX = 1e-4
_FP4_MAX = 6.0
_FP4_MIN_AMAX = 6.0 * (2.0**-126)

_ROW_UB_BUDGET_BYTES = 32768
_BLOCK_UB_BUDGET_BYTES = 98304


@lru_cache(maxsize=16)
def _device_vector_cores(device_idx: int) -> int:
    props = get_torch_device().get_device_properties(device_idx)
    return getattr(props, "vector_core_num", 2 * props.cube_core_num)


def _num_vector_cores(device: torch.device) -> int:
    device_idx = device.index if device.index is not None else get_torch_device().current_device()
    return _device_vector_cores(device_idx)


def _dtype_bytes(dtype: str) -> int:
    if dtype == _FP32:
        return 4
    if dtype in (_BF16, "float16"):
        return 2
    return 1


def _select_row_tile_groups(
    in_group_cols: int,
    out_group_cols: int,
    in_bytes: int,
    out_bytes: int,
    in_place: bool,
) -> tuple[int, bool]:
    """Select how many 1D row-blocks fit per UB tile and whether DMA fast path is eligible."""
    per_group_bytes = in_group_cols * in_bytes if in_place else (in_group_cols * in_bytes + out_group_cols * out_bytes)
    max_groups = _ROW_UB_BUDGET_BYTES // max(1, per_group_bytes)
    if max_groups < 1:
        return 32, False
    block_groups = 128
    while block_groups > max_groups and block_groups > 1:
        block_groups //= 2
    dma_aligned = ((block_groups * in_group_cols * in_bytes) % 32 == 0) and (
        (block_groups * out_group_cols * out_bytes) % 32 == 0
    )
    return block_groups, dma_aligned


def _abs_fp32_bits(value):
    """Return unsigned 32-bit magnitude bits of an FP32 value.

    For IEEE-754 float32, positive magnitudes order monotonically as ``uint32``,
    and every NaN has bits ``> 0x7F800000`` (strictly above finite values and
    ``+inf``), so integer ``max`` propagates NaN without branchy or
    fast-math-sensitive float comparisons.
    """
    return T.reinterpret(T.Cast(_FP32, value), _UINT32) & 0x7FFFFFFF


def _fp8_scale_and_e8m0(amax_bits, use_e8m0_scale: bool, scale_divisor: float = _FP8_MAX):
    """Match DeepSeek-V4's FP8 scale recipe and return ``(fp32_scale, e8m0_byte)``."""
    is_nan = amax_bits > 0x7F800000
    amax = T.reinterpret(amax_bits, _FP32)
    raw_scale = T.if_then_else(is_nan, amax, T.max(amax, _FP8_MIN_AMAX)) * (1.0 / scale_divisor)
    if use_e8m0_scale:
        bits = T.reinterpret(raw_scale, _UINT32)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & ((1 << 23) - 1)
        e8m0 = exponent + T.if_then_else(mantissa != 0, 1, 0)
        rounded = T.reinterpret(e8m0 << 23, _FP32)
        scale = T.if_then_else(is_nan, raw_scale, rounded)
        return scale, T.Cast(_UINT8, T.if_then_else(is_nan, 0xFF, e8m0))
    return raw_scale, T.Cast(_UINT8, 0)


def _mxfp4_scale_and_e8m0(amax_bits, scale_divisor: float = _FP4_MAX):
    """Match DeepSeek-V4's FP4 UE8M0 scale recipe and return ``(fp32_scale, e8m0_byte)``."""
    is_nan = amax_bits > 0x7F800000
    amax = T.reinterpret(amax_bits, _FP32)
    min_amax = max(_FP4_MAX, scale_divisor) * (2.0**-126)
    raw_scale = T.if_then_else(is_nan, amax, T.max(amax, min_amax)) * (1.0 / scale_divisor)
    bits = T.reinterpret(raw_scale, _UINT32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & ((1 << 23) - 1)
    e8m0 = exponent + T.if_then_else(mantissa != 0, 1, 0)
    rounded = T.reinterpret(e8m0 << 23, _FP32)
    scale = T.if_then_else(is_nan, raw_scale, rounded)
    return scale, T.Cast(_UINT8, T.if_then_else(is_nan, 0xFF, e8m0))


def _encode_e2m1_code(value):
    """Encode an FP32 value clamped to [-6, 6] into a 4-bit E2M1 code (round-to-nearest-even)."""
    bits = T.reinterpret(value, _UINT32)
    sign_bit = (bits >> 31) << 3
    a = T.abs(value)
    mag = T.if_then_else(
        a <= 0.25,
        0,
        T.if_then_else(
            a < 0.75,
            1,
            T.if_then_else(
                a <= 1.25,
                2,
                T.if_then_else(
                    a < 1.75,
                    3,
                    T.if_then_else(
                        a <= 2.5,
                        4,
                        T.if_then_else(a < 3.5, 5, T.if_then_else(a <= 5.0, 6, 7)),
                    ),
                ),
            ),
        ),
    )
    return T.Cast(_UINT32, mag) | sign_bit


def _quant_dequant_e2m1(value):
    """Quantize-dequantize an FP32 value clamped to [-6, 6] onto the E2M1 grid (round-to-nearest-even)."""
    bits = T.reinterpret(value, _UINT32)
    is_neg = (bits >> 31) != 0
    a = T.abs(value)
    mag = T.if_then_else(
        a <= 0.25,
        0.0,
        T.if_then_else(
            a < 0.75,
            0.5,
            T.if_then_else(
                a <= 1.25,
                1.0,
                T.if_then_else(
                    a < 1.75,
                    1.5,
                    T.if_then_else(
                        a <= 2.5,
                        2.0,
                        T.if_then_else(a < 3.5, 3.0, T.if_then_else(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return T.if_then_else(is_neg, -mag, mag)


@tilelang.jit(target="ascend")
def _build_row_quant_kernel(
    cols: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    num_cores: int,
):
    """Compile and cache row-wise FP8 quantization on Ascend vector cores."""
    rows = T.dynamic("rows")
    scale_cols = cols // block_cols
    is_e8m0 = scale_dtype == _E8M0
    out_dtype = in_dtype if dequant else _FP8
    y_buf_dtype = in_dtype if dequant else _UINT8
    s_buf_dtype = _UINT8 if is_e8m0 else _FP32
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    s_bytes = 1 if is_e8m0 else 4
    block_groups, use_fast_dma = _select_row_tile_groups(block_cols, block_cols, in_bytes, out_bytes, in_place=dequant)
    s_dma_aligned = use_fast_dma and ((block_groups * s_bytes) % 32 == 0)
    threads = max(32, block_groups)

    @T.prim_func
    def row_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(rows, scale_cols), scale_dtype],
    ):
        total_groups = rows * scale_cols
        with T.Kernel(num_cores) as core_id:
            if not dequant:
                y_u8 = T.view(Y, (rows, cols), dtype=_UINT8)
            if is_e8m0:
                s_u8 = T.view(S, (rows, scale_cols), dtype=_UINT8)
            if use_fast_dma:
                x_1d = T.view(X, (total_groups * block_cols,), dtype=in_dtype)
                y_1d = T.view(Y, (total_groups * block_cols,), dtype=y_buf_dtype)
                s_1d = T.view(S, (total_groups,), dtype=s_buf_dtype)

                x_ub = T.alloc_shared((block_groups, block_cols), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * block_cols,), dtype=in_dtype)
                if not dequant:
                    y_ub = T.alloc_shared((block_groups, block_cols), y_buf_dtype)
                    y_ub_1d = T.view(y_ub, (block_groups * block_cols,), dtype=y_buf_dtype)
                if s_dma_aligned:
                    s_ub = T.alloc_shared((block_groups,), s_buf_dtype)

            for tile_idx in T.Persistent([T.ceildiv(total_groups, block_groups)], num_cores, core_id):
                g_base = tile_idx * block_groups
                if use_fast_dma and (g_base + block_groups <= total_groups):
                    elem_off = g_base * block_cols
                    T.copy(x_1d[elem_off : elem_off + block_groups * block_cols], x_ub_1d)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                amax_bits = T.alloc_var(_UINT32, init=0)
                                for j in range(block_cols):
                                    amax_bits = T.max(amax_bits, _abs_fp32_bits(x_ub[i, j]))
                                scale, e8m0 = _fp8_scale_and_e8m0(amax_bits, use_e8m0_scale)
                                s_val = e8m0 if is_e8m0 else scale
                                if s_dma_aligned:
                                    s_ub[i] = s_val
                                else:
                                    s_1d[g_base + i] = s_val
                                for j in range(block_cols):
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP8_MAX, _FP8_MAX),
                                    )
                                    if dequant:
                                        x_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * scale)
                                    else:
                                        y_ub[i, j] = T.reinterpret(q, _UINT8)
                    if dequant:
                        T.copy(x_ub_1d, y_1d[elem_off : elem_off + block_groups * block_cols])
                    else:
                        T.copy(y_ub_1d, y_1d[elem_off : elem_off + block_groups * block_cols])
                    if s_dma_aligned:
                        T.copy(s_ub, s_1d[g_base : g_base + block_groups])
                else:
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                g = g_base + i
                                if g < total_groups:
                                    row = g // scale_cols
                                    col_group = g % scale_cols
                                    col_base = col_group * block_cols
                                    amax_bits = T.alloc_var(_UINT32, init=0)
                                    for j in range(block_cols):
                                        amax_bits = T.max(amax_bits, _abs_fp32_bits(X[row, col_base + j]))
                                    scale, e8m0 = _fp8_scale_and_e8m0(amax_bits, use_e8m0_scale)
                                    if is_e8m0:
                                        s_u8[row, col_group] = e8m0
                                    else:
                                        S[row, col_group] = scale
                                    for j in range(block_cols):
                                        q = T.Cast(
                                            _FP8,
                                            T.clamp(
                                                T.Cast(_FP32, X[row, col_base + j]) / scale,
                                                -_FP8_MAX,
                                                _FP8_MAX,
                                            ),
                                        )
                                        if dequant:
                                            Y[row, col_base + j] = T.Cast(out_dtype, T.Cast(_FP32, q) * scale)
                                        else:
                                            y_u8[row, col_base + j] = T.reinterpret(q, _UINT8)

    return row_quant


@tilelang.jit(target="ascend")
def _build_block_quant_kernel(
    cols: int,
    block_rows: int,
    block_cols: int,
    in_dtype: str,
    scale_dtype: str,
    use_e8m0_scale: bool,
    dequant: bool,
    num_cores: int,
    scale_divisor: float = _FP8_MAX,
):
    """Compile and cache 2D block FP8 quantization on Ascend vector cores."""
    rows = T.dynamic("rows")
    scale_rows = rows // block_rows
    scale_cols = cols // block_cols
    is_e8m0 = scale_dtype == _E8M0
    out_dtype = _BF16 if dequant else _FP8
    in_place = dequant and (in_dtype == out_dtype)
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    ub_bytes = block_rows * block_cols * (in_bytes if in_place else (in_bytes + out_bytes))
    use_ub = (
        (ub_bytes <= _BLOCK_UB_BUDGET_BYTES)
        and ((block_cols * in_bytes) % 32 == 0)
        and ((block_cols * out_bytes) % 32 == 0)
    )
    threads = 128
    block_elems = block_rows * block_cols

    @T.prim_func
    def block_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, cols), out_dtype],
        S: T.Tensor[(scale_rows, scale_cols), scale_dtype],
    ):
        with T.Kernel(num_cores) as core_id:
            if use_ub:
                x_ub = T.alloc_shared((block_rows, block_cols), in_dtype)
                if not in_place:
                    y_ub = T.alloc_shared((block_rows, block_cols), out_dtype)
            elif not dequant:
                y_u8 = T.view(Y, (rows, cols), dtype=_UINT8)
            scale_ub = T.alloc_shared((1,), _FP32)
            if is_e8m0:
                s_u8 = T.view(S, (scale_rows, scale_cols), dtype=_UINT8)
                e8m0_ub = T.alloc_shared((1,), _UINT8)

            for pid_m, pid_n in T.Persistent([scale_rows, scale_cols], num_cores, core_id):
                row_base = pid_m * block_rows
                col_base = pid_n * block_cols
                if use_ub:
                    T.copy(
                        X[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        x_ub,
                    )
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _UINT32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], _abs_fp32_bits(x_ub[i, j]))
                        amax_frag = T.alloc_fragment((1,), _UINT32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, e8m0 = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale, scale_divisor)
                            scale_ub[0] = scale
                            if is_e8m0:
                                e8m0_ub[0] = e8m0
                        for i, j in T.Parallel(block_rows, block_cols):
                            sc = scale_ub[0]
                            q = T.Cast(_FP8, T.clamp(T.Cast(_FP32, x_ub[i, j]) / sc, -_FP8_MAX, _FP8_MAX))
                            if in_place:
                                x_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                            elif dequant:
                                y_ub[i, j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                            else:
                                y_ub[i, j] = q
                    if in_place:
                        T.copy(
                            x_ub,
                            Y[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        )
                    else:
                        T.copy(
                            y_ub,
                            Y[row_base : row_base + block_rows, col_base : col_base + block_cols],
                        )
                else:
                    with T.SimtVF(threads=threads):
                        acc = T.alloc_reducer((1,), _UINT32, op="max")
                        T.reducer_init(acc)
                        for i, j in T.Parallel(block_rows, block_cols):
                            T.reducer_update(acc[0], _abs_fp32_bits(X[row_base + i, col_base + j]))
                        amax_frag = T.alloc_fragment((1,), _UINT32)
                        T.finalize_reducer(acc, amax_frag)
                        if T.get_thread_binding() == 0:
                            scale, e8m0 = _fp8_scale_and_e8m0(amax_frag[0], use_e8m0_scale, scale_divisor)
                            scale_ub[0] = scale
                            if is_e8m0:
                                e8m0_ub[0] = e8m0
                        for tid in T.Parallel(threads):
                            sc = scale_ub[0]
                            for step in range((block_elems + threads - 1) // threads):
                                idx = tid + step * threads
                                if idx < block_elems:
                                    i = idx // block_cols
                                    j = idx % block_cols
                                    q = T.Cast(
                                        _FP8,
                                        T.clamp(
                                            T.Cast(_FP32, X[row_base + i, col_base + j]) / sc,
                                            -_FP8_MAX,
                                            _FP8_MAX,
                                        ),
                                    )
                                    if dequant:
                                        Y[row_base + i, col_base + j] = T.Cast(out_dtype, T.Cast(_FP32, q) * sc)
                                    else:
                                        y_u8[row_base + i, col_base + j] = T.reinterpret(q, _UINT8)

                if is_e8m0:
                    s_u8[pid_m, pid_n] = e8m0_ub[0]
                else:
                    S[pid_m, pid_n] = scale_ub[0]

    return block_quant


@tilelang.jit(target="ascend")
def _build_fp4_quant_kernel(
    cols: int,
    group_size: int,
    in_dtype: str,
    dequant: bool,
    num_cores: int,
    scale_divisor: float = _FP4_MAX,
):
    """Compile and cache row-wise MXFP4 quantization on Ascend vector cores."""
    rows = T.dynamic("rows")
    num_col_groups = cols // group_size
    packed_cols = cols // 2
    out_cols = cols if dequant else packed_cols
    out_group_cols = group_size if dequant else group_size // 2
    out_dtype = _BF16 if dequant else _FP4X2
    y_buf_dtype = _BF16 if dequant else _UINT8
    in_place = dequant and (in_dtype == out_dtype)
    in_bytes = _dtype_bytes(in_dtype)
    out_bytes = _dtype_bytes(out_dtype)
    block_groups, use_fast_dma = _select_row_tile_groups(
        group_size, out_group_cols, in_bytes, out_bytes, in_place=in_place
    )
    s_dma_aligned = use_fast_dma and (block_groups % 32 == 0)
    threads = max(32, block_groups)

    @T.prim_func
    def fp4_quant(
        X: T.Tensor[(rows, cols), in_dtype],
        Y: T.Tensor[(rows, out_cols), out_dtype],
        S: T.Tensor[(rows, num_col_groups), _E8M0],
    ):
        total_groups = rows * num_col_groups
        with T.Kernel(num_cores) as core_id:
            if not dequant:
                y_u8 = T.view(Y, (rows, out_cols), dtype=_UINT8)
            s_u8 = T.view(S, (rows, num_col_groups), dtype=_UINT8)

            if use_fast_dma:
                x_1d = T.view(X, (total_groups * group_size,), dtype=in_dtype)
                y_1d = T.view(Y, (total_groups * out_group_cols,), dtype=y_buf_dtype)
                s_1d = T.view(S, (total_groups,), dtype=_UINT8)

                x_ub = T.alloc_shared((block_groups, group_size), in_dtype)
                x_ub_1d = T.view(x_ub, (block_groups * group_size,), dtype=in_dtype)
                if not in_place:
                    y_ub = T.alloc_shared((block_groups, out_group_cols), y_buf_dtype)
                    y_ub_1d = T.view(y_ub, (block_groups * out_group_cols,), dtype=y_buf_dtype)
                if s_dma_aligned:
                    s_ub = T.alloc_shared((block_groups,), _UINT8)

            for tile_idx in T.Persistent([T.ceildiv(total_groups, block_groups)], num_cores, core_id):
                g_base = tile_idx * block_groups
                if use_fast_dma and (g_base + block_groups <= total_groups):
                    x_off = g_base * group_size
                    y_off = g_base * out_group_cols
                    T.copy(x_1d[x_off : x_off + block_groups * group_size], x_ub_1d)
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                amax_bits = T.alloc_var(_UINT32, init=0)
                                for j in range(group_size):
                                    amax_bits = T.max(amax_bits, _abs_fp32_bits(x_ub[i, j]))
                                scale, e8m0 = _mxfp4_scale_and_e8m0(amax_bits, scale_divisor)
                                if s_dma_aligned:
                                    s_ub[i] = e8m0
                                else:
                                    s_1d[g_base + i] = e8m0
                                if in_place:
                                    for j in range(group_size):
                                        v = T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP4_MAX, _FP4_MAX)
                                        x_ub[i, j] = T.Cast(out_dtype, _quant_dequant_e2m1(v) * scale)
                                elif dequant:
                                    for j in range(group_size):
                                        v = T.clamp(T.Cast(_FP32, x_ub[i, j]) / scale, -_FP4_MAX, _FP4_MAX)
                                        y_ub[i, j] = T.Cast(out_dtype, _quant_dequant_e2m1(v) * scale)
                                else:
                                    for p in range(group_size // 2):
                                        v0 = T.clamp(T.Cast(_FP32, x_ub[i, 2 * p]) / scale, -_FP4_MAX, _FP4_MAX)
                                        v1 = T.clamp(T.Cast(_FP32, x_ub[i, 2 * p + 1]) / scale, -_FP4_MAX, _FP4_MAX)
                                        c0 = _encode_e2m1_code(v0)
                                        c1 = _encode_e2m1_code(v1)
                                        y_ub[i, p] = T.Cast(_UINT8, c0 | (c1 << 4))
                    if in_place:
                        T.copy(x_ub_1d, y_1d[y_off : y_off + block_groups * out_group_cols])
                    else:
                        T.copy(y_ub_1d, y_1d[y_off : y_off + block_groups * out_group_cols])
                    if s_dma_aligned:
                        T.copy(s_ub, s_1d[g_base : g_base + block_groups])
                else:
                    with T.SimtVF(threads=threads):
                        for i in T.Parallel(threads):
                            if i < block_groups:
                                g = g_base + i
                                if g < total_groups:
                                    row = g // num_col_groups
                                    col_group = g % num_col_groups
                                    col_base = col_group * group_size
                                    amax_bits = T.alloc_var(_UINT32, init=0)
                                    for j in range(group_size):
                                        amax_bits = T.max(amax_bits, _abs_fp32_bits(X[row, col_base + j]))
                                    scale, e8m0 = _mxfp4_scale_and_e8m0(amax_bits, scale_divisor)
                                    s_u8[row, col_group] = e8m0
                                    if dequant:
                                        for j in range(group_size):
                                            v = T.clamp(
                                                T.Cast(_FP32, X[row, col_base + j]) / scale,
                                                -_FP4_MAX,
                                                _FP4_MAX,
                                            )
                                            Y[row, col_base + j] = T.Cast(out_dtype, _quant_dequant_e2m1(v) * scale)
                                    else:
                                        pack_base = col_group * (group_size // 2)
                                        for p in range(group_size // 2):
                                            v0 = T.clamp(
                                                T.Cast(_FP32, X[row, col_base + 2 * p]) / scale,
                                                -_FP4_MAX,
                                                _FP4_MAX,
                                            )
                                            v1 = T.clamp(
                                                T.Cast(_FP32, X[row, col_base + 2 * p + 1]) / scale,
                                                -_FP4_MAX,
                                                _FP4_MAX,
                                            )
                                            c0 = _encode_e2m1_code(v0)
                                            c1 = _encode_e2m1_code(v1)
                                            y_u8[row, pack_base + p] = T.Cast(_UINT8, c0 | (c1 << 4))

    return fp4_quant


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    dequant: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-wise FP8 activation quantization on Ascend NPU."""
    cols = x.size(-1)
    assert cols % block_size == 0
    validate_fp8_scale_pairing(scale_fmt, scale_dtype)
    tl_scale_dtype = _E8M0 if scale_dtype == torch.float8_e8m0fnu else _FP32
    z = x.contiguous()
    y = torch.empty_like(z) if dequant else torch.empty_like(z, dtype=torch.float8_e4m3fn)
    s = z.new_empty(*z.size()[:-1], cols // block_size, dtype=scale_dtype)
    with get_torch_device().device(z.device):
        kernel = _build_row_quant_kernel(
            cols,
            block_size,
            _BF16,
            tl_scale_dtype,
            scale_fmt is not None,
            dequant,
            _num_vector_cores(z.device),
        )
        kernel(z.view(-1, cols), y.view(-1, cols), s.view(-1, cols // block_size))
    if dequant:
        return y
    return y, s


def fp8_weight_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-wise ``block_size x block_size`` FP8 weight quantization on Ascend NPU."""
    if x.dim() != 2:
        raise ValueError(f"fp8_weight_quant expects a 2D weight, got shape {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"fp8_weight_quant expects a bfloat16 or float32 weight on Ascend NPU, got {x.dtype}")
    validate_fp8_scale_pairing(scale_fmt, scale_dtype)
    rows, cols = x.shape
    if rows % block_size or cols % block_size:
        raise ValueError(f"weight shape {(rows, cols)} is not divisible by block_size {block_size}")
    in_tl_dtype = _FP32 if x.dtype == torch.float32 else _BF16
    tl_scale_dtype = _E8M0 if scale_dtype == torch.float8_e8m0fnu else _FP32
    div = resolve_fp8_scale_divisor(x.dtype, scale_fmt, scale_divisor)
    z = x.contiguous()
    y = z.new_empty(z.shape, dtype=torch.bfloat16 if dequant else torch.float8_e4m3fn)
    s = z.new_empty((rows // block_size, cols // block_size), dtype=scale_dtype)
    with get_torch_device().device(z.device):
        kernel = _build_block_quant_kernel(
            cols,
            block_size,
            block_size,
            in_tl_dtype,
            tl_scale_dtype,
            scale_fmt is not None,
            dequant,
            _num_vector_cores(z.device),
            scale_divisor=div,
        )
        kernel(z, y, s)
    if dequant:
        return y
    return y, s


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-wise MXFP4 E2M1 quantization on Ascend NPU."""
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"fp4_act_quant expects a bfloat16 or float32 tensor on Ascend NPU, got {x.dtype}")
    cols = x.size(-1)
    assert cols % block_size == 0 and block_size % 2 == 0
    in_tl_dtype = _FP32 if x.dtype == torch.float32 else _BF16
    div = resolve_fp4_scale_divisor(x.dtype, scale_divisor)
    z = x.contiguous()
    y = (
        z.new_empty(z.shape, dtype=torch.bfloat16)
        if dequant
        else z.new_empty(*z.shape[:-1], cols // 2, dtype=torch.float4_e2m1fn_x2)
    )
    s = z.new_empty(*z.size()[:-1], cols // block_size, dtype=torch.float8_e8m0fnu)
    with get_torch_device().device(z.device):
        kernel = _build_fp4_quant_kernel(
            cols,
            block_size,
            in_tl_dtype,
            dequant,
            _num_vector_cores(z.device),
            scale_divisor=div,
        )
        kernel(z.view(-1, cols), y.view(-1, y.size(-1)), s.view(-1, cols // block_size))
    if dequant:
        return y
    return y, s
