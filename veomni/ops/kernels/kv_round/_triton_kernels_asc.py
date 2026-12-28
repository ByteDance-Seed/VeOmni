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

"""Ascend NPU Triton-Ascend JIT kernels for FP8 and FP4 KV/indexer storage round-trips."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.runtime import driver as _triton_driver

from ....utils.device import get_torch_device


def _ensure_ascend_triton_driver() -> None:
    """Select the Ascend NPU Triton driver when ``transfer_to_npu`` shims the GPU namespace."""
    if _triton_driver is None:
        return
    try:
        from triton.backends import backends

        ascend_backend = backends.get("ascend")
        if ascend_backend is None or not ascend_backend.driver.is_active():
            return
        # Triton >= 3.3 lazily creates ``_active``; Triton 3.2 eagerly sets ``active``.
        if hasattr(_triton_driver, "_active"):
            current = _triton_driver._active
        else:
            current = getattr(_triton_driver, "active", None)
        if current is not None and (
            isinstance(current, ascend_backend.driver) or "npu" in type(current).__name__.lower()
        ):
            return
        _triton_driver.set_active(ascend_backend.driver())
    except Exception:
        pass


@functools.lru_cache(maxsize=16)
def _vector_core_count(dev_idx: int) -> int:
    try:
        props = get_torch_device().get_device_properties(dev_idx)
        num_cores = getattr(props, "vector_core_num", 0) or getattr(props, "cube_core_num", 0)
        if num_cores > 0:
            return int(num_cores)
    except Exception:
        pass
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        num_cores = props.get("num_vectorcore", -1)
        if num_cores <= 0:
            num_cores = props.get("num_aicore", 48)
        return max(int(num_cores), 1)
    except Exception:
        return 48


def _get_num_vector_cores(device: torch.device) -> int:
    """Return the number of Ascend vector cores for ``device``."""
    _ensure_ascend_triton_driver()
    dev_idx = device.index if device.index is not None else get_torch_device().current_device()
    return _vector_core_count(dev_idx)


_ASCEND_910B_UB_BYTES = 192 * 1024  # 196,608 bytes (1,572,864 bits)


@functools.lru_cache(maxsize=16)
def _ubuf_size_bytes(dev_idx: int) -> int:
    """Return Unified Buffer size in bytes for ``dev_idx``, defaulting to 192 KiB (910B/910C)."""
    try:
        props = get_torch_device().get_device_properties(dev_idx)
        ubuf_size = getattr(props, "ubuf_size", 0)
        if ubuf_size and int(ubuf_size) > 0:
            return int(ubuf_size)
    except Exception:
        pass
    return _ASCEND_910B_UB_BYTES


def _get_ubuf_size_bytes(device: torch.device) -> int:
    """Return the Unified Buffer size in bytes for ``device``."""
    dev_idx = device.index if device.index is not None else get_torch_device().current_device()
    return _ubuf_size_bytes(dev_idx)


def _select_groups_per_tile(
    block_size: int,
    is_contiguous: bool,
    *,
    is_fp4: bool = False,
    ubuf_size_bytes: int = _ASCEND_910B_UB_BYTES,
) -> int:
    """Choose a power-of-two number of groups per UB tile.

    Ascend 910B/910C chips expose a 192 KiB Unified Buffer (1,572,864 bits),
    where 4096-element FP8 tiles and 4096/8192-element FP4 tiles overflow UB
    when ``multibuffer=True``. Cap 192 KiB devices to conservative tiles
    (2048/1024 elements for contiguous/strided FP8; 1024/512 for FP4) while
    preserving larger peak-bandwidth tiles on larger-UB chips (e.g. Ascend 950).
    """
    if ubuf_size_bytes > _ASCEND_910B_UB_BYTES:
        if not is_contiguous:
            target_elems = 2048
        elif block_size <= 16:
            target_elems = 8192
        else:
            target_elems = 4096
    elif is_fp4:
        target_elems = 1024 if is_contiguous else 512
    else:
        target_elems = 2048 if is_contiguous else 1024
    groups = 1
    while groups * 2 * block_size <= target_elems and groups < 512:
        groups *= 2
    return groups


@triton.jit
def _triton_round_e4m3_bits(values):
    """Bitwise FP32 -> OCP E4M3FN -> FP32 round-trip matching ``e4m3._round_e4m3_bits``."""
    raw = values.to(tl.int32, bitcast=True)
    magnitude = raw & 0x7FFFFFFF
    sign = raw & (-2147483648)
    clamped_mag = tl.minimum(magnitude, 0x44000000)
    normal_code = (clamped_mag - (120 << 23) + 0x7FFFF + ((clamped_mag >> 20) & 1)) >> 20
    small_code = (clamped_mag.to(tl.float32, bitcast=True) + 16384.0).to(tl.int32, bitcast=True) - (141 << 23)
    code = tl.where(magnitude < (121 << 23), small_code, normal_code)
    normal_bits = (code << 20) + (120 << 23)
    small_bits = (code.to(tl.float32) * (1.0 / 512.0)).to(tl.int32, bitcast=True)
    decoded = tl.where(code < 8, small_bits, normal_bits)
    is_nan = (magnitude >= 0x7F800000) | (code >= 127)
    return tl.where(is_nan, 0x7FC00000, decoded | sign).to(tl.float32, bitcast=True)


@triton.jit
def _ascend_fp8_roundtrip_kernel(
    X,
    Y,
    TOTAL_GROUPS,
    N_BLOCKS,
    X_STRIDE_ROW,
    Y_STRIDE_ROW,
    BLOCK_SIZE: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    total_tiles = (TOTAL_GROUPS + GROUPS_PER_TILE - 1) // GROUPS_PER_TILE
    tiles_per_prog = (total_tiles + num_programs - 1) // num_programs
    tile_start = pid * tiles_per_prog
    tile_end = tl.minimum(tile_start + tiles_per_prog, total_tiles)

    col_offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    g_range = tl.arange(0, GROUPS_PER_TILE).to(tl.int64)

    for tile_idx in range(tile_start, tile_end):
        g_offs = tile_idx * GROUPS_PER_TILE + g_range
        mask = g_offs[:, None] < TOTAL_GROUPS
        if IS_CONTIGUOUS:
            offs = g_offs[:, None] * BLOCK_SIZE + col_offs[None, :]
            x_offs = offs
            y_offs = offs
        else:
            rows = g_offs // N_BLOCKS
            col_blks = g_offs % N_BLOCKS
            x_offs = rows[:, None] * X_STRIDE_ROW + col_blks[:, None] * BLOCK_SIZE + col_offs[None, :]
            y_offs = rows[:, None] * Y_STRIDE_ROW + col_blks[:, None] * BLOCK_SIZE + col_offs[None, :]

        x = tl.load(X + x_offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.0e-4)
        scaled = amax * (1.0 / 448.0)
        bits = scaled.to(tl.int32, bitcast=True)
        exp_byte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = (exp_byte << 23).to(tl.float32, bitcast=True)[:, None]
        q = _triton_round_e4m3_bits(tl.minimum(tl.maximum(x / scale, -448.0), 448.0))
        tl.store(Y + y_offs, (q * scale).to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _ascend_fp4_roundtrip_kernel(
    X,
    Y,
    TOTAL_GROUPS,
    N_BLOCKS,
    X_STRIDE_ROW,
    Y_STRIDE_ROW,
    BLOCK_SIZE: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    USE_E4M3_SCALE: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    total_tiles = (TOTAL_GROUPS + GROUPS_PER_TILE - 1) // GROUPS_PER_TILE
    tiles_per_prog = (total_tiles + num_programs - 1) // num_programs
    tile_start = pid * tiles_per_prog
    tile_end = tl.minimum(tile_start + tiles_per_prog, total_tiles)

    col_offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    g_range = tl.arange(0, GROUPS_PER_TILE).to(tl.int64)

    for tile_idx in range(tile_start, tile_end):
        g_offs = tile_idx * GROUPS_PER_TILE + g_range
        mask = g_offs[:, None] < TOTAL_GROUPS
        if IS_CONTIGUOUS:
            offs = g_offs[:, None] * BLOCK_SIZE + col_offs[None, :]
            x_offs = offs
            y_offs = offs
        else:
            rows = g_offs // N_BLOCKS
            col_blks = g_offs % N_BLOCKS
            x_offs = rows[:, None] * X_STRIDE_ROW + col_blks[:, None] * BLOCK_SIZE + col_offs[None, :]
            y_offs = rows[:, None] * Y_STRIDE_ROW + col_blks[:, None] * BLOCK_SIZE + col_offs[None, :]

        x = tl.load(X + x_offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        if USE_E4M3_SCALE:
            ratio = tl.minimum(tl.maximum(amax, 6.0 * (2.0**-9)) / 6.0, 448.0)
            scale = _triton_round_e4m3_bits(ratio)[:, None]
        else:
            scaled = tl.maximum(amax, 6.0 * (2.0**-126)) * (1.0 / 6.0)
            bits = scaled.to(tl.int32, bitcast=True)
            exp_byte = tl.minimum(((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 254)
            scale = (exp_byte << 23).to(tl.float32, bitcast=True)[:, None]

        v = tl.minimum(tl.maximum(x / scale, -6.0), 6.0)
        a = tl.abs(v)
        nearest = tl.where(
            a <= 0.25,
            0.0,
            tl.where(
                a < 0.75,
                0.5,
                tl.where(
                    a <= 1.25,
                    1.0,
                    tl.where(
                        a < 1.75,
                        1.5,
                        tl.where(a <= 2.5, 2.0, tl.where(a < 3.5, 3.0, tl.where(a <= 5.0, 4.0, 6.0))),
                    ),
                ),
            ),
        )
        sign = v.to(tl.int32, bitcast=True) & (-2147483648)
        rounded = (nearest.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
        tl.store(Y + y_offs, (rounded * scale).to(Y.dtype.element_ty), mask=mask)


def launch_fp8_roundtrip(
    x: Tensor,
    y: Tensor,
    n_rows: int,
    n_blocks: int,
    x_stride: int,
    y_stride: int,
    block_size: int,
) -> None:
    """Launch the Ascend NPU Triton-Ascend FP8 storage round-trip kernel."""
    total_groups = n_rows * n_blocks
    if total_groups <= 0:
        return
    num_cores = _get_num_vector_cores(x.device)
    ubuf_size_bytes = _get_ubuf_size_bytes(x.device)
    row_width = n_blocks * block_size
    is_contiguous = (x_stride == row_width) and (y_stride == row_width)
    groups_per_tile = _select_groups_per_tile(block_size, is_contiguous, is_fp4=False, ubuf_size_bytes=ubuf_size_bytes)
    total_tiles = (total_groups + groups_per_tile - 1) // groups_per_tile
    num_programs = min(total_tiles, num_cores)
    with get_torch_device().device(x.device):
        _ascend_fp8_roundtrip_kernel[(num_programs,)](
            x,
            y,
            total_groups,
            n_blocks,
            x_stride,
            y_stride,
            BLOCK_SIZE=block_size,
            GROUPS_PER_TILE=groups_per_tile,
            IS_CONTIGUOUS=is_contiguous,
            multibuffer=True,
        )


def launch_fp4_roundtrip(
    x: Tensor,
    y: Tensor,
    n_rows: int,
    n_blocks: int,
    x_stride: int,
    y_stride: int,
    block_size: int,
    use_e4m3_scale: bool,
) -> None:
    """Launch the Ascend NPU Triton-Ascend FP4 storage round-trip kernel."""
    total_groups = n_rows * n_blocks
    if total_groups <= 0:
        return
    num_cores = _get_num_vector_cores(x.device)
    ubuf_size_bytes = _get_ubuf_size_bytes(x.device)
    row_width = n_blocks * block_size
    is_contiguous = (x_stride == row_width) and (y_stride == row_width)
    groups_per_tile = _select_groups_per_tile(block_size, is_contiguous, is_fp4=True, ubuf_size_bytes=ubuf_size_bytes)
    total_tiles = (total_groups + groups_per_tile - 1) // groups_per_tile
    num_programs = min(total_tiles, num_cores)
    with get_torch_device().device(x.device):
        _ascend_fp4_roundtrip_kernel[(num_programs,)](
            x,
            y,
            total_groups,
            n_blocks,
            x_stride,
            y_stride,
            BLOCK_SIZE=block_size,
            GROUPS_PER_TILE=groups_per_tile,
            USE_E4M3_SCALE=use_e4m3_scale,
            IS_CONTIGUOUS=is_contiguous,
            multibuffer=True,
        )
