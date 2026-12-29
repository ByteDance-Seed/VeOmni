# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Triton grouped GEMM used by standard MoE Triton experts."""

import math
import time
from enum import Enum
from typing import Optional

import torch
import triton
import triton.language as tl

from .....utils import logging
from .....utils.device import get_torch_device, is_nvidia_cuda_device
from . import scheduling


logger = logging.get_logger(__name__)

_GROUP_GEMM_BLOCK = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP": 8}
# Bound the current single-program prefix scan and per-tile binary search.
# This is a conservative support limit, not a measured performance crossover;
# larger expert groups retain the shape-derived schedule until validated.
_COMPACT_SCHEDULE_MAX_EXPERTS = 256


class ActivationType(str, Enum):
    """Activation a grouped GEMM can apply to its own output."""

    GELU = "gelu"
    SILU = "silu"


@triton.jit
def load_with_pred_1d(ptr, skip_boundary_check: tl.constexpr, mask: tl.tensor, other=0):
    """Masked 1D load. Skip the mask when the block is aligned."""
    if not skip_boundary_check:
        return tl.load(ptr, mask, other=other)
    return tl.load(ptr)


@triton.jit
def load_with_pred_2d(
    ptr,
    skip_boundary_check_0: tl.constexpr,
    skip_boundary_check_1: tl.constexpr,
    mask_0: tl.tensor,
    mask_1: tl.tensor,
    other=0,
):
    """Masked 2D load with independent predicates on each axis."""
    if not skip_boundary_check_0 and not skip_boundary_check_1:
        return tl.load(ptr, mask_0 and mask_1, other=other)
    elif not skip_boundary_check_0 and skip_boundary_check_1:
        return tl.load(ptr, mask_0, other=other)
    elif skip_boundary_check_0 and not skip_boundary_check_1:
        return tl.load(ptr, mask_1, other=other)
    return tl.load(ptr)


@triton.jit
def store_with_pred_2d(
    ptr,
    value,
    skip_boundary_check_0: tl.constexpr,
    skip_boundary_check_1: tl.constexpr,
    mask_0: tl.tensor,
    mask_1: tl.tensor,
):
    """Masked 2D store with independent predicates on each axis."""
    if not skip_boundary_check_0 and not skip_boundary_check_1:
        tl.store(ptr, value, mask_0 and mask_1)
    elif not skip_boundary_check_0 and skip_boundary_check_1:
        tl.store(ptr, value, mask_0)
    elif skip_boundary_check_0 and not skip_boundary_check_1:
        tl.store(ptr, value, mask_1)
    else:
        tl.store(ptr, value)


@triton.jit
def load_block_with_pred_2d(ptr, skip_boundary_check_0: tl.constexpr, skip_boundary_check_1: tl.constexpr):
    """Block-pointer load with optional boundary checks."""
    if not skip_boundary_check_0 and not skip_boundary_check_1:
        return tl.load(ptr, boundary_check=(0, 1))
    elif not skip_boundary_check_0 and skip_boundary_check_1:
        return tl.load(ptr, boundary_check=(0,))
    elif skip_boundary_check_0 and not skip_boundary_check_1:
        return tl.load(ptr, boundary_check=(1,))
    return tl.load(ptr)


@triton.jit
def store_block_with_pred_2d(ptr, value, skip_boundary_check_0: tl.constexpr, skip_boundary_check_1: tl.constexpr):
    """Block-pointer store with optional boundary checks."""
    if not skip_boundary_check_0 and not skip_boundary_check_1:
        tl.store(ptr, value, boundary_check=(0, 1))
    elif not skip_boundary_check_0 and skip_boundary_check_1:
        tl.store(ptr, value, boundary_check=(0,))
    elif skip_boundary_check_0 and not skip_boundary_check_1:
        tl.store(ptr, value, boundary_check=(1,))
    else:
        tl.store(ptr, value)


@triton.jit
def get_pid_mn(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_SIZE: tl.constexpr):
    """Map a linear program id to ``(pid_m, pid_n)`` in grouped tiles."""
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def make_blocked(t: tl.tensor, intermediate_type: tl.dtype) -> tl.tensor:
    """Force an MMA layout tensor into a blocked layout via a dtype round-trip."""
    return t.to(intermediate_type).expand_dims(0).reshape(t.shape)


_sqrt1_2: triton.language.constexpr = math.sqrt(1.0 / 2)


@triton.jit
def activation_fwd(x: tl.tensor, ACTIVATION: tl.constexpr):
    """Apply ``gelu`` or ``silu`` to a GEMM result, before it leaves the kernel.

    Only the names ``veomni.ops.activation`` serves through ATen's own backward ops
    appear here, so what this computes and what the autograd path computes stay the
    same function.
    """
    orig_dtype = x.dtype
    x = x.to(tl.float32)
    if ACTIVATION == "gelu":
        y = x * 0.5 * (1.0 + tl.erf(x * _sqrt1_2))
    elif ACTIVATION == "silu":
        y = x * tl.sigmoid(x)
    else:
        tl.static_assert(False, f"Unsupported activation of {ACTIVATION}")
    return y.to(orig_dtype)


@triton.jit
def _same_nk_tile_prefix_kernel(cumsum_ptr, prefix_ptr, G: tl.constexpr, LANES: tl.constexpr):
    """Prefix the number of 128-row tiles owned by each expert on-device."""
    gids = tl.arange(0, LANES)
    # Widen before ceil division so counts near INT32_MAX cannot wrap.
    ends = tl.load(cumsum_ptr + gids, mask=gids < G, other=0).to(tl.int64)
    starts = tl.load(cumsum_ptr + gids - 1, mask=(gids > 0) & (gids < G), other=0).to(tl.int64)
    tiles = tl.where(gids < G, tl.cdiv(ends - starts, 128), 0)
    tl.store(prefix_ptr + gids, tl.cumsum(tiles), mask=gids < G)


def merged_same_nk_tile_prefix(cumsum_M: torch.Tensor, total_M: int) -> Optional[torch.Tensor]:
    """Build an optional device schedule without reading expert counts on the host."""
    G = cumsum_M.numel()
    if not is_nvidia_cuda_device(cumsum_M.device) or _GROUP_GEMM_BLOCK["BLOCK_M"] != 128 or G <= 0 or total_M <= 0:
        return None
    if G > _COMPACT_SCHEDULE_MAX_EXPERTS:
        logger.warning_once(
            f"MoE compact schedule disabled for {G} experts (> {_COMPACT_SCHEDULE_MAX_EXPERTS}); "
            "using the shape-derived grouped-GEMM launch bound."
        )
        return None
    assert cumsum_M.ndim == 1 and cumsum_M.is_contiguous()
    assert cumsum_M.dtype in (torch.int32, torch.int64)
    prefix = torch.empty_like(cumsum_M)
    with get_torch_device().device(cumsum_M.device):
        _same_nk_tile_prefix_kernel[(1,)](cumsum_M, prefix, G, triton.next_power_of_2(G))
    return prefix


@triton.heuristics(
    values={
        "N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0,
        "K_ALIGNED": lambda args: args["K"] % args["BLOCK_K"] == 0,
        "HAS_ACTIVATION": lambda args: args["ACTIVATION"] is not None,
    }
)
@triton.jit(do_not_specialize=["max_M", "total_M"])
def group_gemm_same_nk_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    act_ptr,
    cumsum_M,
    tile_cumsum,
    max_M,
    total_M,  # Total routed rows, also used for generating the algo. key.
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPOSE_A: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    # No need to support TRANPOSE_C, just ask user to calculate `c.t()` as `b.t() @ a.t()`.
    ACCUMULATE_TO_C: tl.constexpr,
    GROUP: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    K_ALIGNED: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_ACTIVATION: tl.constexpr,
    SAVE_ACTIVATION: tl.constexpr,
    COMPACT_SCHEDULE: tl.constexpr,
    b_extra_ptr=None,
    LOCAL_G: tl.constexpr = 0,
    HAS_EXTRA: tl.constexpr = False,
):
    """Grouped GEMM over tokens (M) with shared N/K per expert."""
    if COMPACT_SCHEDULE:
        # Keep both logical axes in grid.x, with adjacent programs varying N
        # first so column tiles of the same row tile can reuse their A block.
        column_tiles = tl.cdiv(N, BLOCK_N)
        pid = tl.cast(tl.program_id(0), tl.int64)
        tile_id = pid // column_tiles
        n = pid % column_tiles
        if tile_id >= tl.load(tile_cumsum + G - 1):
            return
        lo = tl.full((), 0, tl.int32)
        hi = tl.full((), G, tl.int32)
        while lo < hi:
            middle = (lo + hi) // 2
            if tile_id < tl.load(tile_cumsum + middle):
                hi = middle
            else:
                lo = middle + 1
        gid = lo.to(tl.uint64)
        previous_tiles = tl.load(tile_cumsum + gid - 1, mask=gid > 0, other=0)
        m = tile_id - previous_tiles
    else:
        m, n = get_pid_mn(tl.program_id(axis=0), max_M, N, BLOCK_M, BLOCK_N, GROUP)
        gid = tl.program_id(1).to(tl.uint64)
    gtid_start = tl.load(cumsum_M + gid - 1, mask=gid > 0, other=0)
    gtid_end = tl.load(cumsum_M + gid)
    m_size = (gtid_end - gtid_start).to(tl.uint64)

    if m * BLOCK_M >= m_size:
        return

    a_ptr += gtid_start * K
    if HAS_EXTRA:
        if gid < LOCAL_G:
            b_ptr += gid * K * N
        else:
            b_ptr = b_extra_ptr + (gid - LOCAL_G) * K * N
    else:
        b_ptr += gid * K * N
    c_ptr += gtid_start * N

    offs_m = m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n * BLOCK_N + tl.arange(0, BLOCK_N)

    offs_am = offs_m % m_size.to(tl.int64)
    offs_bn = offs_n % N

    blk_k = tl.arange(0, BLOCK_K)

    stride_am, stride_ak = (K, 1) if not TRANSPOSE_A else (1, m_size)
    stride_bk, stride_bn = (N, 1) if not TRANSPOSE_B else (1, K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + blk_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (blk_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    c_ptrs = c_ptr + N * offs_m[:, None] + 1 * offs_n[None, :]

    if ACCUMULATE_TO_C:
        c = load_with_pred_2d(
            c_ptrs,
            False,
            N_ALIGNED,
            offs_m[:, None] < m_size,
            offs_n[None, :] < N,
            other=0,
        )
    else:
        c = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # Really loading a 2D block. Using `load_with_pred_1d` as we only have one predicate.
        a = load_with_pred_1d(a_ptrs, K_ALIGNED, blk_k[None, :] < K - k * BLOCK_K, other=0)
        b = load_with_pred_1d(b_ptrs, K_ALIGNED, blk_k[:, None] < K - k * BLOCK_K, other=0)

        c = tl.dot(a, b, c)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_ACTIVATION:
        # Makes GELU_APPROX faster, not sure why..
        c = make_blocked(c, c_ptr.dtype.element_ty)
        if SAVE_ACTIVATION:
            store_with_pred_2d(
                act_ptr + gtid_start * N + N * offs_m[:, None] + offs_n[None, :],
                c,
                False,
                N_ALIGNED,
                offs_m[:, None] < m_size,
                offs_n[None, :] < N,
            )
        c = activation_fwd(c, ACTIVATION)

    store_with_pred_2d(c_ptrs, c, False, N_ALIGNED, offs_m[:, None] < m_size, offs_n[None, :] < N)


def same_nk_tile_schedule(cumsum_M: torch.Tensor, total_M: int) -> tuple[Optional[torch.Tensor], Optional[int]]:
    """Build one eager row-tile prefix and its host-side total-row contract.

    The prefix follows the expert boundaries in ``cumsum_M`` and can be reused
    only by inputs with the same row grouping and ``total_M`` rows. Compile,
    capture and unsupported metadata retain the original shape-based schedule.
    No device scalar is read by this selection or prefix construction.
    """
    if scheduling.must_use_shape_derived_bound():
        return None, None
    if type(total_M) is not int:
        raise TypeError("Schedule total_M must be a Python int")
    prefix = merged_same_nk_tile_prefix(cumsum_M, total_M)
    return prefix, total_M if prefix is not None else None


def group_gemm_same_nk(
    a: torch.Tensor,
    b: torch.Tensor,
    cumsum_M: torch.Tensor,
    max_M: int,
    transpose_a: bool = False,
    transpose_b: bool = False,
    activation: Optional[ActivationType] = None,
    save_activation: bool = False,
    c: Optional[torch.Tensor] = None,
    tile_cumsum: Optional[torch.Tensor] = None,
    tile_total_M: Optional[int] = None,
    *,
    b_extra: Optional[torch.Tensor] = None,
):
    """Grouped gemm for same nk

    Keyword arguments:
    a -- lhs matrixs to be matrix multiplied
    b -- rhs matrixs to be matrix multiplied
    cumsum_M -- matrixs's size cumsum on M
    max_M -- matrixs's max size on M
    transpose_a -- transpose `a` or not
    transpose_b -- transpose `b` or not
    activation -- activation type if needed
    save_activation -- return the activation's input or not
    c -- which tensor accumulate to, c = c + ggemm(a, b)
    tile_cumsum -- optional device prefix of per-expert 128-row tile counts
    tile_total_M -- host integer row total used to build tile_cumsum; required
                    with a prefix and equal to a.shape[0]
    b_extra -- dense extra weight groups for the trailing physical expert slots
    """
    if transpose_b:
        G, N, K = b.shape
    else:
        G, K, N = b.shape

    local_groups = G
    if b_extra is not None:
        if (
            b_extra.ndim != 3
            or b_extra.shape[1:] != b.shape[1:]
            or b_extra.dtype != b.dtype
            or b_extra.device != b.device
            or b_extra.layout != torch.strided
            or not b_extra.is_contiguous()
        ):
            raise ValueError("b_extra must be dense contiguous with the same dtype, device and trailing shape as b.")
        G += b_extra.shape[0]

    assert not transpose_a, "Transpose A not tested yet."

    assert a.dtype in [torch.bfloat16, torch.float16], a.dtype
    assert b.dtype in [torch.bfloat16, torch.float16], b.dtype

    assert a.device == b.device, f"a.device = {a.device}, b.device = {b.device}"

    assert len(cumsum_M) == G

    assert activation is None or activation in list(ActivationType), f"Not implemented: activation is {activation}."
    assert activation or not save_activation, "Can't save activation since activation type is None"

    assert a.is_contiguous() and b.is_contiguous(), "Not implemented: Noncontiguous input."

    if tile_cumsum is not None:
        if type(tile_total_M) is not int:
            raise TypeError("tile_total_M must be a Python int when a tile prefix is provided")
        if tile_total_M != a.shape[0]:
            raise ValueError("Tile prefix total does not match the grouped-GEMM input row count")
        assert tile_cumsum.device == cumsum_M.device and tile_cumsum.shape == cumsum_M.shape
        assert tile_cumsum.dtype == cumsum_M.dtype and tile_cumsum.is_contiguous()

    c_is_none = c is None
    if c_is_none:
        c = torch.empty((a.shape[1] if transpose_a else a.shape[0], N), dtype=a.dtype, device=a.device)

    if save_activation:
        act = torch.empty_like(c)

    use_compact = tile_cumsum is not None and _GROUP_GEMM_BLOCK["BLOCK_M"] == 128

    def grid(meta):
        """Bound the launch using shapes only, including when a prefix exists."""
        if use_compact:
            row_tiles = triton.cdiv(a.shape[0], meta["BLOCK_M"]) + G - 1
            return (row_tiles * triton.cdiv(N, meta["BLOCK_N"]),)
        return (triton.cdiv(max_M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]), G)

    with get_torch_device().device(a.device):
        group_gemm_same_nk_kernel[grid](
            a_ptr=a,
            b_ptr=b,
            b_extra_ptr=b_extra,
            c_ptr=c,
            act_ptr=act if save_activation else None,
            cumsum_M=cumsum_M,
            tile_cumsum=tile_cumsum,
            max_M=max_M,
            total_M=a.shape[0],
            G=G,
            LOCAL_G=local_groups,
            HAS_EXTRA=b_extra is not None,
            K=K,
            N=N,
            TRANSPOSE_A=transpose_a,
            TRANSPOSE_B=transpose_b,
            ACCUMULATE_TO_C=not c_is_none,
            ACTIVATION=activation,
            SAVE_ACTIVATION=save_activation,
            COMPACT_SCHEDULE=use_compact,
            **_GROUP_GEMM_BLOCK,
        )

    if save_activation:
        return c, act

    return c


@triton.heuristics(
    values={
        "M_ALIGNED": lambda args: args["M"] % args["BLOCK_M"] == 0,
        "N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0,
    }
)
@triton.jit(do_not_specialize=["total_K"])
def group_gemm_same_mn_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    cumsum_K,
    total_K,  # Used for generating algo. key only.
    G: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPOSE_A: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    ACCUMULATE_TO_C: tl.constexpr,
    GROUP: tl.constexpr,
    M_ALIGNED: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    group_indices_ptr=None,
    HAS_GROUP_INDICES: tl.constexpr = False,
):
    """Grouped GEMM over tokens (K) with shared M/N per expert. Used for wgrad."""
    m, n = get_pid_mn(tl.program_id(axis=0), M, N, BLOCK_M, BLOCK_N, GROUP)
    gid = tl.program_id(1).to(tl.uint64)
    if HAS_GROUP_INDICES:
        gid = tl.load(group_indices_ptr + gid).to(tl.uint64)
    gtid_start = tl.load(cumsum_K + gid - 1, mask=gid > 0, other=0)
    gtid_end = tl.load(cumsum_K + gid)
    k = (gtid_end - gtid_start).to(tl.uint64)

    if TRANSPOSE_A:
        a_block_ptr = tl.make_block_ptr(
            base=a_ptr + gtid_start * M,
            shape=(M, k),
            strides=(1, M),
            offsets=(m * BLOCK_M, 0),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(0, 1),
        )
    else:
        a_block_ptr = tl.make_block_ptr(
            base=a_ptr + gtid_start * M,
            shape=(M, k),
            strides=(k, 1),
            offsets=(m * BLOCK_M, 0),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(1, 0),
        )
    if TRANSPOSE_B:
        b_block_ptr = tl.make_block_ptr(
            base=b_ptr + gtid_start * N,
            shape=(k, N),
            strides=(1, k),
            offsets=(0, n * BLOCK_N),
            block_shape=(BLOCK_K, BLOCK_N),
            order=(0, 1),
        )
    else:
        b_block_ptr = tl.make_block_ptr(
            base=b_ptr + gtid_start * N,
            shape=(k, N),
            strides=(N, 1),
            offsets=(0, n * BLOCK_N),
            block_shape=(BLOCK_K, BLOCK_N),
            order=(1, 0),
        )
    c_block_ptr = tl.make_block_ptr(
        base=c_ptr + gid * M * N,
        shape=(M, N),
        strides=(N, 1),
        offsets=(m * BLOCK_M, n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )

    # Special case: no GEMM needed.
    if k == 0:
        if not ACCUMULATE_TO_C:
            # Zero out the corresponding output region.
            store_block_with_pred_2d(
                c_block_ptr,
                # tl.zeros(..., dtype=c_block_ptr.dtype.element_ty) raises "not implemented".
                tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32).to(c_block_ptr.dtype.element_ty),
                M_ALIGNED,
                N_ALIGNED,
            )
        else:
            # Nothing to do then, just leave the kernel.
            pass

        return

    if ACCUMULATE_TO_C:
        out = load_block_with_pred_2d(c_block_ptr, M_ALIGNED, N_ALIGNED).to(tl.float32)
    else:
        out = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # FIXME: Weird type conversion.
    for _ in range(tl.cdiv(k.to(tl.int64), BLOCK_K)):
        a = load_block_with_pred_2d(a_block_ptr, M_ALIGNED, False)
        b = load_block_with_pred_2d(b_block_ptr, False, N_ALIGNED)

        out += tl.dot(a, b)

        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    store_block_with_pred_2d(c_block_ptr, out.to(c_block_ptr.dtype.element_ty), M_ALIGNED, N_ALIGNED)


def weight_grad_tile_size() -> int:
    """Return the reduction width that replica prefixes must preserve."""
    return _GROUP_GEMM_BLOCK["BLOCK_K"]


def _launch_weight_grad(
    kernel, a, b, c, cumsum, original_total, groups, m, n, accumulate, group_indices, launch_groups
):
    kernel[lambda config: (triton.cdiv(m, config["BLOCK_M"]) * triton.cdiv(n, config["BLOCK_N"]), launch_groups)](
        a_ptr=a,
        b_ptr=b,
        c_ptr=c,
        cumsum_K=cumsum,
        total_K=original_total,
        G=groups,
        M=m,
        N=n,
        TRANSPOSE_A=True,
        TRANSPOSE_B=False,
        ACCUMULATE_TO_C=accumulate,
        group_indices_ptr=group_indices,
        HAS_GROUP_INDICES=group_indices is not None,
        **_GROUP_GEMM_BLOCK,
    )


def group_gemm_weight_grad(a, b, c, cumsum, original_total, accumulate, *, group_indices=None):
    """Write A.T @ B for selected expert groups, optionally extending FP32 prefixes.

    Needs ``accumulate`` and ``group_indices``, which the tensor-descriptor kernel does not implement, so once block
    pointers are known to be removed this uses the pointer-arithmetic kernel on every device. Where block pointers
    work, this is the original launch: one flag check, no closure, no extra work per call.
    """
    global _BLOCK_PTR_REMOVED
    groups, m, n = c.shape
    launch_groups = groups if group_indices is None else group_indices.numel()
    if launch_groups == 0:
        return
    if not _BLOCK_PTR_REMOVED:
        try:
            _launch_weight_grad(
                group_gemm_same_mn_kernel,
                a, b, c, cumsum, original_total, groups, m, n, accumulate, group_indices, launch_groups,
            )  # fmt: skip
            return
        except Exception as exc:
            if not _block_ptr_removed(exc):
                raise
            _BLOCK_PTR_REMOVED = True
    _launch_weight_grad(
        group_gemm_same_mn_ptr_kernel,
        a, b, c, cumsum, original_total, groups, m, n, accumulate, group_indices, launch_groups,
    )  # fmt: skip


@triton.heuristics(
    values={
        "M_ALIGNED": lambda args: args["M"] % args["BLOCK_M"] == 0,
        "N_ALIGNED": lambda args: args["N"] % args["BLOCK_N"] == 0,
    }
)
@triton.jit(do_not_specialize=["total_K"])
def group_gemm_same_mn_ptr_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    cumsum_K,
    total_K,  # Used for generating algo. key only.
    G: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPOSE_A: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    ACCUMULATE_TO_C: tl.constexpr,
    GROUP: tl.constexpr,
    M_ALIGNED: tl.constexpr,
    N_ALIGNED: tl.constexpr,
    group_indices_ptr=None,
    HAS_GROUP_INDICES: tl.constexpr = False,
):
    """Same math as ``group_gemm_same_mn_kernel`` with plain pointer arithmetic.

    For Triton builds without ``tl.make_block_ptr``. Offsets are recomputed every iteration and there is no early
    return: carrying pointer tensors through the loop, or returning early, fails to compile on some Triton backends
    (``PassManager::run failed``). ``k == 0`` needs no special case, the loop runs zero times and the output is
    zeroed (or left as is when accumulating).
    """
    m, n = get_pid_mn(tl.program_id(axis=0), M, N, BLOCK_M, BLOCK_N, GROUP)
    gid = tl.program_id(1).to(tl.int64)
    if HAS_GROUP_INDICES:
        gid = tl.load(group_indices_ptr + gid).to(tl.int64)
    gtid_start = tl.load(cumsum_K + gid - 1, mask=gid > 0, other=0).to(tl.int64)
    gtid_end = tl.load(cumsum_K + gid).to(tl.int64)
    k = gtid_end - gtid_start

    a_base = a_ptr + gtid_start * M
    b_base = b_ptr + gtid_start * N
    offs_m = (m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    m_mask = offs_m < M
    n_mask = offs_n < N
    c_ptrs = c_ptr + gid * M * N + offs_m[:, None] * N + offs_n[None, :]
    c_mask = m_mask[:, None] & n_mask[None, :]

    if ACCUMULATE_TO_C:
        out = tl.load(c_ptrs, mask=c_mask, other=0.0).to(tl.float32)
    else:
        out = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, k, BLOCK_K):
        kk = k0 + offs_k
        k_mask = kk < k
        if TRANSPOSE_A:
            a_ptrs = a_base + offs_m[:, None] + kk[None, :] * M
        else:
            a_ptrs = a_base + offs_m[:, None] * k + kk[None, :]
        if TRANSPOSE_B:
            b_ptrs = b_base + kk[:, None] + offs_n[None, :] * k
        else:
            b_ptrs = b_base + kk[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        out += tl.dot(a, b)

    tl.store(c_ptrs, out.to(c_ptr.dtype.element_ty), mask=c_mask)


@triton.autotune(configs=[triton.Config({}, num_warps=4), triton.Config({}, num_warps=8)], key=["M", "N"])
@triton.jit
def group_gemm_same_mn_td_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    cumsum_K,
    G: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP: tl.constexpr,
):
    """``group_gemm_same_mn_kernel`` for ``TRANSPOSE_A=True, TRANSPOSE_B=False`` (the only layout the MoE callers use)
    written with tensor descriptors, the successor of the block pointers newer Triton removed.

    Per expert ``out[g] = A_g^T @ B_g`` with ``A_g`` of shape ``(k, M)`` and ``B_g`` of shape ``(k, N)``. Descriptors
    zero-fill out-of-bounds tiles, so ragged ``k`` and empty experts (``k == 0``, output zeroed) need no masks.
    Device-side descriptors need a Triton allocator, see ``_ensure_triton_allocator``.
    """
    m, n = get_pid_mn(tl.program_id(axis=0), M, N, BLOCK_M, BLOCK_N, GROUP)
    gid = tl.program_id(1).to(tl.int64)
    start = tl.load(cumsum_K + gid - 1, mask=gid > 0, other=0).to(tl.int64)
    end = tl.load(cumsum_K + gid).to(tl.int64)
    k = (end - start).to(tl.int32)
    a_desc = tl.make_tensor_descriptor(a_ptr + start * M, shape=[k, M], strides=[M, 1], block_shape=[BLOCK_K, BLOCK_M])
    b_desc = tl.make_tensor_descriptor(b_ptr + start * N, shape=[k, N], strides=[N, 1], block_shape=[BLOCK_K, BLOCK_N])
    c_desc = tl.make_tensor_descriptor(
        c_ptr + gid * M * N, shape=[M, N], strides=[N, 1], block_shape=[BLOCK_M, BLOCK_N]
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k, BLOCK_K):
        a = a_desc.load([k0, m * BLOCK_M])
        b = b_desc.load([k0, n * BLOCK_N])
        acc += tl.dot(tl.trans(a), b)
    c_desc.store([m * BLOCK_M, n * BLOCK_N], acc.to(c_desc.dtype))


#: Newer Triton raises ``NotImplementedError("Block pointers have been removed ...")`` from ``tl.make_block_ptr`` (the
#: symbol still exists, so ``hasattr`` cannot detect it). ``group_gemm_same_mn`` keeps the block-pointer kernel while
#: it compiles. The first time compilation reports that error, block pointers are marked removed for the process and,
#: for each (device type, M, N, layout), the fastest fallback that compiles is chosen by timing both and then kept.
#: Nothing here depends on the device: a backend that gains faster tensor-descriptor support is picked up on its own.
_BLOCK_PTR_REMOVED = False
_FALLBACK_CHOICE: dict = {}
_FALLBACK_NAMES = {
    group_gemm_same_mn_td_kernel: "tensor-descriptor",
    group_gemm_same_mn_ptr_kernel: "pointer-arithmetic",
}
_FALLBACK_TIMING_TRIALS = 3
_FALLBACK_TIMING_REPS = 5


def _descriptor_compatible(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, M: int, N: int) -> bool:
    """Descriptor loads need 16-byte aligned bases and row strides (TMA on CUDA); the pointer kernel has no such limit.

    A rank-4 bf16 LoRA projection has an 8-byte row stride, so this must be checked per call, not per shape.
    """
    row_bytes = (M * a.element_size(), N * b.element_size(), N * c.element_size())
    return all(t.data_ptr() % 16 == 0 for t in (a, b, c)) and all(r % 16 == 0 for r in row_bytes)


def _fallback_kernels(transpose_a: bool, transpose_b: bool, descriptor_ok: bool = True) -> list:
    """Fallback kernels that can serve this call; the descriptor kernel only implements the common layout."""
    kernels = [group_gemm_same_mn_ptr_kernel]
    if descriptor_ok and hasattr(tl, "make_tensor_descriptor") and transpose_a and not transpose_b:
        kernels.append(group_gemm_same_mn_td_kernel)
    return kernels


def _pick_fallback(candidates: list, launch, synchronize=None):
    """Return the fastest candidate that compiles for this call.

    Each candidate is compiled (and autotuned) by its first launch, outside the timed region. The launches overwrite
    the same output, so repeating them is safe. Only an error raised while launching (compilation, unsupported
    backend) rejects a candidate, and it is logged; out-of-memory and any failure surfaced by ``synchronize`` (which may
    belong to earlier queued work) propagate. If no candidate compiles, the last error is raised.
    """
    synchronize = synchronize or get_torch_device().synchronize
    timings, error = {}, None
    for kernel in candidates:
        try:
            launch(kernel)
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            logger.warning_rank0(f"MoE wgrad fallback {_FALLBACK_NAMES[kernel]} kernel rejected: {exc!r}")
            error = exc
            continue
        synchronize()
        best = float("inf")
        for _ in range(_FALLBACK_TIMING_TRIALS):
            start = time.perf_counter()
            for _ in range(_FALLBACK_TIMING_REPS):
                launch(kernel)
            synchronize()
            best = min(best, (time.perf_counter() - start) / _FALLBACK_TIMING_REPS)
        timings[kernel] = best
    if not timings:
        raise error
    chosen = min(timings, key=timings.get)
    logger.info_rank0(
        "MoE wgrad grouped GEMM fallback: "
        + ", ".join(f"{_FALLBACK_NAMES[k]} {t * 1e3:.3f} ms" for k, t in timings.items())
        + f" -> {_FALLBACK_NAMES[chosen]}"
    )
    return chosen


def _block_ptr_removed(exc: Exception) -> bool:
    return "Block pointers have been removed" in str(exc)


def _ensure_triton_allocator() -> None:
    """Device-side tensor descriptors need scratch memory from a Triton allocator.

    The allocator is process-global, so only install ours when nobody has installed one.
    """
    try:
        from triton.runtime import _allocation

        if not isinstance(_allocation._allocator.get(), _allocation.NullAllocator):
            return
    except (ImportError, AttributeError):
        pass
    triton.set_allocator(
        lambda size, alignment, stream: torch.empty(size, dtype=torch.int8, device=get_torch_device().current_device())
    )


def _launch_same_mn(kernel, a, b, c, cumsum_K, G, M, N, transpose_a, transpose_b):
    grid = lambda x: (triton.cdiv(M, x["BLOCK_M"]) * triton.cdiv(N, x["BLOCK_N"]), x["G"])  # noqa: E731
    if kernel is group_gemm_same_mn_td_kernel:
        _ensure_triton_allocator()
        kernel[grid](a, b, c, cumsum_K, G=G, M=M, N=N, **_GROUP_GEMM_BLOCK)
        return
    kernel[grid](
        a_ptr=a,
        b_ptr=b,
        c_ptr=c,
        cumsum_K=cumsum_K,
        total_K=b.shape[0],
        G=G,
        M=M,
        N=N,
        TRANSPOSE_A=transpose_a,
        TRANSPOSE_B=transpose_b,
        ACCUMULATE_TO_C=False,
        # Bind the index argument explicitly for torch.compile.
        group_indices_ptr=cumsum_K,
        HAS_GROUP_INDICES=False,
        **_GROUP_GEMM_BLOCK,
    )


def _launch_fallback_same_mn(a, b, c, cumsum_K, G, M, N, transpose_a, transpose_b):
    """Launch the remembered fallback for this shape, choosing it by timing on first use.

    Kept out of ``group_gemm_same_mn`` so the closure below does not turn that function's locals into cells.
    """
    descriptor_ok = _descriptor_compatible(a, b, c, M, N)
    key = (a.device.type, M, N, transpose_a, transpose_b, descriptor_ok)
    kernel = _FALLBACK_CHOICE.get(key)
    if kernel is None:
        kernel = _pick_fallback(
            _fallback_kernels(transpose_a, transpose_b, descriptor_ok),
            lambda k: _launch_same_mn(k, a, b, c, cumsum_K, G, M, N, transpose_a, transpose_b),
        )
        _FALLBACK_CHOICE[key] = kernel
    _launch_same_mn(kernel, a, b, c, cumsum_K, G, M, N, transpose_a, transpose_b)


def group_gemm_same_mn(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    cumsum_K: torch.Tensor,
    max_K: int,
    transpose_a: bool = False,
    transpose_b: bool = False,
):
    """Python launch for ``group_gemm_same_mn_kernel``.

    Where block pointers work this is the original launch plus one flag check per call. The fallback kernels are
    reached only after the one-time "Block pointers have been removed" error.
    """
    global _BLOCK_PTR_REMOVED
    G, M, N = c.shape

    assert a.dtype in [torch.bfloat16, torch.float16], a.dtype
    assert b.dtype in [torch.bfloat16, torch.float16], b.dtype

    assert a.device == b.device, f"a.device = {a.device}, b.device = {b.device}"
    assert a.device == c.device, f"a.device = {a.device}, c.device = {c.device}"

    # TODO(wenyawei):
    assert c is not None, c
    assert len(cumsum_K) == c.shape[0], f"{len(cumsum_K), c.shape}"
    assert a.is_contiguous() and b.is_contiguous() and c.is_contiguous(), "Not implemented: Noncontiguous input."

    with get_torch_device().device(a.device):
        if not _BLOCK_PTR_REMOVED:
            try:
                _launch_same_mn(group_gemm_same_mn_kernel, a, b, c, cumsum_K, G, M, N, transpose_a, transpose_b)
                return
            except Exception as exc:
                # Only the one-time block-pointer removal switches kernels; any other error propagates.
                if not _block_ptr_removed(exc):
                    raise
                _BLOCK_PTR_REMOVED = True
                logger.warning_rank0(
                    "MoE wgrad grouped GEMM: this Triton build has no block pointers; "
                    "using the fastest fallback kernel for each shape."
                )
        _launch_fallback_same_mn(a, b, c, cumsum_K, G, M, N, transpose_a, transpose_b)
