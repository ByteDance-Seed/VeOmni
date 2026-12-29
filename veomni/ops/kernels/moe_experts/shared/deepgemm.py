# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Hopper/Blackwell FP8 preparation for DeepGEMM grouped linear training.

Activations use 1x128 scales for forward/dgrad and independent token-axis
128x1 scales for wgrad. Weights use 128x128 scales. Quantization always reads
the BF16 source; transposed weights reuse the same quantized square tiles.
This module is imported lazily by the CUDA-only backend.
"""

from __future__ import annotations

import array
from collections import OrderedDict
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# SM90 K-grouped GEMM requires FP32 output. Bound its temporary independently
# of the local expert count; a single expert is the minimum indivisible unit.
_WGRAD_WORKSPACE_BYTES = 256 * 1024**2
_PROCESS_DEVICE: int | None = None


def _require_process_device(device: torch.device) -> None:
    # The pinned DeepGEMM JIT caches CUfunction handles without a device key.
    # A handle loaded on another GPU fails even when both GPUs have the same CC.
    global _PROCESS_DEVICE
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _PROCESS_DEVICE is None:
        _PROCESS_DEVICE = index
    elif _PROCESS_DEVICE != index:
        raise RuntimeError(
            "DeepGEMM FP8 MoE requires one CUDA device per process; "
            f"this process already uses cuda:{_PROCESS_DEVICE}, but received cuda:{index}. "
            "Use one distributed worker per GPU."
        )


def _uses_ue8m0(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (10, 0)


@triton.jit
def _quant_ue8m0_exp_and_scale(amax):
    """Return the clamped UE8M0 exponent byte and its FP32 power-of-two scale."""
    scale = tl.maximum(amax, 1.0e-4) / 448.0
    bits = scale.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.minimum(tl.maximum(exponent, 1), 254)
    return exponent, (exponent << 23).to(tl.float32, bitcast=True)


@triton.jit
def _quant_scale(amax, USE_UE8M0: tl.constexpr):
    if USE_UE8M0:
        # Match DeepGEMM ceil_to_ue8m0 before quantizing the payload. Rounding
        # only the GEMM scale would change the values represented by that payload.
        _, scale = _quant_ue8m0_exp_and_scale(amax)
        return scale
    return tl.maximum(amax, 1.0e-4) / 448.0


@triton.jit
def _layout_kernel(Meta, Rows, Unpad, Groups, WRITE_GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    start = tl.load(Meta + block * 6)
    count = tl.load(Meta + block * 6 + 1)
    valid = r < count
    row = block * BLOCK + r
    tl.store(Rows + row, tl.where(valid, start + r, -1))
    if WRITE_GROUPS:
        expert = tl.load(Meta + block * 6 + 2)
        tl.store(Groups + row, tl.where(valid, expert, -1))
    tl.store(Unpad + start + r, row, mask=valid)


@dataclass
class GroupedLayout:
    """Per-expert aligned padding and host K sizes for grouped GEMM launches.

    ``from_counts`` performs one bounded host read when counts reside on CUDA.
    The SM90 K-grouped API requires these host sizes; CUDA graph capture is not
    supported. The resulting metadata is reused by both expert projections and
    all their backward GEMMs.
    """

    counts: tuple[int, ...]
    padded_counts: list[int]
    metadata: torch.Tensor
    rows: torch.Tensor
    unpad: torch.Tensor
    groups: torch.Tensor | None
    ks: torch.Tensor
    use_ue8m0: bool
    #: Whether ``unpad`` is the identity for a single group or a no-op gather.
    #: Fused MoE always pads to ``alignment`` rows per expert, so a rank whose
    #: tokens already divide that way skips a full-size gather in forward and in
    #: backward; the caller only has to slice the padded head off. It is also what
    #: lets a dense projection (one group) reuse this Function at all.
    is_identity_unpad: bool = False
    #: Per-group logical end offsets in the padded M buffer for SM100 PSUM dispatch.
    psum: torch.Tensor | None = None

    @classmethod
    def from_counts(cls, counts: torch.Tensor, device: torch.device) -> GroupedLayout:
        """Create group-local padding without mixing tokens from different experts."""
        logical = tuple(int(n) for n in counts.tolist())
        if any(n < 0 for n in logical):
            raise ValueError("Expert token counts must be nonnegative.")
        import deep_gemm

        _require_process_device(device)
        with torch.cuda.device(device):
            alignment = deep_gemm.get_mk_alignment_for_contiguous_layout()
        if alignment < 128 or alignment % 128:
            raise ValueError("Blockwise FP8 MoE requires a DeepGEMM group alignment divisible by 128.")
        use_ue8m0 = _uses_ue8m0(device)
        padded = [triton.cdiv(n, alignment) * alignment for n in logical]
        num_groups = len(logical)
        flat = array.array("i")
        psum_ends = array.array("i")
        source, target, num_blocks = 0, 0, 0
        for expert, (n, p) in enumerate(zip(logical, padded)):
            psum_ends.append(target + n)
            for offset in range(0, p, 128):
                flat.extend((source + offset, max(0, min(128, n - offset)), expert, target, p, offset))
                num_blocks += 1
            source += n
            target += p
        meta_elems = num_blocks * 6
        flat.extend(padded)
        if use_ue8m0:
            flat.extend(psum_ends)
        if flat:
            # Stage metadata, ks, and optional psum into one stream-safe pinned
            # host buffer so a single async H2D replaces multiple sync copies.
            pinned = torch.empty(len(flat), dtype=torch.int32, device="cpu", pin_memory=True)
            pinned.copy_(torch.frombuffer(flat, dtype=torch.int32))
            dev_buf = pinned.to(device, non_blocking=True)
            metadata = dev_buf[:meta_elems].view(num_blocks, 6)
            ks = dev_buf[meta_elems : meta_elems + num_groups]
            psum = dev_buf[meta_elems + num_groups :] if use_ue8m0 else None
        else:
            metadata = torch.empty((0, 6), dtype=torch.int32, device=device)
            ks = torch.empty((0,), dtype=torch.int32, device=device)
            psum = torch.empty((0,), dtype=torch.int32, device=device) if use_ue8m0 else None
        rows = torch.empty(target, dtype=torch.int32, device=device)
        unpad = torch.empty(source, dtype=torch.int64, device=device)
        groups = None if use_ue8m0 else torch.empty_like(rows)
        if target:
            with torch.cuda.device(device):
                _layout_kernel[(num_blocks,)](metadata, rows, unpad, groups, not use_ue8m0, BLOCK=128)
        # ``unpad`` gathers padded rows back to the source order. It is a slice
        # rather than a gather when there is one group, or when every group was
        # already a multiple of the alignment.
        is_identity_unpad = num_groups == 1 or list(logical) == padded
        return cls(logical, padded, metadata, rows, unpad, groups, ks, use_ue8m0, is_identity_unpad, psum)


_UNIFORM_LAYOUT_CACHE: OrderedDict[tuple[int, int, int, int], GroupedLayout] = OrderedDict()
#: Distinct ``(rows, groups, device, stream)`` combinations a *step* actually meets.
#: ``dyn_bsz`` defaults on, so ``n_rows`` changes almost every micro-batch and an
#: unbounded cache would fill with shapes that never return. A handful of entries
#: covers what is live within one step (dense + grouped per layer, one row count
#: each); anything past that is a shape this step will not ask for again.
#:
#: The per-entry size is ``16 * n_groups * n_rows`` bytes (``unpad`` is int64) plus
#: ``8 * n_groups * n_rows`` for ``rows``/``groups`` and the metadata blocks. It
#: depends on what ``n_rows`` means per family:
#:   - a dense projection is one group over the full packed sequence, so a 256K
#:     layer is ~4 MiB;
#:   - ``linear/grouped`` gives *every* head group the full token count, so the
#:     same 256K sequence costs ``o_groups`` times that -- ~32 MiB at 8 groups;
#:   - a fused MoE splits the tokens among the experts, so the total stays ~4 MiB.
#: The bound is therefore "8 x the largest live entry", i.e. tens of MiB for a dense
#: layer and a few hundred MiB for a wide grouped one at 256K -- not a flat 32 MiB.
_UNIFORM_LAYOUT_CACHE_LIMIT = 8


def get_uniform_layout(n_rows: int, n_groups: int, device: torch.device) -> GroupedLayout:
    """Return a cached :class:`GroupedLayout` for ``n_groups`` groups of ``n_rows`` rows.

    ``from_counts`` reads its counts on the host and JIT-compiles a layout kernel per
    distinct shape, so a dense projection paying that every step was a visible
    per-layer cost. The layout depends only on the shape, so caching it is exact.

    The cache key includes the current CUDA stream, because ``_layout_kernel`` writes
    ``rows`` / ``unpad`` / ``groups`` asynchronously on whatever stream is current
    when a layout is built. A cache hit hands those tensors back without ordering
    them against the caller's stream, so a second stream could read them before the
    first finished writing. Keying by stream keeps same-stream calls on the fast path
    and makes a cross-stream caller build (and synchronize on) its own layout. No
    caller in this repository overlaps these rows across streams today; this is what
    makes that safe rather than accidental.

    It is an LRU rather than a dict with a ``clear()`` cap: clearing on overflow
    throws away the entries the current step is still using, so the next layer would
    rebuild -- and resynchronize -- a layout that was hot a moment ago.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = torch.cuda.current_stream(index)
    # ``cuda_stream`` is the stream's own handle, which is what ``torch.cuda.Stream``
    # hashes on. ``stream_id`` is a per-device slot index and two distinct external
    # streams can share one, which would let a hit return a layout built on another
    # stream -- exactly the cross-stream hazard the key exists to prevent.
    key = (n_rows, n_groups, index, stream.cuda_stream)
    cached = _UNIFORM_LAYOUT_CACHE.get(key)
    if cached is not None:
        # ``index`` is already in the key, so the entry is necessarily for this
        # device -- there is nothing left to check. Comparing
        # ``cached.rows.device == device`` here would be wrong *and* slow: PyTorch
        # says ``torch.device("cuda:0") != torch.device("cuda")``, so a caller
        # passing an unindexed device would miss on every call.
        _UNIFORM_LAYOUT_CACHE.move_to_end(key)
        return cached
    counts = torch.full((n_groups,), n_rows, dtype=torch.int64)
    layout = GroupedLayout.from_counts(counts, device)
    _UNIFORM_LAYOUT_CACHE[key] = layout
    if len(_UNIFORM_LAYOUT_CACHE) > _UNIFORM_LAYOUT_CACHE_LIMIT:
        _UNIFORM_LAYOUT_CACHE.popitem(last=False)
    return layout


@triton.jit
def _row_quant_kernel(
    X,
    Q,
    S,
    Rows,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    H: tl.constexpr,
    P,
    BM: tl.constexpr,
    BK: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    # Long-context routed payloads can exceed 2^31 elements on one Hopper GPU.
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(1) * BK + tl.arange(0, BK)).to(tl.int64)
    source = tl.load(Rows + rows, mask=rows < P, other=-1).to(tl.int64)
    x = tl.load(
        X + source[:, None] * SX0 + cols[None, :] * SX1, mask=(source[:, None] >= 0) & (cols[None, :] < H), other=0
    ).to(tl.float32)
    scale = _quant_scale(tl.max(tl.abs(x), 1), USE_UE8M0)
    tl.store(Q + rows[:, None] * H + cols[None, :], x / scale[:, None], mask=(rows[:, None] < P) & (cols[None, :] < H))
    tl.store(S + rows + tl.program_id(1) * P, scale, mask=rows < P)


@triton.jit
def _row_quant_packed_ue8m0_kernel(
    X,
    Q,
    S_PACKED,
    Rows,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    H: tl.constexpr,
    P,
    BM: tl.constexpr,
):
    """Quantize BM rows x up to 4x128 K-blocks and emit one MN-major packed UE8M0 int32."""
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    k_pack = tl.program_id(1)
    source = tl.load(Rows + rows, mask=rows < P, other=-1).to(tl.int64)
    valid_row = source >= 0
    packed = tl.zeros((BM,), dtype=tl.int32)
    offs_k = tl.arange(0, 128)
    for sub in tl.static_range(4):
        col0 = (k_pack * 4 + sub) * 128
        if col0 < H:
            cols = (col0 + offs_k).to(tl.int64)
            x = tl.load(
                X + source[:, None] * SX0 + cols[None, :] * SX1,
                mask=valid_row[:, None] & (cols[None, :] < H),
                other=0,
            ).to(tl.float32)
            exp, scale = _quant_ue8m0_exp_and_scale(tl.max(tl.abs(x), 1))
            tl.store(
                Q + rows[:, None] * H + cols[None, :],
                (x / scale[:, None]).to(tl.float8e4nv),
                mask=(rows[:, None] < P) & (cols[None, :] < H),
            )
            packed = packed | ((exp & 0xFF) << (sub * 8))
    tl.store(S_PACKED + rows + k_pack.to(tl.int64) * P, packed, mask=rows < P)


def quantize_rows(
    x: torch.Tensor, layout: GroupedLayout, *, packed_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 rows with FP32 scales, or TMA-aligned packed UE8M0 int32 scales on SM100."""
    p, h = layout.rows.numel(), x.shape[1]
    q = torch.empty((p, h), dtype=torch.float8_e4m3fn, device=x.device)
    if packed_ue8m0:
        if not layout.use_ue8m0:
            raise ValueError("Packed UE8M0 row scales require an SM100 layout.")
        k_packed = triton.cdiv(h, 512)
        scales = torch.empty_strided((p, k_packed), (1, p), dtype=torch.int32, device=x.device)
        if p:
            with torch.cuda.device(x.device):
                _row_quant_packed_ue8m0_kernel[(triton.cdiv(p, 16), k_packed)](
                    x,
                    q,
                    scales,
                    layout.rows,
                    x.stride(0),
                    x.stride(1),
                    h,
                    p,
                    16,
                )
        return q, scales
    scales = torch.empty_strided((p, h // 128), (1, p), dtype=torch.float32, device=x.device)
    if p:
        with torch.cuda.device(x.device):
            _row_quant_kernel[(triton.cdiv(p, 16), h // 128)](
                x,
                q,
                scales,
                layout.rows,
                x.stride(0),
                x.stride(1),
                h,
                p,
                16,
                128,
                layout.use_ue8m0,
            )
    return q, scales


@triton.jit
def _weight_quant_kernel(
    W,
    Q,
    QT,
    S,
    ST,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_UE8M0: tl.constexpr,
    STORE_NORMAL: tl.constexpr,
    STORE_TRANSPOSE: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    STORE_U8_EXP: tl.constexpr,
):
    mb, kb, expert = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = mb * BLOCK + tl.arange(0, BLOCK)
    k = kb * BLOCK + tl.arange(0, BLOCK)
    # The expert base is always int64. Only widen intra-expert offsets when
    # their compile-time bound requires it, preserving the small-tile layout.
    if N * K > 2147483648:
        m = m.to(tl.int64)
        k = k.to(tl.int64)
    offsets = expert.to(tl.int64) * N * K + m[:, None] * K + k[None, :]
    w = tl.load(W + offsets).to(tl.float32)
    if ROUND_BF16:
        w = w.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(w), 1), 0)
    if STORE_U8_EXP:
        exp, scale = _quant_ue8m0_exp_and_scale(amax)
        stored_scale = exp.to(tl.uint8)
    else:
        scale = _quant_scale(amax, USE_UE8M0)
        stored_scale = scale
    if STORE_NORMAL:
        tl.store(Q + offsets, w / scale)
        tl.store(S + (expert.to(tl.int64) * (N // BLOCK) + mb) * (K // BLOCK) + kb, stored_scale)
    if STORE_TRANSPOSE:
        transposed = expert.to(tl.int64) * N * K + k[None, :] * N + m[:, None]
        tl.store(QT + transposed, w / scale)
        tl.store(ST + (expert.to(tl.int64) * (K // BLOCK) + kb) * (N // BLOCK) + mb, stored_scale)


@triton.jit
def _pack_u8_block_scales_kernel(E_U8, OUT_I32, M: tl.constexpr, K_BLOCKS: tl.constexpr, K_PACKED: tl.constexpr):
    """Broadcast-pack 128x128 UE8M0 exponent bytes into TMA-aligned MN-major int32 scales."""
    mb = tl.program_id(0)
    kp = tl.program_id(1)
    group = tl.program_id(2).to(tl.int64)
    base_u8 = (group * (M // 128) + mb) * K_BLOCKS
    packed = tl.full((), 0, tl.int32)
    for sub in tl.static_range(4):
        kb = kp * 4 + sub
        if kb < K_BLOCKS:
            packed = packed | (tl.load(E_U8 + base_u8 + kb).to(tl.int32) << (sub * 8))
    rows = mb * 128 + tl.arange(0, 128)
    tl.store(OUT_I32 + group * M * K_PACKED + kp.to(tl.int64) * M + rows, packed)


def _pack_u8_weight_scales(u8_scales: torch.Tensor, m_dim: int) -> torch.Tensor:
    """Broadcast-pack compact ``(E, M//128, K//128)`` uint8 exponents into SM100 int32 scales."""
    e, _, k_blocks = u8_scales.shape
    k_packed = triton.cdiv(k_blocks, 4)
    packed = torch.empty_strided(
        (e, m_dim, k_packed), (m_dim * k_packed, 1, m_dim), dtype=torch.int32, device=u8_scales.device
    )
    with torch.cuda.device(u8_scales.device):
        _pack_u8_block_scales_kernel[(m_dim // 128, k_packed, e)](
            u8_scales, packed, m_dim, k_blocks, k_packed, num_warps=4
        )
    return packed


def quantize_weights(
    w: torch.Tensor,
    *,
    use_ue8m0: bool | None = None,
    store_normal: bool = True,
    store_transpose: bool = True,
    round_bf16: bool = False,
    packed_ue8m0: bool = False,
    defer_transpose_pack: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Quantize 128x128 weight tiles into the requested GEMM orientations.

    ``round_bf16`` preserves the FSDP BF16-cast recipe when the source is an
    FP32 master shard, without materializing a separate BF16 temporary.
    ``packed_ue8m0`` emits SM100 TMA-aligned MN-major ``int32`` scales directly
    so DeepGEMM skips per-call FP32 scale broadcast and packing. When
    ``defer_transpose_pack`` is set alongside ``packed_ue8m0``, the transposed
    scales are returned in their compact ``uint8`` exponent form so autograd
    can retain minimal saved state and pack them only in backward.
    """
    if not (store_normal or store_transpose):
        raise ValueError("At least one quantized weight orientation must be requested.")
    if use_ue8m0 is None:
        use_ue8m0 = _uses_ue8m0(w.device)
    if packed_ue8m0 and not use_ue8m0:
        raise ValueError("Packed UE8M0 weight scales require use_ue8m0=True.")
    e, n, k = w.shape
    q = torch.empty_like(w, dtype=torch.float8_e4m3fn) if store_normal else None
    qt = torch.empty((e, k, n), dtype=torch.float8_e4m3fn, device=w.device) if store_transpose else None
    scale_dtype = torch.uint8 if packed_ue8m0 else torch.float32
    scales = torch.empty((e, n // 128, k // 128), dtype=scale_dtype, device=w.device) if store_normal else None
    scales_t = torch.empty((e, k // 128, n // 128), dtype=scale_dtype, device=w.device) if store_transpose else None
    with torch.cuda.device(w.device):
        _weight_quant_kernel[(n // 128, k // 128, e)](
            w,
            q,
            qt,
            scales,
            scales_t,
            n,
            k,
            128,
            use_ue8m0,
            store_normal,
            store_transpose,
            round_bf16,
            packed_ue8m0,
            num_warps=8,
        )
        if packed_ue8m0:
            if store_normal:
                scales = _pack_u8_weight_scales(scales, n)
            if store_transpose and not defer_transpose_pack:
                scales_t = _pack_u8_weight_scales(scales_t, k)
    return q, scales, qt, scales_t


@triton.jit
def _weight_transpose_kernel(Q, QT, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    nb, kb, expert = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n = nb * BLOCK + tl.arange(0, BLOCK)
    k = kb * BLOCK + tl.arange(0, BLOCK)
    base = expert.to(tl.int64) * N * K
    if N * K > 2147483648:
        n = n.to(tl.int64)
        k = k.to(tl.int64)
    values = tl.load(Q + base + n[:, None] * K + k[None, :])
    tl.store(QT + base + k[None, :] * N + n[:, None], values)


def transpose_fp8_weight(qdata: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose square-block FP8 weights without dequantization or requantization."""
    e, n, k = qdata.shape
    qt = torch.empty((e, k, n), device=qdata.device, dtype=qdata.dtype)
    with torch.cuda.device(qdata.device):
        _weight_transpose_kernel[(n // 128, k // 128, e)](
            qdata.view(torch.uint8), qt.view(torch.uint8), n, k, 128, num_warps=8
        )
    return qt, scale.transpose(1, 2).contiguous()


@triton.jit
def _column_quant_kernel(
    X,
    Q,
    S,
    Meta,
    H: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    block, cb = tl.program_id(0), tl.program_id(1)
    source = tl.load(Meta + block * 6).to(tl.int64)
    count = tl.load(Meta + block * 6 + 1)
    group_start = tl.load(Meta + block * 6 + 3).to(tl.int64)
    group_size = tl.load(Meta + block * 6 + 4)
    group_offset = tl.load(Meta + block * 6 + 5)
    r = tl.arange(0, BK)
    c = (cb * BN + tl.arange(0, BN)).to(tl.int64)
    x = tl.load(
        X + (source + r[:, None]) * SX0 + c[None, :] * SX1, mask=(r[:, None] < count) & (c[None, :] < H), other=0
    ).to(tl.float32)
    scale = _quant_scale(tl.max(tl.abs(x), 0), USE_UE8M0)
    if USE_UE8M0:
        offsets = (group_start + group_offset + r[:, None]) * H + c[None, :]
    else:
        offsets = group_start * H + c[None, :].to(tl.int64) * group_size + group_offset + r[:, None]
    tl.store(Q + offsets, x / scale[None, :], mask=c[None, :] < H)
    tl.store(S + block.to(tl.int64) * H + c, scale, mask=c < H)


def quantize_columns(x: torch.Tensor, layout: GroupedLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize along tokens into the device's native K-grouped wgrad layout.

    The flat FP8 payload concatenates ``[H,padded_tokens_e]`` matrices. Scales
    have logical shape ``[H,sum(padded_tokens_e)/128]`` with MN-major strides.
    Every padding value is zero and every padding scale is finite and nonzero.
    On SM100 the payload is contiguous ``[sum(padded_tokens_e),H]`` for TN,
    with contiguous ``[sum(padded_tokens_e)/128,H]`` power-of-two scales.
    """
    p, h = layout.rows.numel(), x.shape[1]
    q = torch.empty(p * h, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty_strided((h, p // 128), (1, h), dtype=torch.float32, device=x.device)
    if p:
        with torch.cuda.device(x.device):
            _column_quant_kernel[(p // 128, triton.cdiv(h, 32))](
                x,
                q,
                scales,
                layout.metadata,
                h,
                x.stride(0),
                x.stride(1),
                128,
                32,
                layout.use_ue8m0,
            )
    if layout.use_ue8m0:
        return q.view(p, h), scales.T
    return q, scales


def _weight_gradient(x, grad_output, layout, shape, dtype):
    return _weight_gradient_quantized_input(*quantize_columns(x, layout), grad_output, layout, shape, dtype)


def _weight_gradient_quantized_input(qb, sb, grad_output, layout, shape, dtype):
    """Write SM100 gradients directly; bound the mandatory SM90 FP32 workspace.

    Chunk only the expert dimension, never an expert's token reduction. The
    independently quantized column operands are shared by all chunks as views.
    SM100 accumulates internally in FP32 and casts once in the GEMM epilogue.
    """
    import deep_gemm

    experts, n, k = shape
    dw = torch.empty(shape, device=grad_output.device, dtype=dtype)
    if not layout.rows.numel():
        return dw.zero_()
    qa, sa = quantize_columns(grad_output, layout)
    if layout.use_ue8m0:
        # The SM100 scale-packing kernel supports at most 128 groups per call.
        begin = 0
        for expert in range(0, experts, 128):
            end_expert = min(expert + 128, experts)
            ks = layout.padded_counts[expert:end_expert]
            end = begin + sum(ks)
            output = dw[expert:end_expert]
            if end > begin:
                deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                    (qa[begin:end], sa[begin // 128 : end // 128]),
                    (qb[begin:end], sb[begin // 128 : end // 128]),
                    output,
                    ks,
                    layout.ks[expert:end_expert],
                    None,
                    recipe=(1, 1, 128),
                    use_psum_layout=False,
                )
            else:
                output.zero_()
            begin = end
        return dw

    chunk_size = min(experts, max(1, _WGRAD_WORKSPACE_BYTES // (n * k * 4)))
    workspace = torch.empty((chunk_size, n, k), device=grad_output.device, dtype=torch.float32)
    begin = 0
    for expert in range(0, experts, chunk_size):
        end_expert = min(expert + chunk_size, experts)
        ks = layout.padded_counts[expert:end_expert]
        end = begin + sum(ks)
        accumulator = workspace[: end_expert - expert]
        accumulator.zero_()
        if end > begin:
            deep_gemm.k_grouped_fp8_gemm_nt_contiguous(
                (qa[begin * n : end * n], sa[:, begin // 128 : end // 128]),
                (qb[begin * k : end * k], sb[:, begin // 128 : end // 128]),
                accumulator,
                ks,
                layout.ks[expert:end_expert],
                accumulator,
                recipe=(1, 1, 128),
                use_psum_layout=False,
            )
        dw[expert:end_expert].copy_(accumulator)
        begin = end
    return dw


@triton.jit
def _swiglu_kernel(
    X, Y, DY, DX, SIZE, I: tl.constexpr, LIMIT: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = offsets // I * (2 * I) + offsets % I
    gate = tl.load(X + source, offsets < SIZE, 0).to(tl.float32)
    up = tl.load(X + source + I, offsets < SIZE, 0).to(tl.float32)
    gc, uc = gate, up
    if LIMIT is not None:
        limit = tl.full((), LIMIT, tl.float32).to(X.dtype.element_ty).to(tl.float32)
        gc = tl.minimum(gate, limit)
        uc = tl.minimum(tl.maximum(up, -limit), limit)
    denominator = 1.0 + libdevice.exp(-gc)
    # Eager SiLU materializes BF16 before multiplication. Keep that rounding.
    silu = tl.div_rn(gc, denominator).to(X.dtype.element_ty).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + offsets, offsets < SIZE, 0).to(tl.float32)
        # Eager mul backward also rounds before calling aten.silu_backward.
        ds = (dy * uc).to(X.dtype.element_ty).to(tl.float32)
        sigmoid = tl.div_rn(1.0, denominator)
        dg = (ds * sigmoid) * tl.fma(gc, 1.0 - sigmoid, 1.0)
        du = dy * silu
        if LIMIT is not None:
            dg = tl.where(gate <= limit, dg, 0.0)
            du = tl.where((up >= -limit) & (up <= limit), du, 0.0)
        tl.store(DX + source, dg, offsets < SIZE)
        tl.store(DX + source + I, du, offsets < SIZE)
    else:
        tl.store(Y + offsets, silu * uc, offsets < SIZE)


class RecomputedSwiGLU(torch.autograd.Function):
    """Save only the BF16 projection and recompute cheap pointwise intermediates.

    Fuse pointwise work while preserving eager BF16 rounding and SiLU backward,
    including the inclusive clamp-boundary derivative. Inputs are never mutated.
    """

    @staticmethod
    def forward(ctx, projected, limit):
        """Compute the clamped activation without retaining its intermediate copies."""
        projected = projected.contiguous()
        ctx.save_for_backward(projected)
        ctx.limit = limit
        intermediate = projected.shape[-1] // 2
        output = projected.new_empty((*projected.shape[:-1], intermediate))
        if output.numel():
            with torch.cuda.device(projected.device):
                _swiglu_kernel[(triton.cdiv(output.numel(), 1024),)](
                    projected,
                    output,
                    None,
                    None,
                    output.numel(),
                    intermediate,
                    limit,
                    False,
                    1024,
                    enable_fp_fusion=False,
                )
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        """Reconstruct SiLU and clamp values from the original projection."""
        (projected,) = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad = torch.empty_like(projected)
        if grad_output.numel():
            with torch.cuda.device(projected.device):
                _swiglu_kernel[(triton.cdiv(grad_output.numel(), 1024),)](
                    projected,
                    None,
                    grad_output,
                    grad,
                    grad_output.numel(),
                    projected.shape[-1] // 2,
                    ctx.limit,
                    True,
                    1024,
                    enable_fp_fusion=False,
                )
        return grad, None


class GroupedLinear(torch.autograd.Function):
    """BF16-facing linear with SM90/SM100 FP8 GEMMs in forward, dgrad and wgrad.

    Quantization uses a straight-through training approximation. Weight gradients
    accumulate in FP32: SM90 uses a bounded workspace, while SM100 casts directly
    to the parameter dtype in the GEMM epilogue. Persistent BF16 parameters are
    requantized for dgrad; temporary weights retain an invocation-local FP8
    transpose instead. Neither path uses a module-level quantized cache.
    Gathered FP8 parameters use a byte-exact tiled transpose for dgrad.
    Higher-order gradients are unsupported.
    """

    @staticmethod
    def forward(ctx, x, weight, layout, recompute_weight=True, free_input=False):
        """Return BF16 output and save independently quantized token-axis inputs.

        When ``free_input=True``, ``x`` must be a private, single-consumer
        temporary whose storage is no longer needed by the caller or any
        upstream autograd node; its underlying storage is released once the
        FP8 operands are materialized (unless BF16 ``x`` itself is retained for
        wgrad).
        """
        with torch.cuda.device(x.device):
            import deep_gemm

            from .fp8_weight import FP8ExpertWeight

            if isinstance(weight, FP8ExpertWeight):
                qw, sw, qwt, swt = weight.qdata, weight.scale, None, None
                recompute_weight = True
            else:
                qw, sw, qwt, swt = quantize_weights(
                    weight,
                    use_ue8m0=layout.use_ue8m0,
                    store_transpose=ctx.needs_input_grad[0] and not recompute_weight,
                    packed_ue8m0=layout.use_ue8m0,
                    defer_transpose_pack=True,
                )
            ctx.layout = layout
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.input_shape = x.shape
            ctx.input_dtype = x.dtype
            n_padded = layout.rows.numel()
            rq = quantize_rows(x, layout, packed_ue8m0=layout.use_ue8m0) if n_padded else None
            # Wgrad needs token-axis quantization, not a transpose of the forward
            # row quantization. Produce it from BF16 now so autograd need not
            # retain that larger source activation until backward.
            # Sparse expert groups can expand substantially when padded. Keep
            # BF16 instead when it is smaller than the FP8 payload plus scales.
            column_bytes = n_padded * (x.shape[1] + 4 * (x.shape[1] // 128))
            ctx.quantized_input = column_bytes < x.numel() * x.element_size()
            qx, sx = None, None
            if ctx.needs_input_grad[1]:
                qx, sx = quantize_columns(x, layout) if ctx.quantized_input else (x, None)
            if free_input and (ctx.quantized_input or not ctx.needs_input_grad[1]):
                x.untyped_storage().resize_(0)
            del x
            output = weight.new_empty((n_padded, weight.shape[1]))
            if n_padded:
                use_psum = layout.use_ue8m0 and layout.psum is not None
                recipe = (1, 1, 128) if sw.dtype == torch.int32 else (1, 128, 128)
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                    rq,
                    (qw, sw),
                    output,
                    layout.psum if use_psum else layout.groups,
                    recipe=recipe,
                    disable_ue8m0_cast=not layout.use_ue8m0,
                    use_psum_layout=use_psum,
                    ensure_zero_padding=not use_psum,
                )
            del rq, qw, sw
            # Existing BF16 parameters already occupy storage. Requantize them
            # at dgrad rather than retaining an extra FP8 copy across forward.
            # Callers retain FP8 instead for temporary BF16 weight copies.
            source_weight = weight if ctx.needs_input_grad[0] and recompute_weight else None
            ctx.save_for_backward(qx, sx, qwt, swt, source_weight)
            if layout.is_identity_unpad:
                # Already in source order: a single group, or every group padded
                # exactly to its own count. Only the padding tail is dropped, which
                # is what lets a dense projection (one group) reuse this Function
                # without paying a full-size gather per layer.
                #
                # ``narrow`` would return a *view* of a tensor this Function
                # allocated, and an in-place consumer such as ``relu(inplace=True)``
                # after a dense linear row is refused for an autograd output's view.
                # ``clone`` only runs when there is a tail to drop, so the aligned
                # case keeps the buffer.
                if len(layout.counts) != 1 or output.shape[0] == layout.counts[0]:
                    return output
                return output.narrow(0, 0, layout.counts[0]).clone()
            unpadded = output.index_select(0, layout.unpad)
            del output
            return unpadded

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        """Compute input and weight gradients using independently quantized operands."""
        with torch.cuda.device(grad_output.device):
            import deep_gemm

            qx, sx, qwt, swt, source_weight = ctx.saved_tensors
            # Unlike clear_saved_tensors_on_access, this honors retain_graph.
            # Local references keep operands alive until their last use below.
            ctx.maybe_clear_saved_tensors()
            layout = ctx.layout
            dx = dw = None
            if ctx.needs_input_grad[0]:
                if source_weight is not None:
                    from .fp8_weight import FP8ExpertWeight

                    if isinstance(source_weight, FP8ExpertWeight):
                        # Square blocks preserve the exact quantization under transpose.
                        qwt, swt = transpose_fp8_weight(source_weight.qdata, source_weight.scale)
                    else:
                        _, _, qwt, swt = quantize_weights(
                            source_weight,
                            use_ue8m0=layout.use_ue8m0,
                            store_normal=False,
                            packed_ue8m0=layout.use_ue8m0,
                        )
                elif swt is not None and swt.dtype == torch.uint8:
                    swt = _pack_u8_weight_scales(swt, ctx.input_shape[1])
                padded_dx = torch.empty(
                    (layout.rows.numel(), ctx.input_shape[1]), device=grad_output.device, dtype=ctx.input_dtype
                )
                if padded_dx.shape[0]:
                    use_psum = layout.use_ue8m0 and layout.psum is not None
                    recipe = (1, 1, 128) if swt.dtype == torch.int32 else (1, 128, 128)
                    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                        quantize_rows(grad_output, layout, packed_ue8m0=layout.use_ue8m0),
                        (qwt, swt),
                        padded_dx,
                        layout.psum if use_psum else layout.groups,
                        recipe=recipe,
                        disable_ue8m0_cast=not layout.use_ue8m0,
                        use_psum_layout=use_psum,
                        ensure_zero_padding=not use_psum,
                    )
                if layout.is_identity_unpad:
                    if len(layout.counts) != 1 or padded_dx.shape[0] == layout.counts[0]:
                        dx = padded_dx
                    else:
                        # Same view-vs-copy reasoning as the forward: the graph
                        # consumes this gradient and may write into it.
                        dx = padded_dx.narrow(0, 0, layout.counts[0]).clone()
                else:
                    dx = padded_dx.index_select(0, layout.unpad)
                del padded_dx
            # Dgrad is the last consumer of the weight transpose. Do not overlap
            # it with wgrad's output, column operands and FP32 workspace.
            del qwt, swt, source_weight
            if ctx.needs_input_grad[1]:
                if ctx.quantized_input:
                    dw = _weight_gradient_quantized_input(
                        qx, sx, grad_output, layout, ctx.weight_shape, ctx.weight_dtype
                    )
                else:
                    dw = _weight_gradient(qx, grad_output, layout, ctx.weight_shape, ctx.weight_dtype)
            return dx, dw, None, None, None


@triton.jit
def _moe_weighted_combine_fwd_kernel(
    Returned_ptr,
    Weights_ptr,
    InvOrder_ptr,
    Out_ptr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs_h < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(0, TOP_K):
        r = tl.load(InvOrder_ptr + t * TOP_K + k).to(tl.int64)
        w = tl.load(Weights_ptr + t * TOP_K + k).to(tl.float32)
        v = tl.load(Returned_ptr + r * H + offs_h, mask=mask, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(Out_ptr + t * H + offs_h, acc.to(Out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _moe_weighted_combine_bwd_kernel(
    GradOut_ptr,
    Returned_ptr,
    Weights_ptr,
    InvOrder_ptr,
    GradReturned_ptr,
    GradWeights_ptr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs_h < H
    g = tl.load(GradOut_ptr + t * H + offs_h, mask=mask, other=0.0).to(tl.float32)
    for k in tl.static_range(0, TOP_K):
        r = tl.load(InvOrder_ptr + t * TOP_K + k).to(tl.int64)
        w = tl.load(Weights_ptr + t * TOP_K + k).to(tl.float32)
        v = tl.load(Returned_ptr + r * H + offs_h, mask=mask, other=0.0).to(tl.float32)
        tl.store(GradReturned_ptr + r * H + offs_h, (g * w).to(GradReturned_ptr.dtype.element_ty), mask=mask)
        dw = tl.sum(g * v, axis=0)
        tl.atomic_add(GradWeights_ptr + t * TOP_K + k, dw)


class MoEWeightedCombine(torch.autograd.Function):
    """Fused weighted combine over ``top_k`` returned expert rows in BF16."""

    @staticmethod
    def forward(ctx, returned: torch.Tensor, routing_weights: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
        """Combine each token's ``top_k`` expert rows under their routing weights."""
        returned = returned.contiguous()
        routing_weights = routing_weights.contiguous()
        inv_order = inv_order.contiguous()
        num_tokens, top_k = routing_weights.shape
        hidden_dim = returned.shape[1]
        out = torch.empty((num_tokens, hidden_dim), dtype=returned.dtype, device=returned.device)
        if num_tokens > 0 and hidden_dim > 0:
            block_h = 1024
            with torch.cuda.device(returned.device):
                _moe_weighted_combine_fwd_kernel[(num_tokens, triton.cdiv(hidden_dim, block_h))](
                    returned,
                    routing_weights,
                    inv_order,
                    out,
                    H=hidden_dim,
                    TOP_K=top_k,
                    BLOCK_H=block_h,
                )
        ctx.save_for_backward(returned, routing_weights, inv_order)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        """Return gradients for returned rows and routing weights."""
        returned, routing_weights, inv_order = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        num_tokens, top_k = routing_weights.shape
        hidden_dim = returned.shape[1]
        grad_out_c = grad_out.contiguous()
        grad_returned = torch.empty_like(returned)
        grad_weights_fp32 = torch.zeros((num_tokens, top_k), dtype=torch.float32, device=returned.device)
        if num_tokens > 0 and hidden_dim > 0:
            block_h = 1024
            with torch.cuda.device(returned.device):
                _moe_weighted_combine_bwd_kernel[(num_tokens, triton.cdiv(hidden_dim, block_h))](
                    grad_out_c,
                    returned,
                    routing_weights,
                    inv_order,
                    grad_returned,
                    grad_weights_fp32,
                    H=hidden_dim,
                    TOP_K=top_k,
                    BLOCK_H=block_h,
                )
        return (
            grad_returned if ctx.needs_input_grad[0] else None,
            grad_weights_fp32.to(routing_weights.dtype) if ctx.needs_input_grad[1] else None,
            None,
        )
