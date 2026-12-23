"""Internal BF16 combine kernels for validated physical/logical permutations."""

import triton
import triton.language as tl


_ASCEND_CORE_DIM_LIMIT = 65535


@triton.jit(do_not_specialize=["count", "program_offset"])
def _alias_maps(
    logical_order,
    logical_to_physical,
    physical_by_occurrence,
    occurrence_by_physical,
    logical_rank,
    count,
    BLOCK: tl.constexpr,
    program_offset,
    HAS_PROGRAM_OFFSET: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    if HAS_PROGRAM_OFFSET:
        program += program_offset
    index = program * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    occurrence = tl.load(logical_order + index, index < count, other=0)
    physical = tl.load(logical_to_physical + index, index < count, other=0)
    tl.store(physical_by_occurrence + occurrence, physical, index < count)
    tl.store(occurrence_by_physical + physical, occurrence, index < count)
    tl.store(logical_rank + occurrence, index, index < count)


@triton.jit(do_not_specialize=["program_offset"])
def _weighted_combine_forward(
    X,
    W,
    RANKS,
    MAP,
    Y,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    NPU: tl.constexpr,
    program_offset,
    HAS_PROGRAM_OFFSET: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, BLOCK)
    program = tl.program_id(0).to(tl.int64)
    if HAS_PROGRAM_OFFSET:
        program += program_offset
    token = program // tiles
    columns = (program % tiles) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    slots = tl.arange(0, TOPK)
    logical = tl.load(RANKS + token * TOPK + slots)
    # The wrapper bounds count*TOPK so packing cannot overflow int64.
    keys = logical * TOPK + slots
    if NPU:
        # Ascend sort accepts FP32. Its wrapper limits keys to exact FP32 integers.
        keys = keys.to(tl.float32)
    keys = tl.sort(keys, descending=False)
    if NPU:
        keys = keys.to(tl.int32)
    result = tl.full((BLOCK,), 0, tl.float32)
    for ordinal in tl.static_range(TOPK):
        slot = tl.sum(tl.where(slots == ordinal, keys % TOPK, 0), axis=0)
        occurrence = token * TOPK + slot
        physical = tl.load(MAP + occurrence)
        weight = tl.load(W + occurrence).to(tl.float32)
        values = tl.load(X + physical * H + columns, columns < H, other=0).to(tl.float32)
        weighted = (values * weight).to(X.dtype.element_ty).to(tl.float32)
        result = result + weighted
    tl.store(Y + token * H + columns, result.to(Y.dtype.element_ty), columns < H)


@triton.jit(do_not_specialize=["program_offset"])
def _weighted_combine_backward(
    X,
    W,
    DY,
    ORDER,
    DX,
    PRODUCT,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    NEED_INPUT: tl.constexpr,
    NEED_WEIGHTS: tl.constexpr,
    BLOCK: tl.constexpr,
    program_offset,
    HAS_PROGRAM_OFFSET: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(H, BLOCK)
    program = tl.program_id(0).to(tl.int64)
    if HAS_PROGRAM_OFFSET:
        program += program_offset
    physical = program // tiles
    column = (program % tiles) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    occurrence = tl.load(ORDER + physical)
    gradient = tl.load(DY + (occurrence // TOPK) * H + column, column < H, other=0).to(tl.float32)
    if NEED_INPUT:
        weight = tl.load(W + occurrence).to(tl.float32)
        dx = (gradient * weight).to(DX.dtype.element_ty)
        # Match the original unique-index accumulation into a +0 buffer.
        dx = tl.where(dx == 0, 0, dx)
        tl.store(DX + physical * H + column, dx, column < H)
    if NEED_WEIGHTS:
        value = tl.load(X + physical * H + column, column < H, other=0).to(tl.float32)
        product = (gradient * value).to(PRODUCT.dtype.element_ty)
        tl.store(PRODUCT + physical * H + column, product, column < H)


def _launch_combine_kernel(kernel, programs, on_npu, *args, **kwargs):
    if not on_npu or programs <= _ASCEND_CORE_DIM_LIMIT:
        kernel[(programs,)](*args, program_offset=None, HAS_PROGRAM_OFFSET=False, **kwargs)
        return

    # CANN limits coreDim. Each launch covers a disjoint range of program IDs.
    for start in range(0, programs, _ASCEND_CORE_DIM_LIMIT):
        size = min(programs - start, _ASCEND_CORE_DIM_LIMIT)
        kernel[(size,)](*args, program_offset=start, HAS_PROGRAM_OFFSET=True, **kwargs)


def build_alias_maps(logical_order, logical_to_physical, direct, inverse, ranks):
    """Build the maps for weighting physical replica rows in logical order."""
    count = logical_order.numel()
    _launch_combine_kernel(
        _alias_maps,
        triton.cdiv(count, 256),
        logical_order.device.type == "npu",
        logical_order,
        logical_to_physical,
        direct,
        inverse,
        ranks,
        count,
        256,
    )


def _combine_block(value, weights):
    # Process a full top-8 row on Ascend to avoid repeating the slot sort per tile.
    return 2048 if value.device.type == "npu" and value.shape[1] == 2048 and weights.shape[1] == 8 else 256


def weighted_combine_forward(value, weights, ranks, direct, output):
    """Combine weighted replica rows into the caller-provided output."""
    rows, hidden = output.shape
    on_npu = value.device.type == "npu"
    block = _combine_block(value, weights)
    _launch_combine_kernel(
        _weighted_combine_forward,
        rows * triton.cdiv(hidden, block),
        on_npu,
        value,
        weights,
        ranks,
        direct,
        output,
        hidden,
        weights.shape[1],
        block,
        on_npu,
        num_warps=4,
        enable_fp_fusion=False,
    )


def weighted_combine_backward(value, weights, gradient, inverse, dx, product):
    """Write the requested value gradients and routing-weight products."""
    rows, hidden = value.shape
    block = _combine_block(value, weights)
    _launch_combine_kernel(
        _weighted_combine_backward,
        rows * triton.cdiv(hidden, block),
        value.device.type == "npu",
        value,
        weights,
        gradient,
        inverse,
        dx if dx is not None else value,
        product if product is not None else value,
        hidden,
        weights.shape[1],
        dx is not None,
        product is not None,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
