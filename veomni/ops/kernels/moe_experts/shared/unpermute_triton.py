# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic Triton EP combine and token-gather kernels.

Replaces atomic scatter-add with a stable token grouping (``sort`` +
``searchsorted``) followed by a per-token gather-sum kernel. Each output token
accumulates its routed entries sequentially in FP32 registers with zero atomics,
zero host-device syncs, and zero expanded ``[R, H]`` temporaries.
"""

import torch
import triton
import triton.language as tl

from veomni.utils.device import get_torch_device


_DTYPE_TO_TRITON = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def group_indices_by_token(indices: torch.Tensor, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(ordered_idx, bounds)`` grouping row positions by destination token.

    ``ordered_idx`` is the stable argsort of ``indices`` so a token's entries are
    summed in a fixed, shape-determined order. ``bounds`` has shape
    ``[num_tokens + 1]`` where ``[bounds[t], bounds[t + 1])`` slices token ``t``'s
    run in ``ordered_idx`` (empty when token ``t`` received no entries). Uses
    ``sort`` + ``searchsorted`` instead of ``bincount`` so there is no device-to-host
    sync.
    """
    sorted_vals, ordered_idx = torch.sort(indices, stable=True)
    token_ids = torch.arange(num_tokens + 1, device=indices.device, dtype=sorted_vals.dtype)
    bounds = torch.searchsorted(sorted_vals, token_ids)
    return ordered_idx, bounds


@triton.jit
def _gather_sum(
    X,
    W,
    OrderedIdx,
    Bounds,
    Y,
    H: tl.constexpr,
    HAS_W: tl.constexpr,
    PRODUCT: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H
    start = tl.load(Bounds + token).to(tl.int64)
    end = tl.load(Bounds + token + 1).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for idx in range(start, end):
        row = tl.load(OrderedIdx + idx).to(tl.int64)
        x = tl.load(X + row * H + col, mask=mask, other=0.0).to(tl.float32)
        if HAS_W:
            w = tl.load(W + row).to(tl.float32)
            x = (x * w).to(PRODUCT).to(tl.float32)
        acc += x
    tl.store(Y + token * H + col, acc.to(OUT_DTYPE), mask=mask)


@triton.jit
def _combine_backward(
    X,
    W,
    Index,
    DY,
    DX,
    DW,
    H: tl.constexpr,
    PRODUCT: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
    BLOCK: tl.constexpr,
    ALIAS_TOPK: tl.constexpr = 0,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    token = tl.load(Index + row).to(tl.int64)
    weight_row = row
    if ALIAS_TOPK:
        weight_row = token
        token = token // ALIAS_TOPK
    grad = tl.load(DY + token * H + col, col < H, other=0).to(tl.float32)
    if NEED_X:
        w = tl.load(W + weight_row).to(tl.float32)
        dx = (grad * w).to(PRODUCT)
        if ALIAS_TOPK:
            # Match the unique-index accumulation into the alias gather's +0 buffer.
            dx = tl.where(dx == 0, 0, dx)
        tl.store(DX + row * H + col, dx, col < H)
    if NEED_W:
        x = tl.load(X + row * H + col, col < H, other=0).to(tl.float32)
        # Autograd rounds each product before sum_to_size for low-precision
        # multiplication, then casts the reduction to the weight dtype.
        dw = tl.sum((grad * x).to(PRODUCT).to(tl.float32), 0)
        tl.store(DW + weight_row, dw)


def combine_backward(tokens, weights, indices, grad_output, needs_tokens, needs_weights, *, alias_topk=0):
    """Differentiate standard rows or a validated physical-to-occurrence permutation.

    Alias rows use the standard combine's reduction tree and write each routing
    gradient once, without a product buffer or an atomic scatter.
    """
    grad_output = grad_output.contiguous()
    dx = torch.empty_like(tokens) if needs_tokens else None
    dw = torch.empty_like(weights) if needs_weights else None
    if tokens.numel() and (dx is not None or dw is not None):
        with get_torch_device().device(tokens.device):
            _combine_backward[(tokens.shape[0],)](
                tokens,
                weights,
                indices,
                grad_output,
                dx,
                dw,
                tokens.shape[1],
                _DTYPE_TO_TRITON[torch.promote_types(tokens.dtype, weights.dtype)],
                dx is not None,
                dw is not None,
                triton.next_power_of_2(tokens.shape[1]),
                ALIAS_TOPK=alias_topk,
                num_warps=8,
                enable_fp_fusion=False,
            )
    elif dw is not None:
        dw.zero_()
    return dx, dw


def gather_sum_triton(
    values: torch.Tensor,
    indices: torch.Tensor,
    num_tokens: int,
    *,
    weights: torch.Tensor | None = None,
    product_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Deterministically sum ``values`` rows per token in FP32 without atomics."""
    if values.ndim != 2 or indices.ndim != 1 or indices.shape[0] != values.shape[0]:
        raise ValueError("gather_sum_triton expects [R,H] values and [R] indices.")
    if num_tokens < 0:
        raise ValueError("num_tokens must be nonnegative.")
    if num_tokens == 0 and values.shape[0] > 0:
        raise ValueError("moe_unpermute cannot route rows into an empty output.")
    if weights is not None and weights.shape != values.shape[:1]:
        raise ValueError("gather_sum_triton expects [R] weights matching values.")

    if out_dtype is None:
        out_dtype = values.dtype
    if product_dtype is None:
        product_dtype = values.dtype

    output = torch.empty((num_tokens, values.shape[1]), device=values.device, dtype=out_dtype)
    if num_tokens == 0 or values.shape[1] == 0:
        return output
    if values.shape[0] == 0:
        output.zero_()
        return output

    values = values.contiguous()
    indices = indices.contiguous()
    has_weights = weights is not None
    weights_ptr = weights.contiguous() if has_weights else values

    ordered_idx, bounds = group_indices_by_token(indices, num_tokens)
    block = 1024
    grid = (num_tokens, triton.cdiv(values.shape[1], block))
    with get_torch_device().device(values.device):
        _gather_sum[grid](
            values,
            weights_ptr,
            ordered_idx,
            bounds,
            output,
            values.shape[1],
            HAS_W=has_weights,
            PRODUCT=_DTYPE_TO_TRITON[product_dtype],
            OUT_DTYPE=_DTYPE_TO_TRITON[out_dtype],
            BLOCK=block,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return output


class WeightedUnpermute(torch.autograd.Function):
    """Combine valid repeated token indices deterministically in FP32.

    Each index must lie in ``[0, num_tokens)``. The EP permutation produces
    this mapping; range validation on the host would synchronize the device.
    Both forward and backward avoid atomic accumulation and are bit-for-bit
    reproducible across calls.
    """

    @staticmethod
    def forward(ctx, tokens, weights, indices, num_tokens):
        """Group routed rows per token and accumulate weighted sums in FP32."""
        if tokens.ndim != 2 or weights.shape != tokens.shape[:1] or indices.shape != weights.shape:
            raise ValueError("moe_unpermute expects [R,H] tokens and [R] weights/indices.")
        if tokens.dtype not in _DTYPE_TO_TRITON or weights.dtype not in _DTYPE_TO_TRITON:
            raise ValueError("moe_unpermute supports FP16, BF16 and FP32 values.")
        if indices.dtype not in (torch.int32, torch.int64) or num_tokens < 0:
            raise ValueError("moe_unpermute requires integer indices and a nonnegative token count.")
        if num_tokens == 0 and tokens.shape[0]:
            raise ValueError("moe_unpermute cannot route rows into an empty output.")
        if weights.device != tokens.device or indices.device != tokens.device:
            raise ValueError("moe_unpermute inputs must share a device.")

        tokens, weights, indices = tokens.contiguous(), weights.contiguous(), indices.contiguous()
        dtype = torch.promote_types(tokens.dtype, weights.dtype)
        ctx.save_for_backward(tokens, weights, indices)
        return gather_sum_triton(
            tokens,
            indices,
            num_tokens,
            weights=weights,
            product_dtype=dtype,
            out_dtype=dtype,
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        """Gather output gradients and reduce router gradients without expanded temporaries."""
        tokens, weights, indices = ctx.saved_tensors
        dx, dw = combine_backward(tokens, weights, indices, grad_output, *ctx.needs_input_grad[:2])
        return dx, dw, None, None
