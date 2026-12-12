# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic weighted EP token combine with an explicit FP32 accumulation contract."""

import torch

from veomni.utils.device import IS_CUDA_AVAILABLE


def _segment_sum_fp32_index_put(
    ordered_values: torch.Tensor,
    sorted_vals: torch.Tensor,
    bounds: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Fallback per-token FP32 sum using unique-slot 2D ``index_put`` + ``sum(dim=1)``.

    Uses only universal PyTorch ops for backends (e.g. NPU/MLU) where
    ``torch.segment_reduce`` is not implemented. Every ``(token, slot)`` coordinate
    is unique, so ``index_put(..., accumulate=False)`` uses no atomics and both
    forward and backward are deterministic.
    """
    lengths = bounds[1:] - bounds[:-1]
    max_len = int(lengths.max().item())
    if max_len == 0:
        zeros = torch.zeros((num_tokens, ordered_values.shape[1]), dtype=torch.float32, device=ordered_values.device)
        return zeros + ordered_values.sum() * 0.0
    sorted_vals_idx = sorted_vals.to(bounds.dtype)
    slot = torch.arange(sorted_vals.numel(), device=sorted_vals.device, dtype=bounds.dtype) - bounds[sorted_vals_idx]
    buf = ordered_values.new_zeros((num_tokens, max_len, ordered_values.shape[1]))
    buf = buf.index_put((sorted_vals_idx, slot), ordered_values, accumulate=False)
    return buf.sum(dim=1)


def segment_sum_fp32_eager(values: torch.Tensor, indices: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Deterministically sum ``values`` rows per token in FP32 without atomics.

    Groups rows by destination token with a stable sort so accumulation order is
    fixed by the routing layout. Uses ``torch.segment_reduce(..., offsets=bounds,
    unsafe=True)`` on CPU and CUDA/ROCm (zero host sync, no padding) and falls back
    to unique-slot 2D ``index_put`` + ``sum(dim=1)`` on backends where
    ``segment_reduce`` is unavailable (e.g. NPU).
    """
    if values.ndim != 2 or indices.ndim != 1 or indices.shape[0] != values.shape[0]:
        raise ValueError("segment_sum_fp32_eager expects [R,H] values and [R] indices.")
    if num_tokens < 0:
        raise ValueError("num_tokens must be nonnegative.")
    if num_tokens == 0 and values.shape[0] > 0:
        raise ValueError("moe_unpermute cannot route rows into an empty output.")
    if num_tokens == 0 or values.shape[0] == 0:
        zeros = torch.zeros((num_tokens, values.shape[1]), dtype=torch.float32, device=values.device)
        return zeros + values.float().sum() * 0.0

    sorted_vals, ordered_idx = torch.sort(indices, stable=True)
    token_ids = torch.arange(num_tokens + 1, device=indices.device, dtype=sorted_vals.dtype)
    bounds = torch.searchsorted(sorted_vals, token_ids)
    ordered_values = values[ordered_idx].float()

    if values.device.type == "cpu" or IS_CUDA_AVAILABLE:
        return torch.segment_reduce(ordered_values, "sum", offsets=bounds, axis=0, unsafe=True)

    return _segment_sum_fp32_index_put(ordered_values, sorted_vals, bounds, num_tokens)


def eager(tokens, weights, indices, *, num_tokens):
    """Multiply in the promoted dtype, deterministically sum per token in FP32, then cast back."""
    weighted = tokens * weights[:, None]
    return segment_sum_fp32_eager(weighted, indices, num_tokens).to(weighted.dtype)


def triton(tokens, weights, indices, *, num_tokens):
    """Fuse weighting and deterministic per-token gather-sum without FP32 routed copies."""
    from .unpermute_triton import WeightedUnpermute

    return WeightedUnpermute.apply(tokens, weights, indices, num_tokens)
