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
"""Varlen causal attention kernel family for heads wider than FlashAttention.

Variants: ``standard`` registers an ``eager`` PyTorch SDPA row that runs on any
device (CPU / GPU / NPU / MLU) and a ``triton`` GPU row that computes diagonal
causal blocks directly from ``cu_seqlens`` up to ``head_dim=512``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...platform import GpuKernelRequirement
from ...registry import register_op


_MAX_HEAD_DIM = 512


def wide_varlen_attention_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Portable PyTorch SDPA packed varlen causal attention for wide heads.

    Supports any device (CPU / GPU / NPU / MLU), dtype, and head dimension by
    building the block-diagonal causal mask from ``cu_seqlens``.
    """
    del max_seqlen
    if sm_scale is None:
        raise ValueError("wide_varlen_attention requires an explicit sm_scale")
    total_tokens = query.shape[2]
    if total_tokens == 0:
        return (query + key.sum() * 0 + value.sum() * 0) * 0
    device = query.device
    lengths = cu_seqlens.to(device=device, dtype=torch.long).diff().clamp(min=0)
    segment = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)
    if segment.numel() != total_tokens:
        raise ValueError(f"`cu_seqlens` covers {segment.numel()} tokens but row holds {total_tokens}.")
    positions = torch.arange(total_tokens, device=device)
    mask = ((segment[:, None] == segment[None, :]) & (positions[:, None] >= positions[None, :]))[None, None]
    enable_gqa = query.shape[1] != key.shape[1]
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
    )


def wide_varlen_attention_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int | None = None,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Triton packed varlen causal attention wrapper with eager fallback off CUDA."""
    if not query.is_cuda or query.shape[-1] > _MAX_HEAD_DIM:
        return wide_varlen_attention_eager(query, key, value, cu_seqlens, max_seqlen=max_seqlen, sm_scale=sm_scale)
    from .triton_kernel import wide_varlen_attention

    return wide_varlen_attention(query, key, value, cu_seqlens, max_seqlen=max_seqlen, sm_scale=sm_scale)


register_op(
    "wide_varlen_attention",
    "standard",
    "eager",
    description="PyTorch SDPA packed varlen causal attention for wide heads",
    wrapper=wide_varlen_attention_eager,
)

register_op(
    "wide_varlen_attention",
    "standard",
    "triton",
    description="Triton packed varlen causal attention for wide heads",
    wrapper=wide_varlen_attention_triton,
    requirement=GpuKernelRequirement(),
    requires=("triton",),
    default=True,
)


def __getattr__(name: str):
    if name in ("wide_varlen_attention", "wide_varlen_attention_reference"):
        from . import triton_kernel

        return getattr(triton_kernel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "wide_varlen_attention",
    "wide_varlen_attention_eager",
    "wide_varlen_attention_triton",
    "wide_varlen_attention_reference",
]
