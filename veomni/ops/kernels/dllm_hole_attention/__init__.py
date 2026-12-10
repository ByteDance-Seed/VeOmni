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
"""dLLM hole attention kernel family.

Variants: ``standard`` registers an ``eager`` PyTorch SDPA row that runs on any
device (CPU / GPU / NPU / MLU) and a ``triton`` GPU row that reads the shared
clean encoder KV cache in place without copying prefixes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...platform import GpuKernelRequirement
from ...registry import register_op


_MIN_BLOCK = 16
_MAX_HEAD_DIM = 512


def dllm_hole_attention_eager(
    query: torch.Tensor,
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    noise_key: torch.Tensor,
    noise_value: torch.Tensor,
    clean_lo: torch.Tensor,
    clean_hi: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Portable PyTorch SDPA hole attention over packed canvases.

    Builds the ``(batch, 1, K * C, P + K * C)`` boolean hole mask and dispatches
    to ``F.scaled_dot_product_attention`` so CPU, GPU, NPU, and MLU all share
    one exact fallback contract.
    """
    if sm_scale is None:
        raise ValueError("dllm_hole_attention requires an explicit sm_scale")
    batch, heads_q, seqlen_q, _ = query.shape
    cache_length = clean_key.shape[2]
    canvases = clean_lo.shape[1]
    canvas_length = seqlen_q // canvases
    device = query.device

    lo = clean_lo.to(device=device, dtype=torch.long).clamp(0, cache_length)
    hi = clean_hi.to(device=device, dtype=torch.long).clamp(0, cache_length)
    canvas_of_q = torch.arange(seqlen_q, device=device) // canvas_length
    cache_pos = torch.arange(cache_length, device=device)[None, None, :]
    clean_vis = (cache_pos >= lo[:, canvas_of_q, None]) & (cache_pos < hi[:, canvas_of_q, None])
    canvas_of_k = torch.arange(seqlen_q, device=device) // canvas_length
    noise_vis = (canvas_of_q[:, None] == canvas_of_k[None, :]).unsqueeze(0).expand(batch, -1, -1)
    mask = torch.cat([clean_vis, noise_vis], dim=-1).unsqueeze(1)

    key = torch.cat([clean_key, noise_key], dim=2)
    value = torch.cat([clean_value, noise_value], dim=2)
    enable_gqa = heads_q != clean_key.shape[1]
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=sm_scale, enable_gqa=enable_gqa
    )


def dllm_hole_attention_triton(
    query: torch.Tensor,
    clean_key: torch.Tensor,
    clean_value: torch.Tensor,
    noise_key: torch.Tensor,
    noise_value: torch.Tensor,
    clean_lo: torch.Tensor,
    clean_hi: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Triton hole attention wrapper with eager fallback for non-CUDA or tiny shapes."""
    canvases = clean_lo.shape[1]
    canvas_length = query.shape[2] // canvases if canvases > 0 else 0
    if not query.is_cuda or canvas_length % _MIN_BLOCK != 0 or query.shape[-1] > _MAX_HEAD_DIM:
        return dllm_hole_attention_eager(
            query, clean_key, clean_value, noise_key, noise_value, clean_lo, clean_hi, sm_scale=sm_scale
        )
    from .triton_kernel import dllm_hole_attention

    return dllm_hole_attention(
        query, clean_key, clean_value, noise_key, noise_value, clean_lo, clean_hi, sm_scale=sm_scale
    )


register_op(
    "dllm_hole_attention",
    "standard",
    "eager",
    description="PyTorch SDPA hole attention over packed canvases",
    wrapper=dllm_hole_attention_eager,
)

register_op(
    "dllm_hole_attention",
    "standard",
    "triton",
    description="Triton hole attention over packed canvases",
    wrapper=dllm_hole_attention_triton,
    requirement=GpuKernelRequirement(),
    requires=("triton",),
    default=True,
)


def __getattr__(name: str):
    if name in ("dllm_hole_attention", "hole_attention_reference"):
        from . import triton_kernel

        return getattr(triton_kernel, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "dllm_hole_attention",
    "dllm_hole_attention_eager",
    "dllm_hole_attention_triton",
    "hole_attention_reference",
]
