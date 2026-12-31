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

"""DeepSeek-V4 interleaved RoPE inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from .....utils.device import IS_CUDA_AVAILABLE, get_torch_device
from .....utils.import_utils import is_package_available


_HAS_TRITON = is_package_available("triton")


def _has_disjoint_rows(t: Tensor) -> bool:
    """Return True iff every length-``t.shape[-1]`` row occupies disjoint positive-stride storage."""
    d = t.shape[-1]
    if d <= 0 or t.stride(-1) != 1:
        return False
    dims = [(t.stride(i), t.shape[i]) for i in range(t.ndim - 1) if t.shape[i] > 1]
    if any(stride <= 0 for stride, _ in dims):
        return False
    dims.sort(key=lambda pair: pair[0])
    min_next_stride = d
    for stride, size in dims:
        if stride < min_next_stride:
            return False
        min_next_stride += (size - 1) * stride
    return True


def wrapper(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    unsqueeze_dim: int = 1,
    inplace: bool = False,
    conjugate: bool = False,
) -> Tensor:
    """Run inference-only DeepSeek-V4 interleaved trailing-channel RoPE with Triton.

    ``inplace=True`` is a best-effort optimization that mutates ``x`` in place when
    the Triton path executes on disjoint-row CUDA storage (including HF ``[B, H, S, D]``
    and ``[B, S, H, D]`` layouts); callers must always use the returned tensor.
    """
    op_label = "rope/deepseek_v4/deepinfer"
    if torch.is_grad_enabled() and (x.requires_grad or cos.requires_grad or sin.requires_grad):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if x.numel() == 0:
        return x

    is_hf_4d = x.ndim == 4 and unsqueeze_dim == 1
    x_view = x.transpose(1, 2) if is_hf_4d else x

    if not IS_CUDA_AVAILABLE or not _HAS_TRITON:
        raise RuntimeError(f"{op_label} requires CUDA and Triton; select 'eager' when unavailable.")
    if not x_view.is_cuda or not cos.is_cuda or not sin.is_cuda:
        raise ValueError(
            f"{op_label} requires CUDA tensors, got x={x_view.device}, cos={cos.device}, sin={sin.device}. "
            "Select 'eager'."
        )
    if x_view.ndim not in (2, 3, 4):
        raise ValueError(f"{op_label} requires 2D/3D/4D x, got shape {tuple(x_view.shape)}. Select 'eager'.")
    if x_view.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{op_label} supports bf16/fp16/fp32, got {x_view.dtype}. Select 'eager'.")

    r_half = cos.shape[-1]
    d = x_view.shape[-1]
    if r_half <= 0 or (r_half & (r_half - 1)) != 0 or 2 * r_half > d:
        raise ValueError(
            f"{op_label} requires power-of-two rope_dim/2 with 0 < 2*r_half <= head_dim, "
            f"got r_half={r_half}, head_dim={d}. Select 'eager'."
        )
    if x_view.ndim == 4:
        b, seq, h, _ = x_view.shape
        m = b * seq
    elif x_view.ndim == 3:
        b, seq, _ = x_view.shape
        h = 1
        m = b * seq
    else:
        b = 1
        seq = x_view.shape[0]
        h = 1
        m = seq
    if cos.numel() != m * r_half or sin.numel() != m * r_half:
        raise ValueError(
            f"{op_label} requires cos/sin with {m * r_half} elements for [B={b}, S={seq}, r_half={r_half}], "
            f"got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}. Select 'eager'."
        )

    from ._deepinfer_triton import _triton_interleaved_rope_inplace_kernel

    can_inplace = inplace and _has_disjoint_rows(x_view)
    out = x_view if can_inplace else x_view.contiguous().clone()
    if out.ndim == 4:
        stride_b = out.stride(0) if b > 1 else 0
        stride_s = out.stride(1) if seq > 1 else 0
        stride_h = out.stride(2) if h > 1 else 0
    elif out.ndim == 3:
        stride_b = out.stride(0) if b > 1 else 0
        stride_s = out.stride(1) if seq > 1 else 0
        stride_h = 0
    else:
        stride_b = 0
        stride_s = out.stride(0) if seq > 1 else 0
        stride_h = 0
    with get_torch_device().device(out.device):
        _triton_interleaved_rope_inplace_kernel[(m, h)](
            out,
            cos if cos.is_contiguous() else cos.contiguous(),
            sin if sin.is_contiguous() else sin.contiguous(),
            seq,
            stride_b,
            stride_s,
            stride_h,
            D=d,
            ROPE_HALF=r_half,
            CONJUGATE=conjugate,
            num_warps=1,
            enable_fp_fusion=False,
        )
    if is_hf_4d:
        return x if can_inplace else out.transpose(1, 2)
    return out
