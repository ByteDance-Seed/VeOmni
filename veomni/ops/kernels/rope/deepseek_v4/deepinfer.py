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
from . import eager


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

    if (
        IS_CUDA_AVAILABLE
        and _HAS_TRITON
        and x_view.is_cuda
        and x_view.ndim in (2, 3, 4)
        and x_view.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        r_half = cos.shape[-1]
        d = x_view.shape[-1]
        if r_half > 0 and (r_half & (r_half - 1)) == 0 and 2 * r_half <= d:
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

            if m > 0 and h > 0 and cos.numel() == m * r_half and sin.numel() == m * r_half:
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

    s = -sin if conjugate else sin
    if x.ndim == 4:
        c3 = cos.squeeze(-2) if cos.ndim == 4 else cos
        s3 = s.squeeze(-2) if s.ndim == 4 else s
        if is_hf_4d:
            return eager.forward(x, c3, s3, unsqueeze_dim=1)[0]
        return eager.forward(x.transpose(1, 2), c3, s3, unsqueeze_dim=1)[0].transpose(1, 2)
    if x.ndim == 3:
        c3 = cos.unsqueeze(0).expand(x.shape[0], -1, -1) if cos.ndim == 2 else cos
        s3 = s.unsqueeze(0).expand(x.shape[0], -1, -1) if s.ndim == 2 else s
        return eager.forward(x.unsqueeze(1), c3, s3, unsqueeze_dim=1)[0].squeeze(1)
    cos_r = cos.repeat_interleave(2, dim=-1)
    sin_r = s.repeat_interleave(2, dim=-1)
    rope_dim = cos_r.shape[-1]
    nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]
    even, odd = rope[..., 0::2], rope[..., 1::2]
    rot_half = torch.stack((-odd, even), dim=-1).flatten(-2)
    rotated = (rope.float() * cos_r + rot_half.float() * sin_r).to(x.dtype)
    return torch.cat([nope, rotated], dim=-1)
