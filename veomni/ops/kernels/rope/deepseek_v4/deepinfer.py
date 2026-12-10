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


def wrapper(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    unsqueeze_dim: int = 1,
    inplace: bool = False,
    conjugate: bool = False,
) -> Tensor:
    """Run inference-only DeepSeek-V4 interleaved trailing-channel RoPE with Triton."""
    op_label = "rope/deepseek_v4/deepinfer"
    if torch.is_grad_enabled() and (x.requires_grad or cos.requires_grad or sin.requires_grad):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if x.ndim == 4 and unsqueeze_dim == 1:
        y = wrapper(x.transpose(1, 2), cos, sin, unsqueeze_dim=2, inplace=False, conjugate=conjugate)
        return y.transpose(1, 2)

    if (
        IS_CUDA_AVAILABLE
        and _HAS_TRITON
        and x.is_cuda
        and x.ndim in (2, 3, 4)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        r_half = cos.shape[-1]
        d = x.shape[-1]
        if r_half > 0 and (r_half & (r_half - 1)) == 0 and 2 * r_half <= d:
            h = x.shape[2] if x.ndim == 4 else 1
            m = x.numel() // (h * d)
            if m > 0 and cos.numel() == m * r_half and sin.numel() == m * r_half:
                from ._deepinfer_triton import _triton_interleaved_rope_inplace_kernel

                can_strided_inplace = (
                    inplace
                    and x.stride(-1) == 1
                    and (h == 1 or x.stride(-2) == d)
                    and (x.is_contiguous() or x.ndim == 2 or (x.ndim in (3, 4) and x.shape[0] == 1))
                )
                out = x if can_strided_inplace else x.contiguous().clone()
                if out.is_contiguous() or m == 1:
                    stride_m = h * d
                elif out.ndim == 2:
                    stride_m = out.stride(0)
                else:
                    stride_m = out.stride(1)
                with get_torch_device().device(out.device):
                    _triton_interleaved_rope_inplace_kernel[(m, h)](
                        out,
                        cos if cos.is_contiguous() else cos.contiguous(),
                        sin if sin.is_contiguous() else sin.contiguous(),
                        stride_m,
                        h,
                        D=d,
                        ROPE_HALF=r_half,
                        CONJUGATE=conjugate,
                        num_warps=1,
                        enable_fp_fusion=False,
                    )
                return out

    s = -sin if conjugate else sin
    if x.ndim == 4:
        c3 = cos.squeeze(-2) if cos.ndim == 4 else cos
        s3 = s.squeeze(-2) if s.ndim == 4 else s
        return eager.wrapper(x.transpose(1, 2), c3, s3, unsqueeze_dim=1).transpose(1, 2)
    if x.ndim == 3:
        c3 = cos.unsqueeze(0).expand(x.shape[0], -1, -1) if cos.ndim == 2 else cos
        s3 = s.unsqueeze(0).expand(x.shape[0], -1, -1) if s.ndim == 2 else s
        return eager.wrapper(x.unsqueeze(1), c3, s3, unsqueeze_dim=1).squeeze(1)
    cos_r = cos.repeat_interleave(2, dim=-1)
    sin_r = s.repeat_interleave(2, dim=-1)
    rope_dim = cos_r.shape[-1]
    nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]
    even, odd = rope[..., 0::2], rope[..., 1::2]
    rot_half = torch.stack((-odd, even), dim=-1).flatten(-2)
    rotated = (rope.float() * cos_r + rot_half.float() * sin_r).to(x.dtype)
    return torch.cat([nope, rotated], dim=-1)
