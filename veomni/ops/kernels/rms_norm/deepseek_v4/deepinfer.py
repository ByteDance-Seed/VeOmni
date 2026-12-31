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

"""DeepSeek-V4 weighted RMSNorm inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from .....utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability, get_torch_device
from .....utils.import_utils import is_package_available
from . import eager


_HAS_TRITON = is_package_available("triton")


def wrapper(
    x: Tensor,
    weight: Tensor,
    *,
    eps: float,
    group_size: int | None = None,
    fuse_fp8_quant: bool = False,
) -> Tensor:
    """Run inference-only DeepSeek-V4 RMSNorm with optional fused FP8 E4M3 activation quantization."""
    op_label = "rms_norm/deepseek_v4/deepinfer"
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if x.numel() == 0:
        return eager.forward(x, weight, eps=eps, group_size=group_size)[0]

    if group_size is not None:
        raise ValueError(f"{op_label} does not support group_size={group_size}; select 'eager' for grouped RMSNorm.")
    if not IS_CUDA_AVAILABLE or not _HAS_TRITON:
        raise RuntimeError(f"{op_label} requires CUDA and Triton; select 'eager' when unavailable.")
    if not x.is_cuda or not weight.is_cuda or weight.device != x.device:
        raise ValueError(
            f"{op_label} requires x and weight on the same CUDA device, got {x.device} and {weight.device}. "
            "Select 'eager'."
        )
    if x.ndim == 0 or weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError(
            f"{op_label} requires weight shape ({x.shape[-1] if x.ndim else 0},), got {tuple(weight.shape)}."
        )
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or weight.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError(
            f"{op_label} supports bf16/fp16/fp32, got x={x.dtype}, weight={weight.dtype}. Select 'eager'."
        )

    import triton

    from .._deepinfer_triton import (
        _triton_deepseek_rmsnorm_and_fp8_quant_kernel,
        _triton_deepseek_rmsnorm_kernel,
    )

    d = x.shape[-1]
    if d > 32768:
        raise ValueError(f"{op_label} supports hidden_size <= 32768, got {d}. Select 'eager'.")
    m = x.numel() // d
    can_strided_row = x.stride(-1) == 1 and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
    if (
        fuse_fp8_quant
        and x.dtype == torch.bfloat16
        and d % 128 == 0
        and d <= 8192
        and torch.version.hip is None
        and get_gpu_compute_capability(x.device) >= 89
    ):
        x_in = x if can_strided_row else x.contiguous()
        x_stride_row = x_in.stride(-2) if m > 1 else d
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        q = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=x.device)
        s_u8 = torch.empty((m, d // 32), dtype=torch.uint8, device=x.device)
        m_aligned = ((m + 3) // 4) * 4
        s_packed_storage = torch.empty((d // 128, m_aligned), dtype=torch.int32, device=x.device)
        s_packed = torch.as_strided(s_packed_storage, (m, d // 128), (1, m_aligned))
        block_packs = triton.next_power_of_2(d // 128)
        num_warps = 4 if d <= 2048 else 8
        with get_torch_device().device(x.device):
            _triton_deepseek_rmsnorm_and_fp8_quant_kernel[(m,)](
                x_in,
                w_c,
                y,
                q,
                s_u8,
                s_packed_storage,
                x_stride_row,
                m_aligned,
                EPS=float(eps),
                D=d,
                BLOCK_PACKS=block_packs,
                num_warps=num_warps,
            )
        s_scale = s_u8.view(torch.float8_e8m0fnu)
        s_scale._sm100_sfa_packed = s_packed
        y._fp8_quant_cache = (q, s_scale)
        return y

    x_in = x if can_strided_row else x.contiguous()
    x_stride_row = x_in.stride(-2) if m > 1 else d
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_d = triton.next_power_of_2(d)
    num_warps = 4 if block_d <= 2048 else (8 if block_d <= 8192 else 16)
    with get_torch_device().device(x.device):
        _triton_deepseek_rmsnorm_kernel[(m,)](
            x_in,
            w_c,
            y,
            x_stride_row,
            EPS=float(eps),
            D=d,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
    return y
