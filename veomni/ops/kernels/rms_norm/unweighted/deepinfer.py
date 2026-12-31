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

"""Unweighted RMSNorm inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from .....utils.device import IS_CUDA_AVAILABLE, get_torch_device
from .....utils.import_utils import is_package_available
from . import eager


_HAS_TRITON = is_package_available("triton")


def wrapper(x: Tensor, *, eps: float, group_size: int | None = None) -> Tensor:
    """Run inference-only unweighted RMSNorm with Triton."""
    op_label = "rms_norm/unweighted/deepinfer"
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if x.numel() == 0:
        return eager.forward(x, eps=eps, group_size=group_size)[0]

    if group_size is not None:
        raise ValueError(f"{op_label} does not support group_size={group_size}; select 'eager' for grouped RMSNorm.")
    if not IS_CUDA_AVAILABLE or not _HAS_TRITON:
        raise RuntimeError(f"{op_label} requires CUDA and Triton; select 'eager' when unavailable.")
    if not x.is_cuda:
        raise ValueError(f"{op_label} requires CUDA tensors, got {x.device}. Select 'eager'.")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{op_label} supports bf16/fp16/fp32, got {x.dtype}. Select 'eager'.")
    d = x.shape[-1]
    if not (0 < d <= 32768):
        raise ValueError(f"{op_label} supports 0 < hidden_size <= 32768, got {d}. Select 'eager'.")
    m = x.numel() // d

    import triton

    from .._deepinfer_triton import _triton_unweighted_rmsnorm_kernel

    x_c = x.contiguous()
    y = torch.empty_like(x_c)
    block_d = triton.next_power_of_2(d)
    num_warps = 4 if block_d <= 2048 else (8 if block_d <= 8192 else 16)
    with get_torch_device().device(x_c.device):
        _triton_unweighted_rmsnorm_kernel[(m,)](
            x_c,
            y,
            EPS=float(eps),
            D=d,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
    return y
