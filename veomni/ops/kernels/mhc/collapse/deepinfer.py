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

"""mHC stream collapse inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from .....utils.device import IS_CUDA_AVAILABLE, get_torch_device
from .....utils.import_utils import is_package_available
from . import eager


_HAS_TRITON = is_package_available("triton")


def wrapper(hidden_streams: Tensor, pre: Tensor) -> Tensor:
    """Run inference-only 4-stream mHC collapse with Triton."""
    op_label = "mhc/collapse/deepinfer"
    if torch.is_grad_enabled() and (hidden_streams.requires_grad or pre.requires_grad):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if (
        not IS_CUDA_AVAILABLE
        or not _HAS_TRITON
        or not hidden_streams.is_cuda
        or not pre.is_cuda
        or pre.device != hidden_streams.device
        or hidden_streams.ndim != 4
        or hidden_streams.shape[2] != 4
        or pre.shape != (hidden_streams.shape[0], hidden_streams.shape[1], 4)
        or hidden_streams.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return eager.wrapper(hidden_streams, pre)

    b, s, _, d = hidden_streams.shape
    m = b * s
    if m <= 0:
        return eager.wrapper(hidden_streams, pre)

    import triton

    from .._deepinfer_triton import _triton_mhc_collapse4_kernel

    x_c = hidden_streams.contiguous()
    p_c = pre.contiguous() if pre.dtype == torch.float32 else pre.float().contiguous()
    out = torch.empty((b, s, d), dtype=hidden_streams.dtype, device=hidden_streams.device)
    block_d = 1024
    with get_torch_device().device(hidden_streams.device):
        _triton_mhc_collapse4_kernel[(m, triton.cdiv(d, block_d))](
            x_c,
            p_c,
            out,
            D=d,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out
