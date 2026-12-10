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

"""mHC post expand/mix inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor

from .....utils.device import IS_CUDA_AVAILABLE, get_torch_device
from .....utils.import_utils import is_package_available
from . import eager


_HAS_TRITON = is_package_available("triton")


def wrapper(output: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """Run inference-only 4-stream mHC expand-and-mix with Triton."""
    op_label = "mhc/post/deepinfer"
    if torch.is_grad_enabled() and (
        output.requires_grad or residual.requires_grad or post.requires_grad or comb.requires_grad
    ):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if (
        not IS_CUDA_AVAILABLE
        or not _HAS_TRITON
        or not residual.is_cuda
        or not output.is_cuda
        or not post.is_cuda
        or not comb.is_cuda
        or output.device != residual.device
        or post.device != residual.device
        or comb.device != residual.device
        or residual.ndim != 4
        or residual.shape[2] != 4
        or output.shape != (residual.shape[0], residual.shape[1], residual.shape[3])
        or post.shape != (residual.shape[0], residual.shape[1], 4)
        or comb.shape != (residual.shape[0], residual.shape[1], 4, 4)
        or residual.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return eager.wrapper(output, residual, post, comb)

    b, s, _, d = residual.shape
    m = b * s
    if m <= 0:
        return eager.wrapper(output, residual, post, comb)

    import triton

    from .._deepinfer_triton import _triton_mhc_expand4_kernel

    out_c = output.contiguous()
    res_c = residual.contiguous()
    post_c = post.contiguous() if post.dtype == torch.float32 else post.float().contiguous()
    comb_c = comb.contiguous() if comb.dtype == torch.float32 else comb.float().contiguous()
    out = torch.empty((b, s, 4, d), dtype=residual.dtype, device=residual.device)
    block_d = 1024
    with get_torch_device().device(residual.device):
        _triton_mhc_expand4_kernel[(m, triton.cdiv(d, block_d))](
            out_c,
            res_c,
            post_c,
            comb_c,
            out,
            D=d,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out
