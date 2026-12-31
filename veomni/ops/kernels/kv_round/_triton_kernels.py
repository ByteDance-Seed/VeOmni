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

"""Unified Triton kernel dispatcher for ``kv_round`` across CUDA and Ascend NPU."""

from __future__ import annotations

import torch
from torch import Tensor

from ....utils.device import is_nvidia_cuda_device


def _get_backend(device: torch.device):
    """Return the device-specific ``kv_round`` Triton kernel module."""
    if device.type == "npu":
        from . import _triton_kernels_asc

        return _triton_kernels_asc
    if is_nvidia_cuda_device(device):
        from . import _triton_kernels_cuda

        return _triton_kernels_cuda
    raise ValueError(f"Unsupported device type for kv_round Triton kernel: {device.type!r}")


def launch_fp8_roundtrip(
    x: Tensor,
    y: Tensor,
    n_rows: int,
    n_blocks: int,
    x_stride: int,
    y_stride: int,
    block_size: int,
) -> None:
    """Dispatch the FP8 storage round-trip Triton kernel to the active accelerator backend."""
    _get_backend(x.device).launch_fp8_roundtrip(x, y, n_rows, n_blocks, x_stride, y_stride, block_size)


def launch_fp4_roundtrip(
    x: Tensor,
    y: Tensor,
    n_rows: int,
    n_blocks: int,
    x_stride: int,
    y_stride: int,
    block_size: int,
    use_e4m3_scale: bool,
) -> None:
    """Dispatch the FP4 storage round-trip Triton kernel to the active accelerator backend."""
    _get_backend(x.device).launch_fp4_roundtrip(x, y, n_rows, n_blocks, x_stride, y_stride, block_size, use_e4m3_scale)
