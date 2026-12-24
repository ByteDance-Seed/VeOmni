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

"""Unified TileLang quantization interface dispatching across CUDA and Ascend NPU."""

from __future__ import annotations

import torch

from ...utils.device import is_nvidia_cuda_device


__all__ = [
    "act_quant",
    "fp4_act_quant",
    "fp8_weight_quant",
]


def _get_backend(device: torch.device):
    """Return the device-specific TileLang quantization module for ``device``."""
    if device.type == "npu":
        from . import quant_asc

        return quant_asc
    if is_nvidia_cuda_device(device):
        from . import quant_cuda

        return quant_cuda
    raise ValueError(f"Unsupported device type for TileLang quantizer: {device.type!r}")


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    dequant: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-wise FP8 quantization. ``dequant=True`` fuses quant+dequant back to BF16."""
    return _get_backend(x.device).act_quant(x, block_size, scale_fmt, scale_dtype, dequant)


def fp8_weight_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-wise ``block_size x block_size`` FP8 quantization of a 2D weight."""
    backend = _get_backend(x.device)
    if scale_divisor is not None:
        return backend.fp8_weight_quant(
            x, block_size, scale_fmt, scale_dtype, dequant, scale_divisor=scale_divisor
        )
    return backend.fp8_weight_quant(x, block_size, scale_fmt, scale_dtype, dequant)


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Block-wise FP4 quantization. ``dequant=True`` fuses quant+dequant back to BF16."""
    backend = _get_backend(x.device)
    if scale_divisor is not None:
        return backend.fp4_act_quant(x, block_size, dequant, scale_divisor=scale_divisor)
    return backend.fp4_act_quant(x, block_size, dequant)
