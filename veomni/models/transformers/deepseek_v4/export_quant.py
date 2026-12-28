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

"""DSV4 checkpoint export quantization.

The quantizer kernels are optional and accelerator-only. Importing this module
must not load them. Callers go through the wrappers, which reject unsupported
devices first: FP8 runs TileLang on SM90+ NVIDIA GPUs and Ascend NPUs, and its
Triton port on AMD gfx942/gfx950; FP4 runs TileLang on SM90+ NVIDIA GPUs and
Ascend NPUs.
"""

import torch

from veomni.ops.qat._hardware import FP8_QUANTIZER_REQUIREMENT, fp8_quantizer_backend, require_tilelang_sm90
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.import_utils import is_package_available


def require_export_quantizers(*, fp4: bool) -> None:
    """Reject this device unless it runs the FP8 quantizer, and the FP4 one when ``fp4`` is set."""
    if fp4:
        require_tilelang_sm90()
        if not is_package_available("tilelang"):
            raise RuntimeError("DeepSeek-V4 FP4 export requires package 'tilelang'")
    elif IS_NPU_AVAILABLE:
        require_tilelang_sm90()
        if not is_package_available("tilelang"):
            raise RuntimeError("DeepSeek-V4 FP8 export requires package 'tilelang'")
    else:
        FP8_QUANTIZER_REQUIREMENT.check()


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    dequant: bool = False,
    scale_divisor: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor to packed E2M1 FP4 with E8M0 block scales on SM90+ CUDA GPUs or Ascend NPUs."""
    require_tilelang_sm90(x.device)
    from veomni.ops.qat.quant import fp4_act_quant as impl

    if scale_divisor is not None:
        return impl(x, block_size, dequant, scale_divisor=scale_divisor)
    return impl(x, block_size, dequant)


def fp8_weight_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    scale_divisor: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D BF16/FP32 weight tensor to block-scaled FP8 on SM90+ CUDA, AMD gfx942/gfx950, or Ascend NPUs."""
    if fp8_quantizer_backend(x.device) == "triton":
        from veomni.ops.qat.triton_quant import fp8_weight_quant as impl
    else:
        from veomni.ops.qat.quant import fp8_weight_quant as impl

    if scale_divisor is not None:
        return impl(x, block_size, scale_fmt, scale_dtype, scale_divisor=scale_divisor)
    return impl(x, block_size, scale_fmt, scale_dtype)


__all__ = [
    "fp4_act_quant",
    "fp8_weight_quant",
    "require_export_quantizers",
]
