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

"""Bitwise FP32-to-E4M3FN round-trip helper for Ascend NPU eager KV rounding."""

from __future__ import annotations

import torch
from torch import Tensor


def round_e4m3(values: Tensor) -> Tensor:
    """Round FP32 values through OCP E4M3FN and back to FP32.

    On Ascend NPU, ``Tensor.to(torch.float8_e4m3fn)`` is unavailable on some
    hardware/CANN stacks, so we run a bitwise-equivalent FP32 implementation
    matching PyTorch's ``Float8_e4m3fn.h`` narrowing cast semantics.

    TODO: Register a fused Ascend Triton / AscendC ``kv_round`` backend reusing
    this bitwise E4M3 rounding math to eliminate intermediate HBM round-trips,
    keeping this eager path as the accuracy reference.
    """
    if values.device.type != "npu":
        return values.to(torch.float8_e4m3fn).float()
    return _round_e4m3_bits(values)


def _round_e4m3_bits(values: Tensor) -> Tensor:
    """Bitwise FP32 -> E4M3FN -> FP32 round-trip using int32/float32 ops only."""
    if values.dtype != torch.float32:
        values = values.float()
    raw = values.contiguous().view(torch.int32)
    magnitude = raw & 0x7FFFFFFF
    sign = raw & -2147483648
    # Clamp magnitude before normal_code arithmetic to avoid int32 overflow on
    # huge, infinite, or NaN inputs; any value whose rounded code reaches 127
    # (0x7f, the E4M3FN NaN codepoint) or above is rewritten to qNaN below.
    clamped_mag = magnitude.clamp(max=0x44000000)
    normal_code = (clamped_mag - (120 << 23) + 0x7FFFF + ((clamped_mag >> 20) & 1)) >> 20
    # Adding 2^14 rounds at the E4M3 subnormal spacing of 2^-9 (ties to even).
    small_code = (clamped_mag.view(torch.float32) + 16384.0).view(torch.int32) - (141 << 23)
    code = torch.where(magnitude < (121 << 23), small_code, normal_code)
    # Use integer multiplication instead of tensor ``<< 20`` so Ascend CANN
    # stays on AI Core instead of falling back to AICPU ``LeftShift``, which
    # can fail with 0x7110012 under memory pressure. Since clamped_mag <= 512.0
    # (biased FP32 exponent 136), code <= (136 - 120) * 8 = 128 and
    # ``code * (1 << 20)`` never overflows int32.
    normal_bits = code * (1 << 20) + (120 << 23)
    small_bits = (code.float() * (1.0 / 512.0)).view(torch.int32)
    decoded = torch.where(code < 8, small_bits, normal_bits)
    is_nan = (magnitude >= 0x7F800000) | (code >= 127)
    return torch.where(is_nan, 0x7FC00000, decoded | sign).view(torch.float32)
