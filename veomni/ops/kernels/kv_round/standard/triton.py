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

"""Triton blockwise FP8 (E4M3 + UE8M0 scale) storage round-trip."""

from __future__ import annotations

import torch
from torch import Tensor

from .....utils.device import is_nvidia_cuda_device
from ....registry import SavedState
from . import eager as _eager


def _is_triton_supported_device(device: torch.device) -> bool:
    return is_nvidia_cuda_device(device) or device.type == "npu"


def _pow2_block(block_size: int) -> bool:
    """Whether ``block_size`` is a power of two, i.e. usable as a kernel extent."""
    return block_size > 0 and not (block_size & (block_size - 1))


def _row_stride_if_1d_rows(t: Tensor, last: int, n_rows: int) -> int | None:
    if t.stride(-1) != 1:
        return None
    if t.is_contiguous() or n_rows <= 1:
        return last
    if t.ndim == 2:
        return t.stride(0)
    if t.ndim == 3 and t.shape[0] == 1:
        return t.stride(1)
    return None


def triton_fp8_roundtrip(
    x: Tensor,
    block_size: int = 32,
    *,
    quant_features: int = -1,
    inplace: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Run Triton FP8 storage round-trip on CUDA/Ascend NPU or fall back to eager elsewhere.

    ``quant_features`` limits the round trip to the leading channels; ``-1``
    quantizes the whole last dimension. The split is handled before the kernel
    because a group may not straddle it.
    """
    last = x.shape[-1]
    if block_size <= 0:
        raise ValueError(f"FP8 block size must be positive, got {block_size}")
    if quant_features != -1:
        if not (0 < quant_features <= last and quant_features % block_size == 0):
            raise ValueError(
                f"quant_features must fall in (0, {last}] and be divisible by block_size {block_size}, "
                f"got {quant_features}"
            )
    elif last % block_size != 0:
        raise ValueError(f"last dim {last} is not divisible by FP8 block size {block_size}")
    if x.numel() == 0:
        if out is not None:
            return out
        return x if inplace else x.clone()
    if quant_features != -1 and quant_features < last:
        quantized = triton_fp8_roundtrip(
            x[..., :quant_features].contiguous(), block_size, inplace=inplace and out is None
        )
        res = torch.cat([quantized, x[..., quant_features:]], dim=-1)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if (
        _is_triton_supported_device(x.device)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _pow2_block(block_size)
    ):
        from .._triton_kernels import launch_fp8_roundtrip

        n_rows = x.numel() // last
        n_blocks = last // block_size
        x_stride = _row_stride_if_1d_rows(x, last, n_rows)
        z = x if x_stride is not None else x.contiguous()
        if x_stride is None:
            x_stride = last
        copy_to_out = False
        if out is not None:
            y_stride = _row_stride_if_1d_rows(out, last, n_rows)
            if y_stride is not None:
                y = out
            else:
                y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                y_stride = last
                copy_to_out = True
        elif inplace and z is x:
            y = x
            y_stride = x_stride
        else:
            y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            y_stride = last
        if n_rows > 0:
            launch_fp8_roundtrip(z, y, n_rows, n_blocks, x_stride, y_stride, block_size)
        if copy_to_out:
            out.copy_(y)
            return out
        return y
    res = _eager.fp8_roundtrip(x, block_size=block_size, quant_features=quant_features)
    if out is not None:
        out.copy_(res)
        return out
    if inplace:
        x.copy_(res)
        return x
    return res


def forward(x: Tensor, *, block_size: int = 32, quant_features: int = -1) -> tuple[Tensor, SavedState]:
    """Run Triton FP8 storage round-trip."""
    return triton_fp8_roundtrip(x, block_size=block_size, quant_features=quant_features), SavedState(())


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor]:
    """Pass gradient straight through to the input."""
    del saved
    return (grad_output,)
