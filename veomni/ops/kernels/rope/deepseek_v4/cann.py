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

"""Ascend CANN RoPE for DeepSeek-V4 / V4.1 trailing interleaved slice."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .....utils.device import get_torch_device
from ....platform import NpuKernelRequirement
from ....registry import SavedState
from . import eager as _eager


@dataclass(frozen=True)
class _Meta:
    """Metadata saved between CANN forward and orthogonal backward."""

    unsqueeze_dim: int
    nope_dim: int
    cos_dtype: torch.dtype
    sin_dtype: torch.dtype


def _is_npu_tensor(x: Tensor) -> bool:
    return x.device.type == "npu"


def _ops():
    from cann_ops_transformer import ops

    return ops


_SUPPORTED_SOC_PREFIXES = ("Ascend910_93", "Ascend910C", "Ascend950", "Ascend910_95")


@lru_cache(maxsize=16)
def _is_supported_soc(device_index: int | None) -> bool:
    """Ascend 910C (A3) and Ascend 950 (A5, CANN >= 9.3.0) support the BS1D table layout."""
    name = get_torch_device().get_device_name(device_index)
    return name.startswith(_SUPPORTED_SOC_PREFIXES)


class AscendCannRopeRequirement(NpuKernelRequirement):
    """Require an Ascend SoC (910C or 950) supported by CANN RoPE."""

    def matches(self) -> bool:
        """Check the current NPU without probing devices on other platforms."""
        if not super().matches():
            return False
        device = get_torch_device()
        return device.is_available() and _is_supported_soc(device.current_device())

    def check(self) -> None:
        """Reject explicit selection on unsupported hardware during resolution."""
        if not self.matches():
            raise RuntimeError("CANN RoPE requires Ascend 910C (A3) or Ascend 950 (A5)")


def _saveable_table(table: Tensor) -> Tensor:
    # A cached inference tensor cannot be saved by autograd in a later training step.
    return table.clone() if table.is_inference() and not torch.is_inference_mode_enabled() else table


def _supports_fixed_tables(x: Tensor, cos: Tensor, sin: Tensor, unsqueeze_dim: int) -> bool:
    if (
        x.numel() == 0
        or x.ndim != 4
        or not _is_npu_tensor(x)
        or x.dtype not in (torch.bfloat16, torch.float16)
        or cos.ndim != 3
        or sin.ndim != 3
        or cos.shape != sin.shape
        or cos.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or sin.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or cos.requires_grad
        or sin.requires_grad
    ):
        return False
    if unsqueeze_dim not in (-3, -2, 1, 2):
        return False
    seq_dim = 2 if unsqueeze_dim in (-3, 1) else 1
    if cos.shape[1] != x.shape[seq_dim]:
        return False
    if cos.shape[0] not in (1, x.shape[0]):
        return False
    rope_dim = cos.shape[-1] * 2
    head_dim = x.shape[-1]
    return 0 < rope_dim <= head_dim <= 1024 and head_dim % 2 == 0


def _expand_cos_sin(cos: Tensor, sin: Tensor, batch_size: int) -> tuple[Tensor, Tensor]:
    cos_r = cos.repeat_interleave(2, dim=-1).unsqueeze(2).float()
    sin_r = sin.repeat_interleave(2, dim=-1).unsqueeze(2).float()
    if cos_r.shape[0] == 1 and batch_size > 1:
        cos_r = cos_r.expand(batch_size, -1, 1, -1)
        sin_r = sin_r.expand(batch_size, -1, 1, -1)
    return cos_r.contiguous(), sin_r.contiguous()


def forward(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    unsqueeze_dim: int = 1,
    inplace: bool = False,
    conjugate: bool = False,
) -> tuple[Tensor, SavedState]:
    """Rotate the trailing interleaved slice of ``x`` via Ascend CANN ``inplace_partial_rotary_mul``.

    Requires Ascend 910C or Ascend 950. Unsupported dtypes/shapes and trainable tables use ``eager.forward``.
    """
    del inplace
    if cos.device != x.device or sin.device != x.device:
        raise ValueError(f"RoPE tensors must share a device: x={x.device}, cos={cos.device}, sin={sin.device}")
    if _is_npu_tensor(x) and not _is_supported_soc(x.device.index):
        raise RuntimeError("CANN RoPE requires Ascend 910C (A3) or Ascend 950 (A5)")
    cos, sin = _saveable_table(cos), _saveable_table(sin)
    if not _supports_fixed_tables(x, cos, sin, unsqueeze_dim):
        return _eager.forward(x, cos, sin, unsqueeze_dim=unsqueeze_dim, conjugate=conjugate)

    norm_dim = unsqueeze_dim % x.ndim
    rope_dim = cos.shape[-1] * 2
    head_dim = x.shape[-1]
    nope_dim = head_dim - rope_dim

    # Save half-width FP32 tables. FSDP2 can feed a direct caller BF16 on the
    # first pass and FP32 on replay. Keep the first-pass dtypes in non-tensor
    # metadata so backward reproduces the coefficients actually used.
    sin_eff = -sin if conjugate else sin
    cos_saved, sin_saved = cos.float(), sin_eff.float()
    cos_r, sin_r = _expand_cos_sin(cos_saved, sin_saved, x.shape[0])
    # Always clone into a fresh contiguous [B, S, H, D] buffer so caller's ``x`` is never mutated.
    if norm_dim == 1:
        out_bsnd = x.transpose(1, 2).clone(memory_format=torch.contiguous_format)
    else:
        out_bsnd = x.clone(memory_format=torch.contiguous_format)

    _ops().inplace_partial_rotary_mul(
        out_bsnd,
        cos_r,
        sin_r,
        rotary_mode="interleave",
        partial_slice=[nope_dim, head_dim],
    )
    out = out_bsnd.transpose(1, 2) if norm_dim == 1 else out_bsnd
    # Save only compact half-width tables; expand to vendor layout on demand in backward.
    return out, SavedState((cos_saved, sin_saved), _Meta(norm_dim, nope_dim, cos.dtype, sin.dtype))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Apply the transpose of the forward rotation (``sin -> -sin``) via CANN."""
    meta = saved.metadata
    if not isinstance(meta, _Meta):
        return _eager.backward(grad_output, saved)
    cos_saved, sin_saved = saved.tensors
    if cos_saved.device != grad_output.device or sin_saved.device != grad_output.device:
        raise ValueError("RoPE gradient and saved tables must share a device")
    cos_saved = cos_saved.to(meta.cos_dtype)
    sin_saved = sin_saved.to(meta.sin_dtype)
    head_dim = grad_output.shape[-1]
    cos_r, neg_sin_r = _expand_cos_sin(cos_saved, -sin_saved, grad_output.shape[0])

    if meta.unsqueeze_dim == 1:
        grad_bsnd = grad_output.transpose(1, 2).clone(memory_format=torch.contiguous_format)
    else:
        grad_bsnd = grad_output.clone(memory_format=torch.contiguous_format)

    _ops().inplace_partial_rotary_mul(
        grad_bsnd,
        cos_r,
        neg_sin_r,
        rotary_mode="interleave",
        partial_slice=[meta.nope_dim, head_dim],
    )
    grad_x = grad_bsnd.transpose(1, 2) if meta.unsqueeze_dim == 1 else grad_bsnd
    return grad_x, None, None
