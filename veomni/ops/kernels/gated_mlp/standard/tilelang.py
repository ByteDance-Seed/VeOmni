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

"""standard SwiGLU MLP TileKernels adapter (Ascend NPU)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from . import eager as _eager


class _TileKernelsClampedSwiGLUFn(torch.autograd.Function):
    """Autograd bridge around ``tile_kernels.quant.swiglu_{forward,backward}``."""

    @staticmethod
    def forward(ctx, gate_up: Tensor, swiglu_limit: float | None) -> Tensor:
        """Apply clamped SwiGLU activation via ``tile_kernels.quant.swiglu_forward``."""
        from tile_kernels.quant import swiglu_forward

        orig_lead = gate_up.shape[:-1]
        hidden = gate_up.shape[-1] // 2
        fmt = "bf16" if gate_up.dtype == torch.bfloat16 else "fp32"
        gu_2d = gate_up.reshape(-1, hidden * 2).contiguous()
        out_2d = swiglu_forward(gu_2d, fmt=fmt, clamp_value=swiglu_limit)
        ctx.save_for_backward(gu_2d)
        ctx.orig_lead = orig_lead
        ctx.hidden = hidden
        ctx.fmt = fmt
        ctx.swiglu_limit = swiglu_limit
        return out_2d.reshape(*orig_lead, hidden)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        """Backpropagate through clamped SwiGLU via ``tile_kernels.quant.swiglu_backward``."""
        from tile_kernels.quant import swiglu_backward

        (gu_2d,) = ctx.saved_tensors
        go_2d = grad_out.reshape(-1, ctx.hidden).to(gu_2d.dtype).contiguous()
        (grad_gu_2d,) = swiglu_backward(
            gu_2d,
            go_2d,
            fmt=ctx.fmt,
            clamp_value=ctx.swiglu_limit,
        )
        return grad_gu_2d.reshape(*ctx.orig_lead, ctx.hidden * 2), None


def wrapper(
    mlp: nn.Module,
    x: Tensor,
    *,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    clamp_dtype: _eager.ClampDtype = "fp32",
) -> Tensor:
    """Run standard SwiGLU MLP using ``tile_kernels.quant.swiglu`` for clamped SiLU-mul.

    Preserves projection module calls (``gate_proj``, ``up_proj``, ``down_proj``)
    so LoRA wrappers, FSDP2 module hooks, and activation offloading work unchanged.
    """
    if clamp_dtype not in _eager.CLAMP_DTYPES:
        raise ValueError(f"clamp_dtype must be one of {_eager.CLAMP_DTYPES}, got {clamp_dtype!r}.")
    # ``tile_kernels.quant.swiglu_forward`` clamps in FP32; when the caller requests
    # projection-dtype clamping on a non-FP32 input, delegate to eager.
    clamp_width_mismatch = swiglu_limit is not None and clamp_dtype != "fp32" and x.dtype != torch.float32
    if (
        activation not in ("silu", "swish")
        or x.device.type != "npu"
        or x.dtype not in (torch.bfloat16, torch.float32)
        or x.numel() == 0
        or clamp_width_mismatch
    ):
        return _eager.wrapper(mlp, x, swiglu_limit=swiglu_limit, activation=activation, clamp_dtype=clamp_dtype)

    gate = mlp.gate_proj(x)
    up = mlp.up_proj(x)
    hidden_dim = gate.shape[-1]
    if hidden_dim % 128 != 0 or gate.dtype != up.dtype or gate.dtype not in (torch.bfloat16, torch.float32):
        gate_c, up_c = _eager.apply_gate_up_clamp(gate, up, swiglu_limit, clamp_dtype)
        hidden = torch.nn.functional.silu(gate_c) * up_c
        if hidden.dtype != x.dtype:
            hidden = hidden.to(dtype=x.dtype)
        return mlp.down_proj(hidden)

    gate_up = torch.cat([gate, up], dim=-1)
    hidden = _TileKernelsClampedSwiGLUFn.apply(gate_up, swiglu_limit)
    if hidden.dtype != x.dtype:
        hidden = hidden.to(dtype=x.dtype)
    return mlp.down_proj(hidden)
