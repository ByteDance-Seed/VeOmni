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

"""Pre-quantized FP8 inference gated MLP (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .....utils.device import IS_CUDA_AVAILABLE
from ....activation import apply_activation, supports
from ...linear.shared.deepinfer import (
    clamped_swiglu,
    get_cat_weight_and_scale,
    has_triton,
    quantized_matmul,
    require_quantized_linear,
    validate_optional_bias,
)
from ...linear.standard.deepinfer import SUPPORTED_DTYPES, _validate_recipe, paired_wrapper
from . import eager as _eager


def wrapper(
    mlp: nn.Module,
    x: Tensor,
    *,
    swiglu_limit: float | None = None,
    dtype: str = "fp8",
    block_size: int | None = None,
    activation: str = "silu",
    clamp_dtype: _eager.ClampDtype = "fp32",
) -> Tensor:
    """Run a pre-quantized FP8 gated MLP with optional activation clamping.

    Fuses gate+up into one FP8 GEMM and fuses clamped SwiGLU + FP8 activation
    quantization into one Triton launch when ``intermediate`` is a multiple of
    128 and ``activation`` is SiLU (with ``clamp_dtype="fp32"`` when clamped).
    Refuses BF16/unquantized projections, wrapped projections, DTensors, and
    autograd inputs.
    """
    op_label = "gated_mlp/standard/deepinfer"
    _validate_recipe(dtype, block_size, op_label)
    if clamp_dtype not in _eager.CLAMP_DTYPES:
        raise ValueError(f"clamp_dtype must be one of {_eager.CLAMP_DTYPES}, got {clamp_dtype!r}.")

    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if gate_proj is None or up_proj is None or down_proj is None:
        raise ValueError(f"{op_label} requires an MLP module with gate_proj, up_proj, and down_proj.")

    gate_w, _ = require_quantized_linear(gate_proj, op_label)
    up_w, _ = require_quantized_linear(up_proj, op_label)
    down_w, down_scale = require_quantized_linear(down_proj, op_label)

    if x.requires_grad or gate_w.requires_grad or up_w.requires_grad or down_w.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only quantized op and does not support autograd.")
    if x.ndim < 2:
        raise ValueError(f"{op_label} requires input with at least 2 dimensions, got shape {tuple(x.shape)}.")
    intermediate, hidden = gate_w.shape
    if up_w.shape != (intermediate, hidden) or down_w.shape != (hidden, intermediate) or x.shape[-1] != hidden:
        raise ValueError(f"{op_label} incompatible gated-MLP weight shapes or hidden dimension.")
    for proj in (gate_proj, up_proj, down_proj):
        if proj.weight.device != x.device or proj.weight_scale.device != x.device:
            raise ValueError(f"{op_label} weights and scales must be on the same device as input.")

    gate_bias = validate_optional_bias(gate_proj, intermediate, x.device, op_label)
    up_bias = validate_optional_bias(up_proj, intermediate, x.device, op_label)
    down_bias = validate_optional_bias(down_proj, hidden, x.device, op_label)

    if x.numel() == 0:
        return x.new_empty(*x.shape[:-1], hidden)

    if (
        intermediate % 128 == 0
        and gate_bias is None
        and up_bias is None
        and activation in ("silu", "swish")
        and (swiglu_limit is None or clamp_dtype == "fp32")
        and IS_CUDA_AVAILABLE
        and has_triton()
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        w_cat, s_cat = get_cat_weight_and_scale(gate_proj, up_proj)
        gate_up = quantized_matmul(x, w_cat, s_cat)
        gated = clamped_swiglu(gate_up, swiglu_limit, activation=activation, fuse_fp8_quant=True)
        out = quantized_matmul(gated, down_w, down_scale)
        return out if down_bias is None else out + down_bias

    gate, up = paired_wrapper(gate_proj, up_proj, x, dtype=dtype, block_size=block_size)
    gate, up = _eager.apply_gate_up_clamp(gate, up, swiglu_limit, clamp_dtype)
    if supports(activation):
        hidden_act = apply_activation(gate, activation) * up
    else:
        act_fn = getattr(mlp, "act_fn", None)
        if act_fn is None:
            raise ValueError(
                f"{op_label} does not recognize activation={activation!r} and {type(mlp).__name__!r} "
                "does not define `act_fn`."
            )
        hidden_act = act_fn(gate) * up
    out = quantized_matmul(hidden_act.to(x.dtype), down_w, down_scale)
    return out if down_bias is None else out + down_bias


__all__ = ["SUPPORTED_DTYPES", "wrapper"]
