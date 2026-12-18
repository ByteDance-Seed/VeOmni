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

"""Pre-quantized FP8 inference dense linear (``deepinfer``)."""

from __future__ import annotations

from torch import Tensor, nn

from ..shared.deepinfer import (
    QUANT_BLOCK_SIZE,
    act_quant_ue8m0,
    get_cat_weight_and_scale,
    quantized_matmul,
    quantized_matmul_from_quantized_act,
    require_quantized_linear,
    validate_optional_bias,
)


#: Formats supported by ``linear/standard/deepinfer``.
SUPPORTED_DTYPES = ("fp8",)


def _validate_recipe(dtype: str, block_size: int | None, op_label: str) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"{op_label} supports dtype={SUPPORTED_DTYPES} only, got {dtype!r}.")
    if block_size is not None and block_size != QUANT_BLOCK_SIZE:
        raise ValueError(
            f"{op_label} supports only block_size={QUANT_BLOCK_SIZE}, got {block_size}. "
            "The 32-wide UE8M0 block width is fixed by the pre-quantized weight scales."
        )


def wrapper(
    linear: nn.Module,
    x: Tensor,
    *,
    dtype: str = "fp8",
    block_size: int | None = None,
) -> Tensor:
    """Run a pre-quantized FP8 dense projection with dynamic 32-wide FP8 activation quantization.

    Validates that ``linear`` owns a 2D ``float8_e4m3fn`` weight and matching
    ``float8_e8m0fnu`` ``weight_scale``; refuses BF16/unquantized projections,
    wrapped projections, DTensors, and autograd inputs.
    """
    op_label = "linear/standard/deepinfer"
    _validate_recipe(dtype, block_size, op_label)
    weight, scale = require_quantized_linear(linear, op_label)
    if x.requires_grad or weight.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only quantized op and does not support autograd.")
    if x.ndim < 2:
        raise ValueError(f"{op_label} requires input with at least 2 dimensions, got shape {tuple(x.shape)}.")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f"{op_label} input width {x.shape[-1]} does not match weight in_features {weight.shape[1]}.")
    if weight.device != x.device or scale.device != x.device:
        raise ValueError(f"{op_label} weight and weight_scale must be on the same device as input.")
    bias = validate_optional_bias(linear, weight.shape[0], x.device, op_label)

    out = quantized_matmul(x, weight, scale)
    return out if bias is None else out + bias


def paired_wrapper(
    linear_a: nn.Module,
    linear_b: nn.Module,
    x: Tensor,
    *,
    dtype: str = "fp8",
    block_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Run two pre-quantized FP8 projections sharing input ``x``, fusing activation quantization and GEMM."""
    op_label = "linear/standard/deepinfer"
    _validate_recipe(dtype, block_size, op_label)
    w_a, s_a = require_quantized_linear(linear_a, op_label)
    w_b, s_b = require_quantized_linear(linear_b, op_label)
    if x.requires_grad or w_a.requires_grad or w_b.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only quantized op and does not support autograd.")
    if x.ndim < 2:
        raise ValueError(f"{op_label} requires input with at least 2 dimensions, got shape {tuple(x.shape)}.")
    if x.shape[-1] != w_a.shape[1] or x.shape[-1] != w_b.shape[1]:
        raise ValueError(
            f"{op_label} input width {x.shape[-1]} does not match paired weights "
            f"in_features ({w_a.shape[1]}, {w_b.shape[1]})."
        )
    if w_a.device != x.device or s_a.device != x.device or w_b.device != x.device or s_b.device != x.device:
        raise ValueError(f"{op_label} paired weights and scales must be on the same device as input.")

    out_a = w_a.shape[0]
    out_b = w_b.shape[0]
    bias_a = validate_optional_bias(linear_a, out_a, x.device, op_label)
    bias_b = validate_optional_bias(linear_b, out_b, x.device, op_label)
    in_shape = x.shape
    n_rows = x.numel() // in_shape[-1]
    if n_rows == 0:
        return (
            x.new_empty(*in_shape[:-1], out_a),
            x.new_empty(*in_shape[:-1], out_b),
        )

    cached_q = getattr(x, "_fp8_quant_cache", None)
    if cached_q is not None and cached_q[0].shape[0] == n_rows:
        q_x, s_x = cached_q
    else:
        rows = x.reshape(-1, in_shape[-1]).contiguous()
        q_x, s_x = act_quant_ue8m0(rows)

    if out_a % 128 == 0 and bias_a is None and bias_b is None:
        w_cat, s_cat = get_cat_weight_and_scale(linear_a, linear_b)
        out_cat = quantized_matmul_from_quantized_act(q_x, s_x, w_cat, s_cat, x.dtype)
        res_a, res_b = out_cat.split([out_a, out_b], dim=-1)
        return res_a.view(*in_shape[:-1], out_a), res_b.view(*in_shape[:-1], out_b)

    res_a = quantized_matmul_from_quantized_act(q_x, s_x, w_a, s_a, x.dtype).view(*in_shape[:-1], out_a)
    res_b = quantized_matmul_from_quantized_act(q_x, s_x, w_b, s_b, x.dtype).view(*in_shape[:-1], out_b)
    if bias_a is not None:
        res_a = res_a + bias_a
    if bias_b is not None:
        res_b = res_b + bias_b
    return res_a, res_b
