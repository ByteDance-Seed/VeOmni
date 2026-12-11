# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd.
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


"""Resolve VeOmni precision selections and run projections with torchao-ascend."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache, partial

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor


class _WeightOnly(Enum):
    """Weight-only QAT fake-quantization formats supported by torchao-ascend."""

    MXFP4 = "mxfp4"
    MXFP8 = "mxfp8"


# An omitted MX gradient uses the activation format. Weight-only QAT has no quantized gradient.
_PRECISIONS: dict[tuple[str, str, str | None], str | _WeightOnly] = {
    ("mxfp8", "mxfp8", "mxfp8"): "E4M3",
    ("mxfp8", "mxfp8", "mxfp8_e5m2"): "HYBRID",
    ("hifp8", "hifp8", "hifp8"): "HIF8",
    ("mxfp4", "mxfp8", "mxfp8"): "W4A8",
    ("mxfp4", "bf16", None): _WeightOnly.MXFP4,
    ("mxfp8", "bf16", None): _WeightOnly.MXFP8,
}


def linear_projection(weight_dtype: str | None, act_dtype: str | None, grad_dtype: str | None, block_size: int):
    """Bind a dense projection to a validated torchao_ascend precision selection."""
    return partial(_linear, precision=_resolve_precision(weight_dtype, act_dtype, grad_dtype, block_size))


def grouped_projection(weight_dtype: str | None, act_dtype: str | None, grad_dtype: str | None, block_size: int):
    """Bind a grouped projection taking [E,K,N] weights and cumulative expert ends."""
    return partial(_group_gemm, precision=_resolve_precision(weight_dtype, act_dtype, grad_dtype, block_size))


def _load_backend():
    """Import ``torchao_ascend`` so its NPU patches and feature namespaces mount."""
    import torchao_ascend

    return torchao_ascend


def _load_mx_mm():
    """Load the NPU-patched ``mx_mm`` and its option enums after ``torchao_ascend``."""
    _load_backend()
    from torchao.prototype.moe_training.mxfp8_linear import mx_mm
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference

    return mx_mm, KernelPreference, ScaleCalculationMode


def _resolve_precision(
    weight_dtype: str | None, act_dtype: str | None, grad_dtype: str | None, block_size: int
) -> str | _WeightOnly:
    if not weight_dtype or not act_dtype:
        raise ValueError("torchao_ascend requires both weight_dtype and act_dtype.")
    if block_size != 32:
        raise ValueError("torchao_ascend requires block_size=32.")
    pair = (weight_dtype, act_dtype)
    if "hifp4" in pair or pair == ("mxfp4", "mxfp4"):
        raise NotImplementedError(f"torchao_ascend does not implement the operand pair {pair}.")
    grad = act_dtype if grad_dtype is None and act_dtype != "bf16" else grad_dtype
    try:
        return _PRECISIONS[weight_dtype, act_dtype, grad]
    except KeyError:
        raise ValueError(
            f"Unsupported torchao_ascend precision: {weight_dtype=}, {act_dtype=}, {grad_dtype=}."
        ) from None


@lru_cache(None)
def _check_device(device: torch.device) -> None:
    if device.type != "npu":
        raise RuntimeError("torchao_ascend requires an Ascend 950 NPU.")
    name = torch.get_device_module(device).get_device_name(device)
    if "Ascend910_95" not in name and "Ascend950" not in name:
        raise RuntimeError(f"torchao_ascend requires an Ascend 950 NPU, found {name!r}.")


def _bf16(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(t, DTensor):
        raise ValueError("torchao_ascend requires local tensors after FSDP unsharding.")
    if t.device != device:
        raise ValueError("torchao_ascend operands must be on the same device.")
    if t.dtype == torch.bfloat16:
        return t
    if (
        t.dtype == torch.float32
        and torch.is_autocast_enabled("npu")
        and torch.get_autocast_dtype("npu") == torch.bfloat16
    ):
        return t.to(torch.bfloat16)
    raise ValueError(f"torchao_ascend expects BF16 operands or FP32 under BF16 NPU autocast, got {t.dtype}.")


def _check_projection(x: torch.Tensor, weight: torch.Tensor, grouped: bool) -> None:
    if isinstance(x, DTensor) or isinstance(weight, DTensor):
        raise ValueError("torchao_ascend requires local tensors after FSDP unsharding.")
    _check_device(x.device)
    rank = 3 if grouped else 2
    if weight.ndim != rank or x.ndim < 1 or (grouped and x.ndim != 2):
        raise ValueError(f"Invalid torchao_ascend projection shapes: {tuple(x.shape)}, {tuple(weight.shape)}.")
    k = weight.shape[-2] if grouped else weight.shape[-1]
    if x.shape[-1] != k or any(d == 0 or d % 32 for d in weight.shape[-2:]):
        raise ValueError(
            "torchao_ascend requires matching input width and positive projection dimensions divisible by 32."
        )


@lru_cache(None)
def _mx_config(quant_format: str):
    torchao_ascend = _load_backend()
    return torchao_ascend.mxfp8.MXFP8LinearConfig(
        quant_format=quant_format,
        enable_fsdp_low_precision_all_gather=False,
    )


@lru_cache(None)
def _w4_config(grouped: bool):
    torchao_ascend = _load_backend()

    # The functional API also accepts short-lived FSDP unshards, autocast
    # copies and concatenated expert weights. A storage address can be reused
    # for another parameter before the next optimizer step.
    if grouped:
        return torchao_ascend.w4a16.W4A16GMMConfig(weight_layout="in_first")
    return torchao_ascend.w4a16.W4A16LinearConfig()


def _w8_weight(weight: torch.Tensor) -> torch.Tensor:
    torchao_ascend = _load_backend()
    return torchao_ascend.mxfp8_qat.MXFP8FakeQuantization.apply(weight, 32)


def _linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    precision: str | _WeightOnly,
) -> torch.Tensor:
    """Apply a JIT-quantized or weight-only QAT projection with a local [N,K] weight."""
    _check_projection(x, weight, grouped=False)
    x, weight = _bf16(x, x.device), _bf16(weight, x.device)
    if bias is not None:
        bias = _bf16(bias, x.device)
        if bias.shape != (weight.shape[0],):
            raise ValueError("torchao_ascend linear bias must match the output width.")
    if x.numel() == 0:
        return F.linear(x, weight, bias)
    if precision == "HIF8":
        return _load_backend().hifloat8.hifloat8_linear(x, weight, bias)
    if precision is _WeightOnly.MXFP8:
        return F.linear(x, _w8_weight(weight), bias)
    if precision is _WeightOnly.MXFP4:
        torchao_ascend = _load_backend()
        output = torchao_ascend.w4a16.mx_quant_linear(x, weight, _w4_config(False), torch.is_grad_enabled())
    else:
        config = _mx_config(precision)
        mx_mm, kernel_preference, scale_calculation_mode = _load_mx_mm()
        output = mx_mm.apply(
            x,
            weight,
            config.get_key_dtype("inputs"),
            config.get_key_dtype("weight"),
            config.get_key_dtype("grads"),
            config.block_size,
            kernel_preference.AUTO,
            None,
            None,
            scale_calculation_mode.FLOOR,
            False,
            None,
            "jit_quant",
        )
    return output if bias is None else output + bias


def _group_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    *,
    precision: str | _WeightOnly,
) -> torch.Tensor:
    """Project grouped rows with [E,K,N] weights and cumulative int64 expert ends."""
    _check_projection(x, weight, grouped=True)
    if (
        isinstance(group_list, DTensor)
        or group_list.shape != (weight.shape[0],)
        or group_list.dtype != torch.int64
        or group_list.device != x.device
    ):
        raise ValueError(
            "torchao_ascend group_list must be a local int64 cumulative count per expert on the input device."
        )
    x, weight = _bf16(x, x.device), _bf16(weight, x.device)
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[-1])) + x.sum() + weight[:0].sum()
    torchao_ascend = _load_backend()

    if isinstance(precision, _WeightOnly):
        counts = torch.diff(group_list, prepend=group_list.new_zeros(1))
        if precision is _WeightOnly.MXFP4:
            return torchao_ascend.w4a16.mx_quant_group_gemm(
                x,
                weight,
                tokens_per_expert=counts,
                config=_w4_config(True),
                grad_enabled=torch.is_grad_enabled(),
                weight_layout="in_first",
            )
        quantized_weight = _w8_weight(weight.transpose(1, 2).contiguous())
        return torchao_ascend.mxfp8_qat.w8a16_grouped_matmul(x, quantized_weight, counts)

    if precision == "HIF8":
        return torchao_ascend.hifloat8.hifloat8_gmm(x, weight.contiguous(), group_list)

    return torchao_ascend.mxfp8.mx_quant_group_gemm(
        x,
        weight.contiguous(),
        group_list,
        _mx_config(precision),
        # Upstream's forward-only branch skips the FP4 weight conversion on W4A8.
        grad_enabled=torch.is_grad_enabled() or precision == "W4A8",
        group_list_type=0,
    )
