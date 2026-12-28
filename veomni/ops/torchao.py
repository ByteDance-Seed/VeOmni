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

"""Shared TorchAO low-precision primitives for the ``linear`` and ``gated_mlp`` rows.

Covers the formats exposed by the ``torchao`` op row:

* **Dynamic FP8** (``torchao_fp8_linear``): drives torchao's functional
  ``matmul_with_hp_or_float8_args`` directly from plain ``nn.Linear`` weights
  without module swapping, supporting ``tensorwise``, ``rowwise``, and
  ``rowwise_with_gw_hp`` scaling in native ``aten::_scaled_mm`` (SM89+) or
  emulated mode.
* **Block-scaled MXFP8** (``torchao_mxfp8_linear``): forward and backward
  GEMMs with E4M3 values and one E8M0 scale per 32 elements, native on
  SM100+ or emulated.
* **FP4 fake quantization** (``torchao_fake_quant``, ``nvfp4_fake_quant``):
  emulated NVFP4 (16-wide groups, E4M3 block scale + FP32 per-tensor scale) and
  MXFP4 (32-wide groups, E8M0 power-of-two block scale) straight-through
  quantizers built on torchao tensor subclasses.

``torchao`` is imported lazily on the first call, so importing ``veomni.ops`` on
a host without the optional ``float8`` extra stays free.
"""

from __future__ import annotations

from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version

import torch
import torch.nn.functional as F
from packaging.version import Version
from torch import Tensor
from torch.distributed.tensor import DTensor

from ..utils import device


__all__ = [
    "DEFAULT_FLOAT8_RECIPE",
    "FLOAT8_RECIPES",
    "FP4_SUPPORTED_DTYPES",
    "MXFP4_BLOCK_SIZE",
    "MXFP8_BLOCK_SIZE",
    "NVFP4_BLOCK_SIZE",
    "TORCHAO_REQUIRED_VERSION",
    "default_emulated",
    "nvfp4_fake_quant",
    "torchao_fake_quant",
    "torchao_fp8_linear",
    "torchao_mxfp8_linear",
    "validate_float8_recipe",
]

#: Supported torchao dynamic float8 scaling recipes.
FLOAT8_RECIPES: tuple[str, ...] = ("tensorwise", "rowwise", "rowwise_with_gw_hp")
DEFAULT_FLOAT8_RECIPE: str = "tensorwise"
TORCHAO_REQUIRED_VERSION: str = "0.18.0"
MXFP8_BLOCK_SIZE = 32

#: Group widths for the two torchao FP4 fake-quantization layouts.
NVFP4_BLOCK_SIZE = 16
MXFP4_BLOCK_SIZE = 32
FP4_SUPPORTED_DTYPES: tuple[str, ...] = ("nvfp4", "mxfp4")
_FP4_BLOCK_SIZES = {"nvfp4": NVFP4_BLOCK_SIZE, "mxfp4": MXFP4_BLOCK_SIZE}


def default_emulated(dtype: str) -> bool:
    """FP8 and MXFP8 default to native GEMMs; NVFP4 and MXFP4 default to emulation."""
    return dtype in FP4_SUPPORTED_DTYPES


def validate_float8_recipe(recipe: str) -> str:
    """Validate and return a torchao float8 scaling recipe name."""
    if not isinstance(recipe, str) or recipe not in FLOAT8_RECIPES:
        raise ValueError(f"float8 recipe must be one of {FLOAT8_RECIPES}, got {recipe!r}.")
    return recipe


def _require_torchao_version() -> None:
    """Verify the pinned torchao extra before loading its low-precision APIs."""
    try:
        installed_version = version("torchao")
    except PackageNotFoundError as exc:
        raise ImportError(
            f"TorchAO-backed low-precision training requires torchao=={TORCHAO_REQUIRED_VERSION}, which is an optional extra: "
            "uv sync --extra gpu --extra float8 --dev"
        ) from exc
    if Version(installed_version).public != TORCHAO_REQUIRED_VERSION:
        raise ImportError(
            f"TorchAO-backed low-precision training requires torchao=={TORCHAO_REQUIRED_VERSION}; found {installed_version}."
        )


_FLOAT8_CONFIG_CACHE: dict[tuple[str, bool], tuple] = {}


@torch._dynamo.assume_constant_result
def _float8_linear_configs(recipe: str, emulated: bool):
    """Build and cache torchao's ``(Float8LinearConfig, LinearMMConfig)`` pair.

    Marked ``assume_constant_result`` so ``torch.compile(fullgraph=True)`` treats
    the immutable config pair as a compile-time constant instead of tracing
    ``importlib.metadata.version`` I/O.
    """
    key = (recipe, emulated)
    cached = _FLOAT8_CONFIG_CACHE.get(key)
    if cached is not None:
        return cached

    _require_torchao_version()

    from torchao.float8.config import Float8LinearConfig
    from torchao.float8.float8_training_tensor import LinearMMConfig, ScaledMMConfig

    # Weight-gradient GEMMs contract over flattened token rows, which may not
    # be divisible by 16 for packed/ragged batches. Native zero padding keeps
    # those batches valid without changing the returned shapes.
    config = replace(
        Float8LinearConfig.from_recipe_name(recipe),
        pad_inner_dim=True,
        emulate=emulated,
    )
    # VeOmni owns the FSDP transport independently of torchao's module conversion.
    assert not config.enable_fsdp_float8_all_gather and config.emulate is emulated
    linear_mm_config = LinearMMConfig(
        # output
        ScaledMMConfig(
            config.emulate,
            config.gemm_config_output.use_fast_accum,
            False,
            config.pad_inner_dim,
        ),
        # grad_input
        ScaledMMConfig(
            config.emulate,
            config.gemm_config_grad_input.use_fast_accum,
            False,
            config.pad_inner_dim,
        ),
        # grad_weight
        ScaledMMConfig(
            config.emulate,
            config.gemm_config_grad_weight.use_fast_accum,
            False,
            config.pad_inner_dim,
        ),
    )
    result = (config, linear_mm_config)
    _FLOAT8_CONFIG_CACHE[key] = result
    return result


_float8_linear_configs.cache_clear = _FLOAT8_CONFIG_CACHE.clear


def _require_fp8_device(target):
    if not device.is_nvidia_cuda_device(target) or device.get_gpu_compute_capability(target) < 89:
        raise RuntimeError(
            "Native float8 linear (dtype='fp8', emulated=False) requires an NVIDIA CUDA SM89 or newer device."
        )


@torch._dynamo.allow_in_graph
class _EmptyFP8LinearFunction(torch.autograd.Function):
    """Linear over a gathered FP8 weight for an input without elements.

    Nothing is multiplied, so the weight is only read for its shape and original
    precision. Dequantizing it would keep a full-precision copy of the whole
    projection in the autograd graph until backward.
    """

    @staticmethod
    def forward(ctx, x, weight, bias):
        """Return the empty ``[*x.shape[:-1], out_features]`` output."""
        ctx.input_shape, ctx.input_dtype = x.shape, x.dtype
        ctx.weight_shape, ctx.weight_dtype = weight.shape, weight.dtype
        ctx.bias_shape, ctx.bias_dtype = (None, None) if bias is None else (bias.shape, bias.dtype)
        # torchao's float8 GEMM returns the activation's original precision, so the empty output takes it too.
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    @staticmethod
    def backward(ctx, grad_output):
        """Return an empty ``grad_input`` and zero ``grad_weight`` and ``grad_bias``."""
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = grad_output.new_empty(ctx.input_shape, dtype=ctx.input_dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.new_zeros(ctx.weight_shape, dtype=ctx.weight_dtype)
        if ctx.needs_input_grad[2]:
            grad_bias = grad_output.new_zeros(ctx.bias_shape, dtype=ctx.bias_dtype)
        return grad_input, grad_weight, grad_bias


def torchao_fp8_linear(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    recipe: str = DEFAULT_FLOAT8_RECIPE,
    emulated: bool = False,
) -> Tensor:
    """Compute ``x @ weight.T + bias`` with torchao dynamic float8 GEMMs.

    Args:
        x: Input activation tensor ``[..., in_features]``.
        weight: Plain 2D linear weight ``[out_features, in_features]`` with both
            dimensions divisible by 16.
        bias: Optional 1D bias ``[out_features]``.
        recipe: Dynamic scaling recipe: ``"tensorwise"``, ``"rowwise"``, or
            ``"rowwise_with_gw_hp"``.
        emulated: When ``False`` (default), dispatch native ``aten::_scaled_mm``
            on NVIDIA CUDA SM89+. When ``True``, run torchao's emulated float8
            math (no SM89+ hardware required).

    Returns:
        Output tensor of shape ``[*x.shape[:-1], out_features]``. An input without
        elements gives an empty output without reading the weight.
    """
    validate_float8_recipe(recipe)
    if type(emulated) is not bool:
        raise ValueError(f"float8 emulated flag must be a bool, got {emulated!r}.")
    if isinstance(x, DTensor) or isinstance(weight, DTensor):
        raise TypeError("torchao float8 linear does not support a DTensor operand; pass the local tensor.")
    if weight.ndim != 2:
        raise ValueError(f"torchao float8 linear expects a 2D weight, got shape {tuple(weight.shape)}.")
    if weight.shape[0] % 16 or weight.shape[1] % 16:
        raise ValueError(
            f"torchao float8 linear requires in_features ({weight.shape[1]}) and "
            f"out_features ({weight.shape[0]}) divisible by 16."
        )
    if not emulated:
        _require_fp8_device(weight.device)

    config, linear_mm_config = _float8_linear_configs(recipe, emulated)
    from ..distributed.fsdp2.low_precision_weight import unwrap_fp32_qat_weight

    weight = unwrap_fp32_qat_weight(weight)
    if x.numel() == 0:
        if x.ndim == 0 or x.shape[-1] != weight.shape[1]:
            raise ValueError(f"Expected {weight.shape[1]} input features, got input shape {tuple(x.shape)}.")
        if bias is not None and bias.shape != (weight.shape[0],):
            raise ValueError(f"Expected bias of shape ({weight.shape[0]},), got {tuple(bias.shape)}.")
        # Nothing runs on this path to reject the mismatch, as the GEMM path below does.
        if weight.device != x.device or (bias is not None and bias.device != x.device):
            raise ValueError("torchao float8 linear operands must be on the same device.")
        # Same autocast precision as the GEMM path below.
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        return _EmptyFP8LinearFunction.apply(x, weight, bias)

    from torchao.float8.float8_linear import matmul_with_hp_or_float8_args

    # Mirror Float8Linear.forward's autocast handling so both operands keep the
    # active autocast precision just like F.linear.
    if torch.is_autocast_enabled(x.device.type):
        autocast_dtype = torch.get_autocast_dtype(x.device.type)
        x = x.to(autocast_dtype)
        weight = weight.to(autocast_dtype)

    output = matmul_with_hp_or_float8_args.apply(
        x,
        weight.t(),
        linear_mm_config,
        config,
    )
    if bias is not None:
        output = output + bias.to(output.dtype)
    return output


_CHECKED_MXFP8_DEVICES: set[torch.device | None] = set()


@torch._dynamo.assume_constant_result
def _require_mxfp8_runtime(native_device: torch.device | None) -> None:
    """Check the pinned API and native execution device outside the compiled graph."""
    if native_device in _CHECKED_MXFP8_DEVICES:
        return
    from .platform import NVIDIA_SM100_PLUS

    _require_torchao_version()
    if native_device is not None and (
        not device.is_nvidia_cuda_device(native_device)
        or device.get_gpu_compute_capability(native_device) < NVIDIA_SM100_PLUS.min_cc
    ):
        raise RuntimeError(f"Native MXFP8 requires an NVIDIA CUDA SM100+ device, got {native_device}.")
    _CHECKED_MXFP8_DEVICES.add(native_device)


def _quantize_mxfp8(tensor: Tensor, emulated: bool) -> Tensor:
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.prototype.mx_formats.mx_tensor import MXTensor
    from torchao.quantization.quantize_.common import KernelPreference

    preference = KernelPreference.EMULATED if emulated else KernelPreference.AUTO
    # RCEIL rounds amax / 448 up to an E8M0 power of two, so the block
    # maximum fits in E4M3FN. This is the cuBLAS MXFP8 scaling recipe.
    quantized = MXTensor.to_mx(
        tensor.contiguous(),
        torch.float8_e4m3fn,
        block_size=MXFP8_BLOCK_SIZE,
        scaling_mode=ScaleCalculationMode.RCEIL,
        kernel_preference=preference,
    )
    # Derive scales from the supplied precision, including FP32 weights. Use
    # BF16 for the logical GEMM output to match the native block-scaled kernel.
    return MXTensor.from_qdata_and_scales(
        quantized.qdata, quantized.scale, torch.bfloat16, block_size=MXFP8_BLOCK_SIZE, kernel_preference=preference
    )


def _mxfp8_wgrad_operand(rows: Tensor, emulated: bool) -> Tensor:
    """Quantize the transpose in whole 32-token blocks, zero-filling the final block."""
    padding = (-rows.shape[0]) % MXFP8_BLOCK_SIZE
    # A symbolic pad width can be zero at runtime. Branching on its value
    # specializes the compiled backward separately for aligned and ragged batches.
    if isinstance(padding, torch.SymInt) or padding:
        rows = F.pad(rows, (0, 0, 0, padding))
    return _quantize_mxfp8(rows.t(), emulated)


def _mxfp8_weight_operand(weight: Tensor, emulated: bool, *, transposed: bool = False) -> Tensor:
    from ..distributed.fsdp2.low_precision_weight import MXFP8GatheredWeight

    if isinstance(weight, MXFP8GatheredWeight):
        return weight.mx(transposed=transposed, emulated=emulated)
    return _quantize_mxfp8(weight.t() if transposed else weight, emulated)


@torch._dynamo.allow_in_graph
class _MXFP8LinearFunction(torch.autograd.Function):
    """Quantize both operands along the reduction axis of each training GEMM."""

    @staticmethod
    def forward(ctx, x, weight, emulated):
        """Multiply rowwise-quantized inputs by rowwise-quantized weights."""
        ctx.input_shape, ctx.input_dtype = x.shape, x.dtype
        ctx.weight_dtype = weight.dtype
        ctx.emulated = emulated
        shape = (*x.shape[:-1], weight.shape[0])
        if x.numel() == 0:
            return x.new_empty(shape, dtype=torch.bfloat16)
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weight if ctx.needs_input_grad[0] else None)
        x_rows = x.reshape(-1, x.shape[-1])
        output = torch.mm(_quantize_mxfp8(x_rows, emulated), _mxfp8_weight_operand(weight, emulated).t())
        return output.reshape(shape)

    @staticmethod
    def backward(ctx, grad_output):
        """Quantize operands along the reduction axis of each requested gradient."""
        grad_input = grad_weight = None
        if grad_output.numel() == 0:
            if ctx.needs_input_grad[0]:
                grad_input = grad_output.new_empty(ctx.input_shape, dtype=ctx.input_dtype)
            if ctx.needs_input_grad[1]:
                grad_weight = grad_output.new_zeros(
                    (grad_output.shape[-1], ctx.input_shape[-1]), dtype=ctx.weight_dtype
                )
            return grad_input, grad_weight, None

        x, weight = ctx.saved_tensors
        grad_rows = grad_output.reshape(-1, grad_output.shape[-1])
        if weight is not None:
            grad_input = torch.mm(
                _quantize_mxfp8(grad_rows, ctx.emulated),
                _mxfp8_weight_operand(weight, ctx.emulated, transposed=True).t(),
            )
            grad_input = grad_input.reshape(ctx.input_shape).to(ctx.input_dtype)
        if x is not None:
            x_rows = x.reshape(-1, x.shape[-1])
            grad_weight = torch.mm(
                _mxfp8_wgrad_operand(grad_rows, ctx.emulated), _mxfp8_wgrad_operand(x_rows, ctx.emulated).t()
            ).to(ctx.weight_dtype)
        return grad_input, grad_weight, None


def torchao_mxfp8_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None, *, emulated: bool = False) -> Tensor:
    """Compute a BF16 dense projection using 32-wide MXFP8 blocks for all three training GEMMs.

    Accepts local FP32 or BF16 inputs and a plain or FSDP2-gathered MXFP8
    weight with positive dimensions divisible by 32. Arbitrary leading token
    dimensions, including empty batches, are supported. Set ``emulated=True`` to run without SM100+.
    """
    if type(emulated) is not bool:
        raise ValueError(f"MXFP8 emulated flag must be a bool, got {emulated!r}.")
    if isinstance(x, DTensor) or isinstance(weight, DTensor) or isinstance(bias, DTensor):
        raise TypeError("torchao MXFP8 linear expects local tensor operands.")
    if weight.ndim != 2 or any(size == 0 or size % MXFP8_BLOCK_SIZE for size in weight.shape):
        raise ValueError(
            f"MXFP8 weight must be 2D with positive dimensions divisible by 32, got {tuple(weight.shape)}."
        )
    if x.ndim == 0 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"Expected {weight.shape[1]} input features, got input shape {tuple(x.shape)}.")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError(f"MXFP8 linear expects bias of shape ({weight.shape[0]},), got {tuple(bias.shape)}.")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("MXFP8 linear operands must be on the same device.")
    if torch.is_autocast_enabled(x.device.type):
        # The MX quantizer accepts BF16 or FP32. Keep the master weight's
        # precision and cast the result to the model dtype after the GEMM.
        x = x.to(torch.bfloat16)
    if x.dtype not in (torch.bfloat16, torch.float32) or weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"MXFP8 linear requires BF16 or FP32 inputs and weights, got {x.dtype} and {weight.dtype}.")
    _require_mxfp8_runtime(None if emulated else x.device)
    from ..distributed.fsdp2.low_precision_weight import unwrap_fp32_qat_weight

    weight = unwrap_fp32_qat_weight(weight)
    output = _MXFP8LinearFunction.apply(x, weight, emulated)
    return output if bias is None else output + bias.to(output.dtype)


def _mxfp8_model_projection(
    x: Tensor, weight: Tensor, bias: Tensor | None = None, *, emulated: bool = False
) -> Tensor:
    """Return the BF16 MXFP8 result in the dtype used by neighboring model projections."""
    output = torchao_mxfp8_linear(x, weight, bias, emulated=emulated)
    output_dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
    return output.to(output_dtype)


def _nvfp4_roundtrip(x: Tensor, block_size: int) -> Tensor:
    """Quantize-dequantize ``x`` in ``1 x block_size`` groups to NVFP4 with two-level scaling."""
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, per_tensor_amax_to_scale

    # `to_nvfp4` expects a 2D or 3D contiguous tensor; flatten leading dimensions
    # into rows and restore the original shape after dequantizing.
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    # Clamp per_tensor_scale away from 0 so an all-zero operand dequantizes to
    # zeros instead of dividing 0.0 / 0.0 inside torchao's nvfp4_quantize.
    per_tensor_scale = per_tensor_amax_to_scale(torch.max(torch.abs(x_2d))).clamp(min=1e-12)
    quantized = NVFP4Tensor.to_nvfp4(
        x_2d,
        block_size=block_size,
        per_tensor_scale=per_tensor_scale,
        is_swizzled_scales=False,
        use_triton_kernel=False,
    )
    return quantized.dequantize(x.dtype).reshape(x.shape)


def _mxfp4_roundtrip(x: Tensor, block_size: int) -> Tensor:
    """Quantize-dequantize ``x`` in ``1 x block_size`` groups to MXFP4 with an E8M0 scale."""
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.prototype.mx_formats.mx_tensor import MXTensor
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    # MXFP4 QAT keeps torchao's OCP-style FLOOR recipe to reproduce the E2M1
    # deployment round trip, including saturation at the top of a block.
    quantized = MXTensor.to_mx(
        x_2d,
        torch.float4_e2m1fn_x2,
        block_size=block_size,
        scaling_mode=ScaleCalculationMode.FLOOR,
        kernel_preference=KernelPreference.EMULATED,
        is_swizzled_scales=False,
    )
    return quantized.dequantize(x.dtype).reshape(x.shape)


def _check_fp4_operand(x: Tensor, dtype: str, block_size: int) -> None:
    """Validate the shared FP4 QAT contract: local operand, supported dtype, whole groups."""
    # A DTensor reports the global shape, so the divisibility check below would
    # validate a shape this rank does not hold, and a per-tensor ``amax`` would
    # silently depend on how the tensor is partitioned. Same contract as the FP8
    # primitives: the caller passes the local tensor.
    if isinstance(x, DTensor):
        raise TypeError(f"{dtype} fake quantization does not support a DTensor operand; pass the local tensor")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{dtype} fake quantization expects a bfloat16 or float32 operand, got {x.dtype}")
    width = _FP4_BLOCK_SIZES[dtype]
    if block_size != width:
        raise ValueError(f"{dtype} fake quantization requires block_size={width}, got {block_size}.")
    if x.shape[-1] % block_size:
        raise ValueError(
            f"{dtype} fake quantization needs the last dimension ({x.shape[-1]}) divisible by block_size "
            f"{block_size}; the deployment kernels index one scale per group and cannot pad a partial one."
        )


class _TorchaoFp4FakeQuant(torch.autograd.Function):
    """Straight-through TorchAO FP4 fake quantization (supports ``FP32QatWeight``)."""

    @staticmethod
    def forward(ctx, x: Tensor, dtype: str, width: int) -> Tensor:
        """Quantize-dequantize ``x`` (reading raw FP32 when wrapped in ``FP32QatWeight``)."""
        from ..distributed.fsdp2.low_precision_weight import FP32QatWeight

        ctx.out_dtype = x.dtype
        src = x.fp32_data if isinstance(x, FP32QatWeight) else x.detach()
        rounded = _nvfp4_roundtrip(src, width) if dtype == "nvfp4" else _mxfp4_roundtrip(src, width)
        return rounded if rounded.dtype == ctx.out_dtype else rounded.to(ctx.out_dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None]:
        """Pass the output gradient straight through in the operand's facing dtype."""
        grad = grad_output if grad_output.dtype == ctx.out_dtype else grad_output.to(ctx.out_dtype)
        return grad, None, None


def torchao_fake_quant(dtype: str):
    """Return ``(x, block_size=None) -> x`` fake-quantizing to ``dtype`` (``nvfp4`` or ``mxfp4``)."""
    if dtype not in _FP4_BLOCK_SIZES:
        raise ValueError(
            f"torchao fake quantization does not support dtype={dtype!r}; it supports {FP4_SUPPORTED_DTYPES}"
        )

    def quantize(x: Tensor, block_size: int | None = None) -> Tensor:
        width = _FP4_BLOCK_SIZES[dtype] if block_size is None else block_size
        if isinstance(x, DTensor):
            _check_fp4_operand(x, dtype, width)
        if x.numel() == 0:
            return x
        _check_fp4_operand(x, dtype, width)
        return _TorchaoFp4FakeQuant.apply(x, dtype, width)

    return quantize


def nvfp4_fake_quant(x: Tensor, block_size: int = NVFP4_BLOCK_SIZE) -> Tensor:
    """Fake-quantize ``x`` in NVFP4, differentiably into ``x`` via straight-through estimation."""
    return torchao_fake_quant("nvfp4")(x, block_size)


def torchao_all_gather_spec(owner: torch.nn.Module, path: str, attr: str, op, *, get_child_names):
    """Declare FSDP2 low-precision parameter all-gather for a bound torchao op handle.

    * ``mxfp8`` and ``tensorwise`` ``fp8`` quantize FP32 shards before all-gather.
    * ``nvfp4``, ``mxfp4``, and ``rowwise`` / ``rowwise_with_gw_hp`` ``fp8``
      transport raw FP32 weights (``qat_fp32``) so quantizers read untruncated
      FP32 master weights without BF16 intermediate rounding.
    """
    dtype = op.kwargs.get("dtype", "nvfp4")
    recipe = op.kwargs.get("recipe")
    if dtype == "fp8" and recipe is not None:
        validate_float8_recipe(recipe)
    resolved_recipe = DEFAULT_FLOAT8_RECIPE if recipe is None else recipe
    tensorwise = dtype == "fp8" and resolved_recipe == "tensorwise"
    fp32_passthrough = dtype in FP4_SUPPORTED_DTYPES or (
        dtype == "fp8" and resolved_recipe in ("rowwise", "rowwise_with_gw_hp")
    )
    if dtype != "mxfp8" and not tensorwise and not fp32_passthrough:
        return None

    from functools import partial

    from ..distributed.fsdp2.low_precision_all_gather import (
        build_mxfp8_dense_hook,
        build_qat_fp32_hook,
        build_tensorwise_fp8_dense_hook,
    )
    from .registry import AllGatherSpec

    label = "Tensorwise FP8" if tensorwise else ("TorchAO FP32" if fp32_passthrough else "MXFP8")

    def collect_targets():
        targets = []
        for name in get_child_names(path, attr):
            child_path = f"{path}.{name}" if path else name
            fqn = f"{child_path}.weight"
            layer = getattr(owner, name, None)
            if layer is None:
                raise ValueError(f"{label} all-gather could not find child projection module at '{child_path}'.")
            if type(layer) is not torch.nn.Linear:
                raise ValueError(
                    f"{label} all-gather requires a plain nn.Linear at {fqn}, got {type(layer).__name__}."
                )
            targets.append((fqn, layer.weight))
        return tuple(targets)

    if fp32_passthrough:
        return AllGatherSpec(
            dtype="qat_fp32",
            collect_targets=collect_targets,
            build_hook=build_qat_fp32_hook,
            key=("qat_linear", "qat_fp32"),
            reject_unselected_aliases=True,
        )

    builder = build_tensorwise_fp8_dense_hook if tensorwise else build_mxfp8_dense_hook
    emulated = op.kwargs.get("emulated")
    if emulated is None:
        emulated = False
    elif type(emulated) is not bool:
        raise ValueError(f"{label} emulated must be a bool or None: {path}.")

    return AllGatherSpec(
        dtype=dtype,
        collect_targets=collect_targets,
        build_hook=partial(builder, emulated=emulated),
        key=(builder, emulated),
        reject_unselected_aliases=True,
    )
