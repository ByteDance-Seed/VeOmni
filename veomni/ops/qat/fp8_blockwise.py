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

"""Block-wise FP8 fake quantization for quantization-aware training.

QAT needs the forward pass to see exactly the values an FP8 inference kernel
would compute while the backward pass keeps updating BF16 master weights. Both
halves come from reusing the DeepSeek-V4 TileLang quantizers for the
quantize-dequantize round trip and wrapping them in a straight-through
estimator, which keeps training bit-aligned with inference by construction
instead of by a second, drifting reimplementation of the same numerics.
AMD GPUs use a Triton port held to the same reference.

The backward pass is the usual straight-through approximation: a
quantize-dequantize round trip is a step function whose true derivative is zero
almost everywhere, so the gradient is passed through unchanged. Under BF16
inputs (divisor ``448.0``), ``ue8m0`` rounds every scale up so no element
saturates; under direct FP32 + ``ue8m0`` weight quantization (anti-cliff
divisor ``464.0``), elements in ``(448 * 2^k, 464 * 2^k]`` clamp to ``448 * 2^k``
(matching Even/RTNE scale rounding, where doubling the scale would still round
the block peak back to ``448 * 2^k``) while STE passes gradients straight through.

Activation quantizing paths require BF16 operands; weight quantizing paths
accept BF16 or FP32 operands (on NVIDIA SM90+ CUDA and AMD gfx942/gfx950; BF16
on Ascend NPU) so QAT can quantize directly from FP32 master weights without a
BF16 intermediate rounding step.
"""

import torch
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

from ._hardware import fp8_quantizer_backend
from .scale import FP8_MAX, FP8_SHIFTED_SCALE_DIVISOR, resolve_fp8_scale_divisor


# DeepSeek-V4 rounds every scale up to a power of two so that it survives
# storage as a bare E8M0 exponent. Every published V4 checkpoint ships pow2
# scales, and `checkpoint_tensor_converter` exports them the same way, so QAT
# defaults to the same format rather than to the kernels' unrounded scales.
DEFAULT_SCALE_FMT = "ue8m0"

__all__ = [
    "DEFAULT_SCALE_FMT",
    "FP8_SHIFTED_SCALE_DIVISOR",
    "fp8_fake_quant_act",
    "fp8_fake_quant_act_prefix",
    "fp8_fake_quant_stacked_weight",
    "fp8_fake_quant_weight",
]


def _act_quant_impl(x, block_size, scale_fmt, scale_dtype=torch.float32, *, dequant, backend=None):
    if (backend or fp8_quantizer_backend(x.device)) == "triton":
        from .triton_quant import act_quant as quantize
    else:
        from .quant import act_quant as quantize
    return quantize(x, block_size, scale_fmt, scale_dtype, dequant)


def _weight_quant_impl(
    weight,
    block_size,
    scale_fmt,
    scale_dtype=torch.float32,
    *,
    dequant,
    backend=None,
    scale_divisor=None,
):
    if (backend or fp8_quantizer_backend(weight.device)) == "triton":
        from .triton_quant import fp8_weight_quant as quantize
    else:
        from .quant import fp8_weight_quant as quantize
    return quantize(weight, block_size, scale_fmt, scale_dtype, dequant, scale_divisor=scale_divisor)


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    dequant: bool = False,
):
    """Quantize an activation with the backend selected for its device."""
    x = _local_activation_operand(x)
    _validate_block_size(block_size)
    if x.dim() == 0 or x.shape[-1] == 0:
        raise ValueError(f"activation must have a nonzero last dimension, got shape {tuple(x.shape)}")
    if x.shape[-1] % block_size:
        raise ValueError(f"activation of {x.shape[-1]} channels is not divisible by block_size {block_size}")
    backend = _check_operand(x, scale_fmt, "activation")
    return _act_quant_impl(x, block_size, scale_fmt, scale_dtype, dequant=dequant, backend=backend)


def fp8_weight_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    dequant: bool = False,
    scale_divisor: float | None = None,
):
    """Quantize a 2D weight with the backend selected for its device."""
    x = _local_weight_operand(x)
    if x.dim() != 2:
        raise ValueError(f"FP8 weight quantization expects a 2D weight, got shape {tuple(x.shape)}")
    _validate_block_size(block_size)
    rows, cols = x.shape
    if rows % block_size or cols % block_size:
        raise ValueError(f"weight shape {(rows, cols)} is not divisible by block_size {block_size}")
    backend = _check_operand(x, scale_fmt, "weight", allow_fp32=True)
    div = resolve_fp8_scale_divisor(x.dtype, scale_fmt, scale_divisor)
    kwargs = {"dequant": dequant, "backend": backend}
    if x.dtype != torch.bfloat16 or div != FP8_MAX:
        kwargs["scale_divisor"] = div
    return _weight_quant_impl(x, block_size, scale_fmt, scale_dtype, **kwargs)


def _local_activation_operand(x: torch.Tensor) -> torch.Tensor:
    if isinstance(x, DTensor):
        last_dim = x.ndim - 1
        if any(
            isinstance(placement, Partial) or (isinstance(placement, Shard) and placement.dim % x.ndim == last_dim)
            for placement in x.placements
        ):
            raise ValueError(
                "FP8 activation quantization requires the last dimension to be locally complete; "
                "Partial or last-dimension-sharded DTensors are unsupported."
            )
        return x.to_local()
    return x


def _local_weight_operand(weight: torch.Tensor) -> torch.Tensor:
    if isinstance(weight, DTensor):
        if any(not isinstance(placement, Replicate) for placement in weight.placements):
            raise ValueError(
                "FP8 weight quantization cannot consume a sharded DTensor; local quantization would bypass "
                "the owning module's FSDP unshard hook. Pass an unsharded weight or remove that projection "
                "from basic_modules."
            )
        return weight.to_local()
    return weight


def _check_operand(tensor: torch.Tensor, scale_fmt: str | None, what: str, *, allow_fp32: bool = False) -> str:
    """Validate a rank-local tensor and return its quantizer backend."""
    allowed = (torch.bfloat16, torch.float32) if allow_fp32 else (torch.bfloat16,)
    if tensor.dtype not in allowed:
        expected = "bfloat16 or float32" if allow_fp32 else "bfloat16"
        raise TypeError(f"FP8 fake quantization expects a {expected} {what}, got {tensor.dtype}")
    if scale_fmt not in (None, "ue8m0"):
        raise ValueError(f"scale_fmt must be None or 'ue8m0', got {scale_fmt!r}")
    return fp8_quantizer_backend(tensor.device)


def _validate_block_size(block_size: int) -> None:
    if block_size <= 0 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a positive power of two, got {block_size}")


class _Fp8FakeQuantAct(torch.autograd.Function):
    """Straight-through FP8 activation fake quantization."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int, scale_fmt: str | None, backend: str) -> torch.Tensor:
        """Return the activation quantize-dequantize round trip."""
        return _act_quant_impl(x.detach(), block_size, scale_fmt, dequant=True, backend=backend)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        """Pass the output gradient straight through to the activation."""
        return grad_output, None, None, None


class _Fp8FakeQuantWeight(torch.autograd.Function):
    """Straight-through FP8 weight fake quantization."""

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        block_size: int,
        scale_fmt: str | None,
        backend: str,
        scale_divisor: float,
    ) -> torch.Tensor:
        """Return the weight quantize-dequantize round trip as BF16."""
        from ...distributed.fsdp2.low_precision_weight import FP32QatWeight

        ctx.weight_dtype = weight.dtype
        src = weight.fp32_data if isinstance(weight, FP32QatWeight) else weight.detach()
        kwargs = {"dequant": True, "backend": backend}
        if src.dtype != torch.bfloat16 or scale_divisor != FP8_MAX:
            kwargs["scale_divisor"] = scale_divisor
        return _weight_quant_impl(src, block_size, scale_fmt, **kwargs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        """Pass the output gradient straight through to the master weight."""
        grad = grad_output if grad_output.dtype == ctx.weight_dtype else grad_output.to(ctx.weight_dtype)
        return grad, None, None, None, None


class _Fp8FakeQuantStackedWeight(torch.autograd.Function):
    """Straight-through 3D stacked FP8 weight fake quantization for ``FP32QatWeight``."""

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        block_size: int,
        scale_fmt: str | None,
        backend: str,
        scale_divisor: float,
    ) -> torch.Tensor:
        """Return the stacked 3D weight quantize-dequantize round trip as BF16."""
        ctx.weight_dtype = weight.dtype
        experts, rows, cols = weight.shape
        src = weight.fp32_data.reshape(experts * rows, cols)
        kwargs = {"dequant": True, "backend": backend}
        if src.dtype != torch.bfloat16 or scale_divisor != FP8_MAX:
            kwargs["scale_divisor"] = scale_divisor
        return _weight_quant_impl(src, block_size, scale_fmt, **kwargs).view(experts, rows, cols)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        """Pass the output gradient straight through to the master weight."""
        grad = grad_output if grad_output.dtype == ctx.weight_dtype else grad_output.to(ctx.weight_dtype)
        return grad, None, None, None, None


def fp8_fake_quant_act(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
) -> torch.Tensor:
    """Quantize-dequantize an activation over ``1 x block_size`` blocks.

    Blocks run along the last dimension, one scale per block per row, matching
    how the inference GEMMs consume their activation operand.

    Args:
        x: BF16 activation whose last dimension is divisible by ``block_size``.
        block_size: Number of channels sharing a scale. DeepSeek-V4 uses 128 for
            GEMM operands and 64 for the NoPE half of the attention KV entry.
        scale_fmt: ``"ue8m0"`` rounds each scale up to a power of two; ``None``
            keeps the unrounded ``amax / 448`` scale.

    Returns:
        A BF16 tensor holding the dequantized values, differentiable into ``x``
        through a straight-through estimator.
    """
    x = _local_activation_operand(x)
    _validate_block_size(block_size)
    if x.dim() == 0 or x.shape[-1] == 0:
        raise ValueError(f"activation must have a nonzero last dimension, got shape {tuple(x.shape)}")
    if x.shape[-1] % block_size:
        raise ValueError(f"activation of {x.shape[-1]} channels is not divisible by block_size {block_size}")
    backend = _check_operand(x, scale_fmt, "activation")
    return _Fp8FakeQuantAct.apply(x, block_size, scale_fmt, backend)


def fp8_fake_quant_act_prefix(
    x: torch.Tensor,
    quant_features: int,
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
) -> torch.Tensor:
    """Fake-quantize only the leading ``quant_features`` channels of ``x``.

    DeepSeek-V4 stores the NoPE half of an attention KV entry in FP8 and leaves
    the trailing RoPE channels in BF16, so the quantizer has to stop at the
    split rather than run over the whole head.

    Args:
        x: BF16 activation.
        quant_features: Size of the leading slice to quantize; must be a
            multiple of ``block_size``. Passing the full last dimension is
            allowed and degenerates to :func:`fp8_fake_quant_act`.
        block_size: Number of channels sharing a scale.
        scale_fmt: See :func:`fp8_fake_quant_act`.

    Returns:
        A BF16 tensor of the same shape as ``x``, quantized below
        ``quant_features`` and untouched above it.
    """
    x = _local_activation_operand(x)
    _validate_block_size(block_size)
    if x.dim() == 0:
        raise ValueError("activation must have at least one dimension")
    features = x.shape[-1]
    if not 0 < quant_features <= features:
        raise ValueError(f"quant_features must fall in (0, {features}], got {quant_features}")
    if quant_features % block_size:
        raise ValueError(f"quant_features {quant_features} is not divisible by block_size {block_size}")
    backend = _check_operand(x, scale_fmt, "activation")
    if quant_features == features:
        return _Fp8FakeQuantAct.apply(x, block_size, scale_fmt, backend)
    quantized = _Fp8FakeQuantAct.apply(x[..., :quant_features], block_size, scale_fmt, backend)
    return torch.cat([quantized, x[..., quant_features:]], dim=-1)


def fp8_fake_quant_weight(
    weight: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
    *,
    scale_divisor: float | None = None,
) -> torch.Tensor:
    """Quantize-dequantize a 2D weight over square ``block_size x block_size`` tiles.

    Args:
        weight: BF16 or FP32 weight whose both dimensions are divisible by
            ``block_size``.
        block_size: Side length of the quantization tile.
        scale_fmt: See :func:`fp8_fake_quant_act`.
        scale_divisor: Optional scale divisor. Defaults to ``464.0`` for direct
            FP32 + UE8M0 quantization (anti-cliff, Step-0 lossless) and
            ``448.0`` otherwise.

    Returns:
        A BF16 tensor holding the dequantized weight, differentiable into
        ``weight`` through a straight-through estimator.
    """
    weight = _local_weight_operand(weight)
    if weight.dim() != 2:
        raise ValueError(f"FP8 weight fake quantization expects a 2D weight, got shape {tuple(weight.shape)}")
    _validate_block_size(block_size)
    rows, cols = weight.shape
    if rows % block_size or cols % block_size:
        raise ValueError(f"weight shape {(rows, cols)} is not divisible by block_size {block_size}")
    backend = _check_operand(weight, scale_fmt, "weight", allow_fp32=True)
    from ...distributed.fsdp2.low_precision_weight import FP32QatWeight

    src_dtype = torch.float32 if isinstance(weight, FP32QatWeight) else weight.dtype
    div = resolve_fp8_scale_divisor(src_dtype, scale_fmt, scale_divisor)
    return _Fp8FakeQuantWeight.apply(weight, block_size, scale_fmt, backend, div)


def fp8_fake_quant_stacked_weight(
    weight: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
    *,
    scale_divisor: float | None = None,
) -> torch.Tensor:
    """Fake-quantize a stack of 2D weights that inference quantizes independently.

    MoE expert weights arrive as ``[E, rows, cols]`` -- E separate GEMM operands,
    each of which gets its own tile scales. Flattening to ``[E * rows, cols]`` and
    running the quantizer once is *identical* to quantizing the E slices
    separately, provided ``rows`` is a multiple of ``block_size``: only then does
    every tile fall inside one expert instead of straddling two. That condition
    is checked rather than assumed, because when it fails the result is not an
    error but a subtly wrong scale shared across an expert boundary.

    Args:
        weight: BF16 or FP32 weight of shape ``[E, rows, cols]``.
        block_size: Side length of the quantization tile.
        scale_fmt: See :func:`fp8_fake_quant_act`.
        scale_divisor: See :func:`fp8_fake_quant_weight`.

    Returns:
        A BF16 tensor of the input shape holding the dequantized weight,
        differentiable into ``weight`` through a straight-through estimator.
    """
    if isinstance(weight, DTensor):
        if any(
            isinstance(placement, Partial) or (isinstance(placement, Shard) and placement.dim % weight.ndim != 0)
            for placement in weight.placements
        ):
            raise ValueError("FP8 stacked-weight quantization supports only Replicate or Shard(0) DTensor placements.")
        weight = weight.to_local()
    if weight.dim() != 3:
        raise ValueError(f"FP8 stacked weight fake quantization expects a 3D weight, got {tuple(weight.shape)}")
    _validate_block_size(block_size)
    experts, rows, cols = weight.shape
    if rows % block_size or cols % block_size:
        raise ValueError(f"per-expert weight shape {(rows, cols)} is not divisible by block_size {block_size}")
    backend = _check_operand(weight, scale_fmt, "weight", allow_fp32=True)
    from ...distributed.fsdp2.low_precision_weight import FP32QatWeight

    if isinstance(weight, FP32QatWeight):
        div = resolve_fp8_scale_divisor(torch.float32, scale_fmt, scale_divisor)
        return _Fp8FakeQuantStackedWeight.apply(weight, block_size, scale_fmt, backend, div)
    div = resolve_fp8_scale_divisor(weight.dtype, scale_fmt, scale_divisor)
    flat = _Fp8FakeQuantWeight.apply(weight.reshape(experts * rows, cols), block_size, scale_fmt, backend, div)
    return flat.view(experts, rows, cols)
