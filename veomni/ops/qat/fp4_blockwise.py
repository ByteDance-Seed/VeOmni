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

"""Block-wise FP4 fake quantization for quantization-aware training.

The companion to ``fp8_blockwise`` for the one place DeepSeek-V4 leaves FP8: the
routed experts of a V4-Flash checkpoint, whose ``expert_dtype`` is ``fp4``. The
geometry differs from the FP8 weight recipe and the difference matters. FP8 uses
square ``128 x 128`` tiles, one scale per tile; FP4 groups only along the input
dimension, ``32`` channels at a time, giving an ``[out, in / 32]`` scale array --
the same layout ``checkpoint_tensor_converter`` writes when it exports experts.

Scales are always ``float8_e8m0fnu``, i.e. powers of two by construction, so
unlike FP8 there is no ``scale_fmt`` to choose.

The quantization path accepts BF16 or FP32 weights on an NVIDIA SM90 or later
GPU (and BF16 weights on an Ascend NPU). Direct FP32 quantization eliminates
the BF16 intermediate rounding deadband and defaults to the anti-cliff UE8M0
divisor ``7.0`` (Even/RTNE midpoint between ``6.0`` and ``8.0``) so Step-0
checkpoints remain bit-identical while small AdamW updates do not trigger mass
scale flips.
"""

import torch
from torch.distributed.tensor import DTensor

from ...utils.device import get_torch_device, is_nvidia_cuda_device
from ._hardware import require_tilelang_sm90
from .scale import FP4_MAX, FP4_SHIFTED_SCALE_DIVISOR, resolve_fp4_scale_divisor


__all__ = [
    "FP4_BLOCK_SIZE",
    "FP4_SHIFTED_SCALE_DIVISOR",
    "fp4_dequant_weight",
    "fp4_fake_quant_weight",
    "fp4_unpack_nibbles",
]

# `[out, in/32]` per the checkpoint's expert scale layout.
FP4_BLOCK_SIZE = 32

_FP4_TRITON_KERNELS = None


def _get_fp4_triton_kernels():
    """Compile and cache Triton MXFP4 unpack and dequantization kernels lazily."""
    global _FP4_TRITON_KERNELS
    if _FP4_TRITON_KERNELS is not None:
        return _FP4_TRITON_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _decode_e2m1(nibble):
        sign = (nibble >> 3) & 1
        mag = nibble & 7
        exp = mag >> 1
        man = (mag & 1).to(tl.float32)
        pow2 = ((exp - 1 + 127) << 23).to(tl.float32, bitcast=True)
        val = tl.where(exp == 0, man * 0.5, (1.0 + 0.5 * man) * pow2)
        return tl.where(sign != 0, -val, val)

    @triton.jit
    def _decode_e8m0(s_byte):
        return tl.where(
            s_byte == 0,
            2.0**-127,
            tl.where(
                s_byte == 255,
                float("nan"),
                (s_byte << 23).to(tl.float32, bitcast=True),
            ),
        )

    @triton.jit
    def _mxfp4_unpack_nibbles_kernel(
        PACKED_PTR,
        OUT_PTR,
        NUMEL,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < NUMEL
        packed = tl.load(PACKED_PTR + offs, mask=mask, other=0)
        tl.store(OUT_PTR + offs * 2, packed & 0xF, mask=mask)
        tl.store(OUT_PTR + offs * 2 + 1, (packed >> 4) & 0xF, mask=mask)

    @triton.jit
    def _mxfp4_dequant_packed_to_bf16_kernel(
        PACKED_PTR,
        SCALE_PTR,
        OUT_PTR,
        M,
        HALF_N,
        BLOCK_M: tl.constexpr,
        HALF_BLOCK: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < M
        cols = pid_b * HALF_BLOCK + tl.arange(0, HALF_BLOCK).to(tl.int64)

        packed_offsets = rows[:, None] * HALF_N + cols[None, :]
        packed = tl.load(PACKED_PTR + packed_offsets, mask=row_mask[:, None], other=0).to(tl.int32)

        num_blocks = HALF_N // HALF_BLOCK
        scale_offsets = rows * num_blocks + pid_b
        s_byte = tl.load(SCALE_PTR + scale_offsets, mask=row_mask, other=127).to(tl.int32)
        scale = _decode_e8m0(s_byte)[:, None]

        lo = (_decode_e2m1(packed & 0xF) * scale).to(tl.bfloat16)
        hi = (_decode_e2m1((packed >> 4) & 0xF) * scale).to(tl.bfloat16)

        out_row_stride = HALF_N * 2
        out_base = rows[:, None] * out_row_stride + (cols[None, :] * 2)
        tl.store(OUT_PTR + out_base, lo, mask=row_mask[:, None])
        tl.store(OUT_PTR + out_base + 1, hi, mask=row_mask[:, None])

    @triton.jit
    def _mxfp4_dequant_unpacked_to_bf16_kernel(
        CODES_PTR,
        SCALE_PTR,
        OUT_PTR,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < M
        cols = pid_b * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)

        offsets = rows[:, None] * N + cols[None, :]
        codes = tl.load(CODES_PTR + offsets, mask=row_mask[:, None], other=0).to(tl.int32)

        num_blocks = N // BLOCK_N
        scale_offsets = rows * num_blocks + pid_b
        s_byte = tl.load(SCALE_PTR + scale_offsets, mask=row_mask, other=127).to(tl.int32)
        scale = _decode_e8m0(s_byte)[:, None]

        vals = (_decode_e2m1(codes & 0xF) * scale).to(tl.bfloat16)
        tl.store(OUT_PTR + offsets, vals, mask=row_mask[:, None])

    _FP4_TRITON_KERNELS = (
        _mxfp4_unpack_nibbles_kernel,
        _mxfp4_dequant_packed_to_bf16_kernel,
        _mxfp4_dequant_unpacked_to_bf16_kernel,
    )
    return _FP4_TRITON_KERNELS


def fp4_unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack packed MXFP4 ``[..., in_dim // 2]`` nibbles into ``[..., in_dim]`` uint8 E2M1 codes.

    Used by FSDP2 ``Shard(1)`` MXFP4 expert all-gather so the gathered byte
    payload preserves the parameter's exact element count for native copy-out
    while still cutting communication 2x vs BF16 (4x vs FP32).
    """
    if packed.dtype not in (torch.float4_e2m1fn_x2, torch.uint8, torch.int8):
        raise TypeError(f"fp4_unpack_nibbles expects float4_e2m1fn_x2, uint8, or int8 input, got {packed.dtype}")
    if packed.ndim < 1:
        raise ValueError(f"fp4_unpack_nibbles expects at least 1 dimension, got {tuple(packed.shape)}")
    if not is_nvidia_cuda_device(packed.device):
        raise ValueError(f"fp4_unpack_nibbles requires an NVIDIA CUDA tensor, got device {packed.device}")

    out_shape = (*packed.shape[:-1], packed.shape[-1] * 2)
    out = torch.empty(out_shape, device=packed.device, dtype=torch.uint8)
    if packed.numel() == 0:
        return out

    packed_u8 = packed.contiguous().view(torch.uint8)
    import triton

    unpack_kernel, _, _ = _get_fp4_triton_kernels()
    block = 1024
    with get_torch_device().device(packed_u8.device):
        unpack_kernel[(triton.cdiv(packed_u8.numel(), block),)](
            packed_u8,
            out,
            packed_u8.numel(),
            BLOCK=block,
            num_warps=4,
        )
    return out


def fp4_dequant_weight(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int = FP4_BLOCK_SIZE,
    out: torch.Tensor | None = None,
    unpacked: bool = False,
) -> torch.Tensor:
    """Dequantize packed or unpacked MXFP4 E2M1 weights and UE8M0 scales to BF16.

    Because every ``E2M1 * 2^k`` grid point uses at most 2 mantissa bits and an
    8-bit exponent, BF16 (7 mantissa bits + 8-bit exponent) represents the
    dequantized values bit-for-bit losslessly relative to FP32.

    Args:
        packed: Packed FP4 tensor (``float4_e2m1fn_x2``, ``uint8``, or ``int8``)
            of shape ``[..., in_dim // 2]`` when ``unpacked=False``, or unpacked
            1-byte E2M1 code tensor (``uint8`` or ``int8``) of shape
            ``[..., in_dim]`` when ``unpacked=True``.
        scale: UE8M0 block scale tensor (``float8_e8m0fnu`` or ``uint8``) of
            shape ``[..., in_dim // block_size]``.
        block_size: Number of input channels sharing one UE8M0 scale.
        out: Optional preallocated contiguous BF16 output tensor of shape
            ``[..., in_dim]``.
        unpacked: Whether ``packed`` stores one E2M1 code per byte instead of
            two packed nibbles per byte.

    Returns:
        Contiguous BF16 tensor of shape ``[..., in_dim]``.
    """
    if block_size < 2 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of two >= 2, got {block_size}")
    if packed.ndim < 2:
        raise ValueError(f"fp4_dequant_weight expects at least 2 dimensions, got {tuple(packed.shape)}")
    allowed_packed_dtypes = (
        (torch.uint8, torch.int8) if unpacked else (torch.float4_e2m1fn_x2, torch.uint8, torch.int8)
    )
    if packed.dtype not in allowed_packed_dtypes:
        raise TypeError(f"fp4_dequant_weight expects {allowed_packed_dtypes}, got {packed.dtype}")
    if scale.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise TypeError(f"fp4_dequant_weight expects float8_e8m0fnu or uint8 scale, got {scale.dtype}")
    if not is_nvidia_cuda_device(packed.device):
        raise ValueError(f"fp4_dequant_weight requires an NVIDIA CUDA tensor, got device {packed.device}")
    if scale.device != packed.device:
        raise ValueError(f"scale device {scale.device} does not match packed device {packed.device}")

    in_dim = packed.shape[-1] if unpacked else packed.shape[-1] * 2
    if in_dim % block_size != 0:
        raise ValueError(f"Unpacked width {in_dim} is not divisible by block_size {block_size}")
    expected_scale_shape = (*packed.shape[:-1], in_dim // block_size)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(f"Expected scale shape {expected_scale_shape}, got {tuple(scale.shape)}")

    out_shape = (*packed.shape[:-1], in_dim)
    if out is None:
        out = torch.empty(out_shape, device=packed.device, dtype=torch.bfloat16)
    else:
        if (
            out.device != packed.device
            or tuple(out.shape) != out_shape
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be a contiguous bfloat16 tensor on {packed.device} of shape {out_shape}, "
                f"got device={out.device} shape={tuple(out.shape)} dtype={out.dtype} contiguous={out.is_contiguous()}"
            )

    if out.numel() == 0:
        return out

    data_u8 = packed.contiguous().view(torch.uint8)
    scale_u8 = scale.contiguous().view(torch.uint8)
    rows = out.numel() // in_dim
    block_m = 32
    import triton

    _, packed_kernel, unpacked_kernel = _get_fp4_triton_kernels()
    with get_torch_device().device(data_u8.device):
        if unpacked:
            unpacked_kernel[(triton.cdiv(rows, block_m), in_dim // block_size)](
                data_u8,
                scale_u8,
                out,
                rows,
                in_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_size,
                num_warps=4,
            )
        else:
            packed_kernel[(triton.cdiv(rows, block_m), in_dim // block_size)](
                data_u8,
                scale_u8,
                out,
                rows,
                packed.shape[-1],
                BLOCK_M=block_m,
                HALF_BLOCK=block_size // 2,
                num_warps=4,
            )
    return out


class _Fp4FakeQuantWeight(torch.autograd.Function):
    """Straight-through FP4 weight fake quantization."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, block_size: int, scale_divisor: float) -> torch.Tensor:
        """Return the quantize-dequantize round trip for ``weight`` as BF16."""
        require_tilelang_sm90()
        from ...distributed.fsdp2.low_precision_weight import FP32QatWeight
        from .quant import fp4_act_quant

        ctx.weight_dtype = weight.dtype
        src = weight.fp32_data if isinstance(weight, FP32QatWeight) else weight.detach()
        kwargs = {"dequant": True}
        if src.dtype != torch.bfloat16 or scale_divisor != FP4_MAX:
            kwargs["scale_divisor"] = scale_divisor
        return fp4_act_quant(src, block_size, **kwargs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Pass the output gradient straight through to the master weight."""
        grad = grad_output if grad_output.dtype == ctx.weight_dtype else grad_output.to(ctx.weight_dtype)
        return grad, None, None


def fp4_fake_quant_weight(
    weight: torch.Tensor,
    block_size: int = FP4_BLOCK_SIZE,
    *,
    scale_divisor: float | None = None,
) -> torch.Tensor:
    """Quantize-dequantize a weight over ``1 x block_size`` groups of input channels.

    Args:
        weight: BF16 or FP32 weight whose last dimension is the input dimension
            and is divisible by ``block_size``. Leading dimensions are free: a
            stacked MoE expert weight ``[E, out, in]`` is quantized exactly as
            the E separate matrices would be, because a group never spans two
            rows and therefore never spans two experts.
        block_size: Number of input channels sharing a scale.
        scale_divisor: Optional UE8M0 scale divisor. Defaults to ``7.0`` for
            direct FP32 master-weight quantization (anti-cliff, lossless on
            Step-0 checkpoints) and ``6.0`` for legacy BF16 inputs.

    Returns:
        A BF16 tensor holding the dequantized weight, differentiable into
        ``weight`` through a straight-through estimator.
    """
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"FP4 fake quantization expects a bfloat16 or float32 weight, got {weight.dtype}")
    # A DTensor reports the global shape, so the divisibility check below would
    # be answered for dimensions the local shard does not have.
    if isinstance(weight, DTensor):
        raise TypeError("FP4 fake quantization does not support a DTensor weight; pass the local shard")
    if weight.dim() < 2:
        raise ValueError(f"FP4 weight fake quantization expects at least 2 dimensions, got {tuple(weight.shape)}")
    if weight.shape[-1] % block_size:
        raise ValueError(f"weight of {weight.shape[-1]} input channels is not divisible by block_size {block_size}")
    from ...distributed.fsdp2.low_precision_weight import FP32QatWeight

    src_dtype = torch.float32 if isinstance(weight, FP32QatWeight) else weight.dtype
    div = resolve_fp4_scale_divisor(src_dtype, scale_divisor)
    return _Fp4FakeQuantWeight.apply(weight, block_size, div)
