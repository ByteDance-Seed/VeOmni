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

"""Shared FP8/FP4 scale constants and storage pairing checks for QAT quantizers."""

from __future__ import annotations

import torch


FP4_MAX = 6.0
FP8_MAX = 448.0

#: Anti-cliff UE8M0 scale divisors used when quantizing FP32 master weights directly
#: (without BF16 intermediate rounding).
#:
#: * MXFP4 (E2M1) representable magnitudes are ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``,
#:   so every block in a published checkpoint sits at ``amax / scale in {3.0, 4.0, 6.0}``.
#:   The exact midpoint between ``6.0`` (scale ``1``) and ``8.0 = 4.0 * 2`` (scale ``2``)
#:   is ``7.0`` (equivalent to Even/RTNE E8M0 scale rounding): any value in ``(6.0, 7.0]``
#:   would still round back to ``6.0`` even after doubling the scale, so keeping scale ``1``
#:   up to ``7.0`` is strictly Pareto-optimal while keeping Step-0 checkpoints 100%
#:   bit-identical and eliminating the ``6.0 * 2^k + eps`` scale-doubling cliff.
#: * MXFP8 (E4M3) discrete magnitudes above ``224.0`` start at ``240.0``, so the exact
#:   midpoint between ``448.0`` and ``480.0 = 240.0 * 2`` is ``464.0``, keeping Step-0
#:   quantization 100% bit-identical while preventing ``448.0 * 2^k + eps`` scale flips.
FP4_SHIFTED_SCALE_DIVISOR = 7.0
FP8_SHIFTED_SCALE_DIVISOR = 464.0


def resolve_fp4_scale_divisor(dtype: torch.dtype, scale_divisor: float | None = None) -> float:
    """Resolve the UE8M0 scale divisor for MXFP4 weight quantization."""
    if scale_divisor is not None:
        if scale_divisor <= 0:
            raise ValueError(f"scale_divisor must be positive, got {scale_divisor!r}")
        return float(scale_divisor)
    return FP4_SHIFTED_SCALE_DIVISOR if dtype == torch.float32 else FP4_MAX


def resolve_fp8_scale_divisor(
    dtype: torch.dtype,
    scale_fmt: str | None,
    scale_divisor: float | None = None,
) -> float:
    """Resolve the scale divisor for blockwise FP8 weight quantization."""
    if scale_divisor is not None:
        if scale_divisor <= 0:
            raise ValueError(f"scale_divisor must be positive, got {scale_divisor!r}")
        return float(scale_divisor)
    if dtype == torch.float32 and scale_fmt == "ue8m0":
        return FP8_SHIFTED_SCALE_DIVISOR
    return FP8_MAX


def validate_fp8_scale_pairing(scale_fmt: str | None, scale_dtype: torch.dtype) -> None:
    """Reject scale storage that cannot represent the scale the kernel divides by.

    E8M0 has no mantissa. Storing an unrounded FP32 scale as E8M0 and later
    dequantizing with the unrounded value makes ``q * stored_scale`` drift
    from the fused dequant path.
    """
    if scale_fmt not in (None, "ue8m0"):
        raise ValueError(f"scale_fmt must be None or 'ue8m0', got {scale_fmt!r}")
    if scale_dtype not in (torch.float32, torch.float8_e8m0fnu):
        raise ValueError(f"FP8 quantizers support float32 and float8_e8m0fnu scales, got {scale_dtype}")
    if scale_dtype == torch.float8_e8m0fnu and scale_fmt is None:
        raise ValueError(
            'float8_e8m0fnu scales only represent powers of two: pass scale_fmt (DeepSeek V4 uses "ue8m0")'
        )
