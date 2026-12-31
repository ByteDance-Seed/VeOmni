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

"""Quantization scheme, FP8/FP4 blockwise quant/dequant, and load-time converters for DeepSeek-V4.1.

Covers three tightly coupled pieces of DeepSeek-V4.1 checkpoint storage:
- **Quantization scheme**: block size ``32``, ``ue8m0`` scale format, and
  :func:`quantized_storage_dtype` (training / quantizing GEMM ops allocate bf16
  master weights and trigger load-time dequantization).
- **Blockwise FP8/FP4 primitives**: undo the released checkpoint's FP8 dense
  (``(32, 32)`` / ``(1, 32)``) and packed FP4 routed-expert quantizations, and
  re-quantize them back for export.
- **Load-time converters**: pair weights with their ``<param>_scale`` tensors,
  dequantize to bf16 for training, and stack per-expert ``w1``/``w2``/``w3``
  slabs when loading straight from a release directory.
"""

from __future__ import annotations

import re
from typing import Callable, Generator, Sequence

import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from .....models.transformers.deepseek_v4.checkpoint_tensor_converter import (
    _FP4_E2M1_VALUES,
    _dequantize_scaled_weight,
)
from ....checkpoint.convert import ConvertedCheckpointTensor
from .llm.configuration import (
    RELEASED_ENGRAM_LAYER_IDS,
    RELEASED_NUM_HIDDEN_LAYERS,
    shrink_layer_schedule,
)


# ---------------------------------------------------------------------------
# Released quantization scheme
# ---------------------------------------------------------------------------

#: ``quantization_config.weight_block_size`` in the released config, and the
#: width of one activation quantization block. Both sides must agree: the
#: kernels index a weight's scale by the same block counter as the activation's.
QUANT_BLOCK_SIZE = 32

#: ``quantization_config.scale_fmt``. Rounds every scale up to a power of two,
#: which is what lets it be stored as a bare exponent.
SCALE_FMT = "ue8m0"

#: The bare exponent that ``SCALE_FMT`` makes possible: no mantissa, one byte.
SCALE_DTYPE = torch.float8_e8m0fnu

#: The GEMM families that carry quantized weights. Every registered training GEMM
#: op (``eager``, ``fused_triton``, ``liger_kernel``, ``deepgemm``, ``qat``,
#: ``torchao``, etc.) consumes bf16 master parameters (with dynamic on-the-fly
#: quantization for ``deepgemm``/``qat``/``torchao``), whereas ``deepinfer``
#: executes directly on the pre-quantized FP8/FP4 checkpoint tensors. Selecting
#: any non-``deepinfer`` GEMM op on ``deepseek_v41_llm`` / ``deepseek_v41_mtp``
#: implies bf16 allocation and load-time dequantization.
_GEMM_FIELDS = ("moe_implementation", "linear_implementation", "gated_mlp_implementation")


def _gemm_family_impls(config) -> dict[str, list[str | None]]:
    """Return every reachable implementation name for each GEMM family on ``config``.

    Unset fields map to ``[None]``, which ``VeomniOp`` resolves to a BF16 default
    (never ``"deepinfer"``).
    """
    from .....ops import OpsSelection

    ops_impl = getattr(config, "ops_implementation", None)
    if not isinstance(ops_impl, dict):
        ops_cfg = getattr(config, "ops_config", None)
        if ops_cfg is None:
            return {field: [None] for field in _GEMM_FIELDS}
        ops_impl = {field: getattr(ops_cfg, field, None) for field in _GEMM_FIELDS}

    return {field: OpsSelection.from_config_value(ops_impl.get(field)).all_impls() for field in _GEMM_FIELDS}


def validate_deepinfer_gemm_ops(config, *, require_executable: bool = False) -> None:
    """Reject partial/mixed ``deepinfer`` GEMM selections or ``deepinfer`` without quantized storage.

    :func:`quantized_storage_dtype` selects a single module-wide storage format for
    ``deepseek_v41_llm`` and ``deepseek_v41_mtp`` (either pre-quantized FP8/FP4
    tensors or dequantized BF16 master parameters). Because ``deepinfer`` GEMM ops
    require pre-quantized weights while every other GEMM op (including unset
    defaults) requires BF16 parameters, mixing ``"deepinfer"`` with unset or
    non-``"deepinfer"`` GEMM ops cannot run and must fail before model allocation
    or checkpoint loading.

    When ``require_executable=True`` (used by ``validate_build_prerequisites``
    before building a runnable model), leaving all three GEMM ops unset on a
    config with ``weight_quantization`` is also rejected: conversion-only callers
    preserve quantized storage for all-unset configs, whereas executable models
    would bind BF16 default GEMM ops against FP8/FP4 weights.
    """
    model_type = getattr(config, "model_type", None)
    if model_type not in ("deepseek_v41_llm", "deepseek_v41_mtp"):
        return

    family_impls = _gemm_family_impls(config)
    has_deepinfer = any("deepinfer" in impls for impls in family_impls.values())
    if not has_deepinfer:
        if (
            require_executable
            and getattr(config, "weight_quantization", None)
            and all(impl is None for impls in family_impls.values() for impl in impls)
        ):
            raise ValueError(
                f"{model_type} has weight_quantization set (retaining pre-quantized FP8/FP4 storage), "
                f"but all GEMM ops ({', '.join(_GEMM_FIELDS)}) are unset and would resolve to BF16 "
                "defaults that reject quantized weights. Set all three to 'deepinfer' for quantized "
                "inference, or set explicit BF16 GEMM ops (e.g. 'eager') to dequantize at load."
            )
        return

    non_deepinfer = {
        field: [impl if impl is not None else "<default>" for impl in impls if impl != "deepinfer"]
        for field, impls in family_impls.items()
        if any(impl != "deepinfer" for impl in impls)
    }
    if non_deepinfer:
        details = ", ".join(f"{field}={impls!r}" for field, impls in non_deepinfer.items())
        raise ValueError(
            f"{model_type} cannot mix 'deepinfer' with non-'deepinfer' or unset GEMM ops "
            f"(non-deepinfer families: {details}). Pre-quantized storage is module-wide: set all three "
            f"of {', '.join(_GEMM_FIELDS)} exclusively to 'deepinfer' for quantized inference, or use "
            "non-'deepinfer' GEMM ops across all three for BF16 storage."
        )

    if not getattr(config, "weight_quantization", None):
        raise ValueError(
            f"{model_type} selected 'deepinfer' GEMM ops, which require pre-quantized FP8/FP4 "
            "weights, but config.weight_quantization is not set. Use BF16 GEMM ops (e.g. 'eager') "
            "for non-quantized weights, or load a quantized checkpoint."
        )


def _llm_uses_bf16_gemm_ops(config) -> bool:
    """Whether any GEMM family on ``config`` explicitly selects a bf16-parameter op."""
    if getattr(config, "model_type", None) not in ("deepseek_v41_llm", "deepseek_v41_mtp"):
        return False
    validate_deepinfer_gemm_ops(config)
    family_impls = _gemm_family_impls(config)
    return any(impl is not None and impl != "deepinfer" for impls in family_impls.values() for impl in impls)


def quantized_storage_dtype(config) -> torch.dtype | None:
    """The dtype the released weights are stored in, or ``None`` for bf16.

    ``config.weight_quantization`` is present on the released / converted files
    (static pre-quantized storage: FP8 dense + packed FP4 experts + FP8 n-gram
    tables). Frozen ``deepseek_v41_ngram`` keeps it so the 196.6B tables stay in
    FP8 + scale in memory. For ``deepseek_v41_llm`` and ``deepseek_v41_mtp``,
    clearing ``weight_quantization`` OR selecting any GEMM training op
    (``fused_triton``, ``eager``, ``liger_kernel``, ``deepgemm``, ``qat``,
    ``torchao``, ...) implies bf16 master parameter allocation and load-time
    dequantization, since all training ops consume bf16 parameters.

    The scheme is checked rather than assumed. The kernels index a weight's
    scale by the same block counter as the activation's, so a checkpoint
    quantized on a different block width would not fail to run -- it would read
    the wrong scale for every block and return plausible nonsense.
    """
    uses_bf16 = _llm_uses_bf16_gemm_ops(config)
    declared = getattr(config, "weight_quantization", None)
    if not declared or uses_bf16:
        return None

    block_size = declared.get("weight_block_size", [QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE])
    if tuple(block_size) != (QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE):
        raise ValueError(
            f"This checkpoint is quantized in {tuple(block_size)} blocks, but the kernels here are "
            f"built for {(QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE)}. Running it anyway would pair every "
            "block with the wrong scale."
        )
    scale_fmt = declared.get("scale_fmt", SCALE_FMT)
    if scale_fmt != SCALE_FMT:
        raise ValueError(
            f"This checkpoint's scales are {scale_fmt!r}, not {SCALE_FMT!r}. Only the latter rounds "
            f"every scale to a power of two, which is what lets it be stored as the bare exponent "
            f"{SCALE_DTYPE} the kernels read."
        )
    return torch.float8_e4m3fn


# ---------------------------------------------------------------------------
# Blockwise FP8 / packed FP4 quantize & dequantize primitives
# ---------------------------------------------------------------------------

#: e2m1 in bit order: 8 magnitudes, then the same 8 negated. Shared with
#: ``veomni.models.transformers.deepseek_v4.checkpoint_tensor_converter``.
FP4_VALUES = _FP4_E2M1_VALUES


def fp4_table(device: torch.device | None = None) -> torch.Tensor:
    return torch.tensor(FP4_VALUES, dtype=torch.float32, device=device)


def dequant_fp8_blockwise(
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``[out, in]`` fp8 plus its ``[out/bo, in/bi]`` block scale -> ``out_dtype``."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f"expected 2-D weight and scale, got {tuple(weight.shape)} and {tuple(scale.shape)}")
    if weight.size(0) % scale.size(0) or weight.size(1) % scale.size(1):
        raise ValueError(
            f"weight {tuple(weight.shape)} is not an integer number of blocks of scale {tuple(scale.shape)}"
        )
    out_block = weight.size(0) // scale.size(0)
    in_block = weight.size(1) // scale.size(1)
    if in_block not in (32, 128) or out_block not in (1, 32, 128):
        raise ValueError(
            f"unsupported fp8 block {(out_block, in_block)}: the released checkpoint uses (32, 32) for the "
            "projections and (1, 32) for the engram tables, and the reference also accepts (128, 128). A "
            "block outside that set means the scale was read for the wrong tensor, which would rescale "
            "every block rather than fail."
        )
    return _dequantize_scaled_weight(weight, scale, packed_fp4=False).to(out_dtype)


def dequant_fp4_blockwise(
    packed: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``[out, in/2]`` packed e2m1 plus its block scale -> ``[out, in]`` ``out_dtype`` (low nibble first)."""
    if packed.dtype not in (torch.int8, torch.uint8):
        raise ValueError(f"packed fp4 must arrive as int8/uint8, got {packed.dtype}")
    if packed.ndim != 2:
        raise ValueError(f"expected a 2-D packed weight, got {tuple(packed.shape)}")

    out_dim = packed.size(0)
    in_dim = packed.size(1) * 2
    if scale.ndim != 2 or scale.size(0) != out_dim or in_dim % scale.size(1):
        raise ValueError(f"fp4 scale {tuple(scale.shape)} does not block the unpacked weight {(out_dim, in_dim)}")
    return _dequantize_scaled_weight(packed.view(torch.int8), scale, packed_fp4=True).to(out_dtype)


#: Largest finite magnitudes of the two element formats.
FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0

#: Midpoints between consecutive e2m1 magnitudes. A magnitude rounds to the
#: smaller neighbour on a tie.
_FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

#: Smallest block amax a scale is derived from, matching the TileLang QAT kernels.
_MIN_AMAX = 1e-4


def _ue8m0_scale_and_inv(
    amax: torch.Tensor,
    scale_divisor: float,
    *,
    min_amax: float = _MIN_AMAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact power-of-two ``scale`` and ``1 / scale`` as IEEE-754 FP32 tensors.

    Computes ``ceil(log2(amax * float32(1 / scale_divisor)))`` via IEEE-754 bit
    manipulation so export scales match :func:`veomni.ops.qat.quant_cuda.fast_round_scale`
    bit-for-bit on both CUDA and Ascend NPU (using integer division/multiplication
    by ``2**23`` instead of tensor bit-shifts to stay on Ascend AI Core).
    """
    inv_div = torch.tensor(1.0 / scale_divisor, dtype=torch.float32, device=amax.device)
    scaled = amax.float().clamp_min(min_amax) * inv_div
    bits = scaled.contiguous().view(torch.int32)
    exp_bits = (bits // (1 << 23)) & 0xFF
    man_bits = bits & ((1 << 23) - 1)
    exp = exp_bits - 127 + (man_bits != 0).to(torch.int32)
    scale = ((exp + 127).clamp(0, 254) * (1 << 23)).view(torch.float32)
    inv_scale = ((127 - exp).clamp(1, 254) * (1 << 23)).view(torch.float32)
    return scale, inv_scale


def _ue8m0_scale(amax: torch.Tensor, element_max: float) -> torch.Tensor:
    """The power-of-two scale ``ue8m0`` stores: the smallest that fits ``amax`` in the element range."""
    return _ue8m0_scale_and_inv(amax, element_max)[0]


def _encode_ue8m0_bits(scale: torch.Tensor) -> torch.Tensor:
    """Bitwise power-of-two FP32 -> ``float8_e8m0fnu`` conversion for Ascend NPU."""
    # Power-of-two FP32 values store their exact biased exponent in bits 30..23,
    # matching the UE8M0 bit pattern across 2^-127..2^127 and NaN/inf (0xFF).
    exp_bits = (scale.contiguous().float().view(torch.int32) >> 23) & 0xFF
    return exp_bits.to(torch.uint8).view(torch.float8_e8m0fnu)


def _encode_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """Convert a power-of-two FP32 scale tensor to ``float8_e8m0fnu``."""
    if scale.device.type != "npu":
        return scale.to(torch.float8_e8m0fnu)
    return _encode_ue8m0_bits(scale)


def _encode_fp8_e4m3(values: torch.Tensor) -> torch.Tensor:
    """Convert FP32 values to ``float8_e4m3fn``, offloading the cast to CPU on NPU."""
    if values.device.type != "npu":
        return values.to(torch.float8_e4m3fn)
    # Ascend 910B CANN lacks native float8_e4m3fn casts; checkpoint export runs off
    # the training hot loop, so cast on CPU and transfer the 1-byte payload via uint8.
    return values.cpu().to(torch.float8_e4m3fn).view(torch.uint8).to(values.device).view(torch.float8_e4m3fn)


def quant_fp8_blockwise(
    weight: torch.Tensor,
    block: tuple[int, int] = (32, 32),
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[out, in]`` -> fp8 e4m3 weight and its ``[out/bo, in/bi]`` ue8m0 block scale."""
    from .....ops.qat.scale import resolve_fp8_scale_divisor

    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got {tuple(weight.shape)}")
    out_block, in_block = block
    if weight.size(0) % out_block or weight.size(1) % in_block:
        raise ValueError(f"weight {tuple(weight.shape)} is not an integer number of {block} blocks")
    div = resolve_fp8_scale_divisor(weight.dtype, "ue8m0")
    blocked = weight.float().unflatten(0, (-1, out_block)).unflatten(-1, (-1, in_block))
    scale, inv_scale = _ue8m0_scale_and_inv(blocked.abs().amax(dim=(1, 3)), div)
    values = (blocked * inv_scale[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    quantized = _encode_fp8_e4m3(values.flatten(2, 3).flatten(0, 1))
    return quantized, _encode_ue8m0(scale)


def quant_fp4_blockwise(
    weight: torch.Tensor,
    block: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[out, in]`` -> packed e2m1 ``[out, in/2]`` int8 and its ``[out, in/block]`` ue8m0 scale."""
    from .....ops.qat.scale import resolve_fp4_scale_divisor

    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got {tuple(weight.shape)}")
    if weight.size(1) % block or block % 2:
        raise ValueError(f"weight {tuple(weight.shape)} does not split into blocks of {block} columns")
    div = resolve_fp4_scale_divisor(weight.dtype)
    blocked = weight.float().unflatten(-1, (-1, block))
    min_amax = max(FP4_E2M1_MAX, div) * (2.0**-126)
    scale, inv_scale = _ue8m0_scale_and_inv(blocked.abs().amax(dim=-1), div, min_amax=min_amax)
    values = (blocked * inv_scale[..., None]).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX).flatten(1)
    abs_vals = values.abs()
    midpoints = torch.tensor(_FP4_MIDPOINTS, dtype=torch.float32, device=weight.device)
    codes = torch.bucketize(abs_vals, midpoints).to(torch.uint8)
    # Match IEEE/FP4 QAT nearest-even tie breaking: bucketize(right=False) maps
    # every midpoint to the lower code, so round exact ties at odd codes up.
    odd_ties = (abs_vals == 0.75) | (abs_vals == 1.75) | (abs_vals == 3.5)
    codes = codes + odd_ties.to(torch.uint8)
    codes = codes | torch.signbit(values).to(torch.uint8) << 3
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.view(torch.int8), _encode_ue8m0(scale)


def fuse_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``w1`` and ``w3`` -> the ``[2I, H]`` slab ``DeepseekV4Experts`` expects (gate rows first)."""
    if gate.shape != up.shape:
        raise ValueError(f"w1 {tuple(gate.shape)} and w3 {tuple(up.shape)} must match")
    return torch.cat([gate, up], dim=0)


def stack_experts(per_expert: Sequence[torch.Tensor]) -> torch.Tensor:
    """``[E, ...]`` from one tensor per expert, in expert-index order."""
    return torch.stack(list(per_expert), dim=0)


def split_block_shape(weight: torch.Tensor, scale: torch.Tensor) -> tuple[int, int]:
    """The ``(out, in)`` block the scale implies. Exposed for diagnostics."""
    return weight.size(0) // scale.size(0), weight.size(1) // scale.size(1)


# ---------------------------------------------------------------------------
# Load-time checkpoint tensor converters
# ---------------------------------------------------------------------------


_LAYER_ENGRAM_KEY = re.compile(r"^model\.layers\.(\d+)\.engram\.(.*)$")
_LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.(.*)$")


def _is_mtp_config(config) -> bool:
    return getattr(config, "model_type", None) == "deepseek_v41_mtp"


def _drop_mtp_stages(config) -> bool:
    """Whether ``config`` omits the checkpoint's ``mtp.*`` DSpark draft stages.

    ``deepseek_v41_llm`` no longer owns ``model.mtp.*`` (they live in
    ``deepseek_v41_mtp``), so any ``deepseek_v41_llm`` config always drops
    ``model.mtp.*`` if pointed at a legacy combined directory.
    """
    if config is None or _is_mtp_config(config):
        return False
    if getattr(config, "model_type", None) == "deepseek_v41_llm":
        return True
    n_draft = getattr(config, "num_nextn_predict_layers", None)
    block_size = getattr(config, "dspark_block_size", None)
    return (n_draft is not None and n_draft <= 0) or (block_size is not None and block_size <= 0)


def _shrink_maps(config) -> tuple[dict[int, int], dict[int, int], bool] | None:
    """Layer / Engram old->new maps, plus whether draft stages are dropped.

    ``None`` means the live module is the released 40-layer stack (or the
    standalone ``deepseek_v41_mtp`` module, whose ``model.mtp.{0..2}.*`` keys
    never reindex). A shorter backbone stack keeps the CED layers
    ``shrink_layer_schedule`` selected (released 2 and 20 when N=2), not
    ``layers.0`` / ``layers.1`` which would be the first two encoder layers and
    would break the decoder-start candidate source.
    """
    if _is_mtp_config(config):
        return None
    n_layers = getattr(config, "num_hidden_layers", RELEASED_NUM_HIDDEN_LAYERS)
    n_draft = getattr(config, "num_nextn_predict_layers", 0)
    if n_layers == RELEASED_NUM_HIDDEN_LAYERS:
        return None
    schedule = shrink_layer_schedule(n_layers, n_draft=n_draft)
    layer_map = {orig: new for new, orig in enumerate(schedule["kept_layer_ids"])}
    engram_map = dict(zip(RELEASED_ENGRAM_LAYER_IDS, schedule["engram_layer_ids"], strict=False))
    return layer_map, engram_map, _drop_mtp_stages(config)


def remap_shrunk_checkpoint_key(
    name: str,
    layer_map: dict[int, int],
    engram_map: dict[int, int],
    *,
    drop_mtp: bool,
) -> str | None:
    """Rewrite a released FQN onto the shrunk module, or ``None`` to drop it."""
    if drop_mtp and (name == "model.mtp" or name.startswith("model.mtp.")):
        return None
    # Match layer-owned Engram keys before generic layer keys: a shrunk stack
    # remaps Engram connections via ``engram_map`` (e.g. 1->0, 14->1) even when
    # layers 1 and 14 themselves are dropped from ``kept_layer_ids``.
    match = _LAYER_ENGRAM_KEY.match(name)
    if match is not None:
        orig = int(match.group(1))
        if orig not in engram_map:
            return None
        return f"model.layers.{engram_map[orig]}.engram.{match.group(2)}"
    match = _LAYER_KEY.match(name)
    if match is not None:
        orig = int(match.group(1))
        if orig not in layer_map:
            return None
        return f"model.layers.{layer_map[orig]}.{match.group(2)}"
    return name


_FLOAT8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, name, None)
        for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu")
    )
    if dtype is not None
)
_QUANTIZED_WEIGHT_DTYPES = _FLOAT8_DTYPES + (torch.int8, torch.uint8)


def scale_key(weight_name: str) -> str:
    """Scale sibling written by the split converter: ``P`` -> ``P_scale``."""
    return f"{weight_name}_scale"


def weight_name_from_scale_name(name: str) -> str | None:
    if name.endswith("_scale"):
        return name[: -len("_scale")]
    return None


def is_quantized_weight(tensor: torch.Tensor) -> bool:
    return tensor.dtype in _QUANTIZED_WEIGHT_DTYPES


def dequant_converted_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Undo one converted tensor's quantization, including stacked expert slabs."""
    packed = weight.dtype in (torch.int8, torch.uint8)
    if weight.ndim == 3:
        rows = [
            dequant_fp4_blockwise(weight[i], scale[i]) if packed else dequant_fp8_blockwise(weight[i], scale[i])
            for i in range(weight.shape[0])
        ]
        return torch.stack(rows)
    if packed:
        return dequant_fp4_blockwise(weight, scale)
    return dequant_fp8_blockwise(weight, scale)


class DeepseekV41DequantConverter:
    """Pair ``P`` with ``P_scale`` and emit the bf16 weight training expects."""

    def __init__(self, config=None) -> None:
        self.config = config
        self._parts: dict[str, dict[str, torch.Tensor]] = {}
        self._only_mtp = _is_mtp_config(config)
        maps = _shrink_maps(config) if config is not None else None
        if maps is None:
            self._layer_map: dict[int, int] | None = None
            self._engram_map: dict[int, int] | None = None
            self._drop_mtp = _drop_mtp_stages(config)
        else:
            self._layer_map, self._engram_map, self._drop_mtp = maps

    def _rewrite(self, name: str) -> str | None:
        if self._only_mtp:
            if name == "model.mtp" or name.startswith("model.mtp."):
                return name
            return None
        if self._layer_map is None:
            if self._drop_mtp and (name == "model.mtp" or name.startswith("model.mtp.")):
                return None
            return name
        return remap_shrunk_checkpoint_key(name, self._layer_map, self._engram_map, drop_mtp=self._drop_mtp)

    def can_handle(self, name: str) -> bool:
        # A shrunk stack renames every key of a kept layer, unquantized ones included.
        if self._rewrite(name) != name:
            return True
        return weight_name_from_scale_name(name) is not None

    def can_handle_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        if self._rewrite(name) != name:
            return True
        if weight_name_from_scale_name(name) is not None:
            return True
        return is_quantized_weight(tensor)

    def dim0_rowwise_companion(self, name: str) -> str | None:
        """Each weight's scale rows follow its own dim-0 rows (experts, or output rows).

        The streaming loader asks this for every key and uses the answer only
        when the checkpoint holds the scale, so a bf16 tensor reads as is. A
        shrunk stack renames its layers, so it offers no companion: every
        renamed key is converted whole, and the streaming loader refuses one
        that lands on an ExtraParallel parameter (a fused expert slab).
        """
        if self._layer_map is not None or self._rewrite(name) is None:
            return None
        if weight_name_from_scale_name(name) is not None:
            return None
        return scale_key(name)

    def convert_rows(self, name: str, rows: torch.Tensor, companion_rows: torch.Tensor) -> torch.Tensor:
        if rows.shape[0] == 0:
            return torch.empty(rows.shape, dtype=torch.bfloat16)
        return dequant_converted_weight(rows, companion_rows)

    def should_skip_without_loading(self, name: str) -> bool:
        return self._rewrite(name) is None

    def record_skip_without_loading(self, name: str) -> None:
        pass

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        live = self._rewrite(name)
        if live is None:
            return None
        weight_name = weight_name_from_scale_name(live)
        if weight_name is not None:
            return self._take(weight_name, "scale", tensor)
        if is_quantized_weight(tensor):
            return self._take(live, "weight", tensor)
        return ConvertedCheckpointTensor(live, tensor)

    def _take(self, weight_name: str, part: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        parts = self._parts.setdefault(weight_name, {})
        parts[part] = tensor
        if "weight" not in parts or "scale" not in parts:
            return None
        weight = parts["weight"]
        scale = parts["scale"]
        del self._parts[weight_name]
        return ConvertedCheckpointTensor(weight_name, dequant_converted_weight(weight, scale))

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        if not self._parts:
            return []
        leftover = ", ".join(sorted(self._parts))
        raise RuntimeError(
            "DeepseekV41 dequant converter: incomplete checkpoint, unpaired weight/scale for " + leftover
        )


#: One released expert tensor, after the HF layout's prefix rename:
#: ``model.layers.3.mlp.experts.17.w1.weight`` / ``...w1.scale``.
_RELEASED_EXPERT_KEY = re.compile(
    r"^(?P<prefix>model\.(?P<kind>layers|mtp)\.\d+\.mlp\.experts)\.(?P<expert>\d+)\.(?P<proj>w[123])\.(?P<part>weight|scale)$"
)
_FUSED_PROJ = {"w1": "gate_up_proj", "w3": "gate_up_proj", "w2": "down_proj"}


class DeepseekV41LlmConverter:
    """The llm's load converter: dense dequant plus the release's per-expert stacking.

    A split checkpoint already holds fused experts and only needs the dense
    weight/scale pairing (:class:`DeepseekV41DequantConverter`, training only).
    The release, read in place through the HF layout, holds each expert's
    ``w1``/``w2``/``w3`` and its ``scale`` separately; this stacks them into
    ``gate_up_proj`` (``w1`` rows then ``w3`` rows, per expert) and
    ``down_proj``:

    * ``dequantize=True`` (training): each expert is dequantized to bf16 as
      soon as its weight and scale have both arrived, then stacked;
    * ``dequantize=False`` (quantized inference): the packed fp4 bytes and the
      scales are stacked separately, into ``<fused>`` and ``<fused>_scale``.

    Main layers have ``n_routed_experts`` experts and DSpark stages
    ``dspark_n_routed_experts``. :meth:`for_expert_range` restricts a copy to
    experts ``[start, start + num_local)`` of every fused target it is given,
    so the per-rank streaming loader reads only its own experts.
    """

    def __init__(
        self,
        config,
        *,
        dequantize: bool,
        expert_range: tuple[int, int] | None = None,
    ) -> None:
        self.config = config
        self.dequantize = dequantize
        self.expert_range = expert_range
        self.dense = DeepseekV41DequantConverter(config) if dequantize else None
        # The shrunk-stack remap applies to a quantized module too, which dequantizes nothing.
        self._remap = self.dense if self.dense is not None else DeepseekV41DequantConverter(config)
        self._num_experts = {
            "layers": config.n_routed_experts,
            "mtp": getattr(config, "dspark_n_routed_experts", None) or config.n_routed_experts,
        }
        # {(prefix, proj, part): {local_expert: tensor}}; part is "value" once dequantized.
        self._stacks: dict[tuple[str, str, str], dict[int, torch.Tensor]] = {}
        # {(prefix, proj, local_expert): {"weight"|"scale": tensor}} awaiting their pair.
        self._pairs: dict[tuple[str, str, int], dict[str, torch.Tensor]] = {}
        # {(prefix, fused, part): {proj: stacked}} awaiting the other half of gate_up.
        self._fused: dict[tuple[str, str, str], dict[str, torch.Tensor]] = {}

    def _rewrite(self, name: str) -> str | None:
        return self._remap._rewrite(name)

    def _expert(self, name: str) -> re.Match | None:
        live = self._rewrite(name)
        return None if live is None else _RELEASED_EXPERT_KEY.match(live)

    def _local_count(self, kind: str) -> int:
        return self.expert_range[1] if self.expert_range is not None else self._num_experts[kind]

    def can_handle(self, name: str) -> bool:
        if self._expert(name) is not None:
            return True
        if self.dense is None:
            return self._rewrite(name) != name
        return self.dense.can_handle(name)

    def can_handle_tensor(self, name: str, tensor: torch.Tensor) -> bool:
        if self._expert(name) is not None:
            return True
        return self.dense is not None and self.dense.can_handle_tensor(name, tensor)

    def dim0_rowwise_companion(self, name: str) -> str | None:
        if self.dense is None or self._expert(name) is not None:
            return None
        return self.dense.dim0_rowwise_companion(name)

    def convert_rows(self, name: str, rows: torch.Tensor, companion_rows: torch.Tensor) -> torch.Tensor:
        return self.dense.convert_rows(name, rows, companion_rows)

    def should_skip_without_loading(self, name: str) -> bool:
        return self._rewrite(name) is None

    def record_skip_without_loading(self, name: str) -> None:
        pass

    def fused_expert_target(self, name: str) -> tuple[str, int] | None:
        match = self._expert(name)
        if match is None:
            return None
        fused = f"{match['prefix']}.{_FUSED_PROJ[match['proj']]}"
        if not self.dequantize and match["part"] == "scale":
            fused = scale_key(fused)
        return fused, int(match["expert"])

    def for_expert_range(self, start: int, num_local: int) -> DeepseekV41LlmConverter:
        offset = self.expert_range[0] if self.expert_range is not None else 0
        return DeepseekV41LlmConverter(
            self.config, dequantize=self.dequantize, expert_range=(offset + start, num_local)
        )

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        match = self._expert(name)
        if match is None:
            if self.dense is None:
                live = self._rewrite(name)
                return None if live is None else ConvertedCheckpointTensor(live, tensor)
            return self.dense.convert(name, tensor)

        prefix, kind, proj, part = match["prefix"], match["kind"], match["proj"], match["part"]
        expert = int(match["expert"])
        start = self.expert_range[0] if self.expert_range is not None else 0
        local = expert - start
        if not 0 <= local < self._local_count(kind):
            raise ValueError(
                f"{name}: expert {expert} is outside this converter's range [{start}, {start + self._local_count(kind)})."
            )
        if not self.dequantize:
            return self._stack(prefix, kind, proj, part, local, tensor)
        pair = self._pairs.setdefault((prefix, proj, local), {})
        pair[part] = tensor
        if len(pair) < 2:
            return None
        del self._pairs[(prefix, proj, local)]
        return self._stack(prefix, kind, proj, "value", local, dequant_converted_weight(pair["weight"], pair["scale"]))

    def _stack(
        self, prefix: str, kind: str, proj: str, part: str, local: int, tensor: torch.Tensor
    ) -> ConvertedCheckpointTensor | None:
        experts = self._stacks.setdefault((prefix, proj, part), {})
        experts[local] = tensor
        count = self._local_count(kind)
        if len(experts) < count:
            return None
        del self._stacks[(prefix, proj, part)]
        stacked = torch.stack([experts[i] for i in range(count)])
        fused = _FUSED_PROJ[proj]
        name = f"{prefix}.{fused}" if part != "scale" else scale_key(f"{prefix}.{fused}")
        if fused == "down_proj":
            return ConvertedCheckpointTensor(name, stacked)
        halves = self._fused.setdefault((prefix, fused, part), {})
        halves[proj] = stacked
        if len(halves) < 2:
            return None
        del self._fused[(prefix, fused, part)]
        return ConvertedCheckpointTensor(name, torch.cat([halves["w1"], halves["w3"]], dim=1))

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        problems = []
        if self._pairs:
            problems.append(f"experts missing their weight or scale: {sorted(self._pairs)}")
        if self._stacks:
            problems.append(f"incomplete expert stacks: { {key: len(v) for key, v in self._stacks.items()} }")
        if self._fused:
            problems.append(
                f"gate_up halves without their pair: { {key: sorted(v) for key, v in self._fused.items()} }"
            )
        if problems:
            raise RuntimeError("DeepseekV41 llm converter: incomplete checkpoint, " + "; ".join(problems))
        return self.dense.finalize() if self.dense is not None else []

    def export_weights(
        self,
        model: torch.nn.Module,
        *,
        should_quantize: Callable[[str], bool] | None = None,
    ) -> Generator[tuple[str, torch.Tensor]]:
        """Export ``deepseek_v41_llm`` weights in the split checkpoint's own precision layout.

        When the source split checkpoint carried ``<param>_scale`` entries in its
        ``fqn_to_index_mapping`` (or ``_checkpoint_weight_quantization`` on the
        module config), dense projections are requantized to ``(32, 32)`` FP8 with
        ``ue8m0`` scales, stacked routed experts are requantized to packed FP4
        (``int8``) with ``(1, 32)`` ``ue8m0`` scales, non-quantized ``*weight``
        parameters are exported in ``bfloat16``, and ``attn_hc`` / ``ffn_hc`` /
        ``e_score_correction_bias*`` / ``attn_sink`` stay ``float32``. Also restores
        ``weight_quantization`` and strips training-only quantizing ops
        implementations when ``config.json`` is written out alongside the shards.
        """
        yield from _export_split_llm_weights(model, self.config, should_quantize=should_quantize)


def _quantize_expert_slab_local(
    local: torch.Tensor,
    expert_dtype: str,
    block: int = QUANT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a local ``[E_local, out, in]`` expert slab to ``(weight, scale)``."""
    n_experts, out_dim, in_dim = local.shape
    if n_experts == 0:
        if expert_dtype == "fp4":
            return (
                torch.empty((0, out_dim, in_dim // 2), dtype=torch.int8, device=local.device),
                torch.empty((0, out_dim, in_dim // block), dtype=SCALE_DTYPE, device=local.device),
            )
        return (
            torch.empty((0, out_dim, in_dim), dtype=torch.float8_e4m3fn, device=local.device),
            torch.empty((0, out_dim // block, in_dim // block), dtype=SCALE_DTYPE, device=local.device),
        )
    if expert_dtype == "fp4":
        packed_2d, scale_2d = quant_fp4_blockwise(local.reshape(-1, in_dim), block)
        return (
            packed_2d.view(n_experts, out_dim, in_dim // 2),
            scale_2d.view(n_experts, out_dim, in_dim // block),
        )
    pairs = [quant_fp8_blockwise(local[i], (block, block)) for i in range(n_experts)]
    return (
        torch.stack([p[0] for p in pairs], dim=0),
        torch.stack([p[1] for p in pairs], dim=0),
    )


def _unpermute_ep_fsdp_dim0(full: torch.Tensor, mesh, placements) -> torch.Tensor:
    """When both ``ep_fsdp`` and ``ep`` shard dim 0 (Muon zero-comm), ``full_tensor()``
    orders dim 0 as ``(ep_fsdp, ep, E_local)`` whereas physical sharding sliced
    ``ep`` outer and ``ep_fsdp`` inner; transpose back to ``(ep, ep_fsdp, E_local)``.
    """
    dim0_sizes = [
        mesh.size(i) for i, p in enumerate(placements) if isinstance(p, Shard) and p.dim == 0 and mesh.size(i) > 1
    ]
    if len(dim0_sizes) == 2:
        fsdp_sz, ep_sz = dim0_sizes
        e_local = full.shape[0] // (fsdp_sz * ep_sz)
        return full.unflatten(0, (fsdp_sz, ep_sz, e_local)).transpose(0, 1).flatten(0, 2).contiguous()
    return full


def _quantize_expert_slab(
    tensor: torch.Tensor,
    expert_dtype: str,
    *,
    should_quantize: Callable[[str], bool] | None,
    key: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Quantize a 3D stacked expert slab across EP ranks and return ``(weight, scale)`` on the owner rank."""
    if not isinstance(tensor, DTensor):
        if should_quantize is not None and not should_quantize(key):
            return None
        return _quantize_expert_slab_local(tensor, expert_dtype, QUANT_BLOCK_SIZE)

    mesh = tensor.device_mesh
    placements = [
        Shard(0) if (isinstance(p, Shard) and p.dim == 0 and mesh.size(i) > 1) else Replicate()
        for i, p in enumerate(tensor.placements)
    ]
    local = (
        tensor.to_local()
        if list(tensor.placements) == placements
        else tensor.redistribute(mesh, placements).to_local()
    )
    has_dim0_shard = any(isinstance(p, Shard) for p in placements)
    if not has_dim0_shard:
        if should_quantize is not None and not should_quantize(key):
            return None
        return _quantize_expert_slab_local(local, expert_dtype, QUANT_BLOCK_SIZE)

    q_local, s_local = _quantize_expert_slab_local(local, expert_dtype, QUANT_BLOCK_SIZE)
    e_global = tensor.shape[0]
    q_shape = torch.Size((e_global, *q_local.shape[1:]))
    s_shape = torch.Size((e_global, *s_local.shape[1:]))
    q_stride = torch.empty(q_shape, dtype=torch.uint8, device="meta").stride()
    s_stride = torch.empty(s_shape, dtype=torch.uint8, device="meta").stride()
    q_full = _unpermute_ep_fsdp_dim0(
        DTensor.from_local(
            q_local.view(torch.uint8).contiguous(),
            mesh,
            placements,
            run_check=False,
            shape=q_shape,
            stride=q_stride,
        )
        .full_tensor()
        .view(q_local.dtype),
        mesh,
        placements,
    )
    s_full = _unpermute_ep_fsdp_dim0(
        DTensor.from_local(
            s_local.view(torch.uint8).contiguous(),
            mesh,
            placements,
            run_check=False,
            shape=s_shape,
            stride=s_stride,
        )
        .full_tensor()
        .view(SCALE_DTYPE),
        mesh,
        placements,
    )
    if should_quantize is not None and not should_quantize(key):
        return None
    return q_full, s_full


def _export_split_llm_weights(
    model: torch.nn.Module,
    config,
    *,
    should_quantize: Callable[[str], bool] | None = None,
) -> Generator[tuple[str, torch.Tensor]]:
    from .....checkpoint.dcp_checkpointer import ModelState
    from .....distributed.parallel_state import get_parallel_state, is_parallel_state_initialized

    cfg = config if config is not None else getattr(model, "config", None)
    fqn_to_index_mapping: dict[str, int] = getattr(model, "_veomni_fqn_to_index_mapping", None) or {}
    ps = get_parallel_state() if is_parallel_state_initialized() else None
    state = ModelState(model, parallel_state=ps).state_dict() if ps is not None else model.state_dict()

    ckpt_quant = (
        getattr(cfg, "_checkpoint_weight_quantization", None) or getattr(cfg, "weight_quantization", None)
        if cfg is not None
        else None
    )
    expert_export_dtype = (ckpt_quant or {}).get("expert_dtype") or getattr(cfg, "expert_dtype", "fp4") or "fp4"

    # When fqn_to_index_mapping was loaded without scale keys (or was None) but
    # the module originated from a quantized split checkpoint, populate scale
    # companions in fqn_to_index_mapping so save_hf_safetensor keeps them in the
    # same shard as their parent weight.
    quantized_linear_suffixes = (
        ".self_attn.wq_a",
        ".self_attn.wq_b",
        ".self_attn.wkv",
        ".self_attn.wo_a",
        ".self_attn.wo_b",
        ".indexer.wq_b",
        ".engram.wkv",
        ".shared_experts.gate_proj",
        ".shared_experts.up_proj",
        ".shared_experts.down_proj",
        ".main_proj",
    )
    quant_Linear_prefixes = {
        f"{name}.weight"
        for name, mod in model.named_modules()
        if type(mod).__name__ in ("DeepseekV41Linear", "DeepseekV41GroupedLinear")
        or (isinstance(mod, torch.nn.Linear) and name.endswith(quantized_linear_suffixes))
    }
    any_quantized = False
    for key in sorted(state):
        if key.endswith("_scale") and key[: -len("_scale")] in state:
            continue
        tensor = state[key]
        s_key = scale_key(key)
        already_has_scale = s_key in state
        wants_scale = (
            already_has_scale
            or (s_key in fqn_to_index_mapping)
            or (
                not fqn_to_index_mapping
                and ckpt_quant is not None
                and (tensor.ndim == 3 or key in quant_Linear_prefixes)
            )
        )
        if wants_scale and fqn_to_index_mapping and key in fqn_to_index_mapping and s_key not in fqn_to_index_mapping:
            fqn_to_index_mapping[s_key] = fqn_to_index_mapping[key]

        if wants_scale:
            any_quantized = True
            if already_has_scale:
                full_w = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
                s_tensor = state[s_key]
                full_s = s_tensor.full_tensor() if isinstance(s_tensor, DTensor) else s_tensor
                if should_quantize is not None and not should_quantize(key):
                    continue
                yield key, full_w
                yield s_key, full_s
                continue
            if tensor.ndim == 3:
                res = _quantize_expert_slab(tensor, expert_export_dtype, should_quantize=should_quantize, key=key)
                if res is None:
                    continue
                yield key, res[0]
                yield s_key, res[1]
                continue
            full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
            if should_quantize is not None and not should_quantize(key):
                continue
            weight, scale = quant_fp8_blockwise(full, (QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE))
            yield key, weight
            yield s_key, scale
            continue

        full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        if should_quantize is not None and not should_quantize(key):
            continue
        is_bf16_weight = key.endswith(("weight", ".gate_up_proj", ".down_proj")) or full.ndim == 3
        if is_bf16_weight and full.dtype == torch.float32:
            full = full.to(torch.bfloat16)
        elif not is_bf16_weight and full.dtype == torch.bfloat16:
            full = full.to(torch.float32)
        yield key, full

    if cfg is not None:
        cfg._export_strip_qat = True
        cfg._export_quantized = any_quantized


DeepseekV41DequantConverter.export_weights = DeepseekV41LlmConverter.export_weights


def create_deepseek_v41_llm_checkpoint_tensor_converter(model) -> DeepseekV41LlmConverter:
    """Dequantizes for the bf16 training graph; a quantized module only stacks released experts."""
    return DeepseekV41LlmConverter(model.config, dequantize=quantized_storage_dtype(model.config) is None)


def create_deepseek_v41_mtp_checkpoint_tensor_converter(model) -> DeepseekV41LlmConverter:
    """Dequant/stack converter scoped to ``model.mtp.*`` for ``deepseek_v41_mtp``."""
    return DeepseekV41LlmConverter(model.config, dequantize=quantized_storage_dtype(model.config) is None)


__all__ = [
    "FP4_E2M1_MAX",
    "FP4_VALUES",
    "FP8_E4M3_MAX",
    "QUANT_BLOCK_SIZE",
    "SCALE_DTYPE",
    "SCALE_FMT",
    "DeepseekV41DequantConverter",
    "DeepseekV41LlmConverter",
    "create_deepseek_v41_llm_checkpoint_tensor_converter",
    "create_deepseek_v41_mtp_checkpoint_tensor_converter",
    "dequant_converted_weight",
    "dequant_fp4_blockwise",
    "dequant_fp8_blockwise",
    "fp4_table",
    "fuse_gate_up",
    "is_quantized_weight",
    "quant_fp4_blockwise",
    "quant_fp8_blockwise",
    "quantized_storage_dtype",
    "remap_shrunk_checkpoint_key",
    "scale_key",
    "validate_deepinfer_gemm_ops",
    "split_block_shape",
    "stack_experts",
    "weight_name_from_scale_name",
]
