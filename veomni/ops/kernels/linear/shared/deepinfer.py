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

"""Shared runtime helpers for the ``deepinfer`` pre-quantized inference rows.

Provides the 32-wide UE8M0 dynamic FP8 activation quantizer, three-tier GEMM
dispatch (SM100 ``deep_gemm`` -> Triton batched/grouped kernels -> TileLang
``fp8_gemm`` / ``fp4_gemm``), clamped SwiGLU + fused FP8 quantization, paired
weight-concatenation caching, and strict fail-fast quantized-module validation.

Optional GPU packages (``triton``, ``deep_gemm``, ``tilelang``) are imported
lazily so importing ``veomni`` stays free on hosts without them.
"""

from __future__ import annotations

import functools
import math

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from .....utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability, get_torch_device
from .....utils.import_utils import is_package_available
from ....activation import apply_activation, resolve, supports
from ....qat._hardware import require_tilelang_sm90


def fp8_gemm(*args, **kwargs):
    """Run the optional TileLang FP8 GEMM lazily."""
    require_tilelang_sm90()
    from ._deepinfer_tilelang import fp8_gemm as impl

    return impl(*args, **kwargs)


def fp4_gemm(*args, **kwargs):
    """Run the optional TileLang FP8xFP4 GEMM lazily."""
    require_tilelang_sm90()
    from ._deepinfer_tilelang import fp4_gemm as impl

    return impl(*args, **kwargs)


#: Block width along the reduction (and FP8 output) axis for ``deepinfer`` weights.
QUANT_BLOCK_SIZE = 32
#: Scale format for ``deepinfer``: power-of-two bare exponents.
SCALE_FMT = "ue8m0"
#: Storage dtype for bare power-of-two scales.
SCALE_DTYPE = torch.float8_e8m0fnu

_FP8_MAX = 448.0
_FP8_MAX_INV = 1.0 / _FP8_MAX


@functools.lru_cache(maxsize=1)
def has_triton() -> bool:
    """Whether Triton is discoverable (cached once to avoid per-call lookup overhead)."""
    return is_package_available("triton")


def validate_optional_bias(
    module: nn.Module,
    out_features: int,
    device: torch.device,
    op_label: str,
) -> Tensor | None:
    """Validate optional ``module.bias`` for a ``deepinfer`` inference-only projection.

    Raises:
        RuntimeError: when ``bias`` requires gradients.
        ValueError: when ``bias`` has wrong shape or resides on a different device.
    """
    bias = getattr(module, "bias", None)
    if bias is None:
        return None
    if bias.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only quantized op and does not support autograd on bias.")
    if bias.shape != (out_features,) or bias.device != device:
        raise ValueError(f"{op_label} bias must have shape {(out_features,)} on the same device as input.")
    return bias


def require_quantized_linear(module: nn.Module, op_label: str) -> tuple[Tensor, Tensor]:
    """Validate and return ``(weight, weight_scale)`` for an FP8 ``deepinfer`` projection.

    Raises:
        ValueError: when ``module`` is a wrapped/adapter projection (such as LoRA)
            or lacks directly owned pre-quantized FP8 ``weight`` and
            ``SCALE_DTYPE`` ``weight_scale`` with matching 32x32 block shape.
        RuntimeError: when ``weight`` or ``weight_scale`` is a sharded ``DTensor``.
    """
    if not isinstance(module, nn.Linear) or hasattr(module, "base_layer"):
        raise ValueError(
            f"{op_label} cannot run on wrapped projection {type(module).__name__!r}: "
            "deepinfer reads the pre-quantized weight directly and would bypass adapter/wrapper "
            "forward logic (for example LoRA). Set linear_implementation='eager' for wrapped projections."
        )
    weight = module._parameters.get("weight")
    scale = module._parameters.get("weight_scale")
    if scale is None:
        scale = module._buffers.get("weight_scale")
    if not isinstance(weight, Tensor) or not isinstance(scale, Tensor):
        raise ValueError(
            f"{op_label} requires a pre-quantized projection directly owning `weight` and `weight_scale` "
            f"(got {type(module).__name__!r}). For BF16 weights, select 'eager', 'qat', "
            "'torchao', or 'deepgemm' instead."
        )
    if isinstance(weight, DTensor) or isinstance(scale, DTensor):
        raise RuntimeError(
            f"{op_label} received a sharded DTensor weight or scale from {type(module).__name__!r}: "
            "deepinfer expects whole per-rank dense weights."
        )
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"{op_label} requires a 2D float8_e4m3fn weight, got shape={tuple(weight.shape)} dtype={weight.dtype}."
        )
    if scale.ndim != 2 or scale.dtype != SCALE_DTYPE:
        raise ValueError(
            f"{op_label} requires a 2D {SCALE_DTYPE} weight_scale, got shape={tuple(scale.shape)} dtype={scale.dtype}."
        )
    expected_scale_shape = (
        math.ceil(weight.shape[0] / QUANT_BLOCK_SIZE),
        math.ceil(weight.shape[1] / QUANT_BLOCK_SIZE),
    )
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(
            f"{op_label} expected weight_scale shape {expected_scale_shape} for weight shape "
            f"{tuple(weight.shape)}, got {tuple(scale.shape)}."
        )
    return weight, scale


def ue8m0_to_fp32(scale: Tensor) -> Tensor:
    """Convert a ``float8_e8m0fnu`` (or ``uint8`` exponent) tensor to ``float32`` powers of two."""
    if scale.dtype == torch.float32:
        return scale
    return (scale.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)


def act_quant_ue8m0(rows: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize a 2D ``[M, K]`` activation into 32-wide FP8 blocks with UE8M0 scales.

    Uses fused Triton kernels on CUDA (producing SM100-packed ``int32`` scaling
    factors when ``K % 128 == 0``) and falls back to PyTorch math otherwise.
    Reuses ``rows._fp8_quant_cache`` when populated by a preceding fused norm
    or SwiGLU kernel.
    """
    cached = getattr(rows, "_fp8_quant_cache", None)
    if cached is not None and cached[0].shape[0] == rows.shape[0]:
        return cached
    features = rows.shape[-1]
    if features % QUANT_BLOCK_SIZE != 0:
        raise ValueError(f"deepinfer activation width {features} must be a multiple of {QUANT_BLOCK_SIZE}.")
    n_blocks = features // QUANT_BLOCK_SIZE
    n_rows = rows.shape[0]
    if n_rows == 0:
        return (
            rows.new_empty(0, features, dtype=torch.float8_e4m3fn),
            rows.new_empty(0, n_blocks, dtype=SCALE_DTYPE),
        )
    if (
        IS_CUDA_AVAILABLE
        and has_triton()
        and rows.is_cuda
        and rows.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        from ._deepinfer_triton import (
            _triton_act_quant_packed_ue8m0_kernel,
            _triton_act_quant_ue8m0_kernel,
        )

        z = rows.contiguous()
        q = torch.empty(z.shape, dtype=torch.float8_e4m3fn, device=z.device)
        s_u8 = torch.empty((n_rows, n_blocks), dtype=torch.uint8, device=z.device)
        if features % 128 == 0:
            n_packs = features // 128
            m_aligned = ((n_rows + 3) // 4) * 4
            s_packed_storage = torch.empty((n_packs, m_aligned), dtype=torch.int32, device=z.device)
            s_packed = torch.as_strided(s_packed_storage, (n_rows, n_packs), (1, m_aligned))
            with get_torch_device().device(z.device):
                _triton_act_quant_packed_ue8m0_kernel[(n_rows, n_packs)](
                    z, q, s_u8, s_packed_storage, m_aligned, N_PACKS=n_packs
                )
            s_scale = s_u8.view(SCALE_DTYPE)
            s_scale._sm100_sfa_packed = s_packed
            return q, s_scale
        with get_torch_device().device(z.device):
            _triton_act_quant_ue8m0_kernel[(n_rows, n_blocks)](z, q, s_u8, n_blocks, BLOCK_SIZE=QUANT_BLOCK_SIZE)
        return q, s_u8.view(SCALE_DTYPE)
    blocks = rows.float().reshape(n_rows, n_blocks, QUANT_BLOCK_SIZE)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scaled = (amax * _FP8_MAX_INV).contiguous()
    bits = scaled.view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127
    log2_ceil = exponent + ((bits & ((1 << 23) - 1)) != 0).to(torch.int32)
    scales = ((log2_ceil + 127) << 23).view(torch.float32)
    quantized = (blocks / scales).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return quantized.reshape(rows.shape).contiguous(), scales.reshape(n_rows, n_blocks).to(SCALE_DTYPE).contiguous()


def tensor_version(tensor: Tensor) -> int | None:
    """Return ``tensor._version`` for normal tensors, or ``None`` for inference tensors."""
    return None if tensor.is_inference() else tensor._version


def get_sm100_packed_sfb(weight: Tensor, scale: Tensor) -> Tensor:
    """Pre-pack and cache TMA-aligned ``int32`` weight scaling factors on ``scale`` for SM100 ``tcgen05``."""
    import deep_gemm

    w_gemm = weight if weight.dtype == torch.float8_e4m3fn else weight.view(torch.int8)
    n = w_gemm.shape[0]
    k = w_gemm.shape[1] * (2 if w_gemm.dtype == torch.int8 else 1)
    version = tensor_version(scale)
    key = (version, n, k, scale.device.index or 0)
    cached = None if version is None else getattr(scale, "_sm100_sfb_cache", None)
    if cached is None or cached[0] != key:
        gran_n = QUANT_BLOCK_SIZE if w_gemm.dtype == torch.float8_e4m3fn else 1
        with torch.inference_mode(False), torch.no_grad(), get_torch_device().device(scale.device):
            scale_src = scale.clone() if scale.is_inference() else scale
            packed_sfb = deep_gemm.transform_sf_into_required_layout(
                ue8m0_to_fp32(scale_src),
                mn=n,
                k=k,
                recipe=(1, gran_n, QUANT_BLOCK_SIZE),
                is_sfa=False,
            )
        if version is None:
            return packed_sfb
        cached = (key, packed_sfb)
        scale._sm100_sfb_cache = cached
    return cached[1]


def try_sm100_deepgemm_matmul(
    quantized_x: Tensor,
    x_scale: Tensor,
    weight: Tensor,
    scale: Tensor,
    out_dtype: torch.dtype,
) -> Tensor | None:
    """Run ``deep_gemm.fp8_fp4_gemm_nt`` with pre-packed ``int32`` SFs on SM100 ``tcgen05`` when eligible."""
    if (
        not IS_CUDA_AVAILABLE
        or not quantized_x.is_cuda
        or out_dtype not in (torch.bfloat16, torch.float32)
        or get_gpu_compute_capability(quantized_x.device) != 100
    ):
        return None
    w_gemm = weight if weight.dtype == torch.float8_e4m3fn else weight.view(torch.int8)
    k = quantized_x.shape[-1]
    n = w_gemm.shape[0]
    if k < 128 or k % 128 != 0 or n < 32 or n % 32 != 0:
        return None
    try:
        import deep_gemm

        from ...moe_experts.shared.deepgemm import _require_process_device
    except ImportError:
        return None
    if not (hasattr(deep_gemm, "fp8_fp4_gemm_nt") and hasattr(deep_gemm, "transform_sf_into_required_layout")):
        return None

    _require_process_device(quantized_x.device)
    out = quantized_x.new_empty(quantized_x.shape[0], n, dtype=out_dtype)
    sfb_packed = get_sm100_packed_sfb(weight, scale)
    sfa_packed = getattr(x_scale, "_sm100_sfa_packed", None)
    with get_torch_device().device(quantized_x.device):
        if sfa_packed is not None and sfa_packed.shape[0] == quantized_x.shape[0]:
            deep_gemm.fp8_fp4_gemm_nt(
                (quantized_x, sfa_packed),
                (w_gemm, sfb_packed),
                out,
                recipe=(1, 1, QUANT_BLOCK_SIZE),
            )
        else:
            deep_gemm.fp8_fp4_gemm_nt(
                (quantized_x, ue8m0_to_fp32(x_scale)),
                (w_gemm, sfb_packed),
                out,
                recipe=(1, 1, QUANT_BLOCK_SIZE),
            )
    return out


def quantized_matmul_from_quantized_act(
    quantized_x: Tensor,
    x_scale: Tensor,
    weight: Tensor,
    scale: Tensor,
    out_dtype: torch.dtype,
) -> Tensor:
    """Run one quantized GEMM over a pre-quantized 2D activation ``[M, K]``.

    Dispatches across three tiers: SM100 ``deep_gemm`` -> Triton batched/grouped
    FP8/FP4 kernels -> TileLang ``fp8_gemm`` / ``fp4_gemm``.
    """
    m = quantized_x.shape[0]
    if m == 0:
        return quantized_x.new_empty(0, weight.shape[0], dtype=out_dtype)
    deepgemm_out = try_sm100_deepgemm_matmul(quantized_x, x_scale, weight, scale, out_dtype)
    if deepgemm_out is not None:
        return deepgemm_out
    if (
        IS_CUDA_AVAILABLE
        and has_triton()
        and quantized_x.is_cuda
        and out_dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        import triton

        from ._deepinfer_triton import _batched_fp8_gemm_kernel, _grouped_fp8_fp4_gemm_kernel

        k = quantized_x.shape[-1]
        n = weight.shape[0]
        if weight.dtype == torch.float8_e4m3fn and k % QUANT_BLOCK_SIZE == 0 and n % QUANT_BLOCK_SIZE == 0:
            out = quantized_x.new_empty(m, n, dtype=out_dtype)
            block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
            max_bn = 32 if m <= 16 else 128
            block_n = min(max_bn, max(32, triton.next_power_of_2(n)))
            grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n), 1)
            with get_torch_device().device(quantized_x.device):
                _batched_fp8_gemm_kernel[grid](
                    quantized_x.contiguous(),
                    x_scale.contiguous().view(torch.uint8),
                    weight.contiguous(),
                    scale.contiguous().view(torch.uint8),
                    out,
                    m,
                    G=1,
                    N=n,
                    K=k,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=3,
                )
            return out
        if weight.dtype != torch.float8_e4m3fn and k % QUANT_BLOCK_SIZE == 0:
            out = quantized_x.new_empty(m, n, dtype=out_dtype)
            block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
            max_bn = 64 if m <= 16 else 128
            block_n = min(max_bn, max(32, triton.next_power_of_2(n)))
            grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n), 1)
            cumsum_1 = torch.tensor([m], dtype=torch.int64, device=quantized_x.device)
            with get_torch_device().device(quantized_x.device):
                _grouped_fp8_fp4_gemm_kernel[grid](
                    quantized_x.contiguous(),
                    x_scale.contiguous().view(torch.uint8),
                    weight.contiguous().view(torch.uint8),
                    scale.contiguous().view(torch.uint8),
                    out,
                    cumsum_1,
                    N=n,
                    K=k,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=3,
                )
            return out
    if weight.dtype == torch.float8_e4m3fn:
        return fp8_gemm(
            quantized_x,
            x_scale,
            weight,
            scale,
            scale_dtype=SCALE_DTYPE,
            block_size=QUANT_BLOCK_SIZE,
            out_dtype=out_dtype,
        )
    return fp4_gemm(
        quantized_x,
        x_scale,
        weight.view(torch.float4_e2m1fn_x2),
        scale,
        scale_dtype=SCALE_DTYPE,
        act_block_size=QUANT_BLOCK_SIZE,
        out_dtype=out_dtype,
    )


def quantized_matmul_rows(
    rows: Tensor,
    weight: Tensor,
    scale: Tensor,
    out_dtype: torch.dtype,
) -> Tensor:
    """Quantize a 2D activation ``[M, K]`` and multiply against a quantized weight."""
    quantized_x, x_scale = act_quant_ue8m0(rows)
    return quantized_matmul_from_quantized_act(quantized_x, x_scale, weight, scale, out_dtype)


def quantized_matmul(
    x: Tensor,
    weight: Tensor,
    scale: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Compute ``x @ weight.T`` with dynamic 32-wide FP8 activation quantization."""
    in_shape = x.shape
    target_dtype = x.dtype if out_dtype is None else out_dtype
    n_rows = x.numel() // in_shape[-1]
    if n_rows == 0:
        return x.new_empty(*in_shape[:-1], weight.shape[0], dtype=target_dtype)
    cached_q = getattr(x, "_fp8_quant_cache", None)
    if cached_q is not None and cached_q[0].shape[0] == n_rows:
        out = quantized_matmul_from_quantized_act(cached_q[0], cached_q[1], weight, scale, target_dtype)
        return out.view(*in_shape[:-1], weight.shape[0])
    rows = x.reshape(-1, in_shape[-1]).contiguous()
    out = quantized_matmul_rows(rows, weight, scale, target_dtype)
    return out.view(*in_shape[:-1], weight.shape[0])


def get_cat_weight_and_scale(linear_a: nn.Module, linear_b: nn.Module) -> tuple[Tensor, Tensor]:
    """Lazily concatenate and cache ``(weight, weight_scale)`` for two quantized linears sharing an input."""
    versions = (
        tensor_version(linear_a.weight),
        tensor_version(linear_b.weight),
        tensor_version(linear_a.weight_scale),
        tensor_version(linear_b.weight_scale),
    )
    if any(v is None for v in versions):
        with torch.inference_mode(False), torch.no_grad():
            w_cat = torch.cat([linear_a.weight.clone(), linear_b.weight.clone()], dim=0).contiguous()
            s_cat = torch.cat([linear_a.weight_scale.clone(), linear_b.weight_scale.clone()], dim=0).contiguous()
        return w_cat, s_cat
    key = (
        linear_a.weight.data_ptr(),
        linear_b.weight.data_ptr(),
        versions[0],
        versions[1],
        linear_a.weight_scale.data_ptr(),
        linear_b.weight_scale.data_ptr(),
        versions[2],
        versions[3],
    )
    cached = linear_a.__dict__.get("_paired_weight_cache")
    if cached is None or cached[0] != key:
        with torch.inference_mode(False), torch.no_grad():
            w_cat = torch.cat([linear_a.weight, linear_b.weight], dim=0).contiguous()
            s_cat = torch.cat([linear_a.weight_scale, linear_b.weight_scale], dim=0).contiguous()
        cached = (key, w_cat, s_cat)
        linear_a.__dict__["_paired_weight_cache"] = cached
    return cached[1], cached[2]


def clamped_swiglu(
    gate_up: Tensor,
    swiglu_limit: float | None,
    *,
    activation: str = "silu",
    fuse_fp8_quant: bool = True,
) -> Tensor:
    """Apply optional ``swiglu_limit`` clamp and ``act(gate) * up`` on a packed ``[..., 2*I]`` tensor.

    On CUDA with Triton and a SiLU activation, runs the fused Triton kernel and
    attaches ``_fp8_quant_cache`` when ``fuse_fp8_quant`` is true and ``I % 128 == 0``
    so the subsequent down projection skips re-quantizing the intermediate tensor.
    """
    is_silu_act = activation in ("silu", "swish")
    if (
        IS_CUDA_AVAILABLE
        and has_triton()
        and is_silu_act
        and gate_up.is_cuda
        and gate_up.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        import triton

        from ._deepinfer_triton import (
            _triton_clamped_swiglu_and_quant_kernel,
            _triton_clamped_swiglu_kernel,
        )

        z = gate_up.contiguous()
        intermediate = z.shape[-1] // 2
        out = z.new_empty(*z.shape[:-1], intermediate)
        size = out.numel()
        if size > 0:
            n_rows = size // intermediate
            if fuse_fp8_quant and intermediate % 128 == 0:
                n_packs = intermediate // 128
                m_aligned = ((n_rows + 3) // 4) * 4
                q_out = torch.empty((n_rows, intermediate), dtype=torch.float8_e4m3fn, device=z.device)
                s_u8 = torch.empty((n_rows, intermediate // 32), dtype=torch.uint8, device=z.device)
                s_packed_storage = torch.empty((n_packs, m_aligned), dtype=torch.int32, device=z.device)
                s_packed = torch.as_strided(s_packed_storage, (n_rows, n_packs), (1, m_aligned))
                with get_torch_device().device(z.device):
                    _triton_clamped_swiglu_and_quant_kernel[(n_rows, n_packs)](
                        z,
                        out,
                        q_out,
                        s_u8,
                        s_packed_storage,
                        m_aligned,
                        I=intermediate,
                        LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
                        HAS_LIMIT=swiglu_limit is not None,
                    )
                s_scale = s_u8.view(SCALE_DTYPE)
                s_scale._sm100_sfa_packed = s_packed
                out._fp8_quant_cache = (q_out, s_scale)
            else:
                with get_torch_device().device(z.device):
                    _triton_clamped_swiglu_kernel[(triton.cdiv(size, 1024),)](
                        z,
                        out,
                        size,
                        I=intermediate,
                        LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
                        HAS_LIMIT=swiglu_limit is not None,
                        BLOCK=1024,
                    )
        return out

    gate, up = gate_up.chunk(2, dim=-1)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    if supports(activation):
        return apply_activation(gate, activation) * up
    return resolve(activation)(gate) * up


__all__ = [
    "QUANT_BLOCK_SIZE",
    "SCALE_DTYPE",
    "SCALE_FMT",
    "act_quant_ue8m0",
    "clamped_swiglu",
    "fp4_gemm",
    "fp8_gemm",
    "get_cat_weight_and_scale",
    "get_sm100_packed_sfb",
    "has_triton",
    "quantized_matmul",
    "quantized_matmul_from_quantized_act",
    "quantized_matmul_rows",
    "require_quantized_linear",
    "tensor_version",
    "try_sm100_deepgemm_matmul",
    "ue8m0_to_fp32",
    "validate_optional_bias",
]
