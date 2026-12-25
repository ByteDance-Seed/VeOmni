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

"""Pre-quantized FP8 inference block-diagonal grouped linear (``deepinfer``)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .....utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability, get_torch_device
from ..shared.deepinfer import (
    QUANT_BLOCK_SIZE,
    act_quant_ue8m0,
    has_triton,
    quantized_matmul_from_quantized_act,
    require_quantized_linear,
    tensor_version,
    ue8m0_to_fp32,
    validate_optional_bias,
)
from ..standard.deepinfer import SUPPORTED_DTYPES, _validate_recipe


def _get_sm100_grouped_sfb(weight_scale: Tensor, n_groups: int, out_per_group: int, hidden_dim: int) -> Tensor:
    import deep_gemm

    version = tensor_version(weight_scale)
    key = (
        version,
        n_groups,
        out_per_group,
        hidden_dim,
        weight_scale.device.index or 0,
    )
    cached = None if version is None else getattr(weight_scale, "_sm100_grouped_sfb_cache", None)
    if cached is None or cached[0] != key:
        with torch.inference_mode(False), torch.no_grad(), get_torch_device().device(weight_scale.device):
            scale_src = weight_scale.clone() if weight_scale.is_inference() else weight_scale
            sf_3d = ue8m0_to_fp32(scale_src).view(
                n_groups, out_per_group // QUANT_BLOCK_SIZE, hidden_dim // QUANT_BLOCK_SIZE
            )
            packed_sfb = deep_gemm.transform_sf_into_required_layout(
                sf_3d,
                mn=out_per_group,
                k=hidden_dim,
                recipe=(1, QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE),
                num_groups=n_groups,
                is_sfa=False,
            )
        if version is None:
            return packed_sfb
        cached = (key, packed_sfb)
        weight_scale._sm100_grouped_sfb_cache = cached
    return cached[1]


def wrapper(
    linear: nn.Module,
    x: Tensor,
    *,
    dtype: str = "fp8",
    block_size: int | None = None,
) -> Tensor:
    """Run a pre-quantized FP8 block-diagonal grouped projection over ``linear.n_groups`` groups.

    Dispatches across SM100 ``deep_gemm.fp8_einsum`` -> Triton batched FP8 GEMM ->
    per-group TileLang FP8 GEMM. Refuses BF16/unquantized projections, DTensors,
    and autograd inputs.
    """
    op_label = "linear/grouped/deepinfer"
    _validate_recipe(dtype, block_size, op_label)
    weight, scale = require_quantized_linear(linear, op_label)
    if x.requires_grad or weight.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only quantized op and does not support autograd.")

    n_groups = getattr(linear, "n_groups", None)
    if not isinstance(n_groups, int) or n_groups <= 0 or weight.shape[0] % n_groups != 0:
        raise ValueError(f"{op_label} weight shape {tuple(weight.shape)} is incompatible with n_groups={n_groups!r}.")
    out_per_group = weight.shape[0] // n_groups
    if out_per_group % QUANT_BLOCK_SIZE != 0:
        raise ValueError(
            f"{op_label} requires per-group output rows ({out_per_group}) to be divisible by {QUANT_BLOCK_SIZE}."
        )
    in_per_group = weight.shape[1]
    if x.ndim < 2 or x.shape[-2] != n_groups or x.shape[-1] != in_per_group:
        raise ValueError(f"{op_label} expected input shape [..., {n_groups}, {in_per_group}], got {tuple(x.shape)}.")
    if weight.device != x.device or scale.device != x.device:
        raise ValueError(f"{op_label} weight and weight_scale must be on the same device as input.")
    bias = validate_optional_bias(linear, weight.shape[0], x.device, op_label)

    input_shape = x.shape[:-2]
    scale_rows = out_per_group // QUANT_BLOCK_SIZE
    n_rows = x.numel() // (n_groups * in_per_group)
    if n_rows == 0:
        return x.new_empty(*input_shape, n_groups, out_per_group)

    if (
        IS_CUDA_AVAILABLE
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and get_gpu_compute_capability(x.device) == 100
        and in_per_group >= 128
        and in_per_group % 128 == 0
        and out_per_group >= 32
        and out_per_group % 32 == 0
        and bias is None
    ):
        try:
            import deep_gemm

            from ...moe_experts.shared.deepgemm import _require_process_device
        except ImportError:
            deep_gemm = None

        if (
            deep_gemm is not None
            and hasattr(deep_gemm, "fp8_einsum")
            and hasattr(deep_gemm, "transform_sf_into_required_layout")
        ):
            _require_process_device(x.device)
            flat_2d = x.reshape(n_rows, n_groups * in_per_group).contiguous()
            q_2d, s_2d = act_quant_ue8m0(flat_2d)
            sfa_2d = getattr(s_2d, "_sm100_sfa_packed", None)
            if sfa_2d is not None:
                packs_per_group = in_per_group // 128
                m_aligned = sfa_2d.stride(1)
                sfa_3d = torch.as_strided(
                    sfa_2d,
                    (n_rows, n_groups, packs_per_group),
                    (1, packs_per_group * m_aligned, m_aligned),
                )
                w_3d = weight.view(n_groups, out_per_group, in_per_group)
                sfb_3d = _get_sm100_grouped_sfb(scale, n_groups, out_per_group, in_per_group)
                out_3d = x.new_empty((n_rows, n_groups, out_per_group))
                with get_torch_device().device(x.device):
                    deep_gemm.fp8_einsum(
                        "bhr,hdr->bhd",
                        (q_2d.view(n_rows, n_groups, in_per_group), sfa_3d),
                        (w_3d, sfb_3d),
                        out_3d,
                        recipe=(1, 1, QUANT_BLOCK_SIZE),
                    )
                return out_3d.view(*input_shape, n_groups, out_per_group)

    grouped_t = x.reshape(-1, n_groups, in_per_group).transpose(0, 1).contiguous()
    q_all, s_all = act_quant_ue8m0(grouped_t.reshape(-1, in_per_group))
    if (
        IS_CUDA_AVAILABLE
        and has_triton()
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and in_per_group % QUANT_BLOCK_SIZE == 0
        and out_per_group % QUANT_BLOCK_SIZE == 0
    ):
        import triton

        from ..shared._deepinfer_triton import _batched_fp8_gemm_kernel

        out = x.new_empty(n_rows, n_groups, out_per_group)
        block_m = 16 if n_rows <= 16 else (32 if n_rows <= 32 else 64)
        block_n = min(128, max(32, triton.next_power_of_2(out_per_group)))
        grid = (triton.cdiv(n_rows, block_m) * triton.cdiv(out_per_group, block_n), n_groups)
        with get_torch_device().device(x.device):
            _batched_fp8_gemm_kernel[grid](
                q_all,
                s_all.view(torch.uint8),
                weight.contiguous(),
                scale.contiguous().view(torch.uint8),
                out,
                n_rows,
                G=n_groups,
                N=out_per_group,
                K=in_per_group,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=4,
                num_stages=3,
            )
        out = out.view(*input_shape, n_groups, out_per_group)
        return out if bias is None else out + bias.view(n_groups, out_per_group)

    q_all = q_all.view(n_groups, n_rows, in_per_group)
    s_all = s_all.view(n_groups, n_rows, -1)
    outputs = [
        quantized_matmul_from_quantized_act(
            q_all[group],
            s_all[group],
            weight[group * out_per_group : (group + 1) * out_per_group],
            scale[group * scale_rows : (group + 1) * scale_rows],
            x.dtype,
        )
        for group in range(n_groups)
    ]
    out = torch.stack(outputs, dim=1).reshape(*input_shape, n_groups, out_per_group)
    return out if bias is None else out + bias.view(n_groups, out_per_group)


__all__ = ["SUPPORTED_DTYPES", "wrapper"]
