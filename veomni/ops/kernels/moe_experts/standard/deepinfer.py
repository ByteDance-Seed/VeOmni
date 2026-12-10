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

"""Pre-quantized FP4 inference routed MoE experts (``deepinfer``)."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.tensor import DTensor

from .....distributed.moe import dispatch_to_ep_class
from .....distributed.parallel_state import get_parallel_state
from .....utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability, get_torch_device
from ...linear.shared.deepinfer import (
    QUANT_BLOCK_SIZE,
    SCALE_DTYPE,
    act_quant_ue8m0,
    clamped_swiglu,
    has_triton,
    quantized_matmul_from_quantized_act,
    ue8m0_to_fp32,
)


#: Formats supported by ``moe_experts/standard/deepinfer``.
SUPPORTED_DTYPES = ("fp4",)


class DeepInferEPExperts:
    """Local-expert FP4 GEMM execution for ``deepinfer`` (EP and non-EP).

    Dispatches across three tiers: SM100 ``deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous``
    -> Triton ``_grouped_fp8_fp4_gemm_kernel`` -> per-expert TileLang ``fp4_gemm``.
    Not an ``autograd.Function`` because pre-quantized FP4 slabs are inference-only.
    """

    @staticmethod
    def apply(
        permute_tokens: Tensor,
        cumsum: Tensor,
        gate_up: Tensor,
        gate_up_scale: Tensor,
        down: Tensor,
        down_scale: Tensor,
        apply_gate,
    ) -> Tensor:
        """Run ``[T_local, H]`` -> ``[T_local, H]`` grouped by local expert over FP4 slabs."""
        n_tokens = permute_tokens.shape[0]
        alloc_fn = torch.zeros if n_tokens <= 64 else torch.empty
        outputs = alloc_fn(
            n_tokens,
            down.shape[1],
            dtype=permute_tokens.dtype,
            device=permute_tokens.device,
        )
        if n_tokens == 0:
            return outputs

        triton_available = has_triton()
        boundaries = getattr(cumsum, "_cpu_tolist", None)
        use_triton_grouped = (
            IS_CUDA_AVAILABLE
            and triton_available
            and permute_tokens.is_cuda
            and permute_tokens.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and permute_tokens.shape[-1] % QUANT_BLOCK_SIZE == 0
            and down.shape[-1] % QUANT_BLOCK_SIZE == 0
        )
        if boundaries is None and not (use_triton_grouped and n_tokens <= 64):
            boundaries = cumsum.tolist()

        active_slices: list[tuple[int, int, int]] = []
        if boundaries is not None:
            start = 0
            for local_expert, end in enumerate(boundaries):
                end = int(end)
                if end > start:
                    active_slices.append((local_expert, start, end))
                    start = end
            if not active_slices:
                return outputs

        if (
            IS_CUDA_AVAILABLE
            and permute_tokens.is_cuda
            and n_tokens > 64
            and permute_tokens.dtype == torch.bfloat16
            and get_gpu_compute_capability(permute_tokens.device) == 100
            and permute_tokens.shape[-1] >= 128
            and permute_tokens.shape[-1] % 128 == 0
            and down.shape[-1] >= 128
            and down.shape[-1] % 128 == 0
        ):
            try:
                import deep_gemm

                from ..shared.deepgemm import GroupedLayout
            except ImportError:
                deep_gemm = None

            if deep_gemm is not None and hasattr(deep_gemm, "m_grouped_fp8_fp4_gemm_nt_contiguous"):
                counts = [0] * gate_up.shape[0]
                for local_expert, start, end in active_slices:
                    counts[local_expert] = end - start
                layout = GroupedLayout.from_counts(torch.tensor(counts, dtype=torch.int64), permute_tokens.device)
                p = layout.rows.numel()
                if p > 0:
                    valid = (layout.rows >= 0).unsqueeze(-1)
                    safe_rows = layout.rows.clamp_min(0).to(torch.int64)
                    zero = torch.zeros(1, dtype=permute_tokens.dtype, device=permute_tokens.device)
                    padded_in = torch.where(valid, permute_tokens.index_select(0, safe_rows), zero)
                    q_in, s_in = act_quant_ue8m0(padded_in)
                    gate_up_padded = permute_tokens.new_empty(p, gate_up.shape[1])
                    with get_torch_device().device(permute_tokens.device):
                        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                            (q_in, ue8m0_to_fp32(s_in)),
                            (gate_up.view(torch.int8), ue8m0_to_fp32(gate_up_scale)),
                            gate_up_padded,
                            layout.groups,
                            recipe_a=(1, QUANT_BLOCK_SIZE),
                            recipe_b=(1, QUANT_BLOCK_SIZE),
                        )
                    unpadded_gu = gate_up_padded.index_select(0, layout.unpad)
                    if getattr(gate_up, "_mega_moe_interleaved", False):
                        unpadded_gu = (
                            unpadded_gu.view(n_tokens, (gate_up.shape[1] // 2) // 8, 2, 8)
                            .transpose(1, 2)
                            .reshape(n_tokens, gate_up.shape[1])
                        )
                    gated = apply_gate(unpadded_gu)
                    padded_gated = torch.where(valid, gated.index_select(0, safe_rows), zero)
                    q_gated, s_gated = act_quant_ue8m0(padded_gated)
                    down_padded = permute_tokens.new_empty(p, down.shape[1])
                    with get_torch_device().device(permute_tokens.device):
                        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                            (q_gated, ue8m0_to_fp32(s_gated)),
                            (down.view(torch.int8), ue8m0_to_fp32(down_scale)),
                            down_padded,
                            layout.groups,
                            recipe_a=(1, QUANT_BLOCK_SIZE),
                            recipe_b=(1, QUANT_BLOCK_SIZE),
                        )
                    return down_padded.index_select(0, layout.unpad)

        q_tokens, s_tokens = act_quant_ue8m0(permute_tokens)
        gate_up_out = alloc_fn(
            n_tokens,
            gate_up.shape[1],
            dtype=permute_tokens.dtype,
            device=permute_tokens.device,
        )
        if use_triton_grouped:
            import triton

            from ...linear.shared._deepinfer_triton import _grouped_fp8_fp4_gemm_kernel

            max_m = max(end - start for _, start, end in active_slices) if active_slices else min(n_tokens, 16)
            is_sm100 = get_gpu_compute_capability(permute_tokens.device) == 100
            block_m = 16 if (max_m <= 16 or is_sm100) else (32 if max_m <= 32 else 64)
            max_bn = 64 if n_tokens <= 64 else 128
            n_experts = gate_up.shape[0]
            n1 = gate_up.shape[1]
            k1 = permute_tokens.shape[-1]
            block_n1 = min(max_bn, max(32, triton.next_power_of_2(n1)))
            grid1 = (triton.cdiv(max_m, block_m) * triton.cdiv(n1, block_n1), n_experts)
            cumsum_i64 = cumsum.to(torch.int64).contiguous()
            with get_torch_device().device(permute_tokens.device):
                _grouped_fp8_fp4_gemm_kernel[grid1](
                    q_tokens,
                    s_tokens.view(torch.uint8),
                    gate_up.contiguous().view(torch.uint8),
                    gate_up_scale.contiguous().view(torch.uint8),
                    gate_up_out,
                    cumsum_i64,
                    N=n1,
                    K=k1,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n1,
                    num_warps=4,
                    num_stages=3,
                )
            if getattr(gate_up, "_mega_moe_interleaved", False):
                gate_up_out = gate_up_out.view(n_tokens, (n1 // 2) // 8, 2, 8).transpose(1, 2).reshape(n_tokens, n1)
            gated = apply_gate(gate_up_out)
            q_gated, s_gated = act_quant_ue8m0(gated)
            n2 = down.shape[1]
            k2 = gated.shape[-1]
            block_n2 = min(max_bn, max(32, triton.next_power_of_2(n2)))
            grid2 = (triton.cdiv(max_m, block_m) * triton.cdiv(n2, block_n2), n_experts)
            with get_torch_device().device(permute_tokens.device):
                _grouped_fp8_fp4_gemm_kernel[grid2](
                    q_gated,
                    s_gated.view(torch.uint8),
                    down.contiguous().view(torch.uint8),
                    down_scale.contiguous().view(torch.uint8),
                    outputs,
                    cumsum_i64,
                    N=n2,
                    K=k2,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n2,
                    num_warps=4,
                    num_stages=3,
                )
            return outputs

        for local_expert, start, end in active_slices:
            gate_up_out[start:end] = quantized_matmul_from_quantized_act(
                q_tokens[start:end],
                s_tokens[start:end],
                gate_up[local_expert],
                gate_up_scale[local_expert],
                permute_tokens.dtype,
            )

        if getattr(gate_up, "_mega_moe_interleaved", False):
            gate_up_out = (
                gate_up_out.view(n_tokens, (gate_up.shape[1] // 2) // 8, 2, 8)
                .transpose(1, 2)
                .reshape(n_tokens, gate_up.shape[1])
            )
        gated = apply_gate(gate_up_out)
        q_gated, s_gated = act_quant_ue8m0(gated)
        for local_expert, start, end in active_slices:
            outputs[start:end] = quantized_matmul_from_quantized_act(
                q_gated[start:end],
                s_gated[start:end],
                down[local_expert],
                down_scale[local_expert],
                permute_tokens.dtype,
            )
        return outputs


def wrapper(
    hidden_states: Tensor,
    routing_weights: Tensor,
    selected_experts: Tensor,
    fc1_1_weight: Tensor,
    fc1_2_weight: Tensor,
    fc2_weight: Tensor,
    fc1_1_2_weight: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,
    dtype: str = "fp4",
    block_size: int | None = None,
    activation: str = "silu",
    fc1_1_2_scale: Tensor | None = None,
    fc2_scale: Tensor | None = None,
) -> Tensor:
    """Run routed MoE experts over pre-quantized packed FP4 (``torch.int8``) slabs.

    Refuses BF16/unquantized weights, missing scales, split fc1 weights,
    unsupported recipes, DTensors, and autograd inputs.
    """
    del assume_distinct_experts
    op_label = "moe_experts/standard/deepinfer"
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"{op_label} supports dtype={SUPPORTED_DTYPES} only, got {dtype!r}.")
    if block_size is not None and block_size != QUANT_BLOCK_SIZE:
        raise ValueError(
            f"{op_label} supports only block_size={QUANT_BLOCK_SIZE}, got {block_size}. "
            "The 32-wide UE8M0 group width is fixed by the pre-quantized expert scales."
        )
    if hidden_states.requires_grad or routing_weights.requires_grad:
        raise RuntimeError(f"{op_label} is an inference-only quantized op and does not support autograd.")
    if fc1_1_weight.numel() != 0 or fc1_2_weight.numel() != 0:
        raise ValueError(f"{op_label} requires merged gate/up weights (fc1_1_2_weight), not split fc1_1/fc1_2.")
    if not isinstance(fc1_1_2_scale, Tensor) or not isinstance(fc2_scale, Tensor):
        raise ValueError(
            f"{op_label} requires quantized FP4 expert weights with `fc1_1_2_scale` and `fc2_scale`. "
            "For BF16 expert weights, select 'eager', 'fused_triton', 'fused_quack', 'qat', or 'deepgemm'."
        )
    for tensor in (fc1_1_2_weight, fc2_weight, fc1_1_2_scale, fc2_scale):
        if isinstance(tensor, DTensor):
            raise RuntimeError(f"{op_label} received a sharded DTensor expert weight or scale.")
    if fc1_1_2_weight.dtype != torch.int8 or fc2_weight.dtype != torch.int8:
        raise ValueError(
            f"{op_label} requires packed FP4 weights stored as torch.int8, got "
            f"fc1_1_2_weight={fc1_1_2_weight.dtype}, fc2_weight={fc2_weight.dtype}."
        )
    if fc1_1_2_scale.dtype != SCALE_DTYPE or fc2_scale.dtype != SCALE_DTYPE:
        raise ValueError(
            f"{op_label} requires {SCALE_DTYPE} expert scales, got "
            f"fc1_1_2_scale={fc1_1_2_scale.dtype}, fc2_scale={fc2_scale.dtype}."
        )
    if fc1_1_2_weight.ndim != 3 or fc2_weight.ndim != 3:
        raise ValueError(f"{op_label} requires 3D expert weights [E, 2*I, H//2] and [E, H, I//2].")

    n_local, two_i, h_half = fc1_1_2_weight.shape
    n_local_2, hidden_dim, i_half = fc2_weight.shape
    if n_local != n_local_2 or two_i % 2 != 0:
        raise ValueError(
            f"{op_label} incompatible expert slab shapes: "
            f"fc1_1_2_weight={tuple(fc1_1_2_weight.shape)}, fc2_weight={tuple(fc2_weight.shape)}."
        )
    intermediate = two_i // 2
    if hidden_dim != 2 * h_half or intermediate != 2 * i_half:
        raise ValueError(
            f"{op_label} packed FP4 dimensions mismatch: expected hidden={2 * h_half} and "
            f"intermediate={2 * i_half}, got hidden={hidden_dim} and intermediate={intermediate}."
        )
    if hidden_dim % QUANT_BLOCK_SIZE != 0 or intermediate % QUANT_BLOCK_SIZE != 0:
        raise ValueError(
            f"{op_label} requires hidden ({hidden_dim}) and intermediate ({intermediate}) "
            f"divisible by {QUANT_BLOCK_SIZE}."
        )
    expected_fc1_scale = (n_local, 2 * intermediate, hidden_dim // QUANT_BLOCK_SIZE)
    expected_fc2_scale = (n_local, hidden_dim, intermediate // QUANT_BLOCK_SIZE)
    if tuple(fc1_1_2_scale.shape) != expected_fc1_scale or tuple(fc2_scale.shape) != expected_fc2_scale:
        raise ValueError(
            f"{op_label} expected scale shapes {expected_fc1_scale} and {expected_fc2_scale}, "
            f"got {tuple(fc1_1_2_scale.shape)} and {tuple(fc2_scale.shape)}."
        )
    if hidden_states.ndim != 2 or hidden_states.shape[1] != hidden_dim:
        raise ValueError(f"{op_label} requires 2D hidden_states [T, {hidden_dim}], got {tuple(hidden_states.shape)}.")
    if (
        selected_experts.ndim != 2
        or routing_weights.shape != selected_experts.shape
        or selected_experts.shape[0] != hidden_states.shape[0]
    ):
        raise ValueError(f"{op_label} routing_weights and selected_experts must have matching [T, top_k] shapes.")
    for tensor in (fc1_1_2_weight, fc2_weight, fc1_1_2_scale, fc2_scale, selected_experts, routing_weights):
        if tensor.device != hidden_states.device:
            raise ValueError(f"{op_label} all operands must be on the same device as hidden_states.")

    def _apply_gate(gate_up: Tensor) -> Tensor:
        return clamped_swiglu(gate_up, swiglu_limit, activation=activation, fuse_fp8_quant=True)

    ps = get_parallel_state()
    use_ep = ps.ep_enabled and num_experts > n_local
    if use_ep and n_local * ps.ep_size != num_experts:
        raise ValueError(
            f"{op_label} local experts ({n_local}) * ep_size ({ps.ep_size}) != num_experts ({num_experts})."
        )
    if not use_ep and n_local != num_experts:
        raise ValueError(f"{op_label} expert weight count ({n_local}) != num_experts ({num_experts}) without EP.")

    if use_ep and (torch.is_grad_enabled() or ps.sp_enabled or hidden_states.shape[0] > 64):
        return dispatch_to_ep_class(
            DeepInferEPExperts,
            num_experts,
            routing_weights.to(hidden_states.dtype),
            selected_experts,
            hidden_states,
            fc1_1_2_weight,
            fc1_1_2_scale,
            fc2_weight,
            fc2_scale,
            _apply_gate,
        )

    if hidden_states.shape[0] == 0:
        return torch.zeros_like(hidden_states)

    if use_ep:
        ep_rank = dist.get_rank(ps.ep_group)
        local_top_k = selected_experts - ep_rank * n_local
        flat_experts = local_top_k.reshape(-1)
        clamped_experts = torch.where((flat_experts >= 0) & (flat_experts < n_local), flat_experts, n_local)
    else:
        flat_experts = selected_experts.reshape(-1)
        clamped_experts = flat_experts.clamp(min=0, max=n_local)

    order = torch.argsort(clamped_experts, stable=True)
    if not torch.is_grad_enabled() and flat_experts.numel() <= 128 and n_local <= 512:
        expert_ids = torch.arange(n_local, device=hidden_states.device, dtype=clamped_experts.dtype)
        counts = (clamped_experts.unsqueeze(0) == expert_ids.unsqueeze(1)).sum(dim=1)
    else:
        counts = torch.bincount(clamped_experts, minlength=n_local + 1)[:n_local]

    token_indices = torch.div(order, selected_experts.shape[1], rounding_mode="floor")
    permuted_tokens = hidden_states.index_select(0, token_indices)
    cumsum = counts.cumsum(0)
    expert_outputs = DeepInferEPExperts.apply(
        permuted_tokens,
        cumsum,
        fc1_1_2_weight,
        fc1_1_2_scale,
        fc2_weight,
        fc2_scale,
        _apply_gate,
    )
    weights = routing_weights.reshape(-1).index_select(0, order).to(expert_outputs.dtype)
    valid_sorted = (clamped_experts.index_select(0, order) < n_local).unsqueeze(-1)
    weighted = (torch.where(valid_sorted, expert_outputs, 0) * weights[:, None]).to(hidden_states.dtype)
    out = torch.zeros_like(hidden_states).index_add_(0, token_indices, weighted)
    if use_ep:
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=ps.ep_group)
    return out


__all__ = ["SUPPORTED_DTYPES", "DeepInferEPExperts", "wrapper"]
