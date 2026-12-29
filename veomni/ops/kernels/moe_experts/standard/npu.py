# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


"""standard MoE experts npu implementation."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from .....distributed.moe import cumsum_to_counts, dispatch_to_ep_class
from .....distributed.parallel_state import get_parallel_state
from .....utils import logging
from ..shared.activation import is_silu, is_tanh_gelu
from ..shared.swiglu import swiglu_oai


logger = logging.get_logger(__name__)


def _is_npu_tensor(tensor: Tensor) -> bool:
    """Return whether ``tensor`` lives on an NPU device."""
    return tensor.device.type == "npu"


def _can_rematerialize_expert_weight():
    """Avoid retaining a cast copy only when no saved-tensor hook is active.

    In particular, activation offload hooks must not copy an FSDP-managed
    unsharded FP32 parameter as though it were an activation. The hook query is
    private to PyTorch; unknown versions conservatively keep the original path.
    """
    try:
        return torch._C._autograd._top_saved_tensors_default_hooks(False) is None
    except Exception:  # noqa: BLE001 - unknown hook APIs must keep the existing path
        return False


def _npu_grouped_matmul(*args, **kwargs):
    """Call ``torch_npu.npu_grouped_matmul`` via a module seam for CPU tests."""
    import torch_npu

    return torch_npu.npu_grouped_matmul(*args, **kwargs)


class GmmFunction(torch.autograd.Function):
    """NPU grouped matmul with dgrad and wgrad."""

    @staticmethod
    def forward(ctx, x, weight, group_list, fp32_wgrad=False, rematerialize_weight=False):
        """Grouped matmul ``x @ weight`` per expert."""
        # Cast inside the autograd Function so its weight input stays FP32.
        # Casting before the Function would make autograd round its gradient
        # to BF16, even if the grouped GEMM itself returned FP32.
        ctx.fp32_wgrad = fp32_wgrad
        if fp32_wgrad and (weight.dtype != torch.float32 or x.dtype != torch.bfloat16):
            raise ValueError("FP32 expert wgrad requires FP32 expert weight and BF16 activations")
        compute_weight = weight.to(x.dtype) if ctx.fp32_wgrad else weight
        need_dx, need_dw = ctx.needs_input_grad[:2]
        ctx.rematerialize_weight = (
            need_dx and fp32_wgrad and rematerialize_weight and _can_rematerialize_expert_weight()
        )
        ctx.compute_weight_dtype = x.dtype
        saved_weight = weight if ctx.rematerialize_weight else compute_weight
        ctx.save_for_backward(x if need_dw else None, saved_weight if need_dx else None)
        ctx.group_list = group_list

        fwd_output = _npu_grouped_matmul(
            [x], [compute_weight], bias=None, group_list=group_list, split_item=2, group_type=0, group_list_type=1
        )[0]
        return fwd_output

    @staticmethod
    def backward(ctx, grad_output):
        """Compute only the grouped matmul gradients required by autograd."""
        input_tensor, weight = ctx.saved_tensors
        group_list = ctx.group_list

        grad_input = None
        if ctx.needs_input_grad[0]:
            if ctx.rematerialize_weight:
                weight = weight.to(ctx.compute_weight_dtype)
            grad_input = _npu_grouped_matmul(
                [grad_output],
                [weight.transpose(1, 2)],
                bias=None,
                group_list=group_list,
                split_item=2,
                group_type=0,
                group_list_type=1,
            )[0]

        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = _npu_grouped_matmul(
                [input_tensor.float().contiguous().T if ctx.fp32_wgrad else input_tensor.T],
                [grad_output.float() if ctx.fp32_wgrad else grad_output],
                bias=None,
                group_list=group_list,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]

            if ctx.fp32_wgrad and grad_weight.dtype != torch.float32:
                raise RuntimeError("FP32 expert weight-gradient GEMM did not return FP32")

        return (grad_input, grad_weight, None, None, None)[: len(ctx.needs_input_grad)]


def npu_group_gemm(x, weight, group_list, fp32_wgrad=False, rematerialize_weight=False):
    """Apply ``GmmFunction`` to ``(x, weight, group_list)``."""
    output = GmmFunction.apply(x, weight, group_list, fp32_wgrad, rematerialize_weight)
    return output


def _eager_clamped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Apply clamped SwiGLU with eager PyTorch operations."""
    gate, up = x.chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _fc1_weight(
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc1_1_2_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Resolve split vs merged fc1. Same contract as the eager wrapper."""
    has_merged = fc1_1_2_weight is not None
    has_split = fc1_1_weight is not None or fc1_2_weight is not None
    if has_split == has_merged:
        raise ValueError("Provide either split fc1 weights or merged fc1_1_2_weight, not both or neither.")
    if has_merged:
        return fc1_1_2_weight
    if fc1_1_weight is None or fc1_2_weight is None:
        raise ValueError("Split fc1 mode requires both fc1_1_weight and fc1_2_weight.")
    return torch.cat([fc1_1_weight, fc1_2_weight], dim=1)


def _is_triton_ascend_available() -> bool:
    """Return whether the installed Triton runtime includes the Ascend backend."""
    try:
        from triton._C import libtriton
    except ImportError:
        return False
    return hasattr(libtriton, "ascend")


def _clamped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Use Ascend Triton when available and preserve the eager training fallback."""
    if _is_triton_ascend_available():
        from ..shared.npu_clamped_swiglu import npu_triton_clamped_swiglu

        return npu_triton_clamped_swiglu(x, limit)

    return _eager_clamped_swiglu(x, limit)


def _swiglu(x: torch.Tensor, swiglu_limit: float | None, swiglu_alpha: float | None = None) -> torch.Tensor:
    """NPU SwiGLU, or the clamped path when ``swiglu_limit`` is set."""
    import torch_npu

    if swiglu_alpha is not None:
        gate, up = x.chunk(2, dim=-1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        return swiglu_oai(gate, up, swiglu_alpha)
    if swiglu_limit is None:
        return torch_npu.npu_swiglu(x, dim=-1)
    return _clamped_swiglu(x, swiglu_limit)


def _supports_gated_activation(
    activation: str,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
) -> bool:
    """Return whether the grouped-GEMM path computes this gated activation.

    SiLU keeps its clamped and SwiGLU-OAI options. Tanh GELU is supported without
    those SiLU-only options; other activations, including exact-erf ``gelu``, stay
    on the eager row. The wrapper uses this predicate for its fallback policy while
    ``_gated_activation`` uses it to reject direct calls the fused kernel cannot
    honor, so an unsupported option is never silently ignored.
    """
    return is_silu(activation) or (is_tanh_gelu(activation) and swiglu_limit is None and swiglu_alpha is None)


def _gated_activation(
    x: torch.Tensor,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
) -> torch.Tensor:
    """Apply the configured gated activation between the two grouped GEMMs.

    SiLU keeps the existing ``npu_swiglu`` / clamped / SwiGLU-OAI paths. Tanh GELU
    uses ``torch_npu.npu_gelu(approximate="tanh") * up``, which is bit-exact with
    PyTorch tanh-GELU; ``npu_fast_gelu`` is a different approximation and is not
    used. Unsupported activations or SiLU-only options raise consistently on any
    device and point callers back to ``moe_implementation='eager'``.
    """
    if is_silu(activation):
        return _swiglu(x, swiglu_limit, swiglu_alpha)
    if not _supports_gated_activation(activation, swiglu_limit, swiglu_alpha):
        raise ValueError(
            "Unsupported gated activation/options for the NPU fused MoE row: "
            f"activation={activation!r}, swiglu_limit={swiglu_limit!r}, swiglu_alpha={swiglu_alpha!r}; "
            "use moe_implementation='eager'."
        )
    import torch_npu

    gate, up = x.chunk(2, dim=-1)
    return torch_npu.npu_gelu(gate, approximate="tanh") * up


def _npu_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    activation: str = "silu",
    fp32_wgrad: bool = False,
) -> torch.Tensor:
    """NPU single-device fused MoE forward pass (non-EP).

    Accepts either split fc1 weights or a merged fc1_1_2_weight tensor.
    Weights are merged and transposed for the NPU group-gemm kernel.
    """
    import torch_npu

    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    permuted_hidden_states, row_ids_map = torch_npu.npu_moe_token_permute(
        hidden_states, selected_experts.to(torch.int32)
    )
    tokens_per_expert = torch.histc(selected_experts, bins=num_experts, min=0, max=num_experts)

    fc1_weight = _fc1_weight(fc1_1_weight, fc1_2_weight, fc1_1_2_weight).transpose(1, 2)
    intermediate_hidden_states = npu_group_gemm(
        permuted_hidden_states, fc1_weight, tokens_per_expert, fp32_wgrad, fc1_1_2_weight is not None
    )
    intermediate_activations = _gated_activation(intermediate_hidden_states, activation, swiglu_limit, swiglu_alpha)
    output = npu_group_gemm(intermediate_activations, fc2_weight.transpose(1, 2), tokens_per_expert, fp32_wgrad)
    # NPU unpermute applies routing after fc2. Equivalent for a biasless down
    # projection; bf16 rounding can differ from the pre-fc2 fused order.
    hidden_states = torch_npu.npu_moe_token_unpermute(output, row_ids_map, probs=routing_weights)
    return hidden_states


def _npu_expert_math(
    permute_tokens,
    cumsum,
    fc1_weight,
    fc2_weight,
    swiglu_limit=None,
    swiglu_alpha=None,
    activation="silu",
    fp32_wgrad=False,
    rematerialize_weight=False,
):
    """Two Ascend grouped GEMMs with the gated activation between them.

    Takes the shape ``dispatch_to_ep_class`` provides, so the all-to-all plumbing is
    shared with the other rows. No custom backward is needed: ``npu_group_gemm`` is
    Ascend's grouped matmul wrapped in ``GmmFunction``, which builds the graph itself.

    The shared helper hands over a *cumulative* count, but ``npu_group_gemm`` pins
    ``group_list_type=1`` -- per-group sizes, whose sum must equal the row count. So
    the running total is subtracted back out here, exactly as ``MLUGroupGemm`` does
    internally and ``_deepgemm_expert_math`` does explicitly.
    """
    counts = cumsum_to_counts(cumsum)
    intermediate = npu_group_gemm(permute_tokens, fc1_weight, counts, fp32_wgrad, rematerialize_weight)
    activated = _gated_activation(intermediate, activation, swiglu_limit, swiglu_alpha)
    return npu_group_gemm(activated, fc2_weight, counts, fp32_wgrad)


def _balanced_experts(tokens, gate, down, plan, group, gate_transfer, down_transfer, memory, limit, activation):
    host_counts = plan.tokens_per_local_physical_expert.sum(dim=0)
    counts = host_counts.to(tokens.device, dtype=torch.int64, non_blocking=True)
    if gate_transfer is None:
        intermediate = npu_group_gemm(tokens, gate.transpose(1, 2), counts)
        return npu_group_gemm(_swiglu(intermediate, limit), down.transpose(1, 2), counts)

    from .npu_ep_memory import balanced_group_gemm

    replica_gate = gate_transfer.wait()
    replica_down = down_transfer.wait()
    try:
        intermediate = balanced_group_gemm(
            tokens, gate, replica_gate, counts, host_counts, plan, group, gate_transfer, memory, npu_group_gemm
        )
        return balanced_group_gemm(
            _swiglu(intermediate, limit),
            down,
            replica_down,
            counts,
            host_counts,
            plan,
            group,
            down_transfer,
            memory,
            npu_group_gemm,
        )
    finally:
        try:
            gate_transfer.record_stream_use()
        finally:
            down_transfer.record_stream_use()


def npu_ep_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    ep_group: dist.ProcessGroup | None = None,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    activation: str = "silu",
    *,
    load_balancer=None,
    fp32_wgrad: bool = False,
) -> torch.Tensor:
    """NPU expert-parallel fused MoE forward pass.

    Accepts either split fc1 weights or a merged fc1_1_2_weight tensor. The all-to-all
    plumbing is shared with every other fused row; only the per-rank math is Ascend's.
    """
    if load_balancer is not None:
        if fp32_wgrad:
            raise ValueError("NPU EP load balancing does not support FP32 expert wgrad.")
        if not is_silu(activation) or swiglu_alpha is not None:
            raise ValueError("Qwen3.5 EP load balancing requires standard SwiGLU.")
        from .....distributed.moe.moe_layer import dispatch_to_ep_with_replicas

        if ep_group is None or ep_group is not get_parallel_state().ep_group:
            raise ValueError("NPU EP load balancing requires the active expert-parallel process group.")
        gate = fc1_1_2_weight if fc1_1_weight is None and fc1_2_weight is None else None
        return dispatch_to_ep_with_replicas(
            _balanced_experts,
            num_experts,
            routing_weights,
            selected_experts,
            hidden_states,
            gate,
            fc2_weight,
            load_balancer,
            swiglu_limit,
            "silu",
            token_permute_impl="torch_npu",
        )
    fc1_weight = _fc1_weight(fc1_1_weight, fc1_2_weight, fc1_1_2_weight).transpose(1, 2)
    return dispatch_to_ep_class(
        _npu_expert_math,
        num_experts,
        routing_weights,
        selected_experts,
        hidden_states,
        fc1_weight,
        fc2_weight.transpose(1, 2),
        swiglu_limit,
        swiglu_alpha,
        activation,
        fp32_wgrad,
        fc1_1_2_weight is not None,
        token_permute_impl="torch_npu",
    )


def npu_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,  # intentionally unused; see the del below
    swiglu_alpha: float | None = None,
    activation: str = "silu",
    *,
    load_balancer=None,
    fp32_wgrad: bool = False,
):
    """NPU fused MoE entry. Branches on EP."""
    # Router scores stay float32. Cast before the fused scale so the NPU GEMM
    # does not see an fp32 activation against bf16 weights.
    routing_weights = routing_weights.to(dtype=hidden_states.dtype)
    # ``assume_distinct_experts`` only tightens the grouped-GEMM ``max_M``
    # launch bound in the Triton backend. The NPU group GEMM has no such launch
    # bound to tighten, so the flag is a no-op here.
    del assume_distinct_experts
    # EP comm is outside the Function so all2all is not under no_grad.
    if get_parallel_state().ep_enabled:
        final_hidden_states = npu_ep_fused_moe_forward(
            num_experts,
            routing_weights,
            selected_experts,
            hidden_states,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            ep_group=get_parallel_state().ep_group,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            activation=activation,
            load_balancer=load_balancer,
            fp32_wgrad=fp32_wgrad,
        )
    else:
        if load_balancer is not None:
            raise ValueError("NPU EP load balancing requires expert parallelism.")
        final_hidden_states = _npu_fused_moe_forward(
            num_experts,
            routing_weights,
            selected_experts,
            hidden_states,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            activation=activation,
            fp32_wgrad=fp32_wgrad,
        )
    return final_hidden_states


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
    block_size: int = 128,
    dtype: str = "fp8",
    activation: str = "silu",
    load_balancer=None,
    fp32_wgrad: bool = False,
) -> Tensor:
    """Call the NPU fused MoE path. Empty weights are ``None``."""
    is_npu = _is_npu_tensor(hidden_states)
    if load_balancer is not None and not is_silu(activation):
        raise ValueError("NPU EP load balancing requires SiLU routed experts.")
    if load_balancer is not None and not is_npu:
        raise ValueError("NPU EP load balancing requires SiLU routed experts on NPU tensors.")
    if fp32_wgrad and not is_silu(activation):
        raise ValueError("FP32 expert wgrad requires a SiLU activation on the fused_npu MoE backend")
    if fp32_wgrad and not is_npu:
        raise ValueError("FP32 expert wgrad requires NPU tensors on the fused_npu MoE backend")
    supported = _supports_gated_activation(activation, swiglu_limit)
    if not is_npu or not supported:
        # The grouped path is NPU-only and computes SiLU (with its options) or tanh
        # GELU without them. The eager row runs the reference expert loop for CPU
        # tensors and unsupported activations/options, and owns the expert-parallel
        # dispatch those sharded weights need.
        from . import eager as _eager

        if is_npu:
            logger.warning_once(
                f"moe_experts/standard/fused_npu falls back to eager for "
                f"activation={activation!r}, swiglu_limit={swiglu_limit!r}"
            )
        return _eager.wrapper(
            hidden_states,
            routing_weights,
            selected_experts,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            fc1_1_2_weight,
            num_experts=num_experts,
            swiglu_limit=swiglu_limit,
            assume_distinct_experts=assume_distinct_experts,
            block_size=block_size,
            dtype=dtype,
            activation=activation,
        )
    del block_size, dtype
    # Empty tensor = unused layout. Registry args stay tensors.
    return npu_fused_moe_forward(
        num_experts,
        routing_weights,
        selected_experts,
        hidden_states,
        fc1_1_weight if fc1_1_weight.numel() else None,
        fc1_2_weight if fc1_2_weight.numel() else None,
        fc2_weight,
        fc1_1_2_weight if fc1_1_2_weight.numel() else None,
        swiglu_limit=swiglu_limit,
        assume_distinct_experts=assume_distinct_experts,
        activation=activation,
        load_balancer=load_balancer,
        fp32_wgrad=fp32_wgrad,
    )
