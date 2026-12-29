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

"""standard MoE experts Triton implementation.

Registered as ``fused_triton`` on GPU and MLU. Device is the registry fourth
key.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .....distributed.parallel_state import get_parallel_state
from ....activation import apply_activation
from ..shared import swiglu
from ..shared.activation import activation_backward, is_silu
from ..shared.scatter import compute_expert_scatter_index, compute_max_expert_tokens
from ..shared.swiglu import apply_swiglu_clamp


def _expert_activation(gate: Tensor, activation: str) -> Tensor:
    """Evaluate the configured activation, whichever name it is.

    ``fused_triton`` is the GPU default, so a config outside the four served names
    reaches it first. Refusing there would break models that ran fine before the
    activation became a call argument; ``ACT2FN`` resolves the same callable those
    models used, and this row does not quantize, so nothing is lost by evaluating it.
    """
    from ....activation import resolve, supports

    return apply_activation(gate, activation) if supports(activation) else resolve(activation)(gate)


class TritonFusedMoeExpertFunction(torch.autograd.Function):
    """Non-EP Triton fused experts with split fc1 weights."""

    @staticmethod
    def forward(
        ctx,
        num_experts,
        gate_weights,
        expert_index,
        hidden_states,
        fc1_1_weight,
        fc1_2_weight,
        fc2_weight,
        swiglu_limit=None,
        assume_distinct_experts=False,
        activation="silu",
    ):
        # MOE Step 3: dispatch input tokens to the experts
        # result shape is (batch_size * sequence_len * topk, hidden_size)
        # MOE Step 3-1: compute the token num for each expert
        # splits shape (num_experts)
        """Scatter, split fc1 GEMMs, SwiGLU, fc2, gather."""
        from ..shared.dispatch import expert_histogram, moe_scatter, moe_weighted_gather
        from ..shared.group_gemm import group_gemm_same_nk, same_nk_tile_schedule

        splits = expert_histogram(expert_index, num_experts)

        # MOE Step 3-2: compute the each token's index in result
        # scatter_index shape (batch_size * sequence_len, topk)
        # ``argsort().argsort()`` is two O(N log N) sorts back-to-back; the second
        # is only inverting a permutation of [0..N) and can be done in O(N).
        # ``compute_expert_scatter_index`` inlines that.
        _, scatter_index = compute_expert_scatter_index(expert_index)

        # MOE Step 3-3: compute the result, select tokens by scatter_index, and put them together
        # scatter_output shape (batch_size * sequence_len * topk, hidden_size)
        scatter_output = moe_scatter(hidden_states, scatter_index)

        # MOE Step 4: compute linear layer 1-1
        # Not consistent.
        cumsum_t = torch.cumsum(splits, dim=0)
        # ``max_M`` is the per-expert launch bound of the grouped GEMM: the grid
        # walks ``cdiv(max_M, BLOCK_M)`` row-tiles for *every* expert and each
        # tile early-exits once it passes that expert's real row count. So
        # ``max_M`` only has to be ``>= max_e counts[e]`` to stay correct, and
        # any slack over that just wastes launched (early-returning) tiles.
        #
        # With standard top-k routing (``torch.topk`` over the router logits)
        # every token picks ``top_k`` *distinct* experts, so a given expert
        # receives at most one row per token: ``max_e counts[e] <= T`` where
        # ``T = expert_index.shape[0]`` is the token count. A caller that has
        # verified its router is distinct opts in with
        # ``assume_distinct_experts=True`` to use ``T`` instead of the full
        # scattered row count ``T * top_k`` (``scatter_output.shape[0]``),
        # shrinking the launched grid ``top_k``x on the M dimension. The default
        # is ``False`` (conservative ``T * top_k``): the grouped-GEMM output is
        # ``torch.empty`` and tiles past ``max_M`` never launch, so an unsafe
        # tight bound leaves uninitialized rows rather than zeros. Distinctness
        # is a per-router property, so ``T`` must be opted into explicitly (e.g.
        # DeepSeek-V4's learned top-k layers) and hash-style routers keep the
        # conservative default. See ``compute_max_expert_tokens``.
        max_expert_tokens = compute_max_expert_tokens(expert_index, expert_index.shape[1], assume_distinct_experts)
        tile_cumsum, tile_total_M = same_nk_tile_schedule(cumsum_t, scatter_output.shape[0])
        fc1_1_output = group_gemm_same_nk(
            a=scatter_output,
            b=fc1_1_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            transpose_a=False,
            transpose_b=True,
            tile_cumsum=tile_cumsum,
            tile_total_M=tile_total_M,
        )

        # MOE Step 6: compute linear layer 1-2
        # fc1_2_output shape is (batch_size * sequence_len * topk, ffn_dim)
        fc1_2_output = group_gemm_same_nk(
            a=scatter_output,
            b=fc1_2_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            transpose_a=False,
            transpose_b=True,
            tile_cumsum=tile_cumsum,
            tile_total_M=tile_total_M,
        )

        # MOE Step 5a: gpt-oss-style clamped SwiGLU. No-op when swiglu_limit
        # is None. Saved tensors use the clamped values so
        # backward recomputation stays consistent.
        fc1_1_output, fc1_2_output, mask_fc1_1, mask_fc1_2 = apply_swiglu_clamp(
            fc1_1_output, fc1_2_output, swiglu_limit
        )

        # MOE Step 5: apply the model's activation to linear layer 1-1.
        # fc1_1_activation shape is (batch_size * sequence_len * topk, ffn_dim).
        # The activation travels with the call because it is a property of the
        # model, and it is evaluated through ``veomni.ops.activation`` so its
        # backward matches HF's own autograd bit for bit.
        fc1_1_activation = _expert_activation(fc1_1_output, activation)

        # MOE Step 7: compute final result of linear layer 1
        fc1_activation = fc1_1_activation * fc1_2_output

        # MOE Step 8-10: compute linear layer 2 before applying routing weights so
        # the BF16 down-projection sees the same unweighted activation as EP, then
        # fuse weighting and top-k gather without materializing [T * topk, H].
        fc2_output = group_gemm_same_nk(
            a=fc1_activation,
            b=fc2_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            transpose_a=False,
            transpose_b=True,
            tile_cumsum=tile_cumsum,
            tile_total_M=tile_total_M,
        )
        expert_output = moe_weighted_gather(fc2_output, gate_weights, scatter_index)

        # reshape the output with input shape
        output = expert_output.reshape(hidden_states.shape)

        ctx.num_experts = num_experts
        ctx.swiglu_limit = swiglu_limit
        ctx.activation = activation
        ctx.tile_prefix_total = tile_total_M
        ctx.save_for_backward(
            gate_weights,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            hidden_states,
            scatter_index,
            scatter_output,
            cumsum_t,
            fc1_1_output,
            fc1_2_output,
            fc1_activation,
            fc2_output,
            mask_fc1_1 if mask_fc1_1 is not None else torch.empty(0, device=hidden_states.device),
            mask_fc1_2 if mask_fc1_2 is not None else torch.empty(0, device=hidden_states.device),
            tile_cumsum,
        )

        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Split-fc1 grads through gather/scatter and grouped GEMM."""
        from ..shared.dispatch import moe_gather, moe_weighted_gather_backward
        from ..shared.group_gemm import group_gemm_same_mn, group_gemm_same_nk

        (
            gate_weights,
            fc1_1_weight,
            fc1_2_weight,
            fc2_weight,
            hidden_states,
            scatter_index,
            scatter_output,
            cumsum_t,
            fc1_1_output,
            fc1_2_output,
            fc1_activation,
            fc2_output,
            mask_fc1_1,
            mask_fc1_2,
            tile_cumsum,
        ) = ctx.saved_tensors
        tile_total_M = ctx.tile_prefix_total
        swiglu_limit = ctx.swiglu_limit
        hidden_dim = grad_output.shape[-1]
        grad_output = grad_output.reshape(-1, hidden_dim)

        # MOE Step 8-10: fused weighted-gather backward computes scattered
        # grad_fc2_output and router grad_gate_weight without an intermediate
        # [T * topk, H] unweighted gradient buffer.
        grad_fc2_output, grad_gate_weight = moe_weighted_gather_backward(
            grad_output,
            fc2_output,
            gate_weights,
            scatter_index,
            need_weights_grad=ctx.needs_input_grad[1],
        )
        # ``max_M`` for grouped GEMM is a per-expert launch bound. Duplicate
        # top-k routes can make one expert receive more rows than the original
        # token count, so the total scattered row count is a safe bound.
        num_scattered_tokens = grad_fc2_output.shape[0]

        # MOE Step 9
        # dgrad
        grad_fc1_activation = group_gemm_same_nk(
            a=grad_fc2_output,
            b=fc2_weight,
            cumsum_M=cumsum_t,
            max_M=num_scattered_tokens,
            transpose_b=False,
            tile_cumsum=tile_cumsum,
            tile_total_M=tile_total_M,
        )

        # wgrad
        grad_fc2_weight = None
        if fc2_weight.requires_grad:
            grad_fc2_weight = torch.empty_like(fc2_weight)
            group_gemm_same_mn(
                a=grad_fc2_output,
                b=fc1_activation,
                c=grad_fc2_weight,
                cumsum_K=cumsum_t,
                max_K=num_scattered_tokens,
                transpose_a=True,
                transpose_b=False,
            )

        # Recompute during backward through the same path forward used.
        fc1_1_activation = _expert_activation(fc1_1_output, ctx.activation)

        # MOE Step 7
        grad_fc1_1_activation = grad_fc1_activation * fc1_2_output
        grad_fc1_2_output = fc1_1_activation * grad_fc1_activation

        # MOE Step 5a (backward): zero out gradients in the saturated SwiGLU
        # clamp regions; mirrors ``torch.clamp`` autograd. No-op when
        # ``swiglu_limit`` is None (mask tensors are placeholders).
        if swiglu_limit is not None:
            grad_fc1_2_output.masked_fill_(~mask_fc1_2, 0)

        # MOE Step 6
        # grad_scatter_output_2 = torch.empty_like(scatter_output)

        # dgrad
        grad_scatter_output_2 = group_gemm_same_nk(
            a=grad_fc1_2_output,
            b=fc1_2_weight,
            cumsum_M=cumsum_t,
            max_M=num_scattered_tokens,
            transpose_b=False,
            tile_cumsum=tile_cumsum,
            tile_total_M=tile_total_M,
        )

        # wgrad
        grad_fc1_2_weight = None
        if fc1_2_weight.requires_grad:
            grad_fc1_2_weight = torch.empty_like(fc1_2_weight)
            group_gemm_same_mn(
                a=grad_fc1_2_output,
                b=scatter_output,
                c=grad_fc1_2_weight,
                cumsum_K=cumsum_t,
                max_K=num_scattered_tokens,
                transpose_a=True,
                transpose_b=False,
            )

        # MOE Step 5
        grad_fc1_1_output = activation_backward(grad_fc1_1_activation, fc1_1_output, ctx.activation)
        if swiglu_limit is not None:
            grad_fc1_1_output.masked_fill_(~mask_fc1_1, 0)

        # MOE Step 4
        # grad_scatter_output_1 = torch.empty_like(scatter_output)

        # dgrad
        grad_scatter_output_1 = group_gemm_same_nk(
            a=grad_fc1_1_output,
            b=fc1_1_weight,
            cumsum_M=cumsum_t,
            max_M=num_scattered_tokens,
            transpose_b=False,
            tile_cumsum=tile_cumsum,
            tile_total_M=tile_total_M,
        )

        # wgrad
        grad_fc1_1_weight = None
        if fc1_1_weight.requires_grad:
            grad_fc1_1_weight = torch.empty_like(fc1_1_weight)
            group_gemm_same_mn(
                a=grad_fc1_1_output,
                b=scatter_output,
                c=grad_fc1_1_weight,
                cumsum_K=cumsum_t,
                max_K=num_scattered_tokens,
                transpose_a=True,
                transpose_b=False,
            )

        # MOE Step 3
        # MOE Step 3-3
        grad_scatter_output = grad_scatter_output_1 + grad_scatter_output_2
        grad_hidden_states = moe_gather(grad_scatter_output, scatter_index)

        # MOE Step 3-2: no grad
        # MOE Step 3-1: no grad

        # reshape the result with input shape
        grad_hidden_states = grad_hidden_states.reshape(hidden_states.shape)

        return (
            None,  # num_experts
            grad_gate_weight,  # gate_weights
            None,  # expert_index
            grad_hidden_states,  # hidden_states
            grad_fc1_1_weight,  # fc1_1_weight
            grad_fc1_2_weight,  # fc1_2_weight
            grad_fc2_weight,  # fc2_weight
            None,  # swiglu_limit
            None,  # assume_distinct_experts
            None,  # activation
        )


def _use_hopper_narrow_same_nk(rows: Tensor, gate_up: Tensor, down: Tensor, experts: int) -> bool:
    """Select the narrow token tile for Hopper's small, high-expert-count BF16 GEMMs."""
    from .....utils.device import get_gpu_compute_capability, is_nvidia_cuda_device
    from ..shared import scheduling

    # Around 128 routed rows per expert, balanced batches have little padding to save.
    # Gate on the mean from shape metadata without reading the histogram.
    return (
        rows.dtype == gate_up.dtype == down.dtype == torch.bfloat16
        and experts >= 64
        and is_nvidia_cuda_device(rows.device)
        and not scheduling.must_use_shape_derived_bound()
        and rows.shape[0] <= experts * 96
        and rows.shape[-1] % 64 == 0
        and down.shape[-1] % 64 == 0
        and get_gpu_compute_capability(rows.device) == 90
    )


class MergedFc1TritonFusedMoeExpertFunction(torch.autograd.Function):
    """Fused MoE autograd function that natively accepts a merged fc1_1_2 weight [E, 2I, H].

    Uses a single group_gemm_same_nk call for fc1 instead of two separate calls,
    avoiding the split+contiguous copy when the caller already has merged weights.
    Eligible eager calls share a device prefix of same-NK row tiles across
    forward and backward; other calls retain the shape-derived launch bound.
    """

    @staticmethod
    def forward(
        ctx,
        num_experts,
        gate_weights,
        expert_index,
        hidden_states,
        fc1_1_2_weight,
        fc2_weight,
        swiglu_limit=None,
        assume_distinct_experts=False,
        activation="silu",
        swiglu_alpha=None,
        use_etap=False,
    ):
        """Scatter, merged fc1 GEMM, gated activation, fc2, gather."""
        from ..shared.dispatch import expert_histogram, moe_scatter, moe_weighted_gather
        from ..shared.group_gemm import group_gemm_same_nk, same_nk_tile_schedule

        splits = expert_histogram(expert_index, num_experts)
        _, scatter_index = compute_expert_scatter_index(expert_index)
        scatter_output = moe_scatter(hidden_states, scatter_index)

        cumsum_t = torch.cumsum(splits, dim=0)

        # Shape metadata remains a safe bound for unsupported schedules and
        # capture/compile. The optional prefix keeps routing counts on-device.
        max_expert_tokens = compute_max_expert_tokens(expert_index, expert_index.shape[1], assume_distinct_experts)

        # Single fc1 gemm: output shape [T, 2I]
        total_rows = scatter_output.shape[0]
        swap_ab = use_etap and _use_hopper_narrow_same_nk(scatter_output, fc1_1_2_weight, fc2_weight, num_experts)
        tile_cumsum, tile_total_M = same_nk_tile_schedule(cumsum_t, total_rows, swap_ab=swap_ab)
        ctx.swap_ab = swap_ab and tile_cumsum is not None
        fc1_output = group_gemm_same_nk(
            a=scatter_output,
            b=fc1_1_2_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            tile_cumsum=tile_cumsum,
            transpose_a=False,
            transpose_b=True,
            tile_total_M=tile_total_M,
            swap_ab=ctx.swap_ab,
        )

        # chunk is a view, no copy
        fc1_1_output, fc1_2_output = fc1_output.chunk(2, dim=-1)

        # gpt-oss-style clamped SwiGLU pre-activation. ``apply_swiglu_clamp``
        # creates new tensors when ``swiglu_limit is not None`` (so the saved
        # halves are independent of the underlying ``fc1_output`` storage);
        # otherwise it returns the original views and is a no-op.
        fc1_1_output, fc1_2_output, mask_fc1_1, mask_fc1_2 = apply_swiglu_clamp(
            fc1_1_output, fc1_2_output, swiglu_limit
        )

        # SiLU keeps the fused Triton kernel; any other activation is evaluated the
        # same way the split-fc1 forward does it, so ``forward`` and ``backward``
        # cannot disagree about which function was applied.
        if is_silu(activation):
            fc1_activation = swiglu.merged_swiglu_forward(fc1_1_output, fc1_2_output, swiglu_alpha)
        else:
            fc1_activation = _expert_activation(fc1_1_output, activation) * fc1_2_output

        fc2_output = group_gemm_same_nk(
            a=fc1_activation,
            b=fc2_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            tile_cumsum=tile_cumsum,
            transpose_a=False,
            transpose_b=True,
            tile_total_M=tile_total_M,
            swap_ab=ctx.swap_ab,
        )
        expert_output = moe_weighted_gather(fc2_output, gate_weights, scatter_index)
        output = expert_output.reshape(hidden_states.shape)

        ctx.num_experts = num_experts
        ctx.swiglu_limit = swiglu_limit
        ctx.activation = activation
        ctx.swiglu_alpha = swiglu_alpha
        ctx.max_expert_tokens = max_expert_tokens
        # These intermediates are cheap to recompute in backward and do not
        # need to remain live for the entire forward-to-backward interval.
        ctx.tile_prefix_total = tile_total_M
        ctx.save_for_backward(
            gate_weights,
            fc1_1_2_weight,
            fc2_weight,
            hidden_states,
            scatter_index,
            cumsum_t,
            fc1_1_output,
            fc1_2_output,
            fc2_output,
            mask_fc1_1 if mask_fc1_1 is not None else torch.empty(0, device=hidden_states.device),
            mask_fc1_2 if mask_fc1_2 is not None else torch.empty(0, device=hidden_states.device),
            tile_cumsum,
        )

        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Merged-fc1 grads through gather/scatter and grouped GEMM."""
        from ..shared.dispatch import moe_gather, moe_scatter, moe_weighted_gather_backward
        from ..shared.group_gemm import group_gemm_same_mn, group_gemm_same_nk

        (
            gate_weights,
            fc1_1_2_weight,
            fc2_weight,
            hidden_states,
            scatter_index,
            cumsum_t,
            fc1_1_output,
            fc1_2_output,
            fc2_output,
            mask_fc1_1,
            mask_fc1_2,
            tile_cumsum,
        ) = ctx.saved_tensors
        tile_total_M = ctx.tile_prefix_total
        swiglu_limit = ctx.swiglu_limit
        max_expert_tokens = ctx.max_expert_tokens
        hidden_dim = grad_output.shape[-1]
        grad_output = grad_output.reshape(-1, hidden_dim)

        # MOE Step 8-10: fused weighted-gather backward computes scattered
        # grad_fc2_output and router grad_gate_weight in a single pass.
        grad_fc2_output, grad_gate_weight = moe_weighted_gather_backward(
            grad_output,
            fc2_output,
            gate_weights,
            scatter_index,
            need_weights_grad=ctx.needs_input_grad[1],
        )
        # Same-MN weight gradients retain the total scattered row count as
        # their K bound; same-NK dgrad reuses the forward launch bound.
        num_scattered_tokens = grad_fc2_output.shape[0]

        # MOE Step 9 - dgrad
        grad_fc1_activation = group_gemm_same_nk(
            a=grad_fc2_output,
            b=fc2_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            tile_cumsum=tile_cumsum,
            transpose_b=False,
            tile_total_M=tile_total_M,
            swap_ab=ctx.swap_ab,
        )

        if is_silu(ctx.activation):
            fc1_activation, grad_fc1_output = swiglu.merged_swiglu_backward(
                fc1_1_output,
                fc1_2_output,
                grad_fc1_activation,
                mask_fc1_1 if swiglu_limit is not None else None,
                mask_fc1_2 if swiglu_limit is not None else None,
                ctx.swiglu_alpha,
            )
        else:
            gate_grad = activation_backward(grad_fc1_activation * fc1_2_output, fc1_1_output, ctx.activation)
            up_grad = grad_fc1_activation * _expert_activation(fc1_1_output, ctx.activation)
            # Gate on ``swiglu_limit``, not on the mask tensors: forward saves an
            # empty float tensor when clamping is off, so "is not None" is always
            # true and ``~`` would be applied to a float. Same check as the split
            # backward, which passes ``None`` through in that case.
            if swiglu_limit is not None:
                gate_grad.masked_fill_(~mask_fc1_1, 0)
                up_grad.masked_fill_(~mask_fc1_2, 0)
            fc1_activation = _expert_activation(fc1_1_output, ctx.activation) * fc1_2_output
            grad_fc1_output = torch.cat([gate_grad, up_grad], dim=-1)
        del grad_fc1_activation

        # MOE Step 9 - wgrad
        grad_fc2_weight = None
        if fc2_weight.requires_grad:
            grad_fc2_weight = torch.empty_like(fc2_weight)
            group_gemm_same_mn(
                a=grad_fc2_output,
                b=fc1_activation,
                c=grad_fc2_weight,
                cumsum_K=cumsum_t,
                max_K=num_scattered_tokens,
                transpose_a=True,
                transpose_b=False,
            )
        del fc1_activation, grad_fc2_output

        # MOE Step 4 - single dgrad for merged fc1
        grad_scatter_output = group_gemm_same_nk(
            a=grad_fc1_output,
            b=fc1_1_2_weight,
            cumsum_M=cumsum_t,
            max_M=max_expert_tokens,
            tile_cumsum=tile_cumsum,
            transpose_b=False,
            tile_total_M=tile_total_M,
            swap_ab=ctx.swap_ab,
        )

        # MOE Step 4 - single wgrad for merged fc1
        grad_fc1_1_2_weight = None
        if fc1_1_2_weight.requires_grad:
            # Reconstruct the routed input only when FC1 wgrad consumes it.
            scatter_output = moe_scatter(hidden_states, scatter_index)
            grad_fc1_1_2_weight = torch.empty_like(fc1_1_2_weight)
            group_gemm_same_mn(
                a=grad_fc1_output,
                b=scatter_output,
                c=grad_fc1_1_2_weight,
                cumsum_K=cumsum_t,
                max_K=num_scattered_tokens,
                transpose_a=True,
                transpose_b=False,
            )
            del scatter_output
        del grad_fc1_output

        # MOE Step 3
        grad_hidden_states = moe_gather(grad_scatter_output, scatter_index)
        grad_hidden_states = grad_hidden_states.reshape(hidden_states.shape)

        return (
            None,  # num_experts
            grad_gate_weight,  # gate_weights
            None,  # expert_index
            grad_hidden_states,  # hidden_states
            grad_fc1_1_2_weight,  # fc1_1_2_weight
            grad_fc2_weight,  # fc2_weight
            None,  # swiglu_limit
            None,  # assume_distinct_experts
            None,  # activation
            None,  # swiglu_alpha
            None,  # use_etap
        )


def _balanced_experts(tokens, gate, down, plan, group, gate_transfer, down_transfer, memory, limit, activation):
    from ..shared.ep import BalancedEPMergedFc1GroupGemm, EPMergedFc1GroupGemm

    cumsum = plan.tokens_per_local_physical_expert.sum(dim=0).cumsum(dim=0).to(tokens.device)
    if gate_transfer is None:
        return EPMergedFc1GroupGemm.apply(tokens, cumsum, gate, down, limit, activation, None)
    replica_gate = gate_transfer.wait()
    replica_down = down_transfer.wait()
    transfers = (gate_transfer, down_transfer) if memory else None
    return BalancedEPMergedFc1GroupGemm.apply(
        tokens, cumsum, gate, down, replica_gate, replica_down, plan, group, limit, activation, transfers
    )


def group_gemm_fused_moe_forward(
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    fc1_1_weight: torch.Tensor | None,
    fc1_2_weight: torch.Tensor | None,
    fc2_weight: torch.Tensor,
    fc1_1_2_weight: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,
    activation: str = "silu",
    swiglu_alpha: float | None = None,
    *,
    load_balancer=None,
    use_etap: bool = False,
):
    """Triton grouped-gemm fused MoE forward pass.

    Accepts either split fc1 weights (fc1_1_weight, fc1_2_weight) or a merged
    fc1_1_2_weight tensor.

    - Non-EP path: dispatches to ``MergedFc1TritonFusedMoeExpertFunction`` when
      merged weights are provided, or ``TritonFusedMoeExpertFunction`` when split
      weights are provided.  No format conversion is performed.
    - EP path: ``dispatch_to_ep_class`` plus local ``EPGroupGemm`` /
      ``EPMergedFc1GroupGemm``.

    ``swiglu_limit``: gpt-oss / DeepSeek-V4 style clamp on the SwiGLU
    pre-activations (``gate.clamp(max=L)``, ``up.clamp(min=-L, max=L)``).
    ``None`` disables the clamp with zero overhead for models that use standard
    SwiGLU.

    Router scores stay float32 even under FSDP2 bf16 compute. Cast them onto
    ``hidden_states.dtype`` before the fused scale so group-gemm does not see
    an fp32 activation.

    ``assume_distinct_experts``: whether every token routes to ``top_k``
    distinct experts (true for ``torch.topk``-gated routers). For non-EP
    forward shape-derived fallbacks, ``True`` permits ``max_M = T``;
    ``False`` uses ``T * top_k``. Eligible eager split/merged execution uses a
    device tile prefix without a host scalar read, including EP-local GEMMs.
    This flag does not change EP's original fallback row bounds.

    ``use_etap`` opts eligible non-EP merged calls into a swapped-operand tile.
    Split experts, expert parallelism and unsupported configurations keep the original tile.
    """
    if routing_weights.ndim != 2 or routing_weights.shape != selected_experts.shape:
        raise ValueError(
            "routing_weights must have 2-D shape [B*S, topk] matching selected_experts "
            f"{tuple(selected_experts.shape)}, got {tuple(routing_weights.shape)}."
        )
    routing_weights = routing_weights.to(dtype=hidden_states.dtype)
    if load_balancer is not None:
        if torch.version.hip is not None:
            raise ValueError("EP load balancing with fused_triton requires NVIDIA CUDA.")
        if swiglu_alpha is not None:
            raise ValueError("Qwen3.5 EP load balancing requires standard SwiGLU.")
        from .....distributed.moe.moe_layer import dispatch_to_ep_with_replicas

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
            activation,
        )
    # EP comm is outside the Function so all2all is not under no_grad.
    if get_parallel_state().ep_enabled:
        from .....distributed.moe import dispatch_to_ep_class
        from ..shared.ep import EPGroupGemm, EPMergedFc1GroupGemm

        if fc1_1_2_weight is not None:
            if fc1_1_weight is not None or fc1_2_weight is not None:
                raise ValueError("Provide either split fc1 weights or merged fc1_1_2_weight, not both.")
            final_hidden_states = dispatch_to_ep_class(
                EPMergedFc1GroupGemm,
                num_experts,
                routing_weights,
                selected_experts,
                hidden_states,
                fc1_1_2_weight,
                fc2_weight,
                swiglu_limit,
                activation,
                swiglu_alpha,
            )
        else:
            if fc1_1_weight is None or fc1_2_weight is None:
                raise ValueError("EP requires split fc1 weights (fc1_1_weight and fc1_2_weight).")
            final_hidden_states = dispatch_to_ep_class(
                EPGroupGemm,
                num_experts,
                routing_weights,
                selected_experts,
                hidden_states,
                fc1_1_weight,
                fc1_2_weight,
                fc2_weight,
                swiglu_limit,
                activation,
            )
    else:
        if fc1_1_2_weight is not None:
            if fc1_1_weight is not None or fc1_2_weight is not None:
                raise ValueError("Provide either split fc1 weights or merged fc1_1_2_weight, not both.")
            final_hidden_states = MergedFc1TritonFusedMoeExpertFunction.apply(
                num_experts,
                routing_weights,
                selected_experts,
                hidden_states,
                fc1_1_2_weight,
                fc2_weight,
                swiglu_limit,
                assume_distinct_experts,
                activation,
                swiglu_alpha,
                use_etap,
            )
        else:
            if fc1_1_weight is None or fc1_2_weight is None:
                raise ValueError("Split fc1 mode requires both fc1_1_weight and fc1_2_weight.")
            final_hidden_states = TritonFusedMoeExpertFunction.apply(
                num_experts,
                routing_weights,
                selected_experts,
                hidden_states,
                fc1_1_weight,
                fc1_2_weight,
                fc2_weight,
                swiglu_limit,
                assume_distinct_experts,
                activation,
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
    use_etap: bool = False,
) -> Tensor:
    """Call the Triton fused MoE Function. Empty weights are ``None``.

    This is the GPU default row, so a config outside the four served names reaches it
    first; the activation is evaluated from its name alone, through ATen for the served
    set and ``ACT2FN`` otherwise.
    """
    if not isinstance(use_etap, bool):
        raise TypeError("use_etap must be a boolean")
    del block_size, dtype
    # Empty tensor = unused layout. Registry args stay tensors.
    return group_gemm_fused_moe_forward(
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
        use_etap=use_etap,
    )
