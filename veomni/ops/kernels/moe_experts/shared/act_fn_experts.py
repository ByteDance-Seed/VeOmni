# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Reference expert math for an activation a fused kernel cannot compute.

Every fused ``moe_experts`` row bakes SiLU into its grouped GEMM, so any other
activation -- including one ``veomni.ops.activation`` does not evaluate -- runs here.
This is the same per-expert loop the models used before the activation became a call
argument, moved into the family so the fallback belongs to a row instead of to seven
patched forwards.

Expert-parallel shards store only local rows on ``gate_up_proj``, so tokens must go
through the EP dispatch rather than being indexed by global expert id. That dispatch
stays in ``veomni.distributed.moe``; this module supplies the per-rank math.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn


__all__ = ["expert_parallel_size", "merged_experts_act_fn_forward"]

# Re-exported: the definition lives next to ``dispatch_to_ep_class``, which is what
# documents the axis. Kept here because this module is its natural caller.
from .....distributed.moe import expert_parallel_size  # noqa: E402


class _MergedExpertsActFnEP:
    """Local expert math on tokens already dispatched by EP."""

    @staticmethod
    def apply(
        permute_tokens: Tensor,
        cumsum: Tensor,
        gate_up_proj: Tensor,
        down_proj: Tensor,
        act_fn: Callable[[Tensor], Tensor],
        swiglu_limit: float | None = None,
    ) -> Tensor:
        """Run ``down(act_fn(gate) * up)`` on each local expert slice.

        Routing weights are applied later by ``tokens_post_all2all``.
        """
        # EP dispatch already computed these boundaries on the host for all-to-all.
        ends = getattr(cumsum, "_cpu_tolist", None)
        if ends is None:
            ends = cumsum.tolist()
        pieces: list[Tensor] = []
        start = 0
        for expert_idx, end in enumerate(ends):
            current_state = permute_tokens[start:end]
            start = end
            gate, up = nn.functional.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = _gated_expert_activation(gate, up, act_fn, swiglu_limit)
            current_hidden_states = nn.functional.linear(current_hidden_states, down_proj[expert_idx])
            pieces.append(current_hidden_states.to(permute_tokens.dtype))
        output = torch.cat(pieces, dim=0)
        # Empty ranks still have to keep ``permute_tokens`` on the graph so the
        # EP all-to-all backward runs on every rank.
        return output + permute_tokens * 0


def _gated_expert_activation(
    gate: Tensor,
    up: Tensor,
    act_fn: Callable[[Tensor], Tensor],
    swiglu_limit: float | None,
) -> Tensor:
    """Apply optional DSV4-style clamp, then ``act_fn(gate) * up``."""
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return act_fn(gate) * up


def merged_experts_act_fn_forward(
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    act_fn: Callable[[Tensor], Tensor],
    num_experts: int,
    swiglu_limit: float | None = None,
    fc1_1_proj: Tensor | None = None,
    fc1_2_proj: Tensor | None = None,
) -> Tensor:
    """Expert loop: ``down(act_fn(gate) * up)`` then routing weights.

    Expert-parallel shards store only local rows on ``gate_up_proj``. Those tokens must
    go through the same EP dispatch as the fused rows; indexing with global expert ids
    would read past the local shard. Optional ``swiglu_limit`` applies DeepSeek-V4's
    gate/up clamp first.

    ``fc1_1_proj`` / ``fc1_2_proj`` carry the split layout, for a caller whose weights
    are two tensors rather than one fused ``gate_up_proj``. Supplying them overrides
    ``gate_up_proj``, which is what the ``eager`` row does when its split tensors are
    non-empty. The EP branch concatenates them first: the dispatch is written against
    a single 3-D weight.
    """
    has_split = fc1_1_proj is not None and fc1_1_proj.numel() > 0
    if has_split:
        if fc1_2_proj is None or fc1_2_proj.numel() == 0:
            raise ValueError("Split fc1 mode requires both fc1_1_proj and fc1_2_proj.")
        if gate_up_proj.numel() > 0:
            # Both layouts supplied: the caller's intent is ambiguous (which one is the
            # model's weight?) and silently preferring one would hide a wiring bug.
            raise ValueError("Provide either split fc1 weights or merged gate_up_proj, not both.")
        gate_up_proj = torch.cat([fc1_1_proj, fc1_2_proj], dim=1)
    elif gate_up_proj.numel() == 0:
        # Neither layout supplied. Say so here: the shard check below compares
        # ``gate_up_proj.shape[0]`` against ``num_experts``, and on an empty tensor that
        # misfires as "sharded weights" instead of naming the real problem.
        raise ValueError("Provide either split fc1 weights or merged gate_up_proj, not neither.")

    local_experts = gate_up_proj.shape[0]
    if local_experts != num_experts:
        from .....distributed.moe import dispatch_to_ep_class

        ep_size = expert_parallel_size()
        if ep_size <= 1 or num_experts % ep_size or local_experts * ep_size != num_experts:
            raise ValueError(
                "the expert reference loop received expert-parallel sharded weights "
                f"(local {local_experts} vs global {num_experts}). Enable expert "
                "parallelism so tokens are dispatched to local experts."
            )
        return dispatch_to_ep_class(
            _MergedExpertsActFnEP,
            num_experts,
            top_k_weights,
            top_k_index,
            hidden_states,
            gate_up_proj,
            down_proj,
            act_fn,
            swiglu_limit,
        )

    # Keep empty microbatches on the graph so every rank runs backward.
    if top_k_index.numel() == 0:
        return hidden_states * 0

    final_hidden_states = hidden_states.new_zeros(hidden_states.shape)
    # Preserve the reference loop's (expert, top-k slot, token) order,
    # including repeated routes. Only the per-expert counts go to the host.
    num_tokens = top_k_index.shape[0]
    routes = top_k_index.T.reshape(-1)
    counts = routes.new_zeros(num_experts)
    counts.scatter_add_(0, routes, torch.ones_like(routes))
    order = routes.argsort(stable=True)
    slot_ids = order // num_tokens
    token_ids = order % num_tokens
    start = 0
    # Break the Dynamo graph directly on ``tolist()`` rather than ``.cpu().tolist()``;
    # tracing ``scatter_add_`` followed by a device-to-host ``.cpu()`` copy in Inductor
    # can miscompile the copy to read zeros before the scatter completes.
    for expert_idx, count in enumerate(counts.tolist()):
        if not count:
            continue
        top_k_pos = slot_ids[start : start + count]
        token_idx = token_ids[start : start + count]
        start += count
        current_state = hidden_states[token_idx]
        gate, up = nn.functional.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
        current_hidden_states = _gated_expert_activation(gate, up, act_fn, swiglu_limit)
        current_hidden_states = nn.functional.linear(current_hidden_states, down_proj[expert_idx])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states
