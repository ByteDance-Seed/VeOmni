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


from typing import Any, Callable, Optional

import torch
import torch.distributed as dist

from ...utils.device import is_nvidia_cuda_device
from ..parallel_state import get_parallel_state
from .comm import all_to_all
from .ep_load_balance import ExpertReplicaTransfer
from .ep_load_balance.chunk_permutation import ChunkPermutation
from .ep_load_balance.dispatch import _record_ep_balance, _validate_ep_balance_dispatch
from .moe_utils import alias_permute, compact_permute, compact_unpermute, sort_chunks_by_idxs


def _gather_ep_splits(
    num_local_tokens_per_expert: torch.Tensor,
    num_experts: int,
    ep_group: dist.ProcessGroup,
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    ep_size = ep_group.size()
    num_local_experts = num_experts // ep_size
    rank = dist.get_rank(ep_group)

    # gather all the number of tokens per expert from all ep ranks
    # [ep_size, num_experts]
    num_global_tokens_per_expert = torch.zeros(
        ep_size,
        num_local_tokens_per_expert.size(0),
        dtype=num_local_tokens_per_expert.dtype,
        device=num_local_tokens_per_expert.device,
    )
    dist.all_gather_into_tensor(num_global_tokens_per_expert, num_local_tokens_per_expert, group=ep_group)

    start_idx, end_idx = rank * num_local_experts, (rank + 1) * num_local_experts
    local_splits_gpu = num_local_tokens_per_expert.reshape(ep_size, num_local_experts).sum(dim=1)
    num_global_tokens_per_local_expert_gpu = num_global_tokens_per_expert[:, start_idx:end_idx].reshape(
        ep_size, num_local_experts
    )

    # Single host transfer for both input_splits and per-rank local expert counts
    meta_cpu = torch.cat([local_splits_gpu, num_global_tokens_per_local_expert_gpu.reshape(-1)], dim=0).cpu()
    input_splits = meta_cpu[:ep_size].tolist()
    num_global_tokens_per_local_expert = meta_cpu[ep_size:].view(ep_size, num_local_experts)
    output_splits = num_global_tokens_per_local_expert.sum(dim=1).tolist()
    num_global_sum_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(dim=0)

    return input_splits, output_splits, num_global_tokens_per_local_expert, num_global_sum_tokens_per_local_expert


def preprocess(
    expert_mask: Optional[torch.Tensor],
    num_experts: int,
    ep_group: dist.ProcessGroup,
    *,
    selected_experts: Optional[torch.Tensor] = None,
    routing_map: Optional[torch.Tensor] = None,
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    if routing_map is not None:
        # One row per non-zero ``(expert, token)`` entry; ``ne(0)`` deduplicates
        # repeated top-k/hash slots just as ``expert_mask.any(dim=1)`` did.
        num_local_tokens_per_expert = routing_map.ne(0).sum(dim=1)
    elif expert_mask is not None:
        # ``moe_token_permute(eager)`` folds top-k slots with ``expert_mask.sum(dim=1)``
        # and dispatches one row per non-zero ``(expert, token)`` entry while
        # ``moe_token_unpermute(eager)`` sums repeated slot weights via ``weights_idx``.
        # Count unique tokens per expert so duplicate top-k/hash slots do not overstate
        # split sizes.
        num_local_tokens_per_expert = expert_mask.any(dim=1).sum(dim=1)
    elif selected_experts is not None:
        # ``moe_token_permute(torch_npu)`` dispatches one row per ``(token, slot)``
        # entry without deduplicating repeated expert slots, so ``bincount`` matches
        # the permuted row counts directly and avoids materializing a 3-D ``one_hot``.
        num_local_tokens_per_expert = torch.bincount(selected_experts.reshape(-1), minlength=num_experts)
    else:
        raise ValueError("preprocess requires either expert_mask, routing_map, or selected_experts.")

    return _gather_ep_splits(num_local_tokens_per_expert, num_experts, ep_group)


def token_pre_all2all(
    hidden_states: torch.Tensor,
    expert_mask: Optional[torch.Tensor],
    num_experts: int,
    input_splits: torch.Tensor,
    output_splits: torch.Tensor,
    num_global_tokens_per_local_expert: torch.Tensor,
    ep_group: Optional[dist.ProcessGroup] = None,
    *,
    selected_experts: Optional[torch.Tensor] = None,
    routing_map: Optional[torch.Tensor] = None,
    token_permute_impl: str = "eager",
) -> torch.Tensor:
    from ...ops import VeomniOp

    hidden_dim = hidden_states.size(-1)
    hidden_states = hidden_states.reshape(-1, hidden_dim)
    org_hidden_states_shape = hidden_states.shape

    permute_kwargs = {"expert_mask": expert_mask, "num_experts": num_experts}
    if token_permute_impl == "eager":
        permute_kwargs["routing_map"] = routing_map
    local_permuted_hidden_states, local_input_permutation_mapping, routing_map = VeomniOp(
        "moe_token_permute", "standard", token_permute_impl
    )(hidden_states, selected_experts, **permute_kwargs)

    global_permuted_hidden_states = all_to_all(ep_group, local_permuted_hidden_states, output_splits, input_splits)

    # group tokens together by expert
    #
    # No explicit device sync is needed before this line, and it must not be added: the
    # ``.tolist()`` calls above (``input_splits``, and ``num_global_tokens_per_local_expert``
    # below) already force a host round-trip that drains the queued collectives. The
    # Ascend path this replaced had a ``stream_synchronize()`` because it computed its
    # per-expert counts from device tensors without leaving the device.
    num_local_experts = num_experts // ep_group.size()
    permute_order = torch.arange(num_experts).reshape(-1, num_local_experts).T.ravel().tolist()
    global_permuted_hidden_states = sort_chunks_by_idxs(
        global_permuted_hidden_states,
        num_global_tokens_per_local_expert.ravel(),
        permute_order,
    )

    return global_permuted_hidden_states, routing_map, local_input_permutation_mapping, org_hidden_states_shape


def expert_parallel_size() -> int:
    """The ``ep`` axis size, read without assuming the axis is named ``ep``.

    ``ParallelState.ep_enabled`` indexes ``extra_parallel_sizes["ep"]``
    unconditionally, and ``_init_parallel_state`` builds that dict from
    ``extra_parallel_names``. A state initialized with, say, ``("ple",)`` has no
    ``"ep"`` key, so asking whether expert weights are sharded raised
    ``KeyError: 'ep'`` -- which took out tests that never touch experts, because this
    check runs on every call. The question here is only "is expert parallelism on?",
    and a missing axis means no.
    """
    sizes = getattr(get_parallel_state(), "extra_parallel_sizes", None) or {}
    return sizes.get("ep", 1)


def cumsum_to_counts(cumsum: torch.Tensor) -> torch.Tensor:
    """Turn the cumulative expert bounds into per-expert row counts.

    ``dispatch_to_ep_class`` hands its ``ep_class`` a **cumsum**, but several grouped
    kernels want per-group sizes instead -- ``npu_group_gemm`` pins
    ``group_list_type=1``, and ``GroupedLayout.from_counts`` says so in its name. This is
    that conversion, kept in one place so the contract has a single encoding rather than
    one per kernel.
    """
    return cumsum - torch.cat([cumsum.new_zeros(1), cumsum[:-1]])


def dispatch_to_ep_class(
    ep_class: Callable[..., torch.Tensor],
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    *ep_class_args: Any,
    token_permute_impl: str = "eager",
) -> torch.Tensor:
    """Shared EP MoE plumbing: ``preprocess`` + ``token_pre_all2all`` + ``ep_class.apply`` + ``tokens_post_all2all``.

    Mirrors the EP branch of every fused MoE forward (``group_gemm_fused_moe_forward``,
    ``group_gemm_fused_lora_moe_forward``, ``group_gemm_fused_independent_lora_moe_forward``,
    Quack equivalents): the all-to-all dispatch + cumsum computation + combine
    pattern is identical regardless of which autograd ``ep_class`` is being
    called. Extracting it here keeps each call site to a single line and lets
    the EP plumbing evolve in lock-step across LoRA / non-LoRA paths.

    Args:
        ep_class: The per-rank expert math, either a caller-owned EP autograd
            ``Function`` or a plain callable. Typical Functions live in
            ``veomni.ops.kernels.moe_experts`` or ``moe_experts_lora``; a plain
            callable is for rows whose grouped matmul is already a ``Function`` of
            its own, so there is no derivative left to write (the Ascend and DeepGEMM
            rows). Either way it must accept ``(permute_tokens, cumsum,
            *ep_class_args)`` in that order and return a ``[T_local, H]``
            permuted-output tensor.

            Note that ``cumsum`` is a *cumulative* token count. A kernel wanting
            per-expert counts -- Ascend's ``group_list_type=1``, DeepGEMM's
            ``GroupedLayout.from_counts`` -- subtracts the running total back out
            itself; ``MLUGroupGemm`` does it inside its own forward.
        num_experts: total expert count ``E`` for this MoE layer (global on EP).
        routing_weights: ``[B*S, topk]`` per-(token, slot) routing weights —
            applied later by ``tokens_post_all2all`` → ``unpermute``.
        selected_experts: ``[B*S, topk]`` per-(token, slot) global expert ids.
        hidden_states: ``[B, S, H]`` (or ``[N, H]``) input activations.
        *ep_class_args: extra positional args forwarded to ``ep_class.apply``
            after ``permute_tokens`` and ``cumsum`` — typically the per-rank
            slice of base weights (and, for LoRA variants, LoRA tensors and
            scales).
        token_permute_impl: ``VeomniOp`` implementation name for the paired
            ``moe_token_permute`` / ``moe_token_unpermute`` ops. Defaults to
            ``"eager"`` (the ``routing_map`` + ``moe_unpermute`` path, keeping
            ``eager`` rows pure PyTorch even on NPU hosts and using Triton on
            NVIDIA CUDA). Ascend ``fused_npu`` callers pass ``"torch_npu"``.

    Returns:
        ``[B, S, H]`` (or ``[N, H]``) — same shape as ``hidden_states``.
    """
    ep_state = get_parallel_state()
    from ...ops.kernels.moe_experts.shared.token_permute import build_routing_map

    routing_map_seed = build_routing_map(selected_experts, num_experts) if token_permute_impl == "eager" else None
    input_splits, output_splits, num_global_tokens_per_local_expert, num_global_sum_tokens_per_local_expert = (
        preprocess(
            expert_mask=None,
            num_experts=num_experts,
            ep_group=ep_state.ep_group,
            selected_experts=selected_experts,
            routing_map=routing_map_seed,
        )
    )
    permute_tokens, routing_map, local_input_permutation_mapping, org_hidden_states_shape = token_pre_all2all(
        hidden_states=hidden_states,
        expert_mask=None,
        num_experts=num_experts,
        input_splits=input_splits,
        output_splits=output_splits,
        num_global_tokens_per_local_expert=num_global_tokens_per_local_expert,
        ep_group=ep_state.ep_group,
        selected_experts=selected_experts,
        routing_map=routing_map_seed,
        token_permute_impl=token_permute_impl,
    )
    del routing_map_seed

    cpu_cumsum = torch.cumsum(num_global_sum_tokens_per_local_expert, dim=0)
    cumsum = cpu_cumsum.to(permute_tokens.device, non_blocking=True)
    cumsum._cpu_tolist = cpu_cumsum.tolist()

    # An `autograd.Function` class exposes the entry point as `apply`; anything else is
    # called directly. Keyed on the attribute rather than `isinstance(..., type)`, so a
    # class without `apply` reports that instead of being called as a constructor.
    entry = getattr(ep_class, "apply", None)
    final_permute_tokens = (
        entry(permute_tokens, cumsum, *ep_class_args) if entry else ep_class(permute_tokens, cumsum, *ep_class_args)
    )
    del permute_tokens

    return tokens_post_all2all(
        expert_outputs=final_permute_tokens,
        routing_weights=routing_weights,
        selected_experts=selected_experts,
        num_experts=num_experts,
        input_splits=input_splits,
        output_splits=output_splits,
        num_global_tokens_per_local_expert=num_global_tokens_per_local_expert,
        routing_map=routing_map,
        local_input_permutation_mapping=local_input_permutation_mapping,
        org_hidden_states_shape=org_hidden_states_shape,
        ep_group=ep_state.ep_group,
        token_permute_impl=token_permute_impl,
    )


def dispatch_to_ep_with_replicas(
    local_experts: Callable[..., torch.Tensor],
    num_experts: int,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    down: torch.Tensor,
    load_balancer: Any,
    swiglu_limit: float | None,
    activation: str,
    *,
    token_permute_impl: str | None = None,
) -> torch.Tensor:
    """Run a physical alias plan with a backend-owned expert computation."""
    from ...ops import VeomniOp

    plan = _validate_ep_balance_dispatch(num_experts, selected_experts, gate, down, load_balancer)
    _record_ep_balance(load_balancer, plan)
    group = load_balancer.ep_group
    memory = load_balancer.optimize_memory and gate.is_contiguous() and down.is_contiguous() and bool(plan.replicas)
    gate_transfer = down_transfer = None
    if plan.replicas:
        pool = load_balancer.buffer_pool if memory else None
        rank = dist.get_rank(group)
        gate_transfer = ExpertReplicaTransfer._start_validated(gate, plan, group, rank, pool)
        down_transfer = ExpertReplicaTransfer._start_validated(down, plan, group, rank, pool)

    physical_ids = plan.selected_physical_experts
    counts = plan.tokens_per_local_physical_expert
    tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
    output_shape = tokens.shape
    if token_permute_impl is not None:
        # Use the same reduction order as ordinary EP. Only the destination
        # expert changes, so the mapping still addresses the original top-k slots.
        tokens, mapping, routing_map = VeomniOp("moe_token_permute", "standard", token_permute_impl)(
            tokens, physical_ids, num_experts=counts.numel()
        )
    elif plan.replicas:
        routing = plan._host_routing if memory and plan._host_routing is not None else (physical_ids, selected_experts)
        tokens, mapping = alias_permute(tokens, *routing)
    else:
        tokens, mapping = compact_permute(tokens, physical_ids)
    exchanged = all_to_all(group, tokens, plan.output_splits, plan.input_splits)
    order = torch.arange(counts.numel()).reshape(counts.shape).T.ravel().tolist()
    chunk = None
    if is_nvidia_cuda_device(exchanged.device) or (memory and exchanged.device.type == "npu"):
        chunk = ChunkPermutation(counts.ravel(), order, exchanged.device)
        permuted = chunk.apply(exchanged)
    else:
        permuted = sort_chunks_by_idxs(exchanged, counts.ravel(), order)
    del tokens, exchanged

    expert_output = local_experts(
        permuted, gate, down, plan, group, gate_transfer, down_transfer, memory, swiglu_limit, activation
    )
    del permuted
    if chunk is None:
        reverse_order = torch.arange(counts.numel()).reshape(counts.shape[1], counts.shape[0]).T.ravel().tolist()
        expert_output = sort_chunks_by_idxs(expert_output, counts.T.ravel(), reverse_order)
    else:
        expert_output = chunk.apply(expert_output, inverse=True)
    returned = all_to_all(group, expert_output, plan.input_splits, plan.output_splits)
    if token_permute_impl is not None:
        return VeomniOp("moe_token_unpermute", "standard", token_permute_impl)(
            returned,
            mapping,
            routing_weights,
            selected_experts=physical_ids,
            routing_map=routing_map,
            num_experts=counts.numel(),
        )
    if plan.replicas:
        return VeomniOp("moe_unpermute", "alias")(returned, routing_weights, *mapping)
    return compact_unpermute(returned, routing_weights, output_shape, mapping)


def tokens_post_all2all(
    expert_outputs: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    num_experts: int,
    input_splits: torch.Tensor,
    output_splits: torch.Tensor,
    num_global_tokens_per_local_expert: torch.Tensor,
    routing_map: Optional[torch.Tensor],
    local_input_permutation_mapping: torch.Tensor,
    org_hidden_states_shape: torch.Size,
    ep_group: Optional[dist.ProcessGroup] = None,
    *,
    token_permute_impl: str = "eager",
) -> torch.Tensor:
    from ...ops import VeomniOp

    del org_hidden_states_shape
    # group tokens together by expert
    num_local_experts = num_experts // ep_group.size()
    unpermute_order = torch.arange(num_experts).reshape(num_local_experts, -1).T.ravel().tolist()
    expert_outputs = sort_chunks_by_idxs(
        expert_outputs,
        num_global_tokens_per_local_expert.T.ravel(),
        unpermute_order,
    )

    unpermute_outputs = all_to_all(ep_group, expert_outputs, input_splits, output_splits)

    return VeomniOp("moe_token_unpermute", "standard", token_permute_impl)(
        unpermute_outputs,
        local_input_permutation_mapping,
        routing_weights,
        selected_experts=selected_experts,
        routing_map=routing_map,
        num_experts=num_experts,
    )
