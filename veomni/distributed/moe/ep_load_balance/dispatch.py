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


"""Backend-neutral balanced-EP validation and physical telemetry."""

from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist

from ....utils.device import get_device_type
from ...parallel_state import get_parallel_state
from .replicas import EPBalancePlan, _Qwen3_5MoEEPLoadBalancer, _validate_executor_plan


def _validate_merged_expert_weights(gate_up_proj: Any, down_proj: Any) -> None:
    error = "EP load balancing requires compatible merged expert weights"
    if not isinstance(gate_up_proj, torch.Tensor) or gate_up_proj.ndim != 3:
        raise ValueError(f"{error}: gate_up_proj must be a 3-D tensor.")
    if not isinstance(down_proj, torch.Tensor) or down_proj.ndim != 3:
        raise ValueError(f"{error}: down_proj must be a 3-D tensor.")
    if gate_up_proj.shape[0] != down_proj.shape[0]:
        raise ValueError(f"{error}: gate_up_proj and down_proj must have the same expert-row count.")
    if gate_up_proj.shape[1] % 2 != 0:
        raise ValueError(f"{error}: gate_up_proj.shape[1] must be even.")
    if gate_up_proj.shape[1] != 2 * down_proj.shape[2]:
        raise ValueError(f"{error}: gate_up_proj.shape[1] must equal 2 * down_proj.shape[2].")
    if gate_up_proj.shape[2] != down_proj.shape[1]:
        raise ValueError(f"{error}: gate_up_proj.shape[2] must equal down_proj.shape[1].")
    if gate_up_proj.dtype != down_proj.dtype:
        raise ValueError(f"{error}: gate_up_proj and down_proj must have the same dtype.")
    if gate_up_proj.device != down_proj.device:
        raise ValueError(f"{error}: gate_up_proj and down_proj must be on the same device.")
    if gate_up_proj.layout != torch.strided or down_proj.layout != torch.strided:
        raise ValueError(f"{error}: gate_up_proj and down_proj must use the dense strided layout.")


def _validate_ep_balance_dispatch(
    num_experts: int,
    selected_experts: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    load_balancer: Any,
) -> EPBalancePlan:
    """Validate shared balanced-EP metadata before any replica transfer."""
    ep_group = get_parallel_state().ep_group
    if ep_group is None:
        raise ValueError("EP load balancing requires an active expert-parallel process group.")

    # Only the built-in planner validates the full histogram during construction.
    if type(load_balancer) is _Qwen3_5MoEEPLoadBalancer:
        return _build_plan(num_experts, selected_experts, gate_up_proj, down_proj, load_balancer, ep_group)

    # Use the layer dimensions even for malformed plans. At most one replica
    # per original slot bounds both count matrices and the ordered edge list.
    size = ep_group.size()
    widths = (2, 2 * num_experts, 2 * num_experts, 3 * num_experts)
    report = torch.full((sum(widths),), -1, device="cpu", dtype=torch.long)
    layout, sends, receives, replicas = report.split(widths)
    error = None
    try:
        plan = _build_plan(num_experts, selected_experts, gate_up_proj, down_proj, load_balancer, ep_group)
        plan, counts, local_counts = _validate_custom_plan(num_experts, selected_experts, gate_up_proj, plan, ep_group)
        slots = counts.shape[1]
        sends.view(size, -1)[:, :slots] = counts
        receives.view(size, -1)[:, :slots] = local_counts
        if plan.replicas:
            edges = [(r.source_expert, r.alias_expert, r.moved_tokens) for r in plan.replicas]
            replicas.view(-1, 3)[: len(edges)] = torch.tensor(edges, dtype=torch.long, device="cpu")
        layout[1] = int(plan._host_routing is not None)
        layout[0] = slots
    except Exception as exc:
        # Preserve the local diagnostic, but let every peer reach the same decision.
        error = exc

    # A failed local validation cannot supply the device for the group vote.
    if dist.get_backend(ep_group) != "gloo":
        report = report.to(get_device_type())
    gathered = report.new_empty(size * report.numel())
    dist.all_gather_into_tensor(gathered, report, group=ep_group)
    layouts, sent, received, edges = gathered.cpu().view(size, -1).split(widths, dim=1)
    if error is not None:
        raise error
    if (layouts[:, 0] < 0).any():
        raise ValueError("Another EP rank rejected its custom balance plan.")
    if not torch.equal(layouts, layouts[:1].expand_as(layouts)) or not torch.equal(edges, edges[:1].expand_as(edges)):
        raise ValueError("EP ranks disagree on the custom replica layout, order or moved_tokens.")
    # Compare [sender, receiver, slot] including the local diagonal.
    if not torch.equal(sent.view(size, size, -1), received.view(size, size, -1).transpose(0, 1)):
        raise ValueError("Custom plan receive counts do not match the sender's physical expert routes.")
    return plan


def _build_plan(num_experts, selected_experts, gate_up_proj, down_proj, load_balancer, ep_group):
    if getattr(load_balancer, "ep_group", None) is not ep_group:
        raise ValueError("load_balancer.ep_group must be the active expert-parallel process group.")
    if not callable(getattr(load_balancer, "build_plan", None)):
        raise TypeError("load_balancer must expose build_plan(selected_experts).")

    # A planner may gather routes itself. Let every rank enter that call even
    # when only one rank has malformed weights.
    input_error = None
    try:
        _validate_merged_expert_weights(gate_up_proj, down_proj)
        if gate_up_proj.shape[0] != num_experts // ep_group.size():
            raise ValueError(f"EP load balancing requires {num_experts // ep_group.size()} EP-local expert rows.")
    except ValueError as exc:
        input_error = exc
    if isinstance(load_balancer, _Qwen3_5MoEEPLoadBalancer):
        if num_experts != load_balancer.num_experts:
            input_error = ValueError("The load balancer and layer must have the same logical expert count.")
        plan = load_balancer.build_plan(selected_experts, _input_error=input_error)
    else:
        plan = load_balancer.build_plan(selected_experts)
    if input_error is not None:
        raise input_error
    return plan


def _validate_custom_plan(num_experts, selected_experts, gate_up_proj, plan, ep_group):
    if not isinstance(plan, EPBalancePlan):
        raise TypeError("load_balancer.build_plan must return an EPBalancePlan.")
    if plan.num_experts != num_experts:
        raise ValueError(f"The balance plan has {plan.num_experts} logical experts, expected {num_experts}.")
    rank = _validate_executor_plan(gate_up_proj, plan, ep_group)
    if tuple(plan.selected_physical_experts.shape) != tuple(selected_experts.shape):
        raise ValueError("The balance plan physical expert IDs must preserve selected_experts shape.")
    if plan.selected_physical_experts.device != selected_experts.device:
        raise ValueError("The balance plan physical expert IDs must stay on the selected_experts device.")
    if plan.selected_physical_experts.dtype != torch.long:
        raise TypeError("The balance plan physical expert IDs must use torch.long.")

    physical_slots_per_rank = plan.num_local_experts + (plan.max_replicas_per_rank if plan.replicas else 0)
    physical_num_experts = plan.ep_size * physical_slots_per_rank if plan.replicas else num_experts
    physical_ids = plan.selected_physical_experts.reshape(-1).cpu()
    if physical_ids.numel() and (
        int(physical_ids.min().item()) < 0 or int(physical_ids.max().item()) >= physical_num_experts
    ):
        raise ValueError(f"The balance plan physical expert IDs must be in [0, {physical_num_experts}).")

    physical_counts = plan.tokens_per_local_physical_expert.cpu()
    expected_counts_shape = (plan.ep_size, physical_slots_per_rank)
    if tuple(physical_counts.shape) != expected_counts_shape:
        raise ValueError(
            "The balance plan physical count matrix has shape "
            f"{tuple(physical_counts.shape)}, expected {expected_counts_shape}."
        )
    if physical_counts.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise TypeError("The balance plan physical count matrix must contain integers.")
    if bool((physical_counts < 0).any()):
        raise ValueError("The balance plan physical count matrix cannot contain negative values.")
    if not isinstance(plan.input_splits, tuple) or not isinstance(plan.output_splits, tuple):
        raise TypeError("The balance plan input and output splits must be exact tuples.")
    if len(plan.input_splits) != plan.ep_size or len(plan.output_splits) != plan.ep_size:
        raise ValueError("The balance plan input and output splits must each contain one entry per EP rank.")
    if any(not isinstance(split, int) or split < 0 for split in (*plan.input_splits, *plan.output_splits)):
        raise ValueError("The balance plan input and output splits must contain non-negative integers.")
    sent = torch.bincount(physical_ids, minlength=physical_num_experts).view(expected_counts_shape)
    if plan.input_splits != tuple(sent.sum(1).tolist()) or plan.output_splits != tuple(
        physical_counts.sum(1).tolist()
    ):
        raise ValueError("The balance plan input or output splits do not match its physical routing metadata.")
    before, after = plan.rank_loads_before, plan.rank_loads_after
    if len(before) != plan.ep_size or len(after) != plan.ep_size or sum(before) != sum(after):
        raise ValueError("The balance plan rank-load telemetry must conserve routed tokens across EP ranks.")

    # Counts cannot detect a permutation of two routes with different gate weights.
    logical = selected_experts.cpu()
    decoded = physical_ids
    if plan.replicas:
        owners = torch.full((plan.ep_size, physical_slots_per_rank), -1, dtype=torch.long, device="cpu")
        owners[:, : plan.num_local_experts] = torch.arange(num_experts, device="cpu").view(plan.ep_size, -1)
        for replica in plan.replicas:
            slot = plan.num_local_experts + replica.target_slot
            if type(replica.moved_tokens) is not int or replica.moved_tokens <= 0:
                raise ValueError("Replica moved_tokens must be a positive integer.")
            if rank == replica.target_rank and replica.moved_tokens != int(physical_counts[:, slot].sum()):
                raise ValueError("Replica moved_tokens does not match its target slot's receive count.")
            owners[replica.target_rank, slot] = replica.source_expert
        decoded = owners.flatten()[physical_ids]
    if (decoded < 0).any() or not torch.equal(decoded.view_as(logical), logical):
        raise ValueError("Each physical route must preserve its selected logical expert.")
    if plan._host_routing is not None:
        routes = (physical_ids.view_as(logical), logical) if selected_experts.device.type == "npu" else None
        plan = replace(plan, _host_routing=routes)
    return plan, sent, physical_counts


def _record_ep_balance(load_balancer: Any, plan: EPBalancePlan) -> None:
    from ....utils.moe_monitor import get_active_monitor

    monitor = get_active_monitor()
    record_ep_balance = getattr(monitor, "record_ep_balance", None)
    # Plans already contain all EP senders. The monitor later sums across the
    # FSDP/DP+SP group, which includes EP siblings in the supported topology.
    # Contribute each replicated plan once, not once per EP rank.
    if callable(record_ep_balance) and dist.get_rank(load_balancer.ep_group) == 0:
        record_ep_balance(
            load_balancer.layer_index,
            plan.rank_loads_before,
            plan.rank_loads_after,
            len(plan.replicas),
            sum(replica.moved_tokens for replica in plan.replicas),
        )
