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

from typing import Any

import torch
import torch.distributed as dist

from ...parallel_state import get_parallel_state
from .replicas import EPBalancePlan, _Qwen3_5MoEEPLoadBalancer, build_ep_balance_plan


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

    # A bad input on one rank must still join the existing histogram exchange
    # so that every peer stops before any replica or token transfer.
    try:
        if type(load_balancer) is not _Qwen3_5MoEEPLoadBalancer:
            raise TypeError("EP load balancing requires the built-in Qwen3.5-MoE controller.")
        if load_balancer.ep_group is not ep_group:
            raise ValueError("load_balancer.ep_group must be the active expert-parallel process group.")
        if num_experts != load_balancer.num_experts:
            raise ValueError("The load balancer and layer must have the same logical expert count.")
        _validate_merged_expert_weights(gate_up_proj, down_proj)
        if gate_up_proj.shape[0] != num_experts // ep_group.size():
            raise ValueError(f"EP load balancing requires {num_experts // ep_group.size()} EP-local expert rows.")
    except (TypeError, ValueError) as exc:
        return build_ep_balance_plan(
            selected_experts, num_experts, ep_group, max_replicas_per_rank=1, _input_error=exc
        )

    return build_ep_balance_plan(
        selected_experts,
        num_experts,
        ep_group,
        load_balancer.max_replicas_per_rank,
        _retain_host_routing=load_balancer.optimize_memory,
    )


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
