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

"""Optional Hyper MegaMoE implementation of the standard expert contract."""

import os
from functools import lru_cache

import torch

from .....distributed.parallel_state import get_parallel_state


@lru_cache(maxsize=None)
def _executor(hidden, intermediate, experts, top_k, ep_group, split):
    from hyper_multicore import MegaMoeExperts
    from hyper_multicore.experimental import MegaMoeTuningOptions

    return MegaMoeExperts(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=experts,
        top_k=top_k,
        ep_group=ep_group,
        tuning_options=MegaMoeTuningOptions(dispatch_mode="push", dispatch_split=split, combine_split=split),
    )


def wrapper(
    hidden_states,
    routing_weights,
    selected_experts,
    fc1_1_weight,
    fc1_2_weight,
    fc2_weight,
    fc1_1_2_weight,
    *,
    num_experts,
    activation="silu",
    swiglu_limit=None,
    assume_distinct_experts=False,
    block_size=None,
    dtype=None,
):
    """Run merged BF16 SwiGLU experts using current model-owned local weights."""
    if activation not in ("silu", "swish") or swiglu_limit is not None:
        raise ValueError("Hyper MegaMoE currently supports unclamped SwiGLU experts.")
    if fc1_1_weight.numel() or fc1_2_weight.numel() or not fc1_1_2_weight.numel():
        raise ValueError("Hyper MegaMoE currently requires merged gate/up weights.")
    state = get_parallel_state()
    ep_group = state.ep_group if state.ep_enabled else None
    if ep_group is None:
        raise ValueError("Hyper MegaMoE requires EP > 1 with an initialized EP group.")
    if any(t.dtype != torch.bfloat16 for t in (hidden_states, fc1_1_2_weight, fc2_weight)):
        raise ValueError("Hyper MegaMoE requires BF16 hidden states and expert weights.")
    weights = tuple(
        weight.to_local() if hasattr(weight, "to_local") else weight for weight in (fc1_1_2_weight, fc2_weight)
    )
    experts = _executor(
        hidden_states.shape[-1],
        weights[0].shape[1] // 2,
        num_experts,
        selected_experts.shape[-1],
        ep_group,
        int(os.getenv("VEOMNI_MEGAMOE_SPLIT", "128")),
    )
    # Preserve VeOmni fused-NPU routing-weight rounding before MegaMoE conversion.
    probabilities = routing_weights.to(hidden_states.dtype).float().contiguous()
    return experts(hidden_states, selected_experts, probabilities, expert_weights=weights)
