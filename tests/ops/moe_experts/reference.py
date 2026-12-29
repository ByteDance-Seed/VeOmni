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

"""Independent PyTorch references shared by MoE and expert-parallel tests."""

import torch
import torch.nn.functional as F
from torch import Tensor


def _standard_expert_loop(
    hidden: Tensor,
    routing: Tensor,
    selected: Tensor,
    fc1_1: Tensor,
    fc1_2: Tensor,
    fc2: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None,
    route_before_fc2: bool,
    activation: str = "silu",
) -> Tensor:
    if activation in ("silu", "swish"):
        act = F.silu
    elif activation == "gelu_pytorch_tanh":
        act = lambda gate: F.gelu(gate, approximate="tanh")  # noqa: E731
    else:
        raise ValueError(f"unsupported reference activation {activation!r}")
    output = torch.zeros_like(hidden)
    expert_mask = F.one_hot(selected, num_classes=num_experts).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        idx = int(expert_idx[0].item())
        top_k_pos, token_idx = torch.where(expert_mask[idx])
        x = hidden[token_idx]
        gate = F.linear(x, fc1_1[idx])
        up = F.linear(x, fc1_2[idx])
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        intermediate = act(gate) * up
        routing_scale = routing[token_idx, top_k_pos, None]
        if route_before_fc2:
            expert_output = F.linear(intermediate * routing_scale, fc2[idx])
        else:
            expert_output = F.linear(intermediate, fc2[idx]) * routing_scale
        output.index_add_(0, token_idx, expert_output.to(output.dtype))
    return output


def standard_fused_reference(
    hidden: Tensor,
    routing: Tensor,
    selected: Tensor,
    fc1_1: Tensor,
    fc1_2: Tensor,
    fc2: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    activation: str = "silu",
) -> Tensor:
    """Evaluate standard MoE with pre-fc2 routing-weight order.

    Non-EP Quack multiplies routing onto the SwiGLU intermediate, then
    applies ``fc2``. Non-EP Triton uses ``standard_ep_reference`` (post-``fc2``
    routing order) to match EP combine and Hugging Face eager.
    """
    return _standard_expert_loop(
        hidden,
        routing,
        selected,
        fc1_1,
        fc1_2,
        fc2,
        num_experts=num_experts,
        swiglu_limit=swiglu_limit,
        route_before_fc2=True,
        activation=activation,
    )


def standard_ep_reference(
    hidden: Tensor,
    routing: Tensor,
    selected: Tensor,
    fc1_1: Tensor,
    fc1_2: Tensor,
    fc2: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    activation: str = "silu",
) -> Tensor:
    """Evaluate standard MoE with github/main EP combine order.

    ``EPGroupGemm`` finishes ``fc2`` without a routing scale. Combine then
    applies routing, matching ``tokens_post_all2all`` / ``unpermute``.
    """
    return _standard_expert_loop(
        hidden,
        routing,
        selected,
        fc1_1,
        fc1_2,
        fc2,
        num_experts=num_experts,
        swiglu_limit=swiglu_limit,
        route_before_fc2=False,
        activation=activation,
    )
