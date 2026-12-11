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


"""Ascend low-precision grouped projections for routed SwiGLU experts via torchao-ascend."""

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from .....distributed.moe import dispatch_to_ep_class, expert_parallel_size
from ....torchao_ascend import grouped_projection
from ..shared.activation import is_silu
from .npu import _fc1_weight, _swiglu


def _expert_math(tokens, cumsum, fc1, fc2, project, limit):
    gate_up = project(tokens, fc1, cumsum)
    # Some NPU activation kernels require a non-empty launch. Keep the empty
    # fc1 output in the graph so an idle rank gets zero expert gradients.
    hidden = _swiglu(gate_up, limit) if tokens.shape[0] else gate_up[:, : fc2.shape[1]]
    return project(hidden, fc2, cumsum)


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
    weight_dtype: str | None = None,
    act_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
    dtype: str | None = None,
    activation: str = "silu",
) -> Tensor:
    """Run two grouped projections with cumulative local expert ends on either routing path."""
    # Only Triton uses ``assume_distinct_experts``; checkpoints like DeepSeek-V4
    # pass ``dtype=expert_dtype`` at the call site while this row takes explicit operand formats.
    del assume_distinct_experts, dtype
    if not is_silu(activation):
        raise ValueError(f"torchao_ascend routed experts require SiLU, got {activation!r}.")
    weights = (fc1_1_weight, fc1_2_weight, fc2_weight, fc1_1_2_weight)
    if any(isinstance(t, DTensor) for t in (hidden_states, routing_weights, selected_experts, *weights)):
        raise ValueError("torchao_ascend requires local tensors after FSDP unsharding.")
    if fc1_1_weight.numel() and fc1_2_weight.numel() and fc1_1_weight.shape != fc1_2_weight.shape:
        raise ValueError("torchao_ascend split expert gate and up weights must have identical shapes.")
    fc1 = _fc1_weight(
        fc1_1_weight if fc1_1_weight.numel() else None,
        fc1_2_weight if fc1_2_weight.numel() else None,
        fc1_1_2_weight if fc1_1_2_weight.numel() else None,
    )
    if fc2_weight.ndim != 3:
        raise ValueError("torchao_ascend down projection requires expert weights shaped [E,H,I].")
    local_experts, hidden_size, intermediate = fc2_weight.shape
    if any(size <= 0 or size % 32 for size in (hidden_size, intermediate)):
        raise ValueError("torchao_ascend expert hidden and intermediate widths must be positive multiples of 32.")
    if fc1.shape != (local_experts, 2 * intermediate, hidden_size) or hidden_states.shape[-1] != hidden_size:
        raise ValueError("Incompatible torchao_ascend expert gate/up, down or input dimensions.")
    project = grouped_projection(weight_dtype, act_dtype, grad_dtype, block_size)
    args = (fc1.transpose(1, 2), fc2_weight.transpose(1, 2), project, swiglu_limit)
    # Router scores can be FP32. Both grouped projections produce BF16.
    if selected_experts.shape != routing_weights.shape or selected_experts.ndim < 2:
        raise ValueError("torchao_ascend routing scores and expert ids must have matching token and top-k dimensions.")
    top_k = selected_experts.shape[-1]
    tokens = hidden_states.reshape(-1, hidden_size)
    indices = selected_experts.reshape(tokens.shape[0], top_k)
    probs = routing_weights.reshape_as(indices).to(torch.bfloat16)
    ep_size = expert_parallel_size()
    if local_experts * ep_size != num_experts:
        raise ValueError("torchao_ascend expects equal expert shards across the expert-parallel ranks.")
    if ep_size > 1:
        return dispatch_to_ep_class(_expert_math, num_experts, probs, indices, tokens, *args).reshape_as(hidden_states)

    if not tokens.shape[0]:
        ends = selected_experts.new_zeros(num_experts, dtype=torch.int64)
        return (_expert_math(tokens, ends, *args) + probs.sum()).reshape_as(hidden_states)

    import torch_npu

    permuted, mapping = torch_npu.npu_moe_token_permute(tokens, indices.to(torch.int32))
    # Ascend histc accepts integer expert ids, as in the fused_npu row.
    counts = torch.histc(indices, bins=num_experts, min=0, max=num_experts)
    ends = counts.cumsum(0, dtype=torch.int64)
    output = _expert_math(permuted, ends, *args)
    combined = torch_npu.npu_moe_token_unpermute(output, mapping, probs=probs)
    return combined.reshape_as(hidden_states)
