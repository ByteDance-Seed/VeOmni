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

"""MAGI-2 dense and multi-head mixture-of-experts feed-forward layers."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from .configuration_magi2 import Magi2Config, Magi2MoEConfig
from .layers import ForwardContext, GroupedLinear, RMSNorm


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp_max(7.0)
    activated = gate * torch.sigmoid(gate * 1.702) * (1.0 + up.clamp(-7.0, 7.0))
    return activated.to(x.dtype)


def _grouped_linear(x: torch.Tensor, weight: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    # grouped_mm requires 16-byte row strides in both forward and backward. Only tiny models need padding.
    alignment = 16 // x.element_size()
    _, out_dim, in_dim = weight.shape
    pad_in, pad_out = -in_dim % alignment, -out_dim % alignment
    if pad_in or pad_out:
        x = F.pad(x, (0, pad_in))
        weight = F.pad(weight, (0, pad_in, 0, pad_out))
    output = F.grouped_mm(x, weight.transpose(1, 2), offs=ends)
    return output[:, :out_dim] if pad_out else output


class MlpNorm(RMSNorm):
    """Keep MLP normalization weights in FP32 without wrapping the MLP projections."""


class Magi2MLP(nn.Module):
    def __init__(self, config: Magi2Config, num_modality: int):
        super().__init__()
        hidden, intermediate = config.hidden_size, config.intermediate_size
        self.pre_norm = MlpNorm(config, hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        normalized = self.pre_norm(x, ctx.sizes)
        features = self.gate_up_proj(normalized, ctx.sizes)
        return self.down_proj(_swiglu(features), ctx.sizes)


class Magi2Router(nn.Module):
    """Route each head independently and return flat indices into the checkpoint's head-major expert bank."""

    def __init__(self, head_dim: int, config: Magi2MoEConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.route_scale = config.route_scale
        size = config.num_heads * config.num_experts
        self.weight = nn.Parameter(torch.empty(size, head_dim, dtype=torch.float32))
        self.register_buffer("expert_bias", self.weight.new_zeros(size))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight, std=self.weight.size(-1) ** -0.5)
        nn.init.zeros_(self.expert_bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heads = x.size(1)
        with torch.autocast(x.device.type, enabled=False) if not x.is_meta else nullcontext():
            weight = self.weight.float().view(heads, self.num_experts, -1)
            scores = torch.einsum("thd,hed->the", x.float(), weight).sigmoid()
        # Bias only affects which experts run. Their mixture uses the original sigmoid scores.
        ranked = scores + self.expert_bias.view(heads, self.num_experts)
        local_ids = ranked.topk(self.top_k, dim=-1).indices
        selected = scores.gather(-1, local_ids)
        weights = F.normalize(selected, p=1, dim=-1) * self.route_scale
        offsets = torch.arange(heads, device=x.device)[:, None] * self.num_experts
        return local_ids + offsets, weights


class Magi2Experts(nn.Module):
    """Dispatch token-head pairs to the selected experts without replicating expert matrices per token."""

    def __init__(self, width: int, config: Magi2MoEConfig):
        super().__init__()
        self.num_heads = config.num_heads
        if width % self.num_heads:
            raise ValueError("The routed width must be divisible by the number of MoE heads.")
        dim = width // config.num_heads
        count = config.num_heads * config.num_experts
        intermediate = config.expert_intermediate_size
        self.router = Magi2Router(dim, config)
        # VeOmni's empty-weight loader registers parameters on meta after construction.
        # Follow the already registered router to avoid a transient 16 GiB host allocation.
        device = self.router.weight.device
        self.W_gate_up = nn.Parameter(torch.empty(count, 2 * intermediate, dim, device=device))
        self.W_down = nn.Parameter(torch.empty(count, dim, intermediate, device=device))
        self.reset_parameters()

    def reset_parameters(self):
        for weight in (self.W_gate_up, self.W_down):
            nn.init.normal_(weight, std=weight.size(-1) ** -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        heads = x.unflatten(-1, (self.num_heads, -1))
        ids, weights = self.router(heads)
        rows = heads.flatten(0, 1).to(self.W_gate_up.dtype)
        # Sort once for both projections. Repeated offsets represent empty experts.
        sorted_ids, order = ids.flatten().sort(stable=True)
        expert_ids = torch.arange(self.W_gate_up.size(0), device=x.device)
        ends = torch.searchsorted(sorted_ids, expert_ids, right=True, out_int32=True)
        top_k = ids.size(-1)
        source = order // top_k
        # Gather each (token-head, slot) once. Backward then reduces the slots together instead of
        # rounding each addition into a shared BF16 gradient row.
        slots = rows.unsqueeze(1).expand(-1, top_k, -1)
        packed = slots[source, order % top_k]
        features = _grouped_linear(packed, self.W_gate_up, ends)
        values = _grouped_linear(_swiglu(features), self.W_down, ends)
        weighted = values.float() * weights.reshape(-1, 1).index_select(0, order)
        combined = torch.zeros_like(rows, dtype=torch.float32).index_add_(0, source, weighted)
        return combined.reshape_as(x).to(x.dtype)


class Magi2MoELayer(nn.Module):
    def __init__(self, config: Magi2Config):
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        width = moe.split_merge_intermediate_size or hidden
        shared = moe.shared_expert_intermediate_size
        specific = moe.modality_specific_expert_intermediate_size
        # Even layers with shared attention have three distinct MLP norms.
        self.pre_norm = MlpNorm(config, hidden, 3)
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, 3)
        self.modality_down_proj = GroupedLinear(specific, hidden, 3)
        self.split_linear = GroupedLinear(hidden, width)
        self.moe_mlp = Magi2Experts(width, moe)
        self.merge_linear = GroupedLinear(width, hidden)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        normalized = self.pre_norm(x, ctx.sizes)
        shared = self.shared_down_proj(_swiglu(self.shared_gate_up_proj(normalized)))
        features = self.modality_gate_up_proj(normalized, ctx.sizes)
        specific = self.modality_down_proj(_swiglu(features), ctx.sizes)
        split = self.split_linear(normalized)
        routed = self.merge_linear(self.moe_mlp(split))
        return routed + (shared + specific)
