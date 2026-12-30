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

"""Eager joint attention for MAGI-2. The checkpoint uses partial rotary embeddings and a sink per query head."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from .configuration_magi2 import Magi2Config
from .layers import ForwardContext, GroupedLinear, RMSNorm


class FourierRope(nn.Module):
    """Map [text position, t, h, w, T, H, W, ref_T, ref_H, ref_W] to per-token sine and cosine tables."""

    def __init__(self, head_dim: int, multimodal: bool):
        super().__init__()
        # The rotary width is hidden_size // num_heads_q (96), not the projected head dimension (128).
        self.num_bands = head_dim // 8
        self.multimodal = multimodal

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim != 2 or coords.size(1) != 9 + int(self.multimodal):
            raise ValueError(f"Expected MAGI-2 coords with shape [tokens, {9 + int(self.multimodal)}]")
        coords = coords.float()
        positions, grid, reference = coords[:, -9:].chunk(3, dim=-1)
        # Only spatial axes are centered. A singleton axis keeps its original coordinate.
        span = grid - 1
        scale = torch.where(span == 0, 1.0, (reference - 1) / span.clamp_min(1))
        positions = (positions - F.pad(span[:, 1:] / 2, (1, 0))) * scale
        if self.multimodal:
            positions = torch.cat((coords[:, :1], positions), dim=-1)

        # Rebuild these few frequencies once per sequence so meta-init and model.to(bfloat16) cannot round them.
        indices = torch.arange(self.num_bands, device=coords.device, dtype=torch.float32)
        frequencies = (10000.0 ** (indices / self.num_bands)).reciprocal()
        phase = (positions.unsqueeze(-1) * frequencies).flatten(1)
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.unsqueeze(1).chunk(2, dim=-1)
    width = rope.size(-1)
    left, right = x[..., :width].float().chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin, x[..., width:]), dim=-1)


def attention_with_sinks(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int
) -> torch.Tensor:
    """Bidirectional GQA on the valid prefix of [tokens, heads, dim]. This eager path uses quadratic memory."""
    rows, heads, dim = q.shape
    groups = k.size(1)
    # Flatten the queries sharing one KV head into a single matrix without expanding K/V.
    queries = q[:valid].transpose(0, 1).reshape(groups, (heads // groups) * valid, dim)
    with torch.autocast(q.device.type, enabled=False) if not q.is_meta else nullcontext():
        scores = torch.bmm(queries.float(), k[:valid].float().permute(1, 2, 0)) * dim**-0.5
        values = torch.bmm(scores.softmax(-1), v[:valid].float().transpose(0, 1))
        # Inference rounds ordinary attention before the zero-value sink rescales it. Keep logsumexp
        # differentiable: the probability mass assigned to real tokens depends on both Q and K.
        log_mass = scores.logsumexp(-1).view(heads, valid)
        keep = torch.sigmoid(log_mass - sinks.float()[:, None])
        values = values.view(heads, valid, dim).to(q.dtype)
        result = (values.float() * keep.unsqueeze(-1)).to(q.dtype)
    return F.pad(result.transpose(0, 1), (0, 0, 0, 0, 0, rows - valid))


class Magi2Attention(nn.Module):
    def __init__(self, config: Magi2Config, num_modality: int):
        super().__init__()
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        self.heads = (config.num_heads_q, config.num_heads_kv, config.num_heads_kv)
        self.pre_norm = RMSNorm(config, hidden, num_modality)
        self.linear_qkv = GroupedLinear(hidden, sum(self.heads) * self.head_dim, num_modality)
        self.q_norm = RMSNorm(config, self.head_dim, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(config, self.head_dim, num_modality, out_dtype=torch.float32)
        self.sinks = nn.Parameter(torch.zeros(config.num_heads_q, dtype=torch.float32))
        self.linear_g = GroupedLinear(hidden, config.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_proj = GroupedLinear(config.num_heads_q * self.head_dim, hidden, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        qkv = self.linear_qkv(x, ctx.sizes).unflatten(-1, (-1, self.head_dim))
        q, k, v = qkv.split(self.heads, dim=1)
        # Projections and norms operate on modality groups, whereas coordinates and padding use sequence order.
        q = apply_rope(self.q_norm(q, ctx.sizes)[ctx.inv_perm], rope).to(v.dtype)
        k = apply_rope(self.k_norm(k, ctx.sizes)[ctx.inv_perm], rope).to(v.dtype)
        attended = attention_with_sinks(q, k, v[ctx.inv_perm], self.sinks, ctx.valid)
        gate = self.linear_g(x.float(), ctx.sizes).float().sigmoid()
        gated = attended[ctx.perm].float() * gate.unsqueeze(-1)
        return self.linear_proj(gated.flatten(1).to(v.dtype), ctx.sizes)
