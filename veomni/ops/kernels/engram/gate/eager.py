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

"""Engram residual-stream gate eager math."""

from __future__ import annotations

import torch
from torch import Tensor


def wrapper(
    hidden_streams: Tensor,
    kv: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    eps: float,
    clamp_value: float,
    *,
    token_mask: Tensor | None = None,
) -> Tensor:
    """Compute the DeepSeek-V4.1 Engram residual-stream gate in eager PyTorch."""
    hc_mult, hidden_size = hidden_streams.shape[-2], hidden_streams.shape[-1]
    key, value = kv.split([hc_mult * hidden_size, hidden_size], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, hidden_size))

    weight = q_weight.float() * k_weight.float()
    stream = hidden_streams.float()
    rstd = torch.rsqrt(stream.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (stream * weight * key).sum(-1) * rstd * (hidden_size**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (stream + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden_streams.dtype)
