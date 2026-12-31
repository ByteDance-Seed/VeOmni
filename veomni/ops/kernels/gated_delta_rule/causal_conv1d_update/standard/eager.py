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

"""standard causal_conv1d_update eager math (cached inference decode step)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ...optional import optional_tensor


def wrapper(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    activation: str | None = "silu",
) -> Tensor:
    """Cached depthwise causal conv1d state update on ``[B, S, D]``.

    Updates *conv_state* (``[B, D, W]``) in place with the trailing ``W`` frames
    of ``cat([conv_state, x.transpose(1, 2)], dim=-1)``, applies the depthwise
    convolution with *weight* (``[D, W]``) and optional *bias* (``[D]``), and
    applies ``silu`` / ``swish`` when requested. Forward-only inference decode op.
    """
    x_bds = x.transpose(1, 2)
    _, channels, seq_len = x_bds.shape
    state_len = conv_state.shape[-1]

    combined = torch.cat([conv_state, x_bds], dim=-1).to(weight.dtype)
    conv_state.copy_(combined[:, :, -state_len:])
    out = F.conv1d(combined, weight.unsqueeze(1), optional_tensor(bias), padding=0, groups=channels)
    out = out[:, :, -seq_len:]
    if activation in {"silu", "swish"}:
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"unsupported causal_conv1d_update activation: {activation!r}")
    return out.transpose(1, 2).contiguous().to(dtype=x.dtype)
