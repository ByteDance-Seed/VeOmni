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

"""Engram residual-stream gate TileKernels adapter (SM90+ and Ascend NPU)."""

from __future__ import annotations

import torch
from torch import Tensor

from veomni.utils.device import get_device_type
from . import eager as _eager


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
    """Fuse DeepSeek-V4.1 Engram gating via ``tile_kernels.modeling.engram.engram_gate``."""
    hc_mult, hidden_size = hidden_streams.shape[-2], hidden_streams.shape[-1]
    if not (
        hidden_streams.device.type == get_device_type()
        and hidden_streams.dtype in (torch.bfloat16, torch.float32)
        and kv.dtype == torch.bfloat16
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype == q_weight.dtype
        and hc_mult == 4
        and hidden_size % 128 == 0
        and hidden_streams.numel() > 0
    ):
        return _eager.wrapper(
            hidden_streams, kv, q_weight, k_weight, eps, clamp_value, token_mask=token_mask
        )

    from tile_kernels.modeling.engram.engram_gate import engram_gate

    # DeepSeek-V4.1 passes ``token_mask`` where True keeps tokens and False zeroes them;
    # TileKernels ``image_token_mask`` uses the opposite polarity (True zeroes the gate).
    image_token_mask = None if token_mask is None else (~token_mask).contiguous()
    return engram_gate(
        hidden_streams.contiguous(),
        kv.contiguous(),
        q_weight.contiguous(),
        k_weight.contiguous(),
        None,
        clamp_value,
        eps,
        image_token_mask,
    )
