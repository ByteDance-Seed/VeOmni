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

"""PyTorch DeepSeek-V4.1 KV compressor (``compressor`` / ``deepseek_v41``).

The reference for the contract: FP32 projections, a per-channel softmax over
the ``ratio`` tokens of each group, and the weighted sum, cast back to the
hidden dtype. The ``window_indices`` gather and the context-parallel
``shard.gather`` are the steps the modeling file ran inline before this family
existed.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def wrapper(
    hidden_states: Tensor,
    wkv: Tensor,
    wgate: Tensor,
    window_indices: Tensor,
    slices: tuple[tuple[int, int], ...],
    *,
    shard=None,
) -> Tensor:
    """Pool ``[B, T, H]`` into ``[B, G, D]`` latents, ``G = window_indices.shape[0]``."""
    del slices
    x = hidden_states.float()
    kv = F.linear(x, wkv.float())
    gate = F.linear(x, wgate.float())
    if shard is not None:
        kv, gate = shard.gather(kv), shard.gather(gate)
    kv, gate = kv[:, window_indices], gate[:, window_indices]
    return (kv * gate.softmax(dim=2)).sum(dim=2).to(hidden_states.dtype)
