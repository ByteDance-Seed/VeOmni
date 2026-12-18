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

"""mHC multi-stream weighted collapse eager math."""

from __future__ import annotations

from torch import Tensor


def wrapper(hidden_streams: Tensor, pre: Tensor) -> Tensor:
    """Collapse ``hidden_streams[..., hc, D]`` using ``pre[..., hc]`` weights in FP32."""
    return (pre.unsqueeze(-1) * hidden_streams.float()).sum(dim=-2).to(hidden_streams.dtype)
