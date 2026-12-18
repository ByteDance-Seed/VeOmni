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

"""DeepSeek-V4 mHC head on Cambricon Liger Kernel."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..helper import require_liger_input, unweighted_rms


def wrapper(
    hidden_streams: Tensor, fn: Tensor, scale: Tensor, base: Tensor, norm_eps: float, hc_mult: int, hc_eps: float
) -> Tensor:
    """Compute the final gates in FP32 and use Liger for the weighted reduction."""
    require_liger_input(hidden_streams, hc_mult)
    from liger_kernel.ops.backends._cambricon.ops.mhc import LigerMHCPreFunction

    flat = unweighted_rms(hidden_streams.flatten(2).float(), norm_eps)
    with torch.autocast(device_type=hidden_streams.device.type, enabled=False):
        gates = torch.sigmoid(F.linear(flat, fn.float()) * scale.float() + base.float()) + hc_eps
    return LigerMHCPreFunction.apply(hidden_streams, gates)
