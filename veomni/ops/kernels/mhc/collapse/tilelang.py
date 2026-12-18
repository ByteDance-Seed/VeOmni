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

"""mHC multi-stream weighted collapse TileKernels adapter (SM90+)."""

from __future__ import annotations

import torch
from torch import Tensor

from . import eager as _eager


def wrapper(hidden_streams: Tensor, pre: Tensor) -> Tensor:
    """Collapse ``hidden_streams[..., hc, D]`` with ``pre[..., hc]`` via ``tile_kernels``.

    Falls back to exact eager FP32 reduction outside CUDA BF16 non-empty rank>=3 inputs.
    """
    if not (
        hidden_streams.is_cuda
        and pre.is_cuda
        and hidden_streams.dtype == torch.bfloat16
        and hidden_streams.ndim >= 3
        and hidden_streams.numel() > 0
        and pre.shape == hidden_streams.shape[:-1]
    ):
        return _eager.wrapper(hidden_streams, pre)

    from tile_kernels.modeling.mhc.ops import mhc_pre_apply_mix

    return mhc_pre_apply_mix(
        hidden_streams.contiguous(),
        pre.float().contiguous().unsqueeze(-1),
    )
