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

"""DeepSeek-V4 mHC pre on Cambricon Liger Kernel."""

from __future__ import annotations

from torch import Tensor

from ..helper import POST_MULTIPLIER, require_liger_input


def wrapper(
    hidden_streams: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    norm_eps: float,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    *,
    collapse: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Project the streams, normalize the mixing matrix and collapse the inputs."""
    require_liger_input(hidden_streams, hc_mult)
    if not collapse:
        raise ValueError("Liger MLU mHC does not support staggered collapse.")
    from liger_kernel.ops.backends._cambricon.ops.mhc import LigerMHCCoeffsFunction, LigerMHCPreFunction

    pre, post, comb = LigerMHCCoeffsFunction.apply(
        hidden_streams,
        fn.float().t().contiguous(),
        base.float(),
        *scale.float().unbind(),
        False,  # allow_fp32
        sinkhorn_iters,
        norm_eps,
        hc_eps,  # pre_eps
        hc_eps,  # sinkhorn_eps
        POST_MULTIPLIER,
    )
    return post, comb, LigerMHCPreFunction.apply(hidden_streams, pre)
