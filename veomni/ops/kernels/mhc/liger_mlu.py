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

"""DeepSeek-V4 mHC on Cambricon Liger."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .helper import POST_MULTIPLIER, unweighted_rms


def _check(x: Tensor, hc_mult: int = 4) -> None:
    if x.dtype != torch.bfloat16 or hc_mult != 4 or x.shape[-2] != 4:
        raise ValueError("Liger MLU mHC requires BF16 residual streams and hc_mult=4.")


def pre(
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
):
    """Project the streams, normalize the mixing matrix and collapse the inputs."""
    _check(hidden_streams, hc_mult)
    if not collapse:
        raise ValueError("Liger MLU mHC does not support staggered collapse.")
    from liger_kernel.ops import LigerMHCCoeffsFunction, LigerMHCPreFunction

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


def post(output: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """Convert VeOmni's [in,out] mixing matrix to Liger's [out,in] convention."""
    _check(residual)
    from liger_kernel.ops import LigerMHCPostResFunction

    return LigerMHCPostResFunction.apply(residual, output, post, comb.transpose(-1, -2).contiguous())


def head(
    hidden_streams: Tensor, fn: Tensor, scale: Tensor, base: Tensor, norm_eps: float, hc_mult: int, hc_eps: float
) -> Tensor:
    """Compute the final gates in FP32 and use Liger for the weighted reduction."""
    _check(hidden_streams, hc_mult)
    from liger_kernel.ops import LigerMHCPreFunction

    flat = unweighted_rms(hidden_streams.flatten(2).float(), norm_eps)
    with torch.autocast(device_type=hidden_streams.device.type, enabled=False):
        gates = torch.sigmoid(F.linear(flat, fn.float()) * scale.float() + base.float()) + hc_eps
    return LigerMHCPreFunction.apply(hidden_streams, gates)
