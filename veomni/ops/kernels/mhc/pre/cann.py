# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""mHC pre on Ascend CANN (fused projection, Sinkhorn normalization and collapse)."""

from __future__ import annotations

from torch import Tensor

from ..vendor.npu_mhc import npu_mhc_pre_sinkhorn
from . import eager as _eager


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
    pre_mix: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(post, comb, collapsed)`` when ``collapse=True`` via CANN, else eager ``(pre, post, comb)``.

    *hidden_streams* is ``[B, S, H, D]`` BF16. The kernel reads the module
    parameters in FP32, and ``cann_ops_transformer`` owns the backward.
    A *pre_mix* input (V4.1 staggered mHC) only exists on the ``cann_premix`` kernel;
    here it falls back to the eager pre-mix path.
    """
    if not collapse:
        return _eager.wrapper(
            hidden_streams,
            fn,
            scale,
            base,
            norm_eps,
            hc_mult,
            sinkhorn_iters,
            hc_eps,
            collapse=False,
            pre_mix=pre_mix,
        )
    return npu_mhc_pre_sinkhorn(
        hidden_streams,
        fn.float().contiguous(),
        scale.float().contiguous(),
        base.float().contiguous(),
        hc_mult,
        sinkhorn_iters,
        hc_eps,
        norm_eps,
    )
