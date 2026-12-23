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

"""mHC pre with the DeepSeek-V4.1 pre-mix collapse on Ascend CANN."""

from __future__ import annotations

from torch import Tensor

from ..vendor.npu_mhc import npu_mhc_pre_sinkhorn_premix
from . import cann as _cann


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
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``(pre, post, comb, collapsed)`` for the V4.1 staggered mHC via CANN.

    ``cann_ops_transformer.mhc_pre_sinkhorn(pre_mix=...)`` fuses the projection,
    Sinkhorn normalization and the collapse of *hidden_streams* by *pre_mix* (the
    previous site's ``pre``) into one kernel, and exposes this site's ``pre`` as
    ``h_pre``. Its gradient, and the gradient flowing into *pre_mix*, go through
    ``mhc_pre_sinkhorn_backward`` inside the kernel's autograd function.

    Calls without *pre_mix* (including the DeepSeek-V4 ``collapse=True`` form)
    have no premix kernel path and run the ``cann`` implementation, which also
    owns the three-tensor ``collapse=True`` contract.
    """
    if collapse or pre_mix is None:
        return _cann.wrapper(
            hidden_streams,
            fn,
            scale,
            base,
            norm_eps,
            hc_mult,
            sinkhorn_iters,
            hc_eps,
            collapse=collapse,
            pre_mix=pre_mix,
        )
    return npu_mhc_pre_sinkhorn_premix(
        hidden_streams,
        fn.float().contiguous(),
        scale.float().contiguous(),
        base.float().contiguous(),
        hc_mult,
        sinkhorn_iters,
        hc_eps,
        norm_eps,
        pre_mix,
    )
