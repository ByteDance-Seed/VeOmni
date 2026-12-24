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

import inspect
from functools import lru_cache

import torch
from torch import Tensor

from ..vendor.npu_mhc import _mhc_ops, npu_mhc_pre_sinkhorn, npu_mhc_pre_sinkhorn_premix
from . import eager as _eager


@lru_cache(maxsize=1)
def premix_supported() -> bool:
    """Whether the installed ``cann_ops_transformer`` ships the pre-mix kernel (CANN 9.3.0-beta.2 or newer)."""
    try:
        return "pre_mix" in inspect.signature(_mhc_ops().mhc_pre_sinkhorn).parameters
    except ValueError:
        return False


# The vendor pre-mix kernel validates exactly this many Sinkhorn iterations.
_PREMIX_SINKHORN_ITERS = 20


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
    """Return ``(post, comb, collapsed)`` when ``collapse=True`` via CANN, else ``(pre, post, comb)``.

    *hidden_streams* is ``[B, S, H, D]`` BF16. The kernel reads the module
    parameters in FP32, and ``cann_ops_transformer`` owns the backward.

    With *pre_mix* (the V4.1 staggered mHC, ``collapse=False``), the kernel is
    ``mhc_pre_sinkhorn(pre_mix=...)``: it fuses the projection, the Sinkhorn
    normalization and the collapse of *hidden_streams* by *pre_mix* (the previous
    site's ``pre``) into one call, exposes this site's ``pre`` as ``h_pre`` and
    returns ``(pre, post, comb, collapsed)``. The gradient flowing into *pre_mix*
    goes through ``mhc_pre_sinkhorn_backward`` inside the kernel's autograd function.
    ``cann_ops_transformer`` builds without that kernel (CANN 9.2.1) keep the eager
    pre transform; ``mhc_post`` still runs on CANN. The same eager route serves a
    Sinkhorn count the kernel does not validate and calls where nothing requires
    grad (frozen blocks, ``torch.no_grad()``), where the kernel omits ``h_pre``
    and would return three tensors.
    Without *pre_mix* the ``collapse=False`` form is the eager pre transform, and
    ``collapse=True`` (DeepSeek-V4) the collapsed CANN kernel with a three-tensor contract.
    """
    if (
        pre_mix is not None
        and not collapse
        and premix_supported()
        and sinkhorn_iters == _PREMIX_SINKHORN_ITERS
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (hidden_streams, fn, scale, base, pre_mix))
    ):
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
