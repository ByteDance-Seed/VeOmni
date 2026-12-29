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

"""mHC pre TileKernels adapter (SM90+ and Ascend NPU)."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from torch import Tensor

from ....registry import VeomniOp
from .._tile_kernels_bridge import (
    tile_kernels_collapse,
    tile_kernels_sinkhorn,
    tile_kernels_split_mixes,
)
from ..collapse import tilelang as _collapse
from ..helper import (
    FUSED_TOKEN_ALIGN,
    POST_MULTIPLIER,
    TOKEN_ALIGN,
    pad_token_axis,
    require_tilelang_input,
    trim_token_axis,
)
from . import eager as _eager


@functools.lru_cache(maxsize=1)
def _npu_unweighted_rms_norm() -> VeomniOp:
    """Resolve and cache the NPU unweighted RMSNorm op once per process."""
    return VeomniOp("rms_norm", "unweighted", "torch_npu")


def _npu_wrapper(
    hidden_streams: Tensor,
    fn: Tensor,
    scale: Tensor,
    base: Tensor,
    norm_eps: float,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    *,
    collapse: bool,
    pre_mix: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Ascend NPU mHC pre using CANN unweighted RMSNorm + ``tile_kernels.mhc``."""
    if not (
        hidden_streams.dtype in (torch.bfloat16, torch.float32)
        and hidden_streams.ndim == 4
        and hc_mult == 4
        and hidden_streams.shape[-2] == 4
        and sinkhorn_iters >= 1
        and (not collapse or hidden_streams.shape[-1] % 64 == 0)
    ):
        if not collapse and pre_mix is not None:
            pre, post, comb = _eager.wrapper(
                hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
            )
            return pre, post, comb, _collapse.wrapper(hidden_streams, pre_mix)
        return _eager.wrapper(
            hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=collapse
        )

    with torch.amp.autocast(device_type=hidden_streams.device.type, enabled=False):
        flat = _npu_unweighted_rms_norm()(hidden_streams.flatten(start_dim=2).float(), eps=norm_eps)
        mixes = F.linear(flat, fn.float())
        pre, post, comb = tile_kernels_split_mixes(mixes, scale, base, hc_mult, POST_MULTIPLIER, hc_eps)
        comb = tile_kernels_sinkhorn(comb, sinkhorn_iters, hc_eps)

    if not collapse:
        if pre_mix is None:
            return pre, post, comb
        return pre, post, comb, _collapse.wrapper(hidden_streams, pre_mix)
    collapsed = tile_kernels_collapse(hidden_streams, pre)
    return post, comb, collapsed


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
    """TileKernels pre / Sinkhorn (/ optional collapse). Lazy-imports ``tile_kernels``.

    With ``collapse=False`` and *pre_mix*, the ``mhc/collapse`` TileKernels
    collapse of *hidden_streams* by *pre_mix* is appended as a fourth output.
    """
    if hidden_streams.device.type == "npu":
        return _npu_wrapper(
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
    if not collapse and not (
        torch.is_grad_enabled()
        and hidden_streams.device.type != "cpu"
        and hidden_streams.dtype == torch.bfloat16
        and hidden_streams.ndim == 4
        and hc_mult == 4
        and hidden_streams.shape[-2] == 4
        and sinkhorn_iters >= 1
    ):
        if pre_mix is None:
            return _eager.wrapper(
                hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
            )
        # The collapse adapter dispatches independently of grad mode, so evaluation keeps the TileKernels collapse.
        pre, post, comb = _eager.wrapper(
            hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
        )
        return pre, post, comb, _collapse.wrapper(hidden_streams, pre_mix)

    from tile_kernels.modeling.mhc.ops import (
        mhc_pre_apply_mix,
        mhc_pre_big_fuse,
        mhc_pre_norm_fn,
        mhc_pre_split_mixes,
        sinkhorn_normalize,
    )

    require_tilelang_input(hidden_streams, hc_mult)
    fn = fn.float().contiguous()
    scale = scale.float().contiguous()
    base = base.float().contiguous()

    if collapse and not torch.is_grad_enabled():
        hs, seq_len = pad_token_axis(hidden_streams, FUSED_TOKEN_ALIGN)
        post, comb, collapsed = mhc_pre_big_fuse(
            hs,
            fn,
            scale,
            base,
            rms_eps=norm_eps,
            mhc_pre_eps=hc_eps,
            mhc_sinkhorn_eps=hc_eps,
            mhc_post_mult_value=POST_MULTIPLIER,
            sinkhorn_repeat=sinkhorn_iters,
            n_splits=16,
        )
        post, comb = trim_token_axis(post, seq_len), trim_token_axis(comb, seq_len)
        collapsed = trim_token_axis(collapsed, seq_len)
        return post.squeeze(-1), comb, collapsed

    hs, seq_len = pad_token_axis(hidden_streams, TOKEN_ALIGN)
    mixes = mhc_pre_norm_fn(
        hs,
        fn,
        None,
        norm_eps,
        fuse_grad_acc=False,
    )
    pre, post, comb = mhc_pre_split_mixes(
        mixes,
        scale,
        base,
        hc_mult,
        POST_MULTIPLIER,
        hc_eps,
    )
    comb = sinkhorn_normalize(comb, repeat=sinkhorn_iters, eps=hc_eps)
    if not collapse:
        pre = trim_token_axis(pre, seq_len).squeeze(-1)
        post = trim_token_axis(post, seq_len).squeeze(-1)
        comb = trim_token_axis(comb, seq_len)
        if pre_mix is None:
            return pre, post, comb
        return pre, post, comb, _collapse.wrapper(hidden_streams, pre_mix)
    collapsed = mhc_pre_apply_mix(hs, pre)
    post, comb = trim_token_axis(post, seq_len), trim_token_axis(comb, seq_len)
    collapsed = trim_token_axis(collapsed, seq_len)
    return post.squeeze(-1), comb, collapsed
