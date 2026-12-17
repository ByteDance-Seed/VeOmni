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

import torch
import torch.nn.functional as F
from torch import Tensor

from ....registry import VeomniOp
from .._tile_kernels_bridge import (
    tile_kernels_collapse,
    tile_kernels_sinkhorn,
    tile_kernels_split_mixes,
)
from ..helper import (
    FUSED_TOKEN_ALIGN,
    POST_MULTIPLIER,
    TOKEN_ALIGN,
    pad_token_axis,
    require_tilelang_input,
    trim_token_axis,
)
from . import eager as _eager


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
) -> tuple[Tensor, Tensor, Tensor]:
    """Ascend NPU mHC pre using CANN unweighted RMSNorm + ``tile_kernels.mhc``."""
    if not (
        hidden_streams.dtype in (torch.bfloat16, torch.float32)
        and hidden_streams.ndim == 4
        and hc_mult == 4
        and hidden_streams.shape[-2] == 4
        and sinkhorn_iters >= 1
        and (not collapse or hidden_streams.shape[-1] % 64 == 0)
    ):
        return _eager.wrapper(
            hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=collapse
        )

    with torch.amp.autocast(device_type=hidden_streams.device.type, enabled=False):
        flat = VeomniOp("rms_norm", "unweighted", "torch_npu")(
            hidden_streams.flatten(start_dim=2).float(), eps=norm_eps
        )
        mixes = F.linear(flat, fn.float())
        pre, post, comb = tile_kernels_split_mixes(mixes, scale, base, hc_mult, POST_MULTIPLIER, hc_eps)
        comb = tile_kernels_sinkhorn(comb, sinkhorn_iters, hc_eps)

    if not collapse:
        return pre, post, comb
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
) -> tuple[Tensor, Tensor, Tensor]:
    """TileKernels pre / Sinkhorn (/ optional collapse). Lazy-imports ``tile_kernels``."""
    if hidden_streams.device.type == "npu":
        return _npu_wrapper(
            hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=collapse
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
        return _eager.wrapper(
            hidden_streams, fn, scale, base, norm_eps, hc_mult, sinkhorn_iters, hc_eps, collapse=False
        )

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
        return (
            trim_token_axis(pre, seq_len).squeeze(-1),
            trim_token_axis(post, seq_len).squeeze(-1),
            trim_token_axis(comb, seq_len),
        )
    collapsed = mhc_pre_apply_mix(hs, pre)
    post, comb = trim_token_axis(post, seq_len), trim_token_axis(comb, seq_len)
    collapsed = trim_token_axis(collapsed, seq_len)
    return post.squeeze(-1), comb, collapsed
