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

"""Autograd bridges to ``tile_kernels.mhc`` (CUDA + Ascend NPU)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


#: Token alignment for Ascend ``mhc_pre_split_mixes`` (``token_block_size=64``) and Sinkhorn (8).
_SPLIT_TOKEN_ALIGN = 64


def _pad_rows(x: Tensor, align: int) -> tuple[Tensor, int]:
    """Zero-pad the first dimension of a 2D/3D tensor to a multiple of *align*."""
    n = x.shape[0]
    pad = -n % align
    if not pad:
        return x.contiguous(), n
    pad_spec = [0, 0] * (x.ndim - 1) + [0, pad]
    return F.pad(x, pad_spec).contiguous(), n


class _TileKernelsCollapseFn(torch.autograd.Function):
    """Autograd bridge around ``tile_kernels.mhc.mhc_pre_apply_mix_{fwd,bwd}``."""

    @staticmethod
    def forward(ctx, hidden_streams: Tensor, pre: Tensor) -> Tensor:
        """Apply mHC stream collapse via ``mhc_pre_apply_mix_fwd``."""
        from tile_kernels.mhc import mhc_pre_apply_mix_fwd

        orig_shape = hidden_streams.shape
        hc, hidden = orig_shape[-2], orig_shape[-1]
        x_3d = hidden_streams.reshape(-1, hc, hidden).contiguous()
        mix_2d = pre.reshape(-1, hc).float().contiguous()
        out_2d = torch.empty((x_3d.shape[0], hidden), device=x_3d.device, dtype=x_3d.dtype)
        if x_3d.shape[0] > 0:
            mhc_pre_apply_mix_fwd(x_3d, mix_2d, out_2d)

        ctx.save_for_backward(x_3d, mix_2d)
        ctx.orig_shape = orig_shape
        ctx.pre_shape = pre.shape
        ctx.pre_dtype = pre.dtype
        return out_2d.reshape(*orig_shape[:-2], hidden)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        """Backpropagate mHC stream collapse via ``mhc_pre_apply_mix_bwd``."""
        from tile_kernels.mhc import mhc_pre_apply_mix_bwd

        x_3d, mix_2d = ctx.saved_tensors
        n, hc, hidden = x_3d.shape
        if n == 0:
            return x_3d.new_empty(ctx.orig_shape), mix_2d.new_empty(ctx.pre_shape, dtype=ctx.pre_dtype)

        go_2d = grad_out.reshape(n, hidden).to(x_3d.dtype).contiguous()
        # ``mhc_pre_apply_mix_bwd`` accumulates onto ``x_grad``, so zero-init is required.
        grad_x_3d = torch.zeros_like(x_3d)
        grad_mix_2d = mhc_pre_apply_mix_bwd(go_2d, x_3d, mix_2d, grad_x_3d)
        return grad_x_3d.reshape(ctx.orig_shape), grad_mix_2d.reshape(ctx.pre_shape).to(ctx.pre_dtype)


class _TileKernelsSplitMixesFn(torch.autograd.Function):
    """Autograd bridge around ``tile_kernels.mhc.mhc_pre_split_mixes_{fwd,bwd}``."""

    @staticmethod
    def forward(
        ctx,
        mixes: Tensor,
        scale: Tensor,
        base: Tensor,
        hc_mult: int,
        post_mult: float,
        hc_eps: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Split and activate mHC pre/post/comb mixes via ``mhc_pre_split_mixes_fwd``."""
        from tile_kernels.mhc import mhc_pre_split_mixes_fwd

        orig_lead = mixes.shape[:-1]
        mix_dim = mixes.shape[-1]
        mix_2d, orig_n = _pad_rows(mixes.reshape(-1, mix_dim).float(), _SPLIT_TOKEN_ALIGN)
        scale_1d = scale.float().contiguous()
        base_1d = base.float().contiguous()
        padded_n = mix_2d.shape[0]

        pre_2d = torch.empty((padded_n, hc_mult), device=mix_2d.device, dtype=torch.float32)
        post_2d = torch.empty((padded_n, hc_mult), device=mix_2d.device, dtype=torch.float32)
        comb_2d = torch.empty((padded_n, hc_mult * hc_mult), device=mix_2d.device, dtype=torch.float32)
        if padded_n > 0:
            mhc_pre_split_mixes_fwd(
                mix_2d,
                scale_1d,
                base_1d,
                pre_2d,
                post_2d,
                comb_2d,
                post_mult,
                hc_eps,
            )

        ctx.save_for_backward(mix_2d, post_2d, scale_1d, base_1d)
        ctx.orig_lead = orig_lead
        ctx.orig_n = orig_n
        ctx.hc_mult = hc_mult
        ctx.post_mult = post_mult
        ctx.scale_dtype = scale.dtype
        ctx.base_dtype = base.dtype
        return (
            pre_2d[:orig_n].reshape(*orig_lead, hc_mult),
            post_2d[:orig_n].reshape(*orig_lead, hc_mult),
            comb_2d[:orig_n].reshape(*orig_lead, hc_mult, hc_mult),
        )

    @staticmethod
    def backward(ctx, grad_pre: Tensor, grad_post: Tensor, grad_comb: Tensor):
        """Backpropagate mHC split mixes via ``mhc_pre_split_mixes_bwd``."""
        from tile_kernels.mhc import mhc_pre_split_mixes_bwd

        mix_2d, post_2d, scale_1d, base_1d = ctx.saved_tensors
        padded_n, mix_dim = mix_2d.shape
        orig_n = ctx.orig_n
        hc = ctx.hc_mult
        if orig_n == 0:
            return (
                mix_2d.new_empty(*ctx.orig_lead, mix_dim),
                torch.zeros_like(scale_1d, dtype=ctx.scale_dtype),
                torch.zeros_like(base_1d, dtype=ctx.base_dtype),
                None,
                None,
                None,
            )

        gpre_2d = (
            torch.zeros((padded_n, hc), device=mix_2d.device, dtype=torch.float32)
            if grad_pre is None
            else _pad_rows(grad_pre.reshape(orig_n, hc).float(), _SPLIT_TOKEN_ALIGN)[0]
        )
        gpost_2d = (
            torch.zeros((padded_n, hc), device=mix_2d.device, dtype=torch.float32)
            if grad_post is None
            else _pad_rows(grad_post.reshape(orig_n, hc).float(), _SPLIT_TOKEN_ALIGN)[0]
        )
        gcomb_2d = (
            torch.zeros((padded_n, hc * hc), device=mix_2d.device, dtype=torch.float32)
            if grad_comb is None
            else _pad_rows(grad_comb.reshape(orig_n, hc * hc).float(), _SPLIT_TOKEN_ALIGN)[0]
        )

        grad_mix_2d = torch.empty_like(mix_2d)
        grad_scale = torch.empty_like(scale_1d)
        grad_base = torch.empty_like(base_1d)
        mhc_pre_split_mixes_bwd(
            gpre_2d,
            gpost_2d,
            gcomb_2d,
            mix_2d,
            post_2d,
            scale_1d,
            base_1d,
            grad_mix_2d,
            grad_scale,
            grad_base,
            ctx.post_mult,
        )
        return (
            grad_mix_2d[:orig_n].reshape(*ctx.orig_lead, mix_dim),
            grad_scale.to(ctx.scale_dtype),
            grad_base.to(ctx.base_dtype),
            None,
            None,
            None,
        )


class _TileKernelsSinkhornFn(torch.autograd.Function):
    """Autograd bridge around ``tile_kernels.mhc.mhc_sinkhorn_{fwd,bwd}``."""

    @staticmethod
    def forward(ctx, comb: Tensor, repeat: int, eps: float) -> Tensor:
        """Apply Sinkhorn-Knopp normalization via ``mhc_sinkhorn_fwd``."""
        from tile_kernels.mhc import mhc_sinkhorn_fwd

        orig_shape = comb.shape
        hc = orig_shape[-1]
        comb_3d, orig_n = _pad_rows(comb.reshape(-1, hc, hc).float(), 8)
        out_3d = torch.empty_like(comb_3d)
        if orig_n > 0:
            mhc_sinkhorn_fwd(comb_3d, out_3d, repeat, eps)

        ctx.save_for_backward(comb_3d)
        ctx.orig_shape = orig_shape
        ctx.orig_n = orig_n
        ctx.repeat = repeat
        ctx.eps = eps
        return out_3d[:orig_n].reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        """Backpropagate Sinkhorn-Knopp normalization via ``mhc_sinkhorn_bwd``."""
        from tile_kernels.mhc import mhc_sinkhorn_bwd

        (comb_3d,) = ctx.saved_tensors
        orig_n = ctx.orig_n
        hc = comb_3d.shape[-1]
        if orig_n == 0:
            return comb_3d.new_empty(ctx.orig_shape), None, None

        go_3d, _ = _pad_rows(grad_out.reshape(orig_n, hc, hc).float(), 8)
        grad_in_3d = torch.empty_like(comb_3d)
        mhc_sinkhorn_bwd(go_3d, comb_3d, grad_in_3d, ctx.repeat, ctx.eps)
        return grad_in_3d[:orig_n].reshape(ctx.orig_shape), None, None


class _TileKernelsHeadComputeMixFn(torch.autograd.Function):
    """Autograd bridge around ``tile_kernels.mhc.mhc_head_compute_mix_{fwd,bwd}``."""

    @staticmethod
    def forward(ctx, input_mix: Tensor, scale: Tensor, base: Tensor, hc_eps: float) -> Tensor:
        """Compute mHC head mix weights via ``mhc_head_compute_mix_fwd``."""
        from tile_kernels.mhc import mhc_head_compute_mix_fwd

        orig_shape = input_mix.shape
        hc = orig_shape[-1]
        mix_2d = input_mix.reshape(-1, hc).float().contiguous()
        scale_1d = scale.float().reshape(1).contiguous()
        base_1d = base.float().contiguous()
        out_2d = torch.empty_like(mix_2d)
        if mix_2d.shape[0] > 0:
            mhc_head_compute_mix_fwd(mix_2d, scale_1d, base_1d, out_2d, hc_eps)

        ctx.save_for_backward(mix_2d, scale_1d, base_1d)
        ctx.orig_shape = orig_shape
        ctx.scale_shape = scale.shape
        ctx.scale_dtype = scale.dtype
        ctx.base_dtype = base.dtype
        return out_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        """Backpropagate mHC head mix weights via ``mhc_head_compute_mix_bwd``."""
        from tile_kernels.config import get_num_sms, get_num_vec_cores, is_ascend
        from tile_kernels.mhc import mhc_head_compute_mix_bwd

        mix_2d, scale_1d, base_1d = ctx.saved_tensors
        n, hc = mix_2d.shape
        if n == 0:
            return (
                mix_2d.new_empty(ctx.orig_shape),
                torch.zeros(ctx.scale_shape, device=scale_1d.device, dtype=ctx.scale_dtype),
                torch.zeros_like(base_1d, dtype=ctx.base_dtype),
                None,
            )

        num_cores = get_num_vec_cores() if is_ascend() else get_num_sms()
        go_2d = grad_out.reshape(n, hc).float().contiguous()
        grad_mix_2d = torch.empty_like(mix_2d)
        grad_scale_partial = torch.empty((num_cores, 1), device=scale_1d.device, dtype=torch.float32)
        grad_base_partial = torch.empty((num_cores, hc), device=base_1d.device, dtype=torch.float32)
        mhc_head_compute_mix_bwd(
            go_2d,
            mix_2d,
            scale_1d,
            base_1d,
            grad_mix_2d,
            grad_scale_partial,
            grad_base_partial,
            num_cores,
        )
        grad_scale = grad_scale_partial.sum(0).reshape(ctx.scale_shape).to(ctx.scale_dtype)
        grad_base = grad_base_partial.sum(0).to(ctx.base_dtype)
        return grad_mix_2d.reshape(ctx.orig_shape), grad_scale, grad_base, None


def tile_kernels_collapse(hidden_streams: Tensor, pre: Tensor) -> Tensor:
    """Apply ``tile_kernels.mhc.mhc_pre_apply_mix`` with autograd support."""
    return _TileKernelsCollapseFn.apply(hidden_streams, pre)


def tile_kernels_split_mixes(
    mixes: Tensor,
    scale: Tensor,
    base: Tensor,
    hc_mult: int,
    post_mult: float,
    hc_eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply ``tile_kernels.mhc.mhc_pre_split_mixes`` with autograd support."""
    return _TileKernelsSplitMixesFn.apply(mixes, scale, base, hc_mult, post_mult, hc_eps)


def tile_kernels_sinkhorn(comb: Tensor, repeat: int, eps: float) -> Tensor:
    """Apply ``tile_kernels.mhc.mhc_sinkhorn`` with autograd support."""
    return _TileKernelsSinkhornFn.apply(comb, repeat, eps)


def tile_kernels_head_compute_mix(input_mix: Tensor, scale: Tensor, base: Tensor, hc_eps: float) -> Tensor:
    """Apply ``tile_kernels.mhc.mhc_head_compute_mix`` with autograd support."""
    return _TileKernelsHeadComputeMixFn.apply(input_mix, scale, base, hc_eps)
