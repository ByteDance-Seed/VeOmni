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

"""mHC pre transform inference-only Triton implementation (``deepinfer``)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .....utils.device import IS_CUDA_AVAILABLE, get_torch_device
from .....utils.import_utils import is_package_available
from ..collapse import deepinfer as _collapse_deepinfer
from . import eager


_HAS_TRITON = is_package_available("triton")
_POST_MULTIPLIER = 2.0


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
    """Run inference-only mHC pre transform with fused Triton Sinkhorn normalization."""
    op_label = "mhc/pre/deepinfer"
    if torch.is_grad_enabled() and (
        hidden_streams.requires_grad
        or fn.requires_grad
        or scale.requires_grad
        or base.requires_grad
        or (pre_mix is not None and pre_mix.requires_grad)
    ):
        raise RuntimeError(f"{op_label} is an inference-only op and does not support autograd.")

    if hidden_streams.ndim != 4:
        raise ValueError(
            f"{op_label} requires 4D hidden_streams [B, S, hc, D], got shape {tuple(hidden_streams.shape)}."
        )
    b, s, hc, d = hidden_streams.shape
    m = b * s
    hd = hc * d
    if m == 0 or d == 0:
        return eager.wrapper(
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

    if not IS_CUDA_AVAILABLE or not _HAS_TRITON:
        raise RuntimeError(f"{op_label} requires CUDA and Triton; select 'eager' when unavailable.")
    if not hidden_streams.is_cuda:
        raise ValueError(f"{op_label} requires CUDA tensors, got {hidden_streams.device}. Select 'eager'.")
    if hc_mult != 4 or hc != 4:
        raise ValueError(
            f"{op_label} supports only hc_mult=4, got hc_mult={hc_mult} (shape dim={hc}). Select 'eager'."
        )
    if hidden_streams.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{op_label} supports bf16/fp16/fp32, got {hidden_streams.dtype}. Select 'eager'.")
    if hd > 32768:
        raise ValueError(f"{op_label} supports hc_mult * hidden_size <= 32768, got {hd}. Select 'eager'.")

    import triton

    from .._deepinfer_triton import _triton_mhc_mix_sinkhorn_kernel, _triton_unweighted_rmsnorm_fp32_out_kernel

    fn_f32 = fn if (fn.dtype == torch.float32 and fn.is_contiguous()) else fn.float().contiguous()
    base_f32 = base if (base.dtype == torch.float32 and base.is_contiguous()) else base.float().contiguous()
    scale_f32 = scale if (scale.dtype == torch.float32 and scale.is_contiguous()) else scale.float().contiguous()

    x_flat = hidden_streams.contiguous().view(m, hd)
    normed = torch.empty((m, hd), dtype=torch.float32, device=hidden_streams.device)
    block_d = triton.next_power_of_2(hd)
    num_warps = 4 if block_d <= 2048 else (8 if block_d <= 8192 else 16)
    with get_torch_device().device(hidden_streams.device):
        _triton_unweighted_rmsnorm_fp32_out_kernel[(m,)](
            x_flat,
            normed,
            EPS=float(norm_eps),
            D=hd,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        raw = F.linear(normed, fn_f32)
        pre = torch.empty((b, s, hc), dtype=torch.float32, device=hidden_streams.device)
        post = torch.empty((b, s, hc), dtype=torch.float32, device=hidden_streams.device)
        comb = torch.empty((b, s, hc, hc), dtype=torch.float32, device=hidden_streams.device)
        _triton_mhc_mix_sinkhorn_kernel[(m,)](
            raw.contiguous(),
            base_f32,
            scale_f32,
            pre,
            post,
            comb,
            HC=hc,
            SINKHORN_ITERS=int(sinkhorn_iters),
            HC_EPS=float(hc_eps),
            POST_MULT=_POST_MULTIPLIER,
            num_warps=1,
        )
    if not collapse:
        if pre_mix is None:
            return pre, post, comb
        return pre, post, comb, _collapse_deepinfer.wrapper(hidden_streams, pre_mix)
    collapsed = _collapse_deepinfer.wrapper(hidden_streams, pre)
    return post, comb, collapsed
