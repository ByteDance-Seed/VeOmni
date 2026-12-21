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

"""DeepSeek-V4.1 MoE top-k router TileKernels adapter (SM90+ and Ascend NPU)."""

from __future__ import annotations

import torch
from torch import Tensor

from veomni.utils.device import get_device_type

from . import eager as _eager


class _TileKernelsMoeRouterFn(torch.autograd.Function):
    """Autograd bridge around ``tile_kernels.moe.moe_topk_gate_{forward,backward}``."""

    @staticmethod
    def forward(
        ctx,
        logits: Tensor,
        bias: Tensor,
        image_bias: Tensor | None,
        image_mask: Tensor | None,
        top_k: int,
        routed_scaling_factor: float,
    ) -> tuple[Tensor, Tensor]:
        """Compute top-k router weights and indices via ``tile_kernels.moe.moe_topk_gate_forward``."""
        from tile_kernels.moe import moe_topk_gate_forward

        logits_f32 = logits.float().contiguous()
        bias_f32 = bias.float().contiguous()
        has_img = image_bias is not None and image_mask is not None
        img_bias_f32 = image_bias.float().contiguous() if has_img else None
        img_mask_1d = image_mask.reshape(-1).to(torch.bool).contiguous() if has_img else None
        scores = torch.empty_like(logits_f32)

        topk_idx, topk_weights = moe_topk_gate_forward(
            logits_f32,
            num_topk=top_k,
            use_shared_as_routed=False,
            num_shared_experts=0,
            routed_scaling_factor=float(routed_scaling_factor),
            ep_rank=0,
            scoring_func="sqrtsoftplus",
            bias=bias_f32,
            image_bias=img_bias_f32,
            image_token_mask=img_mask_1d,
            scores=scores,
        )

        ctx.save_for_backward(scores, topk_idx, topk_weights)
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.logits_dtype = logits.dtype
        ctx.mark_non_differentiable(topk_idx)
        return topk_weights, topk_idx

    @staticmethod
    def backward(ctx, grad_weights: Tensor, grad_indices: Tensor | None):
        """Backpropagate router weights into logits via ``tile_kernels.moe.moe_topk_gate_backward``."""
        from tile_kernels.moe import moe_topk_gate_backward

        del grad_indices
        scores, topk_idx, topk_weights = ctx.saved_tensors
        if grad_weights is None:
            return None, None, None, None, None, None
        grad_logits = moe_topk_gate_backward(
            scores,
            topk_idx,
            topk_weights,
            grad_weights.float().contiguous(),
            routed_scaling_factor=ctx.routed_scaling_factor,
            scoring_func="sqrtsoftplus",
        )
        return grad_logits.to(ctx.logits_dtype), None, None, None, None, None


def wrapper(
    logits: Tensor,
    bias: Tensor,
    *,
    top_k: int,
    scoring_func: str = "sqrtsoftplus",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    image_bias: Tensor | None = None,
    image_mask: Tensor | None = None,
    uniform_route_image_mask: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute DeepSeek-V4.1 top-k routing via ``tile_kernels.moe.moe_topk_gate``."""
    if not (
        logits.device.type == get_device_type()
        and logits.ndim == 2
        and logits.shape[0] > 0
        and logits.shape[-1] >= 128
        and logits.shape[-1] % 64 == 0
        and scoring_func == "sqrtsoftplus"
        and norm_topk_prob
        and top_k > 1
        and top_k <= 32
        and not uniform_route_image_mask
    ):
        return _eager.wrapper(
            logits,
            bias,
            top_k=top_k,
            scoring_func=scoring_func,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=routed_scaling_factor,
            image_bias=image_bias,
            image_mask=image_mask,
            uniform_route_image_mask=uniform_route_image_mask,
        )

    return _TileKernelsMoeRouterFn.apply(
        logits,
        bias,
        image_bias,
        image_mask,
        top_k,
        routed_scaling_factor,
    )
