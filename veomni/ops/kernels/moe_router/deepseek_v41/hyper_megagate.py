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

"""HyperMulticore 0.5.0 Top-K routing for DeepSeek-V4.1 on Ascend."""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _plan(device):
    from hyper_multicore.modules.mega_gate.plan import build_mega_gate_plan

    return build_mega_gate_plan(device)


def wrapper(
    logits,
    bias,
    *,
    top_k,
    scoring_func="sqrtsoftplus",
    norm_topk_prob=True,
    routed_scaling_factor=1.0,
    image_bias=None,
    image_mask=None,
    uniform_route_image_mask=False,
):
    """Run the Route stage on VeOmni's temperature-scaled FP32 projection."""
    from hyper_multicore.modules.mega_gate.function import _MegaGateRouteFunction

    if scoring_func != "sqrtsoftplus" or (top_k > 1 and not norm_topk_prob):
        raise ValueError("MegaGate requires sqrtsoftplus and normalized Top-K weights.")
    if logits.numel() == 0:
        raise ValueError("MegaGate requires a non-empty token batch.")
    plan = _plan(logits.device)
    vision = image_mask is not None and image_bias is not None
    bias = bias.detach().float()
    # HyperMulticore 0.5.0's public mega_gate also computes the projection.
    weights, indices = _MegaGateRouteFunction.apply(
        logits.float(),
        bias,
        image_bias.detach().float() if vision else bias,
        image_mask.reshape(-1).contiguous() if vision else plan.vision_mask_placeholder,
        vision,
        plan,
        top_k,
        routed_scaling_factor,
    )
    if uniform_route_image_mask and image_mask is not None:
        mask = image_mask.reshape(-1, 1)
        uniform = torch.arange(indices.numel(), device=indices.device, dtype=indices.dtype).view_as(indices)
        indices = torch.where(mask, uniform % logits.shape[-1], indices)
        weights = torch.where(mask, torch.zeros_like(weights), weights)
    return weights, indices
