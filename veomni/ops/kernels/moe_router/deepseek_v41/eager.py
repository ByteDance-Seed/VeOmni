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

"""DeepSeek-V4.1 MoE top-k router eager math."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.activations import ACT2FN


_TOPK_NORM_EPS = 1e-20


def _score_logits(logits: Tensor, scoring_func: str) -> Tensor:
    """Apply the configured router scoring activation to *logits*."""
    if scoring_func == "sqrtsoftplus":
        return F.softplus(logits).sqrt()
    if scoring_func == "sigmoid":
        return torch.sigmoid(logits)
    if scoring_func == "softmax":
        return F.softmax(logits, dim=-1)
    if scoring_func in ACT2FN:
        return ACT2FN[scoring_func](logits)
    raise ValueError(f"Unsupported MoE router scoring_func: {scoring_func!r}")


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
    """Compute ``(weights, indices)`` for DeepSeek-V4.1 top-k routing in eager PyTorch."""
    scores = _score_logits(logits, scoring_func)
    eff_bias = bias.float()
    if image_mask is not None and image_bias is not None:
        eff_bias = torch.where(image_mask.reshape(-1, 1), image_bias.float(), eff_bias)

    indices = torch.topk(scores + eff_bias, top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    if norm_topk_prob and top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_NORM_EPS)
    weights = weights * routed_scaling_factor
    if image_mask is not None and uniform_route_image_mask:
        img_flat = image_mask.reshape(-1, 1)
        ar = torch.arange(indices.shape[0], device=indices.device, dtype=indices.dtype).unsqueeze(1)
        ks = torch.arange(top_k, device=indices.device, dtype=indices.dtype).unsqueeze(0)
        uniform_idx = (ar * top_k + ks) % logits.shape[-1]
        indices = torch.where(img_flat, uniform_idx, indices)
        weights = torch.where(img_flat, torch.zeros_like(weights), weights)
    return weights, indices
