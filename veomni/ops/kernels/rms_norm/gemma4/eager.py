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

"""Weightless RMSNorm eager math with Gemma 4's single-cast rounding.

``Gemma4RMSNorm(with_scale=False)`` -- ``v_norm`` and the router's pre-softmax
norm -- normalizes in fp32 and casts the product once. The shared ``unweighted``
row instead rounds ``rstd`` to the activation dtype before multiplying, which is
the DeepSeek-V4 contract and costs about one bf16 ulp per element, so the two
orderings cannot live in one row, so this variant exists separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ....registry import SavedState
from ..group import apply_group_size_unweighted


@dataclass(frozen=True)
class _Meta:
    """Whether the empty-tensor path ran, plus ``eps`` for the eager fallback."""

    empty: bool
    eps: float


def forward(x: Tensor, *, eps: float) -> tuple[Tensor, SavedState]:
    """RMSNorm without an affine weight, rounding only on the final cast.

    Empty ``x`` is returned unchanged. Backward returns a one-element
    ``(grad_x,)`` tuple.
    """
    if x.numel() == 0:
        return x, SavedState((x,), _Meta(True, eps))

    x_f = x.float()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    output = (x_f * rstd).to(x.dtype)
    return output, SavedState((x, rstd), _Meta(False, eps))


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor]:
    """Return ``(grad_x,)``. There is no weight grad.

    Same analytic gradient as the ``unweighted`` row: both rows compute the RMS
    normalization, they differ only in where the forward result is rounded.
    """
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    x, *optional_rstd = saved.tensors
    if meta.empty:
        return (torch.zeros_like(x),)

    (rstd,) = optional_rstd
    x_f = x.float()
    n = x.shape[-1]
    scaled_grad = grad_output.float()
    grad_x = rstd * scaled_grad - (rstd.pow(3) / n) * x_f * (scaled_grad * x_f).sum(dim=-1, keepdim=True)
    return (grad_x.to(x.dtype),)


forward, backward = apply_group_size_unweighted(forward, backward)
