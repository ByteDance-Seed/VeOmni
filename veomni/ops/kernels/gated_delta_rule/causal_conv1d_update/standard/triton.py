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

"""standard causal_conv1d_update vendored Triton-Ascend adapter (NPU decode)."""

from __future__ import annotations

from torch import Tensor

from ...optional import optional_tensor


def wrapper(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    activation: str | None = "silu",
) -> Tensor:
    """Vendored Triton-Ascend causal conv1d state update on ``[B, S, D]``.

    Updates *conv_state* (``[B, D, W]``) in place via the BDT Triton-Ascend
    decode kernel and returns ``[B, S, D]``. Forward-only inference decode op.
    """
    if activation not in {None, "silu", "swish"}:
        raise ValueError(f"unsupported causal_conv1d_update activation: {activation!r}")

    from ...vendor.triton.convolution import causal_conv1d_update_bdt_impl

    out_bds = causal_conv1d_update_bdt_impl(
        x=x.transpose(1, 2).contiguous(),
        conv_state=conv_state,
        weight=weight,
        bias=optional_tensor(bias),
        activation=activation,
    )
    return out_bds.transpose(1, 2).contiguous()
