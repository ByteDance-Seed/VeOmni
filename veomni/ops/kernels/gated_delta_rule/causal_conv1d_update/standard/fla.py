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

"""standard causal_conv1d_update FLA adapter (cached inference decode step)."""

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
    """FLA Triton single-step causal conv1d update on ``[B, 1, D]``.

    Updates *conv_state* (``[B, D, W]``) in place and returns ``[B, 1, D]``.
    Forward-only inference decode kernel. Lazy-imports ``fla``.
    """
    if x.shape[1] != 1:
        raise ValueError(f"causal_conv1d_update fla expects seq_len=1, got shape {tuple(x.shape)}")
    if conv_state.shape[-1] != weight.shape[-1]:
        raise ValueError(
            "causal_conv1d_update fla expects conv_state width to match kernel width; "
            f"got state_len={conv_state.shape[-1]} and kernel_size={weight.shape[-1]}"
        )
    if activation not in {None, "silu", "swish"}:
        raise ValueError(f"unsupported causal_conv1d_update activation: {activation!r}")

    from fla.modules.convolution import causal_conv1d_update

    output, updated_cache = causal_conv1d_update(
        x=x,
        cache=conv_state,
        residual=None,
        weight=weight,
        bias=optional_tensor(bias),
        activation=activation,
    )
    if updated_cache is not None and updated_cache.data_ptr() != conv_state.data_ptr():
        conv_state.copy_(updated_cache)
    return output
