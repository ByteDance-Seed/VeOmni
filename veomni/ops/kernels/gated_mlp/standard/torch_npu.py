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

"""Ascend 950 gated MLP with native low-precision gate, up and down projections."""

from torch import Tensor, nn

from ....activation import apply_activation
from ....npu_quant import linear_projection
from . import eager as _eager


def wrapper(
    mlp: nn.Module,
    x: Tensor,
    *,
    dtype: str = "mxfp8",
    recipe: str | None = None,
    block_size: int | None = None,
    swiglu_limit: float | None = None,
    activation: str = "silu",
    clamp_dtype: _eager.ClampDtype = "input",
) -> Tensor:
    """Apply the model activation and optional clamp between native NPU projections."""
    from .._module import render

    if clamp_dtype not in _eager.CLAMP_DTYPES:
        raise ValueError(f"clamp_dtype must be one of {_eager.CLAMP_DTYPES}, got {clamp_dtype!r}.")
    project = linear_projection(dtype=dtype, recipe=recipe, block_size=block_size)
    gate_w, gate_b, up_w, up_b, down_w, down_b = render(mlp, impl="torch_npu", activation=activation).weights

    gate, up = project(x, gate_w, _eager.optional_bias(gate_b), up=(up_w, _eager.optional_bias(up_b)))
    gate_c, up_c = _eager.apply_gate_up_clamp(gate, up, swiglu_limit, clamp_dtype)
    hidden = apply_activation(gate_c, activation) * up_c
    return project(hidden.to(gate.dtype), down_w, _eager.optional_bias(down_b))
