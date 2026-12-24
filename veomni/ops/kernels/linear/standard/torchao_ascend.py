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

"""Ascend 950 dense projection with explicit weight and activation formats via torchao-ascend."""

from torch import Tensor, nn

from ....torchao_ascend import linear_projection
from .._module import resolve_projection


def wrapper(
    linear: nn.Module,
    x: Tensor,
    *,
    weight_dtype: str | None = None,
    act_dtype: str | None = None,
    grad_dtype: str | None = None,
    block_size: int = 32,
) -> Tensor:
    """Apply the chosen torchao_ascend recipe to an ordinary Linear weight and optional bias."""
    weight, _ = resolve_projection("torchao_ascend", linear, x)
    project = linear_projection(weight_dtype, act_dtype, grad_dtype, block_size)
    return project(x, weight, linear.bias)
