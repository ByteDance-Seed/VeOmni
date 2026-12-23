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

"""Ascend 950 native FP8, MXFP8 and HiFloat8 dense projections."""

from torch import Tensor, nn

from ....npu_quant import linear_projection
from .._module import resolve_projection


def wrapper(
    linear: nn.Module,
    x: Tensor,
    *,
    dtype: str = "mxfp8",
    recipe: str | None = None,
    block_size: int | None = None,
) -> Tensor:
    """Project through a plain Linear using torch_npu for all training GEMMs."""
    weight, shortcut = resolve_projection("torch_npu", linear, x)
    assert shortcut is None
    project = linear_projection(dtype=dtype, recipe=recipe, block_size=block_size)
    return project(x, weight, linear.bias)
