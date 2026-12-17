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

"""MoE top-k router kernel family used by DeepSeek-V4.1."""

from ...platform import NVIDIA_SM90_PLUS, GpuKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .deepseek_v41 import eager as dsv41_eager
from .deepseek_v41 import tilelang as dsv41_tilelang


_TILELANG_GPU = GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,))
_TILELANG_NPU = NpuKernelRequirement()

register_op(
    "moe_router",
    "deepseek_v41",
    "eager",
    description="PyTorch DeepSeek-V4.1 MoE top-k router with bias, normalization, and scaling",
    wrapper=dsv41_eager.wrapper,
)

register_op(
    "moe_router",
    "deepseek_v41",
    "tilelang",
    description="TileKernels DeepSeek-V4.1 fused sqrtsoftplus MoE top-k router on NVIDIA SM90+",
    wrapper=dsv41_tilelang.wrapper,
    requirement=_TILELANG_GPU,
    requires=("tile_kernels",),
)

register_op(
    "moe_router",
    "deepseek_v41",
    "tilelang",
    description="TileKernels DeepSeek-V4.1 fused sqrtsoftplus MoE top-k router on Ascend NPU",
    wrapper=dsv41_tilelang.wrapper,
    requirement=_TILELANG_NPU,
    requires=("tile_kernels",),
)
