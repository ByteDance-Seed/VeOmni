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

"""DeepSeek-V4.1 KV compressor kernels.

``compressor`` has a ``deepseek_v41`` row: the ``eager`` impl is the PyTorch
reference (FP32 projections, gather, per-channel softmax pooling) and the
``cann`` impl is the Ascend CANN TND compressor from ``cann_ops_transformer``.
"""

from ...platform import NpuKernelRequirement
from ...registry import register_op
from .deepseek_v41 import cann as dsv41_compressor_cann
from .deepseek_v41 import eager as dsv41_compressor_eager


register_op(
    "compressor",
    "deepseek_v41",
    "eager",
    description="PyTorch DeepSeek-V4.1 KV compressor",
    wrapper=dsv41_compressor_eager.wrapper,
)

register_op(
    "compressor",
    "deepseek_v41",
    "cann",
    description="Ascend CANN DeepSeek-V4.1 KV compressor",
    wrapper=dsv41_compressor_cann.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)
