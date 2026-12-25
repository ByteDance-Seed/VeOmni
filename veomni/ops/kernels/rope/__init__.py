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

"""RoPE kernel family.

Variants: ``full`` (rotate every channel for text or rank-3 vision layouts),
``partial`` (rotate a prefix), ``interleave`` (interleaved pairs in, rotate-half
out), ``mrope`` (remix 3-axis multimodal tables, then rotate-half),
``deepseek_v4`` (trailing interleaved slice), and ``wan`` (complex
multiply by freqs, also accepting a diffusers real pair). Each variant
registers an eager row plus optional CUDA / NPU adapters. ``full`` and
``partial`` also expose ``liger_kernel``.
"""

from ...platform import GpuKernelRequirement, MluKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .deepseek_v4 import cann as dsv4_cann
from .deepseek_v4 import deepinfer as dsv4_deepinfer
from .deepseek_v4 import eager as dsv4_eager
from .deepseek_v4 import triton as dsv4_triton
from .full import eager as full_eager
from .full import liger_kernel as full_liger
from .full import torch_npu as full_npu
from .interleave import eager as interleave_eager
from .mrope import eager as mrope_eager
from .partial import eager as partial_eager
from .partial import liger_kernel as partial_liger
from .partial import torch_npu as partial_npu
from .wan import eager as wan_eager
from .wan import torch_npu as wan_npu
from .wan import triton as wan_triton


_GPU = GpuKernelRequirement()
_MLU = MluKernelRequirement()


register_op(
    "rope",
    "full",
    "eager",
    full_eager.forward,
    full_eager.backward,
    description="PyTorch rotary embedding over every channel, including rank-3 vision layout",
)

register_op(
    "rope",
    "full",
    "liger_kernel",
    full_liger.forward,
    full_liger.backward,
    description="Liger Kernel rotary embedding over every channel, including rank-3 vision layout",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rope",
    "full",
    "liger_kernel",
    full_liger.forward,
    full_liger.backward,
    description="Liger Kernel rotary embedding over every channel, including rank-3 vision layout",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rope",
    "full",
    "torch_npu",
    full_npu.forward,
    full_npu.backward,
    description="torch_npu rotary embedding over every channel, including rank-3 vision layout",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rope",
    "partial",
    "eager",
    partial_eager.forward,
    partial_eager.backward,
    description="PyTorch rotary embedding over a channel prefix",
)

register_op(
    "rope",
    "partial",
    "liger_kernel",
    partial_liger.forward,
    partial_liger.backward,
    description="Liger Kernel rotary embedding over a channel prefix with eager fallback",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rope",
    "partial",
    "liger_kernel",
    partial_liger.forward,
    partial_liger.backward,
    description="Liger Kernel rotary embedding over a channel prefix with eager fallback",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rope",
    "partial",
    "torch_npu",
    partial_npu.forward,
    partial_npu.backward,
    description="torch_npu rotary embedding over a channel prefix",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rope",
    "interleave",
    "eager",
    interleave_eager.forward,
    interleave_eager.backward,
    description="PyTorch rotary embedding for interleaved pairs with rotate-half output",
)

register_op(
    "rope",
    "mrope",
    "eager",
    mrope_eager.forward,
    mrope_eager.backward,
    description="PyTorch multimodal rotary embedding with section-split 3-axis tables",
)

register_op(
    "rope",
    "deepseek_v4",
    "eager",
    dsv4_eager.forward,
    dsv4_eager.backward,
    description="PyTorch DeepSeek-V4 rotary embedding over a trailing interleaved slice",
)

register_op(
    "rope",
    "deepseek_v4",
    "triton",
    dsv4_triton.forward,
    dsv4_triton.backward,
    description="Triton DeepSeek-V4 rotary embedding over a trailing interleaved slice",
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rope",
    "deepseek_v4",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4 rotary embedding with optional in-place and conjugate rotation",
    wrapper=dsv4_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rope",
    "deepseek_v4",
    "cann",
    dsv4_cann.forward,
    dsv4_cann.backward,
    description="Ascend CANN DeepSeek-V4 rotary embedding over a trailing interleaved slice",
    requirement=dsv4_cann.AscendCannRopeRequirement(),
    requires=("cann_ops_transformer",),
)

register_op(
    "rope",
    "wan",
    "eager",
    wan_eager.forward,
    wan_eager.backward,
    description="PyTorch Wan rotary embedding using complex multiplication",
)

register_op(
    "rope",
    "wan",
    "triton",
    wan_triton.forward,
    wan_triton.backward,
    description="Triton Wan rotary embedding using complex multiplication",
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rope",
    "wan",
    "torch_npu",
    wan_npu.forward,
    wan_npu.backward,
    description="torch_npu Wan rotary embedding using complex multiplication",
    requirement=NpuKernelRequirement(),
)
