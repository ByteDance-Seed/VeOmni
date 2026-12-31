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

"""RMSNorm kernel family.

Variants: ``standard`` (offset 0, llama-style cast), ``deepseek_v4`` (offset 0,
fp32 affine scale), ``offset`` (offset 1, gemma-style fp32 scale), ``unweighted``
(no affine weight, ``rstd`` rounded before the multiply), ``gemma4`` (no affine
weight, single cast on the final product), ``residual_add`` (fused residual add
+ standard RMSNorm), and ``residual_add_offset`` (fused residual add + offset
RMSNorm). Every variant accepts optional ``group_size`` to reduce last-dim
chunks independently. Each variant registers an eager row plus optional CUDA /
MLU / NPU adapters.
"""

from ...platform import GpuKernelRequirement, MluKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .deepseek_v4 import deepinfer as deepseek_v4_deepinfer
from .deepseek_v4 import eager as deepseek_v4_eager
from .deepseek_v4 import liger_kernel as deepseek_v4_liger
from .deepseek_v4 import torch_npu as deepseek_v4_npu
from .gemma4 import eager as gemma4_eager
from .offset import eager as offset_eager
from .offset import liger_kernel as offset_liger
from .offset import torch_npu as offset_npu
from .residual_add import eager as residual_add_eager
from .residual_add import liger_kernel as residual_add_liger
from .residual_add import torch_npu as residual_add_npu
from .residual_add import triton as residual_add_triton
from .residual_add_offset import eager as residual_add_offset_eager
from .residual_add_offset import liger_kernel as residual_add_offset_liger
from .residual_add_offset import torch_npu as residual_add_offset_npu
from .standard import eager as standard_eager
from .standard import liger_kernel as standard_liger
from .standard import torch_npu as standard_npu
from .standard import triton as standard_triton
from .unweighted import deepinfer as unweighted_deepinfer
from .unweighted import eager as unweighted_eager
from .unweighted import liger_kernel as unweighted_liger
from .unweighted import torch_npu as unweighted_npu


_GPU = GpuKernelRequirement()
_MLU = MluKernelRequirement()


register_op(
    "rms_norm",
    "standard",
    "eager",
    standard_eager.forward,
    standard_eager.backward,
    description="PyTorch standard RMSNorm with Llama-style casting",
)

register_op(
    "rms_norm",
    "standard",
    "liger_kernel",
    standard_liger.forward,
    standard_liger.backward,
    description="Liger Kernel standard RMSNorm with Llama-style casting",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "standard",
    "liger_kernel",
    standard_liger.forward,
    standard_liger.backward,
    description="Liger Kernel standard RMSNorm with Llama-style casting",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "standard",
    "torch_npu",
    standard_npu.forward,
    standard_npu.backward,
    description="torch_npu standard RMSNorm with Llama-style casting",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rms_norm",
    "standard",
    "triton",
    standard_triton.forward,
    standard_triton.backward,
    description="Triton standard RMSNorm with Llama-style casting",
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rms_norm",
    "deepseek_v4",
    "eager",
    deepseek_v4_eager.forward,
    deepseek_v4_eager.backward,
    description="PyTorch DeepSeek-V4 RMSNorm with an fp32 affine scale",
)

register_op(
    "rms_norm",
    "deepseek_v4",
    "liger_kernel",
    deepseek_v4_liger.forward,
    deepseek_v4_liger.backward,
    description="Liger Kernel DeepSeek-V4 RMSNorm with offset 0 and Gemma-style scaling",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "deepseek_v4",
    "liger_kernel",
    deepseek_v4_liger.forward,
    deepseek_v4_liger.backward,
    description="Liger Kernel DeepSeek-V4 RMSNorm with offset 0 and Gemma-style scaling",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "deepseek_v4",
    "torch_npu",
    deepseek_v4_npu.forward,
    deepseek_v4_npu.backward,
    description="torch_npu DeepSeek-V4 RMSNorm with offset 0",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rms_norm",
    "deepseek_v4",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4 RMSNorm with optional fused FP8 activation quantization",
    wrapper=deepseek_v4_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rms_norm",
    "offset",
    "eager",
    offset_eager.forward,
    offset_eager.backward,
    description="PyTorch RMSNorm with offset-1 weights and Gemma-style scaling",
)

register_op(
    "rms_norm",
    "offset",
    "liger_kernel",
    offset_liger.forward,
    offset_liger.backward,
    description="Liger Kernel RMSNorm with offset-1 weights and Gemma-style scaling",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "offset",
    "liger_kernel",
    offset_liger.forward,
    offset_liger.backward,
    description="Liger Kernel RMSNorm with offset-1 weights and Gemma-style scaling",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "offset",
    "torch_npu",
    offset_npu.forward,
    offset_npu.backward,
    description="torch_npu RMSNorm with offset-1 weights and Gemma-style scaling",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rms_norm",
    "gemma4",
    "eager",
    gemma4_eager.forward,
    gemma4_eager.backward,
    description="PyTorch RMSNorm without an affine weight, casting once on the final product",
)

register_op(
    "rms_norm",
    "unweighted",
    "eager",
    unweighted_eager.forward,
    unweighted_eager.backward,
    description="PyTorch RMSNorm without an affine weight",
)

register_op(
    "rms_norm",
    "unweighted",
    "liger_kernel",
    unweighted_liger.forward,
    unweighted_liger.backward,
    description="Liger Kernel RMSNorm without an affine weight",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "unweighted",
    "liger_kernel",
    unweighted_liger.forward,
    unweighted_liger.backward,
    description="Liger Kernel RMSNorm without an affine weight",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "unweighted",
    "deepinfer",
    description="Inference-only Triton unweighted RMSNorm",
    wrapper=unweighted_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rms_norm",
    "unweighted",
    "torch_npu",
    unweighted_npu.forward,
    unweighted_npu.backward,
    description="torch_npu RMSNorm without an affine weight",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rms_norm",
    "residual_add",
    "eager",
    residual_add_eager.forward,
    residual_add_eager.backward,
    description="PyTorch fused residual-add + standard RMSNorm with Llama-style casting",
)

register_op(
    "rms_norm",
    "residual_add",
    "liger_kernel",
    residual_add_liger.forward,
    residual_add_liger.backward,
    description="Liger Kernel fused residual-add + standard RMSNorm with Llama-style casting",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "residual_add",
    "liger_kernel",
    residual_add_liger.forward,
    residual_add_liger.backward,
    description="Liger Kernel fused residual-add + standard RMSNorm with Llama-style casting",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "residual_add",
    "torch_npu",
    residual_add_npu.forward,
    residual_add_npu.backward,
    description="torch_npu fused residual-add + standard RMSNorm with Llama-style casting",
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "rms_norm",
    "residual_add",
    "triton",
    residual_add_triton.forward,
    residual_add_triton.backward,
    description="Triton fused residual-add + standard RMSNorm with Llama-style casting",
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "rms_norm",
    "residual_add_offset",
    "eager",
    residual_add_offset_eager.forward,
    residual_add_offset_eager.backward,
    description="PyTorch fused residual-add + offset-1 RMSNorm with Gemma-style scaling",
)

register_op(
    "rms_norm",
    "residual_add_offset",
    "liger_kernel",
    residual_add_offset_liger.forward,
    residual_add_offset_liger.backward,
    description="Liger Kernel fused residual-add + offset-1 RMSNorm with Gemma-style scaling",
    requirement=_GPU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "residual_add_offset",
    "liger_kernel",
    residual_add_offset_liger.forward,
    residual_add_offset_liger.backward,
    description="Liger Kernel fused residual-add + offset-1 RMSNorm with Gemma-style scaling",
    requirement=_MLU,
    requires=("liger_kernel",),
    default=True,
)

register_op(
    "rms_norm",
    "residual_add_offset",
    "torch_npu",
    residual_add_offset_npu.forward,
    residual_add_offset_npu.backward,
    description="torch_npu fused residual-add + offset-1 RMSNorm with Gemma-style scaling",
    requirement=NpuKernelRequirement(),
    default=True,
)
