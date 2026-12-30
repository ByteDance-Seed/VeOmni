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


"""Qwen4-Exp query-sparse attention (QSA).

All rows consume the compact ``[B, S, K]`` global token selection the QSA
indexer produces. ``eager`` expands it to a dense mask and runs quadratic GQA
as a portable numerical reference. ``tilelang`` gathers the selected K/V rows
on NVIDIA GPUs. ``triton`` builds forward and reverse tile lists on ROCm and
can consume the same selection before block-to-token expansion. ``torch_npu``
prunes per-query-chunk KV intervals with an int8 scatter mask and runs
``torch_npu.npu_fusion_attention`` on Ascend NPUs.

``qsa_indexer`` produces that selection. Packed-block boundaries and the
Ulysses/CP exchange stay in the model, because only the model knows the
sequence layout. These rows see one local attention call.
"""

from ...platform import NVIDIA_GPU, ROCM_GPU, GpuKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .standard import eager as qsa_eager
from .standard import tilelang as qsa_tilelang
from .standard import torch_npu as qsa_torch_npu
from .standard import triton as qsa_triton


register_op(
    "qsa_attention",
    "standard",
    "eager",
    description="PyTorch dense-mask QSA reference",
    wrapper=qsa_eager.wrapper,
)

register_op(
    "qsa_attention",
    "standard",
    "tilelang",
    description="TileLang gather-based QSA sparse attention",
    wrapper=qsa_tilelang.wrapper,
    requirement=GpuKernelRequirement(platforms=(NVIDIA_GPU,)),
    requires=("tilelang",),
)

register_op(
    "qsa_attention",
    "standard",
    "triton",
    description="Triton block-sparse QSA training with FP32 saved output on AMD ROCm",
    wrapper=qsa_triton.wrapper,
    requirement=GpuKernelRequirement(platforms=(ROCM_GPU,)),
    requires=("triton",),
)

register_op(
    "qsa_attention",
    "standard",
    "torch_npu",
    description="torch_npu bounded-mask QSA sparse attention",
    wrapper=qsa_torch_npu.wrapper,
    requirement=NpuKernelRequirement(),
)
