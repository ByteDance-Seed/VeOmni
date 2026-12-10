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

"""Gated delta-rule kernels used by Qwen3.5 GatedDeltaNet.

Three independent families share this package. They are not a compound
kernel and are not ``rms_norm`` variants.

``rms_norm_gated`` is ``weight * rms_norm(x) * act(gate)``, where ``act`` is
SiLU (``silu`` / ``swish`` / ``None``) or ``sigmoid`` as Qwen4-Exp selects
through ``output_gate_type``. Functional extra is *weight*. FLA's unused norm
bias is accepted.
``causal_conv1d`` is depthwise causal conv on ``[B, S, D]``. ``None`` or empty
bias / ``cu_seqlens`` are unused. FLA ``seq_idx`` / ``backend`` are accepted.
Eager has no varlen path.
``chunk_gated_delta_rule`` takes FLA ``[B, T, H, D]``. ``None`` or empty
``initial_state`` / ``cu_seqlens`` are unused. NPU varlen tables are accepted.
Eager has no varlen path.
"""

from ...platform import (
    GpuKernelRequirement,
    MluKernelRequirement,
    NpuKernelRequirement,
    NvidiaGpuPlatform,
)
from ...registry import register_op
from .causal_conv1d.standard import eager as conv_eager
from .causal_conv1d.standard import fla as conv_fla
from .causal_conv1d.standard import triton as conv_triton
from .causal_conv1d_update.standard import eager as conv_update_eager
from .causal_conv1d_update.standard import fla as conv_update_fla
from .causal_conv1d_update.standard import triton as conv_update_triton
from .chunk_gated_delta_rule.standard import eager as chunk_eager
from .chunk_gated_delta_rule.standard import fla as chunk_fla
from .chunk_gated_delta_rule.standard import fla_npu as chunk_fla_npu
from .chunk_gated_delta_rule.standard import flash_qla as chunk_flash_qla
from .chunk_gated_delta_rule.standard import triton as chunk_triton
from .recurrent_gated_delta_rule.standard import eager as recurrent_eager
from .recurrent_gated_delta_rule.standard import fla as recurrent_fla
from .rms_norm_gated.standard import eager as rms_eager
from .rms_norm_gated.standard import fla as rms_fla
from .rms_norm_gated.standard import torch_npu as rms_torch_npu


_GPU = GpuKernelRequirement()
_FLASH_QLA_GPU = GpuKernelRequirement(platforms=(NvidiaGpuPlatform(min_cc=90, max_cc=100),))

#: ``chunk_gated_delta_rule`` rows that consume grouped q/k heads directly, so a
#: model must not expand ``Hk`` up to ``Hv`` before the call. The flat ``fla``
#: and vendored ``triton`` rows index q/k/v with one head count and silently
#: mis-index ``Hk < Hv``, so models expand for every other implementation.
#: This is a backend fact, not model policy: models opt in individually, and a
#: model may keep the expanded layout for a grouped-capable row.
GROUPED_VALUE_HEAD_IMPLS = frozenset({"flash_qla", "fla_npu"})


register_op(
    "rms_norm_gated",
    "standard",
    "eager",
    description="PyTorch RMSNorm with a SiLU gate",
    wrapper=rms_eager.wrapper,
)

register_op(
    "rms_norm_gated",
    "standard",
    "fla",
    description="flash-linear-attention fused RMSNorm with a SiLU gate",
    wrapper=rms_fla.wrapper,
    requirement=_GPU,
    requires=("fla",),
)

register_op(
    "rms_norm_gated",
    "standard",
    "fla",
    description="flash-linear-attention fused RMSNorm with a SiLU gate",
    wrapper=rms_fla.wrapper,
    requirement=MluKernelRequirement(),
    requires=("fla",),
)

register_op(
    "rms_norm_gated",
    "standard",
    "fla",
    description="flash-linear-attention fused RMSNorm with a SiLU gate",
    wrapper=rms_fla.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("fla",),
)

register_op(
    "rms_norm_gated",
    "standard",
    "torch_npu",
    description="Fused RMSNorm using torch_npu; SiLU uses npu_swiglu and sigmoid uses the eager gate",
    wrapper=rms_torch_npu.wrapper,
    requirement=NpuKernelRequirement(),
)

register_op(
    "causal_conv1d",
    "standard",
    "eager",
    description="PyTorch depthwise causal convolution",
    wrapper=conv_eager.wrapper,
)

register_op(
    "causal_conv1d",
    "standard",
    "fla",
    description="flash-linear-attention depthwise causal convolution with variable-length support",
    wrapper=conv_fla.wrapper,
    requirement=_GPU,
    requires=("fla",),
)

register_op(
    "causal_conv1d",
    "standard",
    "fla",
    description="flash-linear-attention depthwise causal convolution with variable-length support",
    wrapper=conv_fla.wrapper,
    requirement=MluKernelRequirement(),
    requires=("fla",),
)

register_op(
    "causal_conv1d",
    "standard",
    "fla",
    description="flash-linear-attention depthwise causal convolution with variable-length support",
    wrapper=conv_fla.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("fla",),
)

register_op(
    "causal_conv1d",
    "standard",
    "triton",
    conv_triton.forward,
    conv_triton.backward,
    description="Vendored Triton depthwise causal convolution with variable-length support",
    requirement=NpuKernelRequirement(),
    requires=("triton",),
)

register_op(
    "causal_conv1d_update",
    "standard",
    "eager",
    description="PyTorch cached depthwise causal convolution decode step",
    wrapper=conv_update_eager.wrapper,
)

register_op(
    "causal_conv1d_update",
    "standard",
    "fla",
    description="flash-linear-attention cached depthwise causal convolution decode step",
    wrapper=conv_update_fla.wrapper,
    requirement=_GPU,
    requires=("fla",),
)

register_op(
    "causal_conv1d_update",
    "standard",
    "fla",
    description="flash-linear-attention cached depthwise causal convolution decode step",
    wrapper=conv_update_fla.wrapper,
    requirement=MluKernelRequirement(),
    requires=("fla",),
)

register_op(
    "causal_conv1d_update",
    "standard",
    "fla",
    description="flash-linear-attention cached depthwise causal convolution decode step",
    wrapper=conv_update_fla.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("fla",),
)

register_op(
    "causal_conv1d_update",
    "standard",
    "triton",
    description="Vendored Triton-Ascend cached depthwise causal convolution decode step",
    wrapper=conv_update_triton.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("triton",),
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "eager",
    description="PyTorch chunked gated delta rule",
    wrapper=chunk_eager.wrapper,
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "fla",
    description="flash-linear-attention chunked gated delta rule with variable-length support",
    wrapper=chunk_fla.wrapper,
    requirement=_GPU,
    requires=("fla",),
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "fla",
    description="flash-linear-attention chunked gated delta rule with variable-length support",
    wrapper=chunk_fla.wrapper,
    requirement=MluKernelRequirement(),
    requires=("fla",),
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "fla",
    description="flash-linear-attention chunked gated delta rule with variable-length support",
    wrapper=chunk_fla.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("fla",),
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "flash_qla",
    description="FlashQLA chunked gated delta rule",
    wrapper=chunk_flash_qla.wrapper,
    requirement=_FLASH_QLA_GPU,
    requires=("flash_qla",),
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "triton",
    chunk_triton.forward,
    chunk_triton.backward,
    description="Vendored Triton chunked gated delta rule with variable-length support",
    requirement=NpuKernelRequirement(),
    requires=("triton",),
)

register_op(
    "chunk_gated_delta_rule",
    "standard",
    "fla_npu",
    chunk_fla_npu.forward,
    chunk_fla_npu.backward,
    description="AscendC chunked gated delta rule with variable-length support",
    requirement=NpuKernelRequirement(),
    # AscendC runs GDN; input guarding and Q/K L2Norm still use Triton-Ascend.
    requires=("fla_npu", "triton"),
)

register_op(
    "recurrent_gated_delta_rule",
    "standard",
    "eager",
    description="PyTorch recurrent gated delta rule decode step",
    wrapper=recurrent_eager.wrapper,
)

register_op(
    "recurrent_gated_delta_rule",
    "standard",
    "fla",
    description="flash-linear-attention fused recurrent gated delta rule decode step",
    wrapper=recurrent_fla.wrapper,
    requirement=_GPU,
    requires=("fla",),
)

register_op(
    "recurrent_gated_delta_rule",
    "standard",
    "fla",
    description="flash-linear-attention fused recurrent gated delta rule decode step",
    wrapper=recurrent_fla.wrapper,
    requirement=MluKernelRequirement(),
    requires=("fla",),
)

register_op(
    "recurrent_gated_delta_rule",
    "standard",
    "fla",
    description="flash-linear-attention fused recurrent gated delta rule decode step",
    wrapper=recurrent_fla.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("fla",),
)
