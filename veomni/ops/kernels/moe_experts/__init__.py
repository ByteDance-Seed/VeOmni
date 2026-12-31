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

"""MoE experts kernel family.

``standard`` is routed SwiGLU (split or merged fc1). ``gpt_oss`` is the
interleaved gate/up layout with bias and ``alpha`` / ``limit``. Eager is
the HF expert loop (regular autograd). Fused rows wrap the local Functions.
"""

from ...platform import (
    NVIDIA_SM70_PLUS,
    NVIDIA_SM90_PLUS,
    ROCM_GPU,
    GpuKernelRequirement,
    MluKernelRequirement,
    NpuKernelRequirement,
    NvidiaGpuPlatform,
)
from ...qat._hardware import FP8_QUANTIZER_REQUIREMENT
from ...registry import register_op
from .gpt_oss import eager as gpt_oss_eager
from .gpt_oss import quack as gpt_oss_quack
from .kimi_k3 import eager as kimi_k3_eager
from .kimi_k3 import fused_npu as kimi_k3_fused_npu
from .shared import token_permute, unpermute, weighted_combine
from .standard import deepgemm as standard_deepgemm
from .standard import deepinfer as standard_deepinfer
from .standard import eager as standard_eager
from .standard import hyper_megamoe as standard_hyper_megamoe
from .standard import mlu as standard_mlu
from .standard import npu as standard_npu
from .standard import qat as standard_qat
from .standard import quack as standard_quack
from .standard import triton as standard_triton
from .swiglu_oai import eager as swiglu_oai_eager
from .swiglu_oai import npu as swiglu_oai_npu
from .swiglu_oai import triton as swiglu_oai_triton


_GPU_SM70_OR_ROCM = GpuKernelRequirement(platforms=(NVIDIA_SM70_PLUS, ROCM_GPU))
_NVIDIA_SM90_PLUS = GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,))
_QAT_GPU = FP8_QUANTIZER_REQUIREMENT


class _TritonAscendRequirement(NpuKernelRequirement):
    """An importable Triton package alone does not guarantee the Ascend backend."""

    def matches(self) -> bool:
        """Require both an NPU and the Ascend compiler."""
        return super().matches() and standard_npu._is_triton_ascend_available()

    def check(self) -> None:
        """Reject explicit Triton requests when a generic build shadows Triton-Ascend."""
        if not self.matches():
            raise RuntimeError("The NPU alias combine requires Triton-Ascend.")


#: ``moe_experts`` rows that fake-quantize the operands they are handed. Adapters
#: need the real weights, and ``moe_experts_lora`` has no matching row, so an
#: expert-LoRA request on one of these must be refused rather than silently
#: falling back to a full-precision ``eager`` base.
#:
#: ``deepgemm`` belongs here for the same reason as ``qat``: its
#: ``GroupedLinear`` runs the FP8 GEMM in forward, dgrad *and* wgrad. Leaving it
#: out let a non-SwiGLU activation reach ``merged_experts_act_fn_forward`` -- plain
#: ``F.linear`` in the model dtype -- and train the routed experts unquantized
#: while the config said ``deepgemm``. The remaining rows (``fused_triton``,
#: ``fused_quack``, ``fused_npu``, ``fused_mlu``, ``eager``) do bf16 math and
#: ignore ``dtype``, so falling back changes nothing for them.
QUANTIZING_IMPLS = frozenset({"qat", "deepgemm"})


register_op(
    "moe_unpermute",
    "standard",
    "eager",
    wrapper=unpermute.eager,
    description="Deterministic weighted token combine with FP32 accumulation",
)
register_op(
    "moe_unpermute",
    "standard",
    "triton",
    wrapper=unpermute.triton,
    description="Deterministic fused weighted token combine with FP32 accumulation",
    requirement=GpuKernelRequirement(platforms=(NVIDIA_SM70_PLUS,)),
    requires=("triton",),
)

register_op(
    "moe_token_permute",
    "standard",
    "eager",
    wrapper=token_permute.permute_eager,
    description="PyTorch MoE token permutation grouped by selected expert indices",
)
register_op(
    "moe_token_permute",
    "standard",
    "torch_npu",
    wrapper=token_permute.permute_torch_npu,
    description="torch_npu fused MoE token permutation grouped by selected expert indices",
    requirement=NpuKernelRequirement(),
)
register_op(
    "moe_token_unpermute",
    "standard",
    "eager",
    wrapper=token_permute.unpermute_eager,
    description="PyTorch weighted MoE token unpermutation with FP32 accumulation from row_ids_map",
)
register_op(
    "moe_token_unpermute",
    "standard",
    "torch_npu",
    wrapper=token_permute.unpermute_torch_npu,
    description="torch_npu fused weighted MoE token unpermutation from row_ids_map",
    requirement=NpuKernelRequirement(),
)


register_op(
    "moe_unpermute",
    "alias",
    "eager",
    wrapper=weighted_combine.eager,
    description="Combine physical replica rows in logical routing order",
)
for requirement in (GpuKernelRequirement(platforms=(NVIDIA_SM70_PLUS,)), _TritonAscendRequirement()):
    register_op(
        "moe_unpermute",
        "alias",
        "triton",
        wrapper=weighted_combine.triton,
        description="Fused BF16 replica combine with backend-specific gradient reduction",
        requirement=requirement,
        requires=("triton",),
        default=True,
    )


register_op(
    "moe_experts",
    "standard",
    "eager",
    description="PyTorch routed SwiGLU MoE experts with split or merged gate/up weights",
    wrapper=standard_eager.wrapper,
)

register_op(
    "moe_experts",
    "standard",
    "fused_triton",
    description="Triton grouped-GEMM routed SwiGLU MoE experts",
    wrapper=standard_triton.wrapper,
    requirement=_GPU_SM70_OR_ROCM,
    requires=("triton",),
    default=True,
)

register_op(
    "moe_experts",
    "standard",
    "fused_mlu",
    description="Apex grouped-GEMM routed SwiGLU MoE experts",
    wrapper=standard_mlu.wrapper,
    requirement=MluKernelRequirement(),
    requires=("apex",),
    default=True,
)

register_op(
    "moe_experts",
    "standard",
    "fused_triton",
    description="Triton grouped-GEMM routed SwiGLU MoE experts",
    wrapper=standard_triton.wrapper,
    requirement=MluKernelRequirement(),
    requires=("triton",),
    default=True,
)

register_op(
    "moe_experts",
    "standard",
    "fused_quack",
    description="Quack CUTLASS/CuTe routed SwiGLU MoE experts",
    wrapper=standard_quack.wrapper,
    requirement=_NVIDIA_SM90_PLUS,
    requires=("quack",),
)

register_op(
    "moe_experts",
    "standard",
    "qat",
    description="Blockwise FP8/FP4 fake-quantized Triton grouped-GEMM routed SwiGLU MoE experts",
    wrapper=standard_qat.wrapper,
    requirement=_QAT_GPU,
    requires=("triton",),
    all_gather=standard_qat.all_gather_spec,
)

register_op(
    "moe_experts",
    "standard",
    "qat",
    description="Blockwise FP8/FP4 fake-quantized torch_npu grouped-GEMM routed SwiGLU MoE experts",
    wrapper=standard_qat.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("tilelang",),
    all_gather=standard_qat.all_gather_spec,
)

register_op(
    "moe_experts",
    "standard",
    "deepgemm",
    description="DeepGEMM blockwise FP8 expert forward, input gradients and weight gradients",
    wrapper=standard_deepgemm.wrapper,
    requirement=GpuKernelRequirement(
        platforms=(NvidiaGpuPlatform(min_cc=90, max_cc=90), NvidiaGpuPlatform(min_cc=100, max_cc=100)),
    ),
    requires=("deep_gemm", "triton"),
    all_gather=standard_deepgemm.all_gather_spec,
)

register_op(
    "moe_experts",
    "standard",
    "deepinfer",
    description="Pre-quantized FP4 inference routed MoE experts (SM100 DeepGEMM, Triton, or TileLang)",
    wrapper=standard_deepinfer.wrapper,
    requirement=_NVIDIA_SM90_PLUS,
    requires=("triton",),
)

register_op(
    "moe_experts",
    "standard",
    "fused_npu",
    description="torch_npu grouped-GEMM routed SwiGLU MoE experts",
    wrapper=standard_npu.wrapper,
    requirement=NpuKernelRequirement(),
    default=True,
)

register_op(
    "moe_experts",
    "standard",
    "fused_hyper_megamoe",
    description="Hyper MegaMoE BF16 merged SwiGLU experts (experimental)",
    wrapper=standard_hyper_megamoe.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("hyper_multicore",),
)

register_op(
    "moe_experts",
    "gpt_oss",
    "eager",
    description="PyTorch GPT-OSS MoE experts with interleaved gate/up weights and bias",
    wrapper=gpt_oss_eager.wrapper,
)

register_op(
    "moe_experts",
    "gpt_oss",
    "fused_quack",
    description="Quack CUTLASS/CuTe GPT-OSS MoE experts with interleaved gate/up weights and bias",
    wrapper=gpt_oss_quack.wrapper,
    requirement=_NVIDIA_SM90_PLUS,
    requires=("quack",),
)


register_op(
    "moe_experts",
    "kimi_k3",
    "eager",
    description="PyTorch routed SituGLU MoE experts (Kimi K3)",
    wrapper=kimi_k3_eager.wrapper,
)

register_op(
    "moe_experts",
    "kimi_k3",
    "fused_npu",
    description="NPU group-GEMM situ fused MoE experts (Kimi K3 SituGLU, EP-aware)",
    wrapper=kimi_k3_fused_npu.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("triton",),
    default=True,
)

register_op(
    "moe_experts",
    "swiglu_oai",
    "eager",
    description="PyTorch SwiGLU-OAI MoE experts with merged gate/up weights",
    wrapper=swiglu_oai_eager.wrapper,
)

register_op(
    "moe_experts",
    "swiglu_oai",
    "fused_triton",
    description="Triton grouped-GEMM SwiGLU-OAI MoE experts",
    wrapper=swiglu_oai_triton.wrapper,
    requirement=_GPU_SM70_OR_ROCM,
    requires=("triton",),
    default=True,
)

register_op(
    "moe_experts",
    "swiglu_oai",
    "fused_npu",
    description="torch_npu grouped-GEMM SwiGLU-OAI MoE experts",
    wrapper=swiglu_oai_npu.wrapper,
    requirement=NpuKernelRequirement(),
    default=True,
)
