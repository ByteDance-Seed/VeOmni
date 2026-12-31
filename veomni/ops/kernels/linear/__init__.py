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

"""Linear projection kernel family.

Variant ``standard`` is a 2D linear projection ``x @ weight.T + bias``. Variant
``grouped`` is a block-diagonal grouped projection over ``n_groups`` head
groups.

Rows take the projection **module**, not raw tensors: ``op(self.q_a_proj, x)``.
``_module.resolve_projection`` decides how to reach the weight, so a model never
has to know whether it is looking at an ``nn.Linear`` or a wrapped one, and never
branches on the row itself.

The ``qat`` row sits next to the eager reference: it fake-quantizes both GEMM
operands and keeps the multiply in the model dtype, which is what an emulated
low-precision deployment GEMM computes. NVIDIA SM90+ and Ascend NPU use
TileLang; AMD gfx942/gfx950 uses the equivalent Triton quantizers.
``torchao`` serves TorchAO's dynamic FP8 and block-scaled MXFP8 GEMMs plus FP4 fake
quantization. It is ``standard`` only, so a model that also binds ``grouped`` (DeepSeek-V4) uses it
only on ``standard`` sites.

``deepgemm`` is not a recipe at all: it *is* the deployment GEMM, running forward,
input gradient and weight gradient on the FP8 tensor cores via DeepGEMM. ``qat``
emulates the same rounding and multiplies in the model dtype, so the two are
different kernels behind one field rather than two settings of one kernel.

The precision is a row *argument* (``dtype``), not part of the name: ``qat`` is
FP8-only (``dtype="fp8"``), and ``torchao`` serves FP8, MXFP8, NVFP4, and MXFP4.
"""

from functools import partial

from ...platform import NVIDIA_SM90_PLUS, GpuKernelRequirement, NpuKernelRequirement, NvidiaGpuPlatform
from ...qat._hardware import FP8_QUANTIZER_REQUIREMENT
from ...registry import register_op
from .grouped import deepgemm as grouped_deepgemm
from .grouped import deepinfer as grouped_deepinfer
from .grouped import eager as grouped_eager
from .grouped import qat as grouped_qat
from .standard import deepgemm as standard_deepgemm
from .standard import deepinfer as standard_deepinfer
from .standard import eager as standard_eager
from .standard import qat as standard_qat
from .standard import torchao as standard_torchao


_NPU = NpuKernelRequirement()
_QAT_GPU = FP8_QUANTIZER_REQUIREMENT
_NVIDIA_SM90_PLUS = GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,))
#: DeepGEMM ships Hopper and Blackwell kernels only. SM90 and SM100 are named
#: explicitly so an SM89 host -- which has an E4M3 type but no DeepGEMM kernel --
#: is refused at resolve time instead of failing inside the first launch.
_NVIDIA_SM90_OR_SM100 = GpuKernelRequirement(
    platforms=(NvidiaGpuPlatform(min_cc=90, max_cc=90), NvidiaGpuPlatform(min_cc=100, max_cc=100)),
)


register_op(
    "linear",
    "standard",
    "eager",
    description="PyTorch dense linear projection",
    wrapper=standard_eager.wrapper,
)

register_op(
    "linear",
    "standard",
    "qat",
    description="Blockwise FP8 fake-quantized dense linear projection",
    wrapper=standard_qat.wrapper,
    requirement=_QAT_GPU,
    all_gather=standard_qat.all_gather_spec,
)

register_op(
    "linear",
    "standard",
    "qat",
    description="Blockwise FP8 fake-quantized dense linear projection on Ascend NPU",
    wrapper=standard_qat.wrapper,
    requirement=_NPU,
    requires=("tilelang",),
    all_gather=standard_qat.all_gather_spec,
)

register_op(
    "linear",
    "standard",
    "torchao",
    description="TorchAO low-precision (FP8 / MXFP8 / NVFP4 / MXFP4) dense linear projection",
    wrapper=standard_torchao.wrapper,
    requires=("torchao",),
    all_gather=standard_torchao.all_gather_spec,
)

register_op(
    "linear",
    "grouped",
    "eager",
    description="PyTorch block-diagonal grouped linear projection",
    wrapper=grouped_eager.module_wrapper,
)

_GROUPED_FP32_ALL_GATHER = partial(standard_qat.all_gather_spec, allow_linear_subclass=True)


register_op(
    "linear",
    "grouped",
    "qat",
    description="Blockwise FP8 fake-quantized grouped linear projection",
    wrapper=grouped_qat.module_wrapper,
    requirement=_QAT_GPU,
    all_gather=_GROUPED_FP32_ALL_GATHER,
)

register_op(
    "linear",
    "grouped",
    "qat",
    description="Blockwise FP8 fake-quantized grouped linear projection on Ascend NPU",
    wrapper=grouped_qat.module_wrapper,
    requirement=_NPU,
    requires=("tilelang",),
    all_gather=_GROUPED_FP32_ALL_GATHER,
)

register_op(
    "linear",
    "standard",
    "deepgemm",
    description="DeepGEMM blockwise FP8 dense linear forward, input gradients and weight gradients",
    wrapper=standard_deepgemm.wrapper,
    requirement=_NVIDIA_SM90_OR_SM100,
    requires=("deep_gemm", "triton"),
    all_gather=standard_qat.all_gather_spec,
)

register_op(
    "linear",
    "grouped",
    "deepgemm",
    description="DeepGEMM blockwise FP8 grouped linear forward, input gradients and weight gradients",
    wrapper=grouped_deepgemm.wrapper,
    requirement=_NVIDIA_SM90_OR_SM100,
    requires=("deep_gemm", "triton"),
    all_gather=_GROUPED_FP32_ALL_GATHER,
)

register_op(
    "linear",
    "standard",
    "deepinfer",
    description="Pre-quantized FP8 inference dense linear (SM100 DeepGEMM, Triton, or TileLang)",
    wrapper=standard_deepinfer.wrapper,
    requirement=_NVIDIA_SM90_PLUS,
    requires=("triton",),
)

register_op(
    "linear",
    "grouped",
    "deepinfer",
    description="Pre-quantized FP8 inference grouped linear (SM100 DeepGEMM, Triton, or TileLang)",
    wrapper=grouped_deepinfer.wrapper,
    requirement=_NVIDIA_SM90_PLUS,
    requires=("triton",),
)


def paired_linear(x, linear_a, linear_b, *, op_a=None, op_b=None):
    """Run two projections sharing input ``x``, fusing work when both bind ``deepinfer``.

    Non-``deepinfer`` handles invoke each projection individually without altering
    training or standard-backend execution.
    """
    if op_a is None:
        op_a = getattr(linear_a, "veomni_linear", None)
    if op_b is None:
        op_b = getattr(linear_b, "veomni_linear", None)
    if (
        op_a is not None
        and op_b is not None
        and op_a.impl == "deepinfer"
        and op_b.impl == "deepinfer"
        and op_a.kwargs == op_b.kwargs
    ):
        return standard_deepinfer.paired_wrapper(linear_a, linear_b, x, **op_a.kwargs)

    out_a = op_a(linear_a, x) if op_a is not None else linear_a(x)
    out_b = op_b(linear_b, x) if op_b is not None else linear_b(x)
    return out_a, out_b
