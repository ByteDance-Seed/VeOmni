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

"""DeepSeek Sparse Attention compound kernels.

``dsa_attention`` / ``dsa_indexer`` have ``deepseek_v4``, ``deepseek_v41``
and ``glm`` rows, and ``dsa_indexer`` also has a ``glm5_next`` row for
GLM-5.3-Flash's k-pool indexer selection. Fused impls are opaque wrappers
around TileLang, Triton, or FlashMLA ``Function.apply``. The ``deepseek_v4``
``triton`` indexer is the AMD ROCm counterpart of the TileLang one; its Triton
attention row implements the same sparse MQA contract. The ``deepseek_v4``
``cann`` rows call the Ascend CANN Lightning Indexer and sparse FlashMLA, and
the ``glm`` ``cann`` attention row calls the Ascend CANN sparse FlashMLA. The
``glm5_next`` ``cann`` indexer row calls ``pool_key_indexer``.
"""

from ...platform import NVIDIA_SM90_PLUS, ROCM_GPU, GpuKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .attention.deepseek_v4 import cann as dsv4_attn_cann
from .attention.deepseek_v4 import deepinfer as dsv4_attn_deepinfer
from .attention.deepseek_v4 import eager as dsv4_attn_eager
from .attention.deepseek_v4 import tilelang as dsv4_attn_tilelang
from .attention.deepseek_v4 import triton as dsv4_attn_triton
from .attention.glm import cann as glm_attn_cann
from .attention.glm import eager as glm_attn_eager
from .attention.glm import flashmla_cudnn as glm_attn_flashmla
from .indexer.deepseek_v4 import cann as dsv4_indexer_cann
from .indexer.deepseek_v4 import eager as dsv4_indexer_eager
from .indexer.deepseek_v4 import tilelang as dsv4_indexer_tilelang
from .indexer.deepseek_v4 import triton as dsv4_indexer_triton
from .indexer.deepseek_v41 import cann as dsv41_indexer_cann
from .indexer.deepseek_v41 import deepinfer as dsv41_indexer_deepinfer
from .indexer.deepseek_v41 import eager as dsv41_indexer_eager
from .indexer.deepseek_v41 import tilelang as dsv41_indexer_tilelang
from .indexer.glm import cudnn as glm_indexer_cudnn
from .indexer.glm import eager as glm_indexer_eager
from .indexer.glm5_next import cann as glm5_indexer_cann
from .indexer.glm5_next import eager as glm5_indexer_eager


_GPU = GpuKernelRequirement()
_TILELANG = GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,))
_ROCM = GpuKernelRequirement(platforms=(ROCM_GPU,))
_GLM_FUSED = GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,))

register_op(
    "dsa_attention",
    "deepseek_v4",
    "eager",
    description="PyTorch DeepSeek-V4 sparse attention",
    wrapper=dsv4_attn_eager.wrapper,
)

register_op(
    "dsa_attention",
    "deepseek_v4",
    "tilelang",
    description="TileLang DeepSeek-V4 sparse attention",
    wrapper=dsv4_attn_tilelang.wrapper,
    requirement=_TILELANG,
    requires=("tilelang",),
)

register_op(
    "dsa_attention",
    "deepseek_v4",
    "triton",
    description="Triton DeepSeek-V4 sparse attention for AMD ROCm",
    wrapper=dsv4_attn_triton.wrapper,
    requirement=_ROCM,
    requires=("triton",),
)

register_op(
    "dsa_attention",
    "deepseek_v4",
    "cann",
    description="Ascend CANN DeepSeek-V4 sparse attention",
    wrapper=dsv4_attn_cann.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)

register_op(
    "dsa_attention",
    "deepseek_v4",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4 sparse MQA attention with zero-copy ori_kv/cmp_kv",
    wrapper=dsv4_attn_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "dsa_attention",
    "glm",
    "eager",
    description="PyTorch GLM sparse attention",
    wrapper=glm_attn_eager.wrapper,
)

register_op(
    "dsa_attention",
    "glm",
    "flashmla_cudnn",
    description="FlashMLA cuDNN GLM sparse attention",
    wrapper=glm_attn_flashmla.wrapper,
    requirement=_GLM_FUSED,
    requires=("cudnn", "flash_mla"),
)

register_op(
    "dsa_attention",
    "glm",
    "cann",
    description="Ascend CANN GLM sparse attention (sparse FlashMLA, TND)",
    wrapper=glm_attn_cann.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)

register_op(
    "dsa_indexer",
    "deepseek_v4",
    "eager",
    description="PyTorch DeepSeek-V4 sparse-attention indexer",
    wrapper=dsv4_indexer_eager.wrapper,
)

register_op(
    "dsa_indexer",
    "deepseek_v4",
    "tilelang",
    description="TileLang DeepSeek-V4 sparse-attention indexer",
    wrapper=dsv4_indexer_tilelang.wrapper,
    requirement=_TILELANG,
    requires=("tilelang",),
)

register_op(
    "dsa_indexer",
    "deepseek_v4",
    "triton",
    description="Triton DeepSeek-V4 sparse-attention indexer for AMD ROCm",
    wrapper=dsv4_indexer_triton.wrapper,
    requirement=_ROCM,
    requires=("triton",),
)

register_op(
    "dsa_indexer",
    "deepseek_v4",
    "cann",
    description="Ascend CANN DeepSeek-V4 sparse-attention indexer",
    wrapper=dsv4_indexer_cann.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)

register_op(
    "dsa_indexer",
    "deepseek_v41",
    "eager",
    description="PyTorch DeepSeek-V4.1 two-stage sparse-attention indexer",
    wrapper=dsv41_indexer_eager.wrapper,
)

register_op(
    "dsa_indexer",
    "deepseek_v41",
    "tilelang",
    description="TileLang DeepSeek-V4.1 two-stage sparse-attention indexer",
    wrapper=dsv41_indexer_tilelang.wrapper,
    requirement=_TILELANG,
    requires=("tilelang",),
)

register_op(
    "dsa_indexer",
    "deepseek_v41",
    "cann",
    description="Ascend CANN DeepSeek-V4.1 sparse-attention indexer",
    wrapper=dsv41_indexer_cann.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)

register_op(
    "dsa_indexer",
    "deepseek_v41",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4.1 two-stage sparse-attention indexer",
    wrapper=dsv41_indexer_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "dsa_indexer",
    "glm",
    "eager",
    description="PyTorch GLM sparse-attention indexer",
    wrapper=glm_indexer_eager.wrapper,
)

register_op(
    "dsa_indexer",
    "glm",
    "cudnn",
    description="cuDNN GLM sparse-attention indexer",
    wrapper=glm_indexer_cudnn.wrapper,
    requirement=_GLM_FUSED,
    requires=("cudnn", "flash_mla"),
)

register_op(
    "dsa_indexer",
    "glm5_next",
    "eager",
    description="PyTorch GLM-5.3-Flash k-pool indexer selection",
    wrapper=glm5_indexer_eager.wrapper,
)

register_op(
    "dsa_indexer",
    "glm5_next",
    "cann",
    description="Ascend CANN GLM-5.3-Flash k-pool indexer (pool_key_indexer)",
    wrapper=glm5_indexer_cann.wrapper,
    requirement=NpuKernelRequirement(),
    requires=("cann_ops_transformer",),
)
