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

"""Manifold-constrained Hyper-Connection kernels used by DeepSeek-V4 and DeepSeek-V4.1.

Four variants share this package: ``pre`` (supports ``collapse=True`` for V4 and
``collapse=False`` for V4.1 staggered mHC), ``post``, ``head`` (DeepSeek-V4),
and ``collapse`` (DeepSeek-V4.1 multi-stream weighted collapse). Eager is the
modeling math (regular autograd). ``tilelang`` uses TileKernels on SM90+.
``triton`` uses AMD Primus kernels on ROCm for DeepSeek-V4 ``pre``, ``post``,
and ``head`` only.
``cann`` is the Ascend CANN fused pre and post, with eager wrappers for
``head`` and ``collapse`` so one ``mhc_implementation`` name covers all variants.
For the V4.1 staggered mHC the ``pre`` kernel is ``mhc_pre_sinkhorn(pre_mix=...)``,
which fuses the projection, the Sinkhorn normalization and the pre-mix collapse
(with backward); ``cann_ops_transformer`` builds without that kernel keep the
eager pre transform.
"""

from ...platform import NVIDIA_SM90_PLUS, ROCM_GPU, GpuKernelRequirement, NpuKernelRequirement
from ...registry import register_op
from .collapse import deepinfer as collapse_deepinfer
from .collapse import eager as collapse_eager
from .collapse import tilelang as collapse_tilelang
from .head import eager as head_eager
from .head import tilelang as head_tilelang
from .head import triton as head_triton
from .post import cann as post_cann
from .post import deepinfer as post_deepinfer
from .post import eager as post_eager
from .post import tilelang as post_tilelang
from .post import triton as post_triton
from .pre import cann as pre_cann
from .pre import deepinfer as pre_deepinfer
from .pre import eager as pre_eager
from .pre import tilelang as pre_tilelang
from .pre import triton as pre_triton


_GPU = GpuKernelRequirement()
_TILELANG = GpuKernelRequirement(platforms=(NVIDIA_SM90_PLUS,))
_TRITON = GpuKernelRequirement(platforms=(ROCM_GPU,))
_CANN = NpuKernelRequirement()

register_op(
    "mhc",
    "pre",
    "eager",
    description="PyTorch DeepSeek-V4/V4.1 mHC pre transform with Sinkhorn normalization and optional collapse",
    wrapper=pre_eager.wrapper,
)

register_op(
    "mhc",
    "pre",
    "tilelang",
    description="TileKernels DeepSeek-V4/V4.1 mHC pre transform with Sinkhorn normalization and optional collapse",
    wrapper=pre_tilelang.wrapper,
    requirement=_TILELANG,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "pre",
    "tilelang",
    description="TileKernels DeepSeek-V4/V4.1 mHC pre transform with Sinkhorn normalization and optional collapse on Ascend NPU",
    wrapper=pre_tilelang.wrapper,
    requirement=_CANN,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "pre",
    "triton",
    description="Triton DeepSeek-V4 mHC pre transform with Sinkhorn normalization and collapse for AMD ROCm",
    wrapper=pre_triton.wrapper,
    requirement=_TRITON,
    requires=("triton",),
)

register_op(
    "mhc",
    "pre",
    "cann",
    description="Ascend CANN DeepSeek-V4/V4.1 mHC pre transform with Sinkhorn normalization; fuses the V4.1 pre-mix collapse (mhc_pre_sinkhorn)",
    wrapper=pre_cann.wrapper,
    requirement=_CANN,
    requires=("cann_ops_transformer",),
)

register_op(
    "mhc",
    "pre",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4/V4.1 mHC pre transform with Sinkhorn normalization",
    wrapper=pre_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "mhc",
    "post",
    "eager",
    description="PyTorch DeepSeek-V4 mHC residual post-mix",
    wrapper=post_eager.wrapper,
)

register_op(
    "mhc",
    "post",
    "tilelang",
    post_tilelang.forward,
    post_tilelang.backward,
    description="TileKernels DeepSeek-V4 mHC residual post-mix",
    requirement=_TILELANG,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "post",
    "tilelang",
    post_tilelang.forward,
    post_tilelang.backward,
    description="TileKernels DeepSeek-V4/V4.1 mHC residual post-mix on Ascend NPU",
    requirement=_CANN,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "post",
    "triton",
    description="Triton DeepSeek-V4 mHC residual post-mix for AMD ROCm",
    wrapper=post_triton.wrapper,
    requirement=_TRITON,
    requires=("triton",),
)

register_op(
    "mhc",
    "post",
    "cann",
    description="Ascend CANN DeepSeek-V4 mHC residual post-mix",
    wrapper=post_cann.wrapper,
    requirement=_CANN,
    requires=("cann_ops_transformer",),
)

register_op(
    "mhc",
    "post",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4/V4.1 mHC residual post-mix",
    wrapper=post_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)

register_op(
    "mhc",
    "head",
    "eager",
    description="PyTorch DeepSeek-V4 final mHC collapse",
    wrapper=head_eager.wrapper,
)

register_op(
    "mhc",
    "head",
    "tilelang",
    description="TileKernels DeepSeek-V4 final mHC collapse",
    wrapper=head_tilelang.wrapper,
    requirement=_TILELANG,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "head",
    "tilelang",
    description="TileKernels DeepSeek-V4 final mHC collapse on Ascend NPU",
    wrapper=head_tilelang.wrapper,
    requirement=_CANN,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "head",
    "triton",
    description="Triton DeepSeek-V4 final mHC collapse for AMD ROCm",
    wrapper=head_triton.wrapper,
    requirement=_TRITON,
    requires=("triton",),
)

register_op(
    "mhc",
    "head",
    "cann",
    description="PyTorch DeepSeek-V4 final mHC collapse for CANN builds (no CANN head kernel)",
    wrapper=head_eager.wrapper,
    requirement=_CANN,
)

register_op(
    "mhc",
    "collapse",
    "eager",
    description="PyTorch DeepSeek-V4.1 mHC multi-stream weighted collapse",
    wrapper=collapse_eager.wrapper,
)

register_op(
    "mhc",
    "collapse",
    "tilelang",
    description="TileKernels DeepSeek-V4.1 mHC multi-stream weighted collapse",
    wrapper=collapse_tilelang.wrapper,
    requirement=_TILELANG,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "collapse",
    "tilelang",
    description="TileKernels DeepSeek-V4.1 mHC multi-stream weighted collapse on Ascend NPU",
    wrapper=collapse_tilelang.wrapper,
    requirement=_CANN,
    requires=("tile_kernels",),
)

register_op(
    "mhc",
    "collapse",
    "cann",
    description="PyTorch DeepSeek-V4.1 mHC multi-stream weighted collapse for CANN builds",
    wrapper=collapse_eager.wrapper,
    requirement=_CANN,
)

register_op(
    "mhc",
    "collapse",
    "deepinfer",
    description="Inference-only Triton DeepSeek-V4.1 mHC multi-stream weighted collapse",
    wrapper=collapse_deepinfer.wrapper,
    requirement=_GPU,
    requires=("triton",),
)
