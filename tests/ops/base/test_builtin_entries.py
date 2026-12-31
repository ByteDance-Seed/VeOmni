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

"""Canonical metadata contract for built-in operation registry rows."""

from __future__ import annotations

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OP_REGISTRY
from veomni.ops.kernels.rope.deepseek_v4.cann import AscendCannRopeRequirement
from veomni.ops.platform import (
    GpuKernelRequirement,
    MluKernelRequirement,
    NpuKernelRequirement,
    NvidiaGpuPlatform,
    RocmGpuPlatform,
    XpuKernelRequirement,
)
from veomni.utils.import_utils import is_package_available


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


_QHC_BUILTIN = "cann_ops_transformer.ops.mhc.text_gated_residual"
_QHC_CUSTOM = "cann_ops_transformer_custom.ops.mhc.text_gated_residual"
_QHC_DEP = (
    _QHC_CUSTOM if is_package_available(_QHC_CUSTOM) and not is_package_available(_QHC_BUILTIN) else _QHC_BUILTIN
)

_ANY = None
_GPU = ("gpu", (("nvidia", None, None), ("rocm", None, None)))
_GPU_SM70 = ("gpu", (("nvidia", 70, None), ("rocm", None, None)))
_GPU_SM80 = ("gpu", (("nvidia", 80, None), ("rocm", None, None)))
_GPU_NVIDIA = ("gpu", (("nvidia", None, None),))
_GPU_NVIDIA_SM70 = ("gpu", (("nvidia", 70, None),))
_GPU_NVIDIA_SM80 = ("gpu", (("nvidia", 80, None),))
_GPU_NVIDIA_SM89 = ("gpu", (("nvidia", 89, None),))
_GPU_NVIDIA_SM89_ROCM = ("gpu", (("nvidia", 89, None), ("rocm", None, None)))
_GPU_NVIDIA_SM90 = ("gpu", (("nvidia", 90, None),))
_GPU_NVIDIA_SM90_ROCM_GFX942_GFX950 = (
    "gpu",
    (("nvidia", 90, None), ("rocm", ("gfx942", "gfx950"), None)),
)
_GPU_NVIDIA_SM90_OR_SM100 = ("gpu", (("nvidia", 90, 90), ("nvidia", 100, 100)))
_GPU_NVIDIA_SM100 = ("gpu", (("nvidia", 100, None),))
_GPU_NVIDIA_SM90_TO_SM100 = ("gpu", (("nvidia", 90, 100),))
_GPU_ROCM = ("gpu", (("rocm", None, None),))
_NPU = ("npu", ())
_MLU = ("mlu", ())
_XPU = ("xpu", ())


_BUILTIN_ENTRIES = (
    ("moe_unpermute", "alias", "eager", "any", _ANY, ()),
    ("moe_unpermute", "alias", "triton", "cuda", _GPU_NVIDIA_SM70, ("triton",)),
    ("moe_unpermute", "alias", "triton", "npu", _NPU, ("triton",)),
    ("moe_unpermute", "standard", "eager", "any", _ANY, ()),
    ("moe_unpermute", "standard", "triton", "cuda", _GPU_NVIDIA_SM70, ("triton",)),
    ("moe_token_permute", "standard", "eager", "any", _ANY, ()),
    ("moe_token_permute", "standard", "torch_npu", "npu", _NPU, ()),
    ("moe_token_unpermute", "standard", "eager", "any", _ANY, ()),
    ("moe_token_unpermute", "standard", "torch_npu", "npu", _NPU, ()),
    ("dllm_hole_attention", "standard", "eager", "any", _ANY, ()),
    ("dllm_hole_attention", "standard", "triton", "cuda", _GPU_NVIDIA, ("triton",)),
    ("wide_varlen_attention", "standard", "eager", "any", _ANY, ()),
    ("wide_varlen_attention", "standard", "triton", "cuda", _GPU_NVIDIA, ("triton",)),
    ("async_ulysses_qkv", "standard", "eager", "any", _ANY, ()),
    ("async_ulysses_qkv", "dit", "eager", "any", _ANY, ()),
    ("async_ulysses_qkv", "bagel", "eager", "any", _ANY, ()),
    ("async_ulysses_o", "standard", "eager", "any", _ANY, ()),
    ("async_ulysses_o", "dit", "eager", "any", _ANY, ()),
    ("async_ulysses_o", "bagel", "eager", "any", _ANY, ()),
    ("attention", "standard", "eager", "any", _ANY, ()),
    ("attention", "standard", "sdpa", "any", _ANY, ()),
    ("attention", "standard", "flash_attention_2", "cuda", _GPU_SM80, ("flash_attn",)),
    ("attention", "standard", "flash_attention_2", "npu", _NPU, ()),
    ("attention", "standard", "flash_attention_2", "mlu", _MLU, ("flash_attn",)),
    ("attention", "standard", "flash_attention_2_hub", "cuda", _GPU_NVIDIA_SM80, ("kernels",)),
    ("attention", "standard", "flash_attention_2_hub", "xpu", _XPU, ("kernels",)),
    ("attention", "standard", "flash_attention_3", "cuda", _GPU_NVIDIA_SM90, ("flash_attn_interface",)),
    ("attention", "standard", "flash_attention_3_hub", "cuda", _GPU_NVIDIA_SM90, ("kernels",)),
    ("attention", "standard", "flash_attention_4", "cuda", _GPU_NVIDIA_SM90, ("flash_attn.cute",)),
    ("attention", "standard", "flex_attention", "cuda", _GPU_NVIDIA, ()),
    (
        "attention",
        "standard",
        "magi_attention",
        "cuda",
        _GPU_NVIDIA_SM100,
        ("magi_attention", "flash_attn_cute", "debugpy"),
    ),
    ("attention", "standard", "veomni_eager", "any", _ANY, ()),
    ("attention", "standard", "veomni_flash_attention_2", "cuda", _GPU_SM80, ("flash_attn",)),
    ("attention", "standard", "veomni_flash_attention_2", "npu", _NPU, ()),
    ("attention", "standard", "veomni_flash_attention_2", "mlu", _MLU, ("flash_attn",)),
    ("attention", "standard", "veomni_flash_attention_2_hub", "cuda", _GPU_NVIDIA_SM80, ("kernels",)),
    ("attention", "standard", "veomni_flash_attention_2_hub", "xpu", _XPU, ("kernels",)),
    (
        "attention",
        "standard",
        "veomni_flash_attention_3",
        "cuda",
        _GPU_NVIDIA_SM90,
        ("flash_attn_interface",),
    ),
    ("attention", "standard", "veomni_flash_attention_3_hub", "cuda", _GPU_NVIDIA_SM90, ("kernels",)),
    ("attention", "standard", "veomni_flash_attention_4", "cuda", _GPU_NVIDIA_SM90, ("flash_attn.cute",)),
    ("attention", "standard", "veomni_flash_attention_aiter", "cuda", _GPU_ROCM, ("aiter",)),
    ("attention", "standard", "veomni_flex_attention", "cuda", _GPU_NVIDIA, ()),
    (
        "attention",
        "standard",
        "veomni_magi_attention",
        "cuda",
        _GPU_NVIDIA_SM100,
        ("magi_attention", "flash_attn_cute", "debugpy"),
    ),
    ("attention", "standard", "veomni_sage_attention", "cuda", _GPU_NVIDIA_SM80, ("sageattention",)),
    ("attention", "standard", "veomni_sdpa", "any", _ANY, ()),
    ("dsa_attention", "deepseek_v4", "eager", "any", _ANY, ()),
    ("dsa_attention", "deepseek_v4", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tilelang",)),
    ("dsa_attention", "deepseek_v4", "triton", "cuda", _GPU_ROCM, ("triton",)),
    ("dsa_attention", "deepseek_v4", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("dsa_attention", "deepseek_v4", "deepinfer", "cuda", _GPU, ("triton",)),
    ("dsa_attention", "glm", "eager", "any", _ANY, ()),
    ("dsa_attention", "glm", "flashmla_cudnn", "cuda", _GPU_NVIDIA_SM90, ("cudnn", "flash_mla")),
    ("dsa_attention", "glm", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("dsa_indexer", "deepseek_v4", "eager", "any", _ANY, ()),
    ("dsa_indexer", "deepseek_v4", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tilelang",)),
    ("dsa_indexer", "deepseek_v4", "triton", "cuda", _GPU_ROCM, ("triton",)),
    ("dsa_indexer", "deepseek_v4", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("dsa_indexer", "deepseek_v41", "eager", "any", _ANY, ()),
    ("dsa_indexer", "deepseek_v41", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tilelang",)),
    ("dsa_indexer", "deepseek_v41", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("dsa_indexer", "deepseek_v41", "deepinfer", "cuda", _GPU, ("triton",)),
    ("compressor", "deepseek_v41", "eager", "any", _ANY, ()),
    ("compressor", "deepseek_v41", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("dsa_indexer", "glm", "eager", "any", _ANY, ()),
    ("dsa_indexer", "glm", "cudnn", "cuda", _GPU_NVIDIA_SM90, ("cudnn", "flash_mla")),
    ("dsa_indexer", "glm5_next", "eager", "any", _ANY, ()),
    ("dsa_indexer", "glm5_next", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("rms_norm_gated", "standard", "eager", "any", _ANY, ()),
    ("rms_norm_gated", "standard", "fla", "cuda", _GPU, ("fla",)),
    ("rms_norm_gated", "standard", "fla", "mlu", _MLU, ("fla",)),
    ("rms_norm_gated", "standard", "fla", "npu", _NPU, ("fla",)),
    ("rms_norm_gated", "standard", "torch_npu", "npu", _NPU, ()),
    ("rms_norm_gated", "standard", "triton", "npu", _NPU, ("triton",)),
    ("causal_conv1d", "standard", "eager", "any", _ANY, ()),
    ("causal_conv1d", "standard", "fla", "cuda", _GPU, ("fla",)),
    ("causal_conv1d", "standard", "fla", "mlu", _MLU, ("fla",)),
    ("causal_conv1d", "standard", "fla", "npu", _NPU, ("fla",)),
    ("causal_conv1d", "standard", "triton", "npu", _NPU, ("triton",)),
    ("causal_conv1d", "standard", "fla_npu", "npu", _NPU, ("fla_npu",)),
    ("chunk_gated_delta_rule", "standard", "eager", "any", _ANY, ()),
    ("chunk_gated_delta_rule", "standard", "fla", "cuda", _GPU, ("fla",)),
    ("chunk_gated_delta_rule", "standard", "fla", "mlu", _MLU, ("fla",)),
    ("chunk_gated_delta_rule", "standard", "fla", "npu", _NPU, ("fla",)),
    (
        "chunk_gated_delta_rule",
        "standard",
        "flash_qla",
        "cuda",
        _GPU_NVIDIA_SM90_TO_SM100,
        ("flash_qla",),
    ),
    ("chunk_gated_delta_rule", "standard", "triton", "npu", _NPU, ("triton",)),
    ("chunk_gated_delta_rule", "standard", "fla_npu", "npu", _NPU, ("fla_npu", "triton")),
    ("load_balancing_loss", "standard", "eager", "any", _ANY, ()),
    ("load_balancing_loss", "standard", "triton", "cuda", _GPU, ("triton",)),
    ("qhc_inject", "standard", "eager", "any", _ANY, ()),
    ("qhc_inject", "standard", "triton", "npu", _NPU, ("triton",)),
    ("chunk_kda", "kimi_k3", "eager", "any", _ANY, ()),
    ("chunk_kda", "kimi_k3", "fla", "cuda", _GPU, ("fla",)),
    ("chunk_kda", "kimi_k3", "ascendc", "npu", _NPU, ("fla_npu", "triton_ascend_kernels")),
    ("cross_entropy_loss", "standard", "eager", "any", _ANY, ()),
    ("cross_entropy_loss", "standard", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("cross_entropy_loss", "standard", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("cross_entropy_loss", "standard", "chunk_loss", "any", _ANY, ()),
    ("cross_entropy_loss", "standard", "chunk_loss", "npu", _NPU, ()),
    ("cross_entropy_loss", "standard", "cce", "npu", _NPU, ("triton",)),
    ("cross_entropy_loss", "weighted", "eager", "any", _ANY, ()),
    ("cross_entropy_loss", "weighted", "chunk_loss", "any", _ANY, ()),
    ("token_logprobs", "standard", "eager", "any", _ANY, ()),
    ("token_logprobs", "standard", "flash_attn", "cuda", _GPU, ("flash_attn.ops.triton.cross_entropy",)),
    ("token_logprobs", "standard", "torch_npu", "npu", _NPU, ()),
    ("mhc", "pre", "eager", "any", _ANY, ()),
    ("mhc", "pre", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tile_kernels",)),
    ("mhc", "pre", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("mhc", "pre", "triton", "cuda", _GPU_ROCM, ("triton",)),
    ("mhc", "pre", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("mhc", "pre", "deepinfer", "cuda", _GPU, ("triton",)),
    ("mhc", "post", "eager", "any", _ANY, ()),
    ("mhc", "post", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tile_kernels",)),
    ("mhc", "post", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("mhc", "post", "triton", "cuda", _GPU_ROCM, ("triton",)),
    ("mhc", "post", "cann", "npu", _NPU, ("cann_ops_transformer",)),
    ("mhc", "post", "deepinfer", "cuda", _GPU, ("triton",)),
    ("mhc", "head", "eager", "any", _ANY, ()),
    ("mhc", "head", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tile_kernels",)),
    ("mhc", "head", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("mhc", "head", "triton", "cuda", _GPU_ROCM, ("triton",)),
    ("mhc", "head", "cann", "npu", _NPU, ()),
    ("mhc", "collapse", "eager", "any", _ANY, ()),
    ("mhc", "collapse", "tilelang", "cuda", _GPU_NVIDIA_SM90, ("tile_kernels",)),
    ("mhc", "collapse", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("mhc", "collapse", "cann", "npu", _NPU, ()),
    ("mhc", "collapse", "deepinfer", "cuda", _GPU, ("triton",)),
    ("engram", "gate", "eager", "any", _ANY, ()),
    ("engram", "gate", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("moe_router", "deepseek_v41", "eager", "any", _ANY, ()),
    ("moe_router", "deepseek_v41", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("qhc", "standard", "eager", "any", _ANY, ()),
    ("qhc", "standard", "cann", "npu", _NPU, (_QHC_DEP,)),
    ("qsa_attention", "standard", "eager", "any", _ANY, ()),
    ("qsa_attention", "standard", "tilelang", "cuda", _GPU_NVIDIA, ("tilelang",)),
    ("qsa_attention", "standard", "torch_npu", "npu", _NPU, ()),
    ("qsa_indexer", "standard", "eager", "any", _ANY, ()),
    ("minimax_sparse_indexer", "standard", "eager", "any", _ANY, ()),
    ("minimax_sparse_attention", "standard", "eager", "any", _ANY, ()),
    ("minimax_sparse_attention", "standard", "torch_npu", "npu", _NPU, ()),
    ("moe_experts", "standard", "eager", "any", _ANY, ()),
    ("moe_experts", "standard", "fused_triton", "cuda", _GPU_SM70, ("triton",)),
    ("moe_experts", "standard", "fused_triton", "mlu", _MLU, ("triton",)),
    ("moe_experts", "standard", "fused_quack", "cuda", _GPU_NVIDIA_SM90, ("quack",)),
    ("moe_experts", "standard", "qat", "cuda", _GPU_NVIDIA_SM90_ROCM_GFX942_GFX950, ("triton",)),
    ("moe_experts", "standard", "qat", "npu", _NPU, ("tilelang",)),
    ("moe_experts", "standard", "deepgemm", "cuda", _GPU_NVIDIA_SM90_OR_SM100, ("deep_gemm", "triton")),
    ("moe_experts", "standard", "deepinfer", "cuda", _GPU_NVIDIA_SM90, ("triton",)),
    ("moe_experts", "standard", "fused_npu", "npu", _NPU, ()),
    ("moe_experts", "standard", "fused_hyper_megamoe", "npu", _NPU, ("hyper_multicore",)),
    ("moe_experts", "standard", "fused_mlu", "mlu", _MLU, ("apex",)),
    ("moe_experts", "gpt_oss", "eager", "any", _ANY, ()),
    ("moe_experts", "gpt_oss", "fused_quack", "cuda", _GPU_NVIDIA_SM90, ("quack",)),
    ("moe_experts", "swiglu_oai", "eager", "any", _ANY, ()),
    ("moe_experts", "swiglu_oai", "fused_triton", "cuda", _GPU_SM70, ("triton",)),
    ("moe_experts", "swiglu_oai", "fused_npu", "npu", _NPU, ()),
    ("moe_experts", "kimi_k3", "eager", "any", _ANY, ()),
    ("moe_experts", "kimi_k3", "fused_npu", "npu", _NPU, ("triton",)),
    ("moe_experts_lora", "shared", "eager", "any", _ANY, ()),
    ("moe_experts_lora", "shared", "fused_triton", "cuda", _GPU_SM70, ("triton",)),
    ("moe_experts_lora", "shared", "fused_npu", "npu", _NPU, ()),
    ("moe_experts_lora", "independent", "eager", "any", _ANY, ()),
    ("moe_experts_lora", "independent", "fused_triton", "cuda", _GPU_SM70, ("triton",)),
    ("moe_experts_lora", "independent", "fused_npu", "npu", _NPU, ()),
    ("kv_round", "standard", "none", "any", _ANY, ()),
    ("kv_round", "standard", "eager", "any", _ANY, ()),
    ("kv_round", "standard", "triton", "cuda", _GPU_NVIDIA_SM89_ROCM, ("triton",)),
    ("kv_round", "standard", "triton", "npu", _NPU, ("triton",)),
    ("kv_round", "deepseek_v4", "none", "any", _ANY, ()),
    ("kv_round", "deepseek_v4", "eager", "any", _ANY, ()),
    ("kv_round", "deepseek_v4", "triton", "cuda", _GPU_NVIDIA_SM89_ROCM, ("triton",)),
    ("kv_round", "deepseek_v4", "triton", "npu", _NPU, ("triton",)),
    ("kv_round", "fp4", "none", "any", _ANY, ()),
    ("kv_round", "fp4", "eager", "any", _ANY, ()),
    # NVIDIA-only on GPU: ``triton_fp4_roundtrip`` hands every ROCm input to the eager row,
    # so advertising ROCm would select a backend that never runs.
    ("kv_round", "fp4", "triton", "cuda", _GPU_NVIDIA_SM89, ("triton",)),
    ("kv_round", "fp4", "triton", "npu", _NPU, ("triton",)),
    ("layer_norm", "standard", "eager", "any", _ANY, ()),
    ("layer_norm", "standard", "apex", "cuda", _GPU, ("fused_layer_norm_cuda",)),
    ("linear", "standard", "eager", "any", _ANY, ()),
    ("linear", "standard", "qat", "cuda", _GPU_NVIDIA_SM90_ROCM_GFX942_GFX950, ()),
    ("linear", "standard", "qat", "npu", _NPU, ("tilelang",)),
    ("linear", "standard", "torchao", "any", _ANY, ("torchao",)),
    ("linear", "standard", "deepgemm", "cuda", _GPU_NVIDIA_SM90_OR_SM100, ("deep_gemm", "triton")),
    ("linear", "standard", "deepinfer", "cuda", _GPU_NVIDIA_SM90, ("triton",)),
    ("linear", "grouped", "eager", "any", _ANY, ()),
    ("linear", "grouped", "qat", "cuda", _GPU_NVIDIA_SM90_ROCM_GFX942_GFX950, ()),
    ("linear", "grouped", "qat", "npu", _NPU, ("tilelang",)),
    ("linear", "grouped", "deepgemm", "cuda", _GPU_NVIDIA_SM90_OR_SM100, ("deep_gemm", "triton")),
    ("linear", "grouped", "deepinfer", "cuda", _GPU_NVIDIA_SM90, ("triton",)),
    ("rms_norm", "standard", "eager", "any", _ANY, ()),
    ("rms_norm", "standard", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rms_norm", "standard", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rms_norm", "standard", "torch_npu", "npu", _NPU, ()),
    ("rms_norm", "standard", "triton", "cuda", _GPU, ("triton",)),
    ("rms_norm", "deepseek_v4", "eager", "any", _ANY, ()),
    ("rms_norm", "deepseek_v4", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rms_norm", "deepseek_v4", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rms_norm", "deepseek_v4", "torch_npu", "npu", _NPU, ()),
    ("rms_norm", "deepseek_v4", "deepinfer", "cuda", _GPU, ("triton",)),
    ("rms_norm", "offset", "eager", "any", _ANY, ()),
    ("rms_norm", "offset", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rms_norm", "offset", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rms_norm", "offset", "torch_npu", "npu", _NPU, ()),
    ("rms_norm", "gemma4", "eager", "any", _ANY, ()),
    ("rms_norm", "unweighted", "eager", "any", _ANY, ()),
    ("rms_norm", "unweighted", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rms_norm", "unweighted", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rms_norm", "unweighted", "deepinfer", "cuda", _GPU, ("triton",)),
    ("rms_norm", "unweighted", "torch_npu", "npu", _NPU, ()),
    ("rms_norm", "residual_add", "eager", "any", _ANY, ()),
    ("rms_norm", "residual_add", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rms_norm", "residual_add", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rms_norm", "residual_add", "torch_npu", "npu", _NPU, ()),
    ("rms_norm", "residual_add", "triton", "cuda", _GPU, ("triton",)),
    ("rms_norm", "residual_add_offset", "eager", "any", _ANY, ()),
    ("rms_norm", "residual_add_offset", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rms_norm", "residual_add_offset", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rms_norm", "residual_add_offset", "torch_npu", "npu", _NPU, ()),
    ("rope", "full", "eager", "any", _ANY, ()),
    ("rope", "full", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rope", "full", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rope", "full", "torch_npu", "npu", _NPU, ()),
    ("rope", "partial", "eager", "any", _ANY, ()),
    ("rope", "partial", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("rope", "partial", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("rope", "partial", "torch_npu", "npu", _NPU, ()),
    ("rope", "interleave", "eager", "any", _ANY, ()),
    ("rope", "mrope", "eager", "any", _ANY, ()),
    ("situ_and_mul", "kimi_k3", "eager", "any", _ANY, ()),
    ("situ_and_mul", "kimi_k3", "triton", "npu", _NPU, ("triton",)),
    ("rope", "deepseek_v4", "eager", "any", _ANY, ()),
    ("rope", "deepseek_v4", "triton", "cuda", _GPU, ("triton",)),
    ("rope", "deepseek_v4", "deepinfer", "cuda", _GPU, ("triton",)),
    ("rope", "deepseek_v4", "cann", "npu", ("npu", ("910C", "950")), ("cann_ops_transformer",)),
    ("rope", "wan", "eager", "any", _ANY, ()),
    ("rope", "wan", "triton", "cuda", _GPU, ("triton",)),
    ("rope", "wan", "torch_npu", "npu", _NPU, ()),
    ("gated_mlp", "standard", "eager", "any", _ANY, ()),
    ("gated_mlp", "standard", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("gated_mlp", "standard", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
    ("gated_mlp", "standard", "tilelang", "npu", _NPU, ("tile_kernels",)),
    ("gated_mlp", "standard", "qat", "cuda", _GPU_NVIDIA_SM90_ROCM_GFX942_GFX950, ()),
    ("gated_mlp", "standard", "qat", "npu", _NPU, ("tilelang",)),
    ("gated_mlp", "standard", "torchao", "any", _ANY, ("torchao",)),
    ("gated_mlp", "standard", "deepgemm", "cuda", _GPU_NVIDIA_SM90_OR_SM100, ("deep_gemm", "triton")),
    ("gated_mlp", "standard", "deepinfer", "cuda", _GPU_NVIDIA_SM90, ("triton",)),
    ("gated_mlp", "geglu", "eager", "any", _ANY, ()),
    ("gated_mlp", "geglu", "liger_kernel", "cuda", _GPU, ("liger_kernel",)),
    ("gated_mlp", "geglu", "liger_kernel", "mlu", _MLU, ("liger_kernel",)),
)


def _requirement_metadata(requirement):
    """Normalize requirements into data independent of shared preset objects."""
    if requirement is None:
        return None
    if isinstance(requirement, GpuKernelRequirement):
        platforms = []
        for platform in requirement.platforms:
            if isinstance(platform, NvidiaGpuPlatform):
                platforms.append(("nvidia", platform.min_cc, platform.max_cc))
            elif isinstance(platform, RocmGpuPlatform):
                platforms.append(("rocm", platform.architectures, None))
            else:
                raise AssertionError(f"unexpected GPU platform type: {type(platform).__name__}")
        return "gpu", tuple(platforms)
    if isinstance(requirement, AscendCannRopeRequirement):
        return "npu", ("910C", "950")
    if isinstance(requirement, NpuKernelRequirement):
        return "npu", ()
    if isinstance(requirement, MluKernelRequirement):
        return "mlu", ()
    if isinstance(requirement, XpuKernelRequirement):
        return "xpu", ()
    raise AssertionError(f"unexpected requirement type: {type(requirement).__name__}")


def test_builtin_entry_catalog_is_exact():
    """Verify every built-in row and its hardware/dependency metadata alongside structural invariants."""
    assert OP_REGISTRY._entries, "OP_REGISTRY must not be empty"
    actual = {
        (*key, _requirement_metadata(entry.requirement), entry.requires) for key, entry in OP_REGISTRY._entries.items()
    }
    for op, variant, impl, device, req_meta, _requires in actual:
        if device == "any":
            assert req_meta is None, f"{op}/{variant}/{impl} on device='any' must not set hardware requirement"
        else:
            expected_kind = "gpu" if device == "cuda" else device
            assert req_meta is not None and req_meta[0] == expected_kind, (
                f"{op}/{variant}/{impl} on device={device!r} has mismatched requirement {req_meta}"
            )

    expected = set(_BUILTIN_ENTRIES)
    assert len(expected) == len(_BUILTIN_ENTRIES), "Duplicate expected built-in rows"
    assert actual == expected


_BUILTIN_DEFAULT_ENTRIES = {
    ("moe_unpermute", "alias", "triton", "cuda"),
    ("moe_unpermute", "alias", "triton", "npu"),
    ("minimax_sparse_attention", "standard", "torch_npu", "npu"),
    ("chunk_kda", "kimi_k3", "ascendc", "npu"),
    ("cross_entropy_loss", "standard", "liger_kernel", "cuda"),
    ("cross_entropy_loss", "standard", "liger_kernel", "mlu"),
    ("cross_entropy_loss", "standard", "chunk_loss", "npu"),
    ("token_logprobs", "standard", "flash_attn", "cuda"),
    ("token_logprobs", "standard", "torch_npu", "npu"),
    ("load_balancing_loss", "standard", "triton", "cuda"),
    ("moe_experts", "kimi_k3", "fused_npu", "npu"),
    ("moe_experts", "standard", "fused_triton", "cuda"),
    ("moe_experts", "standard", "fused_mlu", "mlu"),
    ("moe_experts", "standard", "fused_triton", "mlu"),
    ("moe_experts", "standard", "fused_npu", "npu"),
    ("moe_experts", "swiglu_oai", "fused_triton", "cuda"),
    ("moe_experts", "swiglu_oai", "fused_npu", "npu"),
    ("rms_norm", "standard", "liger_kernel", "cuda"),
    ("rms_norm", "standard", "liger_kernel", "mlu"),
    ("rms_norm", "standard", "torch_npu", "npu"),
    ("rms_norm", "deepseek_v4", "liger_kernel", "cuda"),
    ("rms_norm", "deepseek_v4", "liger_kernel", "mlu"),
    ("rms_norm", "deepseek_v4", "torch_npu", "npu"),
    ("rms_norm", "offset", "liger_kernel", "cuda"),
    ("rms_norm", "offset", "liger_kernel", "mlu"),
    ("rms_norm", "offset", "torch_npu", "npu"),
    ("rms_norm", "unweighted", "liger_kernel", "cuda"),
    ("rms_norm", "unweighted", "liger_kernel", "mlu"),
    ("rms_norm", "unweighted", "torch_npu", "npu"),
    ("rms_norm", "residual_add", "liger_kernel", "cuda"),
    ("rms_norm", "residual_add", "liger_kernel", "mlu"),
    ("rms_norm", "residual_add", "torch_npu", "npu"),
    ("rms_norm", "residual_add_offset", "liger_kernel", "cuda"),
    ("rms_norm", "residual_add_offset", "liger_kernel", "mlu"),
    ("rms_norm", "residual_add_offset", "torch_npu", "npu"),
    ("rope", "full", "liger_kernel", "cuda"),
    ("rope", "full", "liger_kernel", "mlu"),
    ("rope", "full", "torch_npu", "npu"),
    ("rope", "partial", "liger_kernel", "cuda"),
    ("rope", "partial", "liger_kernel", "mlu"),
    ("rope", "partial", "torch_npu", "npu"),
    ("situ_and_mul", "kimi_k3", "triton", "npu"),
    ("gated_mlp", "standard", "liger_kernel", "cuda"),
    ("gated_mlp", "standard", "liger_kernel", "mlu"),
    ("gated_mlp", "geglu", "liger_kernel", "cuda"),
    ("gated_mlp", "geglu", "liger_kernel", "mlu"),
    ("kv_round", "standard", "triton", "cuda"),
    ("kv_round", "standard", "triton", "npu"),
    ("kv_round", "deepseek_v4", "triton", "cuda"),
    ("kv_round", "deepseek_v4", "triton", "npu"),
    ("kv_round", "fp4", "triton", "cuda"),
    ("kv_round", "fp4", "triton", "npu"),
}


def test_builtin_default_entries_are_exact():
    """Only the intended device rows set default=True."""
    actual = {key for key, entry in OP_REGISTRY._entries.items() if entry.default}
    assert actual == _BUILTIN_DEFAULT_ENTRIES
