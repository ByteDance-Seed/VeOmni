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

"""Model registration, public construction, and instance-local op selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from operator import attrgetter

import pytest
import torch
from transformers import PretrainedConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config, stamp_attn_implementation
from tests.models.tiny_configs import (
    tiny_deepseek_v3_config as _tiny_deepseek_v3_config,
)
from tests.models.tiny_configs import (
    tiny_deepseek_v4_config as _tiny_deepseek_v4_config,
)
from tests.models.tiny_configs import (
    tiny_flux_config as _tiny_flux_config,
)
from tests.models.tiny_configs import (
    tiny_gemma3_text_config as _tiny_gemma3_text_config,
)
from tests.models.tiny_configs import (
    tiny_gemma4_config as _tiny_gemma4_config,
)
from tests.models.tiny_configs import (
    tiny_gemma4_text_config as _tiny_gemma4_text_config,
)
from tests.models.tiny_configs import (
    tiny_glm5_next_config as _tiny_glm5_next_config,
)
from tests.models.tiny_configs import (
    tiny_glm5_next_text_config as _tiny_glm5_next_text_config,
)
from tests.models.tiny_configs import (
    tiny_glm_moe_dsa_config as _tiny_glm_moe_dsa_config,
)
from tests.models.tiny_configs import (
    tiny_gpt_oss_config as _tiny_gpt_oss_config,
)
from tests.models.tiny_configs import (
    tiny_kimi_k3_config as _tiny_kimi_k3_config,
)
from tests.models.tiny_configs import (
    tiny_kimi_linear_config as _tiny_kimi_linear_config,
)
from tests.models.tiny_configs import (
    tiny_llama_config as _tiny_llama_config,
)
from tests.models.tiny_configs import (
    tiny_ltx2_3_config as _tiny_ltx2_3_config,
)
from tests.models.tiny_configs import (
    tiny_minimax_h3_config as _tiny_minimax_h3_config,
)
from tests.models.tiny_configs import (
    tiny_minimax_m3_vl_config as _tiny_minimax_m3_vl_config,
)
from tests.models.tiny_configs import (
    tiny_movqgan_config as _tiny_movqgan_config,
)
from tests.models.tiny_configs import (
    tiny_qwen2_5_omni_config as _tiny_qwen2_5_omni_config,
)
from tests.models.tiny_configs import (
    tiny_qwen2_5_omni_text_config as _tiny_qwen2_5_omni_text_config,
)
from tests.models.tiny_configs import (
    tiny_qwen2_5_omni_thinker_config as _tiny_qwen2_5_omni_thinker_config,
)
from tests.models.tiny_configs import (
    tiny_qwen2_5_vl_config as _tiny_qwen2_5_vl_config,
)
from tests.models.tiny_configs import (
    tiny_qwen2_config as _tiny_qwen2_config,
)
from tests.models.tiny_configs import (
    tiny_qwen2_vl_config as _tiny_qwen2_vl_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_config as _tiny_qwen3_5_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_moe_config as _tiny_qwen3_5_moe_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_moe_text_config as _tiny_qwen3_5_moe_text_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_5_text_config as _tiny_qwen3_5_text_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_config as _tiny_qwen3_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_moe_config as _tiny_qwen3_moe_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_omni_moe_config as _tiny_qwen3_omni_moe_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_omni_moe_text_config as _tiny_qwen3_omni_moe_text_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_omni_moe_thinker_config as _tiny_qwen3_omni_moe_thinker_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_vl_config as _tiny_qwen3_vl_config,
)
from tests.models.tiny_configs import (
    tiny_qwen3_vl_moe_config as _tiny_qwen3_vl_moe_config,
)
from tests.models.tiny_configs import tiny_qwen4_moe_config
from tests.models.tiny_configs import (
    tiny_qwen_audio_jev_config as _tiny_qwen_audio_jev_config,
)
from tests.models.tiny_configs import (
    tiny_qwen_image21_config as _tiny_qwen_image21_config,
)
from tests.models.tiny_configs import (
    tiny_qwen_image_config as _tiny_qwen_image_config,
)
from tests.models.tiny_configs import (
    tiny_seed_oss_config as _tiny_seed_oss_config,
)
from tests.models.tiny_configs import (
    tiny_wan_config as _tiny_wan_config,
)
from tests.models.tiny_configs import (
    tiny_wan_t2v_config as _tiny_wan_t2v_config,
)
from veomni.models import (
    MODEL_CONFIG_REGISTRY,
    MODEL_PROCESSOR_REGISTRY,
    MODELING_REGISTRY,
    build_config,
    build_foundation_model,
    check_context_parallel_supported,
    check_model_build_prerequisites,
    get_model_class,
)
from veomni.ops import VeomniOp


_CPU_LAUNCH = LaunchSpec(device="cpu")
_ACCELERATOR_LAUNCH = LaunchSpec(device="accelerator")

# Families whose MODELING_REGISTRY entry resolves from a standalone
# ``veomni.models.transformers.<pkg>.modeling_<m>`` module.
_STANDALONE_HF_FAMILIES = frozenset(
    {
        "deepseek_v3",
        "deepseek_v4",
        "gemma3_text",
        "gemma4",
        "gemma4_text",
        "glm5_next",
        "glm5_next_text",
        "glm_moe_dsa",
        "gpt_oss",
        "kimi_k3",
        "kimi_linear",
        "llama",
        "qwen2",
        "qwen2_5_omni",
        "qwen2_5_omni_text",
        "qwen2_5_omni_thinker",
        "qwen2_5_vl",
        "qwen2_vl",
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_moe",
        "qwen3_omni_moe",
        "qwen3_omni_moe_text",
        "qwen3_omni_moe_thinker",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen4_exp",
        "qwen_audio_jev",
        "seed_oss",
    }
)


def _assert_expected_generated_module_source(model_type: str, model_cls: type) -> None:
    if model_type not in _STANDALONE_HF_FAMILIES:
        return
    # Talker architectures on Omni models intentionally delegate to pristine HF.
    if "Talker" in model_cls.__name__:
        return
    mod = model_cls.__module__
    assert mod.startswith("veomni.models.transformers.") and ".modeling_" in mod and ".generated" not in mod, (
        f"Expected {model_type} ({model_cls.__name__}) to resolve from a standalone "
        f"veomni.models.transformers.<pkg>.modeling_<m> module, got {mod!r}"
    )


class _UnregisteredConfig(PretrainedConfig):
    model_type = "unregistered_test_model"

    def __init__(self):
        super().__init__()
        self.architectures = ["UnregisteredForCausalLM"]


@dataclass(frozen=True)
class _ModelCase:
    model_type: str
    config_factory: Callable[[str], PretrainedConfig]
    architectures: tuple[str, ...]
    has_registered_config: bool = False
    registered_config_aliases: tuple[str, ...] = ()
    registered_model_aliases: tuple[str, ...] = ()
    processor_class_name: str | None = None
    # Representative integration points, not an exhaustive snapshot of model internals.
    eager_ops: tuple[tuple[str, str], ...] = (("veomni_ce", "cross_entropy_loss"),)
    isolation_op_path: str | None = None
    # Attention that binds from ``config.ops_config.attn_implementation`` needs the
    # ops selection stamped before HF construction. Families that keep HF attn
    # as eager leave HF attn as eager; stamping sdpa makes PreTrainedModel reject them.
    stamps_hf_attn: bool = True
    # Some architectures deliberately support only portable attention backends.
    alternate_op_impl: tuple[str, str] | None = None


def _tiny_hunyuanvideo15_config(architecture):
    from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.configuration_hunyuanvideo15_transformer import (
        HunyuanVideo15Config,
    )

    config = HunyuanVideo15Config(
        hidden_size=24,
        heads_num=2,
        rope_dim_list=[4, 4, 4],
        in_channels=2,
        out_channels=2,
        mm_double_blocks_depth=1,
        text_states_dim=16,
        vision_states_dim=8,
    )
    config.architectures = [architecture]
    return config


_MODEL_CASES = (
    _ModelCase(
        model_type="HunyuanVideo15Model",
        config_factory=_tiny_hunyuanvideo15_config,
        architectures=("HunyuanVideo15Model",),
        has_registered_config=True,
        registered_config_aliases=("HunyuanVideo15ConditionModel",),
        registered_model_aliases=("HunyuanVideo15ConditionModel",),
        stamps_hf_attn=False,
        eager_ops=(),
    ),
    _ModelCase(
        model_type="deepseek_v3",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.3.mlp.experts.veomni_moe", "moe_experts"),
            ("model.layers.3.mlp.shared_experts.veomni_gated_mlp", "gated_mlp"),
        ),
        config_factory=_tiny_deepseek_v3_config,
        architectures=(
            "DeepseekV3ForCausalLM",
            "DeepseekV3ForSequenceClassification",
            "DeepseekV3ForTokenClassification",
            "DeepseekV3Model",
        ),
    ),
    _ModelCase(
        model_type="deepseek_v4",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.self_attn.q_b_norm.veomni_unweighted_rms_norm", "rms_norm"),
            ("model.layers.0.attn_hc.veomni_mhc_pre", "mhc"),
            ("model.layers.0.veomni_mhc_post", "mhc"),
            ("model.layers.0.self_attn.veomni_dsa_attention", "dsa_attention"),
            ("model.layers.3.self_attn.compressor.indexer.veomni_dsa_indexer", "dsa_indexer"),
            ("model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
            ("model.layers.0.mlp.shared_experts.veomni_gated_mlp", "gated_mlp"),
            ("model.hc_head.veomni_mhc_head", "mhc"),
        ),
        config_factory=_tiny_deepseek_v4_config,
        architectures=("DeepseekV4ForCausalLM", "DeepseekV4Model"),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="flux",
        eager_ops=(
            ("blocks.0.attn.norm_q_a.veomni_rms_norm", "rms_norm"),
            ("blocks.0.attn.veomni_attn", "attention"),
        ),
        isolation_op_path="blocks.0.attn.veomni_attn",
        stamps_hf_attn=False,
        config_factory=_tiny_flux_config,
        architectures=("FluxModel",),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="gemma3_text",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_gemma3_text_config,
        architectures=("Gemma3ForCausalLM", "Gemma3TextModel"),
    ),
    _ModelCase(
        model_type="gemma4",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.language_model.layers.0.self_attn.veomni_attn", "attention"),
            ("model.vision_tower.encoder.layers.0.self_attn.veomni_attn", "attention"),
            ("model.vision_tower.encoder.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="model.language_model.layers.0.experts.veomni_moe",
        config_factory=_tiny_gemma4_config,
        has_registered_config=True,
        architectures=("Gemma4ForConditionalGeneration", "Gemma4Model"),
    ),
    _ModelCase(
        model_type="gemma4_text",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.0.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_gemma4_text_config,
        # `gemma4/__init__.py` registers a VeOmni config for this model_type
        # (MODEL_CONFIG_REGISTRY.register("gemma4_text")), exactly like gemma3_text.
        # Leaving this at the default False makes the registry gate assert that the
        # key is absent, which it is not -- the case was simply never flipped when
        # the config landed.
        has_registered_config=True,
        architectures=("Gemma4ForCausalLM", "Gemma4TextModel"),
    ),
    _ModelCase(
        model_type="gpt_oss",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        # HF rejects sdpa for GptOss, and gpt_oss moe has no fused_triton row.
        isolation_op_path="veomni_ce",
        config_factory=_tiny_gpt_oss_config,
        architectures=(
            "GptOssForCausalLM",
            "GptOssForSequenceClassification",
            "GptOssForTokenClassification",
            "GptOssModel",
        ),
    ),
    _ModelCase(
        model_type="glm5_next",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.attn_hc.veomni_mhc_pre", "mhc"),
            ("model.language_model.layers.0.veomni_mhc_post", "mhc"),
            ("model.language_model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.language_model.layers.3.mlp.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="model.language_model.layers.3.mlp.experts.veomni_moe",
        config_factory=_tiny_glm5_next_config,
        architectures=("Glm5NextForConditionalGeneration", "Glm5NextModel"),
    ),
    _ModelCase(
        model_type="glm5_next_text",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.attn_hc.veomni_mhc_pre", "mhc"),
            ("model.layers.0.veomni_mhc_post", "mhc"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.3.mlp.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="model.layers.3.mlp.experts.veomni_moe",
        config_factory=_tiny_glm5_next_text_config,
        architectures=("Glm5NextForCausalLM", "Glm5NextTextModel"),
    ),
    _ModelCase(
        model_type="glm_moe_dsa",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.self_attn.veomni_dsa_attention", "dsa_attention"),
            ("model.layers.0.self_attn.indexer.veomni_dsa_indexer", "dsa_indexer"),
        ),
        config_factory=_tiny_glm_moe_dsa_config,
        architectures=("GlmMoeDsaForCausalLM", "GlmMoeDsaModel"),
    ),
    _ModelCase(
        model_type="kimi_k3",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("language_model.model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("language_model.model.layers.3.self_attn.veomni_attn", "attention"),
            ("vision_tower.encoder.blocks.0.veomni_attn", "attention"),
            ("language_model.model.layers.1.self_attn.veomni_chunk_kda", "chunk_kda"),
            ("language_model.model.layers.1.block_sparse_moe.experts.veomni_moe", "moe_experts"),
            (
                "language_model.model.layers.1.block_sparse_moe.experts.act_fn.veomni_situ_and_mul",
                "situ_and_mul",
            ),
        ),
        # The kimi_k3 moe_experts variant (SituGLU) has no fused_triton row.
        isolation_op_path="veomni_ce",
        config_factory=_tiny_kimi_k3_config,
        architectures=("KimiK3ForConditionalGeneration",),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="kimi_linear",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.3.self_attn.veomni_attn", "attention"),
            ("model.layers.1.self_attn.veomni_chunk_kda", "chunk_kda"),
            ("model.layers.1.block_sparse_moe.experts.veomni_moe", "moe_experts"),
            ("model.layers.1.block_sparse_moe.experts.act_fn.veomni_situ_and_mul", "situ_and_mul"),
        ),
        # The kimi_k3 moe_experts variant (SituGLU) has no fused_triton row.
        isolation_op_path="veomni_ce",
        config_factory=_tiny_kimi_linear_config,
        architectures=("KimiLinearForCausalLM",),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="llama",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_llama_config,
        architectures=(
            "LlamaForCausalLM",
            "LlamaForTokenClassification",
            "LlamaForSequenceClassification",
            "LlamaModel",
        ),
    ),
    _ModelCase(
        model_type="minimax_m3_vl",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.self_attn.veomni_msa_indexer", "minimax_sparse_indexer"),
            ("model.language_model.layers.0.self_attn.veomni_msa_attention", "minimax_sparse_attention"),
            ("model.language_model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
            ("model.vision_tower.layers.0.self_attn.veomni_attn", "attention"),
        ),
        config_factory=_tiny_minimax_m3_vl_config,
        architectures=("MiniMaxM3SparseForConditionalGeneration",),
        has_registered_config=True,
        processor_class_name="MiniMaxM3VLProcessor",
    ),
    _ModelCase(
        model_type="movqgan",
        config_factory=_tiny_movqgan_config,
        architectures=("MoVQGAN",),
        has_registered_config=True,
        processor_class_name="MoVQGANProcessor",
        eager_ops=(),
    ),
    _ModelCase(
        model_type="seed_oss",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_seed_oss_config,
        architectures=(
            "SeedOssForCausalLM",
            "SeedOssForQuestionAnswering",
            "SeedOssForSequenceClassification",
            "SeedOssForTokenClassification",
            "SeedOssModel",
        ),
    ),
    _ModelCase(
        model_type="qwen2",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_qwen2_config,
        architectures=(
            "Qwen2ForCausalLM",
            "Qwen2ForTokenClassification",
            "Qwen2ForSequenceClassification",
            "Qwen2ForQuestionAnswering",
            "Qwen2Model",
        ),
    ),
    _ModelCase(
        model_type="qwen2_vl",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.visual.blocks.0.attn.veomni_attn", "attention"),
            ("model.language_model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.language_model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_qwen2_vl_config,
        architectures=("Qwen2VLForConditionalGeneration", "Qwen2VLModel"),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="qwen2_5_vl",
        config_factory=_tiny_qwen2_5_vl_config,
        architectures=("Qwen2_5_VLForConditionalGeneration", "Qwen2_5_VLModel"),
        has_registered_config=True,
        registered_config_aliases=("qwen2_5_vl_text",),
    ),
    _ModelCase(
        model_type="qwen2_5_omni",
        eager_ops=(("thinker.veomni_ce", "cross_entropy_loss"),),
        config_factory=_tiny_qwen2_5_omni_config,
        architectures=("Qwen2_5OmniForConditionalGeneration",),
        has_registered_config=True,
        processor_class_name="Qwen2_5OmniProcessor",
    ),
    _ModelCase(
        model_type="qwen2_5_omni_thinker",
        config_factory=_tiny_qwen2_5_omni_thinker_config,
        architectures=("Qwen2_5OmniThinkerForConditionalGeneration",),
    ),
    _ModelCase(
        model_type="qwen2_5_omni_text",
        config_factory=_tiny_qwen2_5_omni_text_config,
        architectures=("Qwen2_5OmniThinkerTextModel",),
        eager_ops=(),
    ),
    _ModelCase(
        model_type="qwen3",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        config_factory=_tiny_qwen3_config,
        architectures=(
            "Qwen3ForCausalLM",
            "Qwen3ForTokenClassification",
            "Qwen3ForSequenceClassification",
            "Qwen3Model",
        ),
    ),
    _ModelCase(
        model_type="qwen3_5",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.linear_attn.veomni_rms_norm_gated", "rms_norm_gated"),
            ("model.language_model.layers.0.linear_attn.veomni_causal_conv1d", "causal_conv1d"),
            ("model.language_model.layers.0.linear_attn.veomni_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
        ),
        config_factory=_tiny_qwen3_5_config,
        architectures=(
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5Model",
        ),
    ),
    _ModelCase(
        model_type="qwen3_5_text",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.linear_attn.veomni_rms_norm_gated", "rms_norm_gated"),
            ("model.layers.0.linear_attn.veomni_causal_conv1d", "causal_conv1d"),
            ("model.layers.0.linear_attn.veomni_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
        ),
        config_factory=_tiny_qwen3_5_text_config,
        architectures=(
            "Qwen3_5ForCausalLM",
            "Qwen3_5TextModel",
        ),
    ),
    _ModelCase(
        model_type="qwen3_5_moe",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
            ("model.language_model.layers.0.linear_attn.veomni_rms_norm_gated", "rms_norm_gated"),
            ("model.language_model.layers.0.linear_attn.veomni_causal_conv1d", "causal_conv1d"),
            ("model.language_model.layers.0.linear_attn.veomni_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
        ),
        isolation_op_path="model.language_model.layers.0.mlp.experts.veomni_moe",
        config_factory=_tiny_qwen3_5_moe_config,
        architectures=("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeModel"),
    ),
    _ModelCase(
        model_type="qwen3_5_moe_text",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
            ("model.layers.0.linear_attn.veomni_rms_norm_gated", "rms_norm_gated"),
            ("model.layers.0.linear_attn.veomni_causal_conv1d", "causal_conv1d"),
            ("model.layers.0.linear_attn.veomni_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
        ),
        isolation_op_path="model.layers.0.mlp.experts.veomni_moe",
        config_factory=_tiny_qwen3_5_moe_text_config,
        architectures=("Qwen3_5MoeForCausalLM", "Qwen3_5MoeTextModel"),
    ),
    _ModelCase(
        model_type="qwen3_moe",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
            ("model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.layers.0.self_attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.layers.0.mlp.experts.veomni_moe",
        config_factory=_tiny_qwen3_moe_config,
        architectures=(
            "Qwen3MoeForCausalLM",
            "Qwen3MoeForTokenClassification",
            "Qwen3MoeForSequenceClassification",
            "Qwen3MoeForQuestionAnswering",
            "Qwen3MoeModel",
        ),
    ),
    _ModelCase(
        model_type="qwen3_omni_moe",
        eager_ops=(
            ("thinker.veomni_ce", "cross_entropy_loss"),
            ("thinker.veomni_lb", "load_balancing_loss"),
            ("thinker.model.language_model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="thinker.model.language_model.layers.0.mlp.experts.veomni_moe",
        config_factory=_tiny_qwen3_omni_moe_config,
        architectures=("Qwen3OmniMoeForConditionalGeneration",),
        has_registered_config=True,
        processor_class_name="Qwen3OmniMoeProcessor",
    ),
    _ModelCase(
        model_type="qwen3_omni_moe_thinker",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.language_model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="model.language_model.layers.0.mlp.experts.veomni_moe",
        config_factory=_tiny_qwen3_omni_moe_thinker_config,
        architectures=("Qwen3OmniMoeThinkerForConditionalGeneration",),
    ),
    _ModelCase(
        model_type="qwen3_omni_moe_text",
        config_factory=_tiny_qwen3_omni_moe_text_config,
        architectures=("Qwen3OmniMoeThinkerTextModel",),
        eager_ops=(),
    ),
    _ModelCase(
        model_type="qwen3_vl",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("model.language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.self_attn.veomni_rope", "rope"),
            ("model.language_model.layers.0.self_attn.veomni_attn", "attention"),
            ("model.visual.blocks.0.attn.veomni_rope", "rope"),
            ("model.visual.blocks.0.attn.veomni_attn", "attention"),
        ),
        isolation_op_path="model.language_model.layers.0.self_attn.veomni_attn",
        config_factory=_tiny_qwen3_vl_config,
        architectures=("Qwen3VLForConditionalGeneration", "Qwen3VLModel"),
    ),
    _ModelCase(
        model_type="qwen_audio_jev",
        eager_ops=(
            ("language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("language_model.layers.0.linear_attn.veomni_rms_norm_gated", "rms_norm_gated"),
            ("language_model.layers.0.linear_attn.veomni_causal_conv1d", "causal_conv1d"),
            ("language_model.layers.0.linear_attn.veomni_chunk_gated_delta_rule", "chunk_gated_delta_rule"),
            ("audio_encoder.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("audio_encoder.layers.0.self_attn.veomni_attn", "attention"),
            ("audio_encoder.layers.0.self_attn.veomni_rope", "rope"),
            ("audio_encoder.layers.0.mlp.veomni_gated_mlp", "gated_mlp"),
        ),
        isolation_op_path="language_model.layers.0.input_layernorm.veomni_rms_norm",
        config_factory=_tiny_qwen_audio_jev_config,
        architectures=("QwenAudioJevForAudioDecision",),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="qwen3_vl_moe",
        eager_ops=(
            ("veomni_ce", "cross_entropy_loss"),
            ("veomni_lb", "load_balancing_loss"),
            ("model.language_model.layers.0.input_layernorm.veomni_rms_norm", "rms_norm"),
            ("model.language_model.layers.0.mlp.experts.veomni_moe", "moe_experts"),
        ),
        isolation_op_path="model.language_model.layers.0.mlp.experts.veomni_moe",
        config_factory=_tiny_qwen3_vl_moe_config,
        architectures=(
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3VLMoeModel",
            "Qwen3VLMoeTextModel",
        ),
    ),
    _ModelCase(
        model_type="LTXVideoTransformerModel",
        config_factory=_tiny_ltx2_3_config,
        architectures=("LTXVideoTransformerModel",),
        has_registered_config=True,
        registered_config_aliases=("LTXVideoConditionModel",),
        registered_model_aliases=("LTXVideoConditionModel",),
        eager_ops=(
            ("transformer_blocks.0.veomni_rms_norm_unweighted", "rms_norm"),
            ("transformer_blocks.0.attn1.attention_function.veomni_attn", "attention"),
        ),
        isolation_op_path="transformer_blocks.0.attn1.attention_function.veomni_attn",
        stamps_hf_attn=False,
    ),
    _ModelCase(
        model_type="MiniMaxH3DiTModel",
        config_factory=_tiny_minimax_h3_config,
        architectures=("MiniMaxH3DiTModel",),
        has_registered_config=True,
        registered_config_aliases=("MiniMaxH3ConditionModel",),
        registered_model_aliases=("MiniMaxH3ConditionModel",),
        eager_ops=(
            ("dit.blocks.0.attn.q_norm.veomni_rms_norm", "rms_norm"),
            ("dit.blocks.0.attn.veomni_attn", "attention"),
            ("dit.blocks.0.attn.veomni_rope", "rope"),
        ),
        isolation_op_path="dit.blocks.0.attn.q_norm.veomni_rms_norm",
        stamps_hf_attn=False,
    ),
    _ModelCase(
        model_type="QwenImageTransformer2DModel",
        config_factory=_tiny_qwen_image_config,
        architectures=("QwenImageTransformer2DModel",),
        has_registered_config=True,
        registered_config_aliases=("QwenImageConditionModel",),
        registered_model_aliases=("QwenImageConditionModel",),
        eager_ops=(("transformer_blocks.0.attn.processor.veomni_attn", "attention"),),
        isolation_op_path="transformer_blocks.0.attn.processor.veomni_attn",
        stamps_hf_attn=False,
    ),
    _ModelCase(
        model_type="QwenImage21Transformer2DModel",
        config_factory=_tiny_qwen_image21_config,
        architectures=("QwenImage21Transformer2DModel",),
        has_registered_config=True,
        registered_config_aliases=("QwenImage21ConditionModel",),
        registered_model_aliases=("QwenImage21ConditionModel",),
        eager_ops=(("transformer_blocks.0.attn.attention", "attention"),),
        isolation_op_path="transformer_blocks.0.attn.attention",
        stamps_hf_attn=False,
        alternate_op_impl=("attn_implementation", "veomni_sdpa"),
    ),
    _ModelCase(
        model_type="wan",
        eager_ops=(
            ("blocks.0.self_attn.norm_q.veomni_rms_norm", "rms_norm"),
            ("blocks.0.self_attn.attn.veomni_attn", "attention"),
            ("blocks.0.self_attn.veomni_rope", "rope"),
        ),
        # wan rope has no liger row; isolate via attention (sdpa) and keep rope in eager_ops
        isolation_op_path="blocks.0.self_attn.attn.veomni_attn",
        stamps_hf_attn=False,
        config_factory=_tiny_wan_config,
        architectures=("WanModel",),
        has_registered_config=True,
    ),
    _ModelCase(
        model_type="WanTransformer3DModel",
        config_factory=_tiny_wan_t2v_config,
        architectures=("WanTransformer3DModel",),
        has_registered_config=True,
        registered_config_aliases=("WanTransformer3DConditionModel",),
        registered_model_aliases=("WanTransformer3DConditionModel",),
        # Portable attention is sdpa; there is no model-local eager forward.
        eager_ops=(),
    ),
)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize(
    "model_case",
    [
        case
        for case in _MODEL_CASES
        if case.model_type
        in {
            "WanTransformer3DModel",
            "LTXVideoTransformerModel",
            "QwenImageTransformer2DModel",
            "QwenImage21Transformer2DModel",
        }
    ],
    ids=lambda case: case.model_type,
)
@pytest.mark.parametrize(
    ("initial_attention", "constructor_kwargs", "expected_attention"),
    [
        pytest.param("flash_attention_2", {"attn_implementation": "sdpa"}, "sdpa", id="override-flash-sdpa"),
        pytest.param("flash_attention_2", {"attn_implementation": "eager"}, "eager", id="override-flash-eager"),
        pytest.param("sdpa", {}, "sdpa", id="preserve-omitted"),
        pytest.param("sdpa", {"attn_implementation": None}, "sdpa", id="preserve-none"),
        pytest.param("sdpa", {"attn_implementation": "not_a_backend"}, None, id="reject-invalid"),
    ],
)
def test_diffusers_constructor_attention_override_precedes_hf_init(
    monkeypatch, model_case, initial_attention, constructor_kwargs, expected_attention
):
    """Constructor choices must reach HF checks and the same bound attention handle."""
    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    config = model_case.config_factory(model_case.architectures[0])
    config._set_ops_implementation(eager_ops_config())
    # Simulate a saved flash selection without requiring its package on this CPU worker.
    config._attn_implementation = initial_attention
    previous_ops = dict(config.ops_implementation)
    model_cls = get_model_class(config)
    if expected_attention is None:
        with pytest.raises(ValueError, match="not_a_backend"):
            model_cls(config, **constructor_kwargs)
        return

    model = model_cls(config, **constructor_kwargs)
    assert model.config is config
    assert {key: value for key, value in config.ops_implementation.items() if key != "attn_implementation"} == {
        key: value for key, value in previous_ops.items() if key != "attn_implementation"
    }
    if constructor_kwargs.get("attn_implementation") is None:
        assert config.ops_implementation == previous_ops
    assert config._attn_implementation == config.ops_config.attn_implementation == expected_attention
    assert "_attn_implementation_internal" not in vars(config)
    attention_path = model_case.isolation_op_path or "blocks.0.attn1.processor.veomni_attn"
    assert attrgetter(attention_path)(model).impl == expected_attention


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_get_model_class_unknown_type_raises():
    with pytest.raises(RuntimeError, match="unregistered_test_model.*not registered in veomni.models"):
        get_model_class(_UnregisteredConfig())


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_get_model_class_hf_backend(monkeypatch):
    monkeypatch.setenv("MODELING_BACKEND", "hf")
    from transformers import AutoModelForCausalLM

    assert get_model_class(_tiny_qwen3_config()) is AutoModelForCausalLM


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_build_foundation_model_requires_ops_config():
    config = _tiny_qwen3_config()
    config.ops_implementation.clear()
    with pytest.raises(ValueError, match="ops_implementation"):
        build_foundation_model(config)


@pytest.mark.launch_plan(
    provider=lambda context: (
        _CPU_LAUNCH
        if context.params["model_case"].model_type in {"HunyuanVideo15Model", "QwenImage21Transformer2DModel"}
        else _ACCELERATOR_LAUNCH
    )
)
@pytest.mark.parametrize("model_case", _MODEL_CASES, ids=lambda model_case: model_case.model_type)
def test_build_foundation_model_constructs_registered_model(model_case: _ModelCase):
    cfg = eager_ops_config()
    if model_case.model_type == "HunyuanVideo15Model":
        # Native attention is dense SDPA and rejects eager/veomni_eager.
        cfg.attn_implementation = "sdpa"
    model = build_foundation_model(
        model_case.config_factory(model_case.architectures[0]),
        torch_dtype="float32",
        init_device="cpu",
        ops_implementation=cfg,
    )
    assert model.config.ops_implementation["rms_norm_implementation"] == "eager"
    assert model.__class__.__name__ == model_case.architectures[0]
    _assert_expected_generated_module_source(model_case.model_type, type(model))
    for path, expected_op in model_case.eager_ops:
        op = attrgetter(path)(model)
        assert isinstance(op, VeomniOp), path
        assert op.op == expected_op, path
        assert op.impl == ("veomni_eager" if expected_op == "attention" else "eager"), path


_ALTERNATE_OP_IMPLS = {
    "cross_entropy_loss": ("cross_entropy_loss_implementation", "chunk_loss"),
    "moe_experts": ("moe_implementation", "fused_triton"),
    "rms_norm": ("rms_norm_implementation", "liger_kernel"),
    "attention": ("attn_implementation", "veomni_flash_attention_2"),
    "rope": ("rotary_pos_emb_implementation", "liger_kernel"),
}


def _op_bindings(model, selected_path):
    """Snapshot handles and selected implementations, including unrelated model ops."""
    bindings = {
        (module_name, attribute): (value, value.impl)
        for module_name, module in model.named_modules()
        for attribute, value in vars(module).items()
        if isinstance(value, VeomniOp)
    }
    # Diffusers processors can hold the selected op outside the nn.Module tree.
    selected = attrgetter(selected_path)(model)
    module_name, _, attribute = selected_path.rpartition(".")
    bindings[module_name, attribute] = (selected, selected.impl)
    return bindings


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize(
    "model_case",
    [case for case in _MODEL_CASES if case.eager_ops],
    ids=lambda case: case.model_type,
)
def test_model_instances_keep_distinct_impls(model_case: _ModelCase, available_nvidia_ops):
    """Construction and later config changes must not rebind existing instances.

    This checks selection only; platform gates are stubbed and no optimized
    kernel executes. Family parity and ops tests own numerical execution.
    """
    eager_config = eager_ops_config()
    selected_path = model_case.isolation_op_path or model_case.eager_ops[0][0]
    selected_op_name = next(op for path, op in model_case.eager_ops if path == selected_path)

    def construct(config):
        model_config = model_case.config_factory(model_case.architectures[0])
        if selected_op_name == "attention" and model_case.stamps_hf_attn:
            stamp_attn_implementation(model_config, config.attn_implementation)
        model_config._set_ops_implementation(config)
        model_cls = get_model_class(model_config)
        _assert_expected_generated_module_source(model_case.model_type, model_cls)
        return model_cls(model_config)

    eager = construct(eager_config)
    selected_op = attrgetter(selected_path)
    assert selected_op(eager).impl == ("veomni_eager" if selected_op_name == "attention" else "eager")
    eager_bindings = _op_bindings(eager, selected_path)
    field, alternate_impl = model_case.alternate_op_impl or _ALTERNATE_OP_IMPLS[selected_op(eager).op]
    alternate_config = eager_ops_config()
    setattr(alternate_config, field, alternate_impl)
    alternate = construct(alternate_config)
    assert selected_op(alternate).impl == alternate_impl
    alternate_bindings = _op_bindings(alternate, selected_path)

    assert _op_bindings(eager, selected_path) == eager_bindings
    assert _op_bindings(alternate, selected_path) == alternate_bindings


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize("model_case", _MODEL_CASES, ids=lambda model_case: model_case.model_type)
def test_model_registry_entries(model_case: _ModelCase):
    assert (model_case.model_type in MODEL_CONFIG_REGISTRY.valid_keys()) is model_case.has_registered_config
    assert set(model_case.registered_config_aliases) <= set(MODEL_CONFIG_REGISTRY.valid_keys())
    assert model_case.model_type in MODELING_REGISTRY.valid_keys()
    assert set(model_case.registered_model_aliases) <= set(MODELING_REGISTRY.valid_keys())
    if model_case.processor_class_name is not None:
        assert model_case.processor_class_name in MODEL_PROCESSOR_REGISTRY.valid_keys()


@pytest.mark.launch_plan(
    provider=lambda context: (
        _CPU_LAUNCH
        if context.params["model_case"].model_type in {"HunyuanVideo15Model", "QwenImage21Transformer2DModel"}
        else _ACCELERATOR_LAUNCH
    )
)
@pytest.mark.parametrize("model_case", _MODEL_CASES, ids=lambda model_case: model_case.model_type)
def test_get_model_class_returns_registered_architectures(model_case: _ModelCase):
    for architecture in model_case.architectures:
        model_cls = get_model_class(model_case.config_factory(architecture))
        assert model_cls.__name__ == architecture, architecture
        _assert_expected_generated_module_source(model_case.model_type, model_cls)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_get_model_config_uses_the_registered_dsv4_subclass(tmp_path):
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config as UpstreamConfig

    from veomni.models.registry import get_model_config
    from veomni.models.transformers.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    DeepseekV4Config(
        num_hidden_layers=2,
        layer_types=["compressed_sparse_attention"] * 2,
    ).save_pretrained(tmp_path)
    config = get_model_config(str(tmp_path), dsa_indexer_loss=True, dsa_indexer_loss_coef=0.25)
    assert type(config) is DeepseekV4Config
    assert type(config) is not UpstreamConfig
    assert config.dsa_indexer_loss is True
    assert config.dsa_indexer_loss_coef == 0.25
    assert type(build_config(str(tmp_path), dsa_indexer_loss=True)) is DeepseekV4Config


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_a_config_that_cannot_ask_for_the_objective_is_left_alone():
    from transformers import AutoConfig

    other = AutoConfig.for_model("llama", num_hidden_layers=2)
    assert not hasattr(other, "dsa_indexer_loss")
    assert not hasattr(other, "validate_build_prerequisites")
    check_model_build_prerequisites(other)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_the_generic_hook_reaches_the_model_that_implements_it():
    from veomni.models.transformers.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    cfg = eager_ops_config()
    cfg.dsa_indexer_implementation = "eager"
    config = DeepseekV4Config(
        num_hidden_layers=2,
        layer_types=["compressed_sparse_attention"] * 2,
        dsa_indexer_loss=True,
        ops_implementation=cfg,
    )
    with pytest.raises(ValueError, match="dsa_indexer_implementation"):
        check_model_build_prerequisites(config)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_context_parallel_is_refused_on_npu(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    import veomni.models.auto as auto
    from veomni.distributed.context_parallel import support as cp_support

    monkeypatch.setattr(auto, "is_parallel_state_initialized", lambda: True)
    monkeypatch.setattr(auto, "get_parallel_state", lambda: SimpleNamespace(cp_enabled=True))
    monkeypatch.setattr(cp_support, "IS_NPU_AVAILABLE", True)
    with pytest.raises(NotImplementedError, match="GPU-only"):
        check_context_parallel_supported(_tiny_qwen3_config())


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_context_parallel_gate_is_inert_when_no_parallel_state_was_installed(monkeypatch: pytest.MonkeyPatch):
    from veomni.distributed import parallel_state as parallel_state_module

    monkeypatch.setattr(parallel_state_module, "_PARALLEL_STATE", None)
    monkeypatch.setattr(parallel_state_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state_module.dist, "get_world_size", lambda: 2)
    check_context_parallel_supported(_tiny_qwen3_config())


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_hunyuanvideo15_registry(tmp_path, monkeypatch):
    from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.configuration_hunyuanvideo15_transformer import (
        HunyuanVideo15Config,
    )
    from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_transformer.modeling_hunyuanvideo15_transformer import (
        HunyuanVideo15Model,
    )

    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    HunyuanVideo15Config().save_pretrained(tmp_path)
    config = build_config(str(tmp_path))
    assert isinstance(config, HunyuanVideo15Config)
    assert get_model_class(config) is HunyuanVideo15Model
    condition_config = MODEL_CONFIG_REGISTRY[config.condition_model_type]()
    condition_model = MODELING_REGISTRY[config.condition_model_type]()
    assert condition_model.config_class is condition_config


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_build_foundation_model_preserves_subconfig_independent_attention():
    """build_foundation_model must not flatten sub-config attention unless attn_implementation is passed."""
    from veomni.models.auto import build_foundation_model

    config = _tiny_qwen3_vl_config()
    config._set_ops_implementation(eager_ops_config())
    config.vision_config._set_ops_implementation({"attn_implementation": "sdpa"})

    assert config._attn_implementation == "veomni_eager"
    assert config.text_config._attn_implementation == "veomni_eager"
    assert config.vision_config._attn_implementation == "veomni_sdpa"

    model = build_foundation_model(config_path=config, init_device="meta")
    assert model.config.text_config._attn_implementation == "veomni_eager"
    assert model.config.vision_config._attn_implementation == "veomni_sdpa"
    assert model.model.language_model.layers[0].self_attn.veomni_attn.impl == "veomni_eager"
    assert model.model.visual.blocks[0].attn.veomni_attn.impl == "veomni_sdpa"

    # Explicit attn_implementation kwarg overrides all sub-configs.
    overridden = build_foundation_model(config_path=config, init_device="meta", attn_implementation="eager")
    assert overridden.config.text_config._attn_implementation == "eager"
    assert overridden.config.vision_config._attn_implementation == "eager"
    assert overridden.model.language_model.layers[0].self_attn.veomni_attn.impl == "eager"
    assert overridden.model.visual.blocks[0].attn.veomni_attn.impl == "eager"


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_hf_backend_build_uses_native_config_without_mutating_adapter(monkeypatch):
    from transformers import Qwen3Config

    from veomni.models.configuration_base import VeOmniPretrainedConfig

    monkeypatch.setenv("MODELING_BACKEND", "hf")
    config = _tiny_qwen3_config()
    model = build_foundation_model(
        config, torch_dtype="float32", init_device="cpu", ops_implementation=eager_ops_config()
    )
    assert type(model.config) is Qwen3Config
    assert not hasattr(model.config, "ops_config")
    assert isinstance(config, VeOmniPretrainedConfig)
    assert model.config is not config


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_direct_generated_model_adapts_raw_hf_config_and_preserves_identity(tmp_path):
    from transformers import LlamaConfig

    from tests.tools.training_utils import make_eager_ops_config
    from veomni.models.configuration_base import VeOmniPretrainedConfig
    from veomni.models.transformers.llama.modeling_llama import LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        ops_implementation=make_eager_ops_config(),
    )
    assert not isinstance(config, VeOmniPretrainedConfig)
    model = LlamaForCausalLM(config).eval()
    assert model.config is config
    assert isinstance(config, VeOmniPretrainedConfig)
    assert issubclass(model.config_class, VeOmniPretrainedConfig)
    model.save_pretrained(tmp_path)
    reloaded = LlamaForCausalLM.from_pretrained(tmp_path).eval()
    inputs = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(model(inputs).logits, reloaded(inputs).logits)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize(
    "family",
    ["ltx", "minimax", "qwen_image", "wan", "hunyuanvideo15", "text_encoder", "omni", "fake_a", "fake_b", "movqgan"],
)
@pytest.mark.parametrize("attention", [None, "eager", "sdpa", "flash_attention_2"])
def test_delegating_wrappers_preserve_attention_without_hf_kernel_loading(monkeypatch, family, attention):
    """Orchestration and embedding wrappers leave backend validation to actual attention modules."""
    from veomni.models.seed_omni.configuration_omni import OmniConfig
    from veomni.models.seed_omni.modeling_omni import OmniModel

    def forbid_loading(*args, **kwargs):
        raise AssertionError("A wrapper without HF attention must not preload attention kernels")

    monkeypatch.setattr("transformers.modeling_utils.lazy_import_flash_attention", forbid_loading)
    monkeypatch.setattr("veomni.ops.install._load_veomni_local_flash_kernel", forbid_loading)
    ops = {} if attention is None else {"attn_implementation": attention}
    if family in ("fake_a", "fake_b"):
        from veomni.models.seed_omni.modules.fake_model.fake_module_a.modeling import FakeModuleA
        from veomni.models.seed_omni.modules.fake_model.fake_module_b.modeling import FakeModuleB

        cls = FakeModuleA if family == "fake_a" else FakeModuleB
        config = cls.config_class(hidden_size=8, ops_implementation=ops)

        def construct():
            return cls(config)
    elif family == "hunyuanvideo15":
        from veomni.models.diffusers.hunyuanvideo15.hunyuanvideo15_condition.modeling_hunyuanvideo15_condition import (
            HunyuanVideo15ConditionModel,
        )

        monkeypatch.setattr(HunyuanVideo15ConditionModel, "_load_components", lambda self, device: None)
        config = HunyuanVideo15ConditionModel.config_class(generator_device="cpu", ops_implementation=ops)

        def construct():
            return HunyuanVideo15ConditionModel(config)
    elif family == "movqgan":
        from veomni.models.transformers.movqgan.modeling_movqgan import MoVQGAN

        config = _tiny_movqgan_config()
        config._set_ops_implementation(ops)

        def construct():
            return MoVQGAN(config)
    elif family == "text_encoder":
        from veomni.models.seed_omni.modules.text_encoder.configuration import TextEncoderConfig
        from veomni.models.seed_omni.modules.text_encoder.modeling import TextEncoder

        config = TextEncoderConfig(vocab_size=8, hidden_size=8, ops_implementation=ops)

        def construct():
            return TextEncoder(config)
    elif family == "omni":
        config = OmniConfig(_module_entries={}, training_graphs={}, generation_graphs={}, ops_implementation=ops)

        def construct():
            return OmniModel(config, {})
    else:
        from veomni.models.diffusers.ltx2_3.ltx_condition.modeling_ltx2_3_condition import LTXVideoConditionModel
        from veomni.models.diffusers.minimax_h3.minimax_h3_condition.modeling_minimax_h3_condition import (
            MiniMaxH3ConditionModel,
        )
        from veomni.models.diffusers.qwen_image.qwen_image_condition.modeling_qwen_image_condition import (
            QwenImageConditionModel,
        )
        from veomni.models.diffusers.wan_t2v.wan_condition.modeling_wan_condition import WanTransformer3DConditionModel

        cls = {
            "ltx": LTXVideoConditionModel,
            "minimax": MiniMaxH3ConditionModel,
            "qwen_image": QwenImageConditionModel,
            "wan": WanTransformer3DConditionModel,
        }[family]
        if family == "minimax":
            config = cls.config_class(skip_encoder_load=True, ops_implementation=ops)
        else:
            monkeypatch.setattr(cls, "_load_components", lambda self: None)
            config = cls.config_class(ops_implementation=ops)

        def construct():
            return cls(config)

    expected = config.ops_config.attn_implementation
    model = construct()
    assert model.config is config
    assert config._attn_implementation == config.ops_config.attn_implementation == expected
    assert "_attn_implementation_internal" not in vars(config)


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
@pytest.mark.parametrize("model_case", _MODEL_CASES, ids=lambda model_case: model_case.model_type)
def test_cpu_hf_reference_constructs_without_optional_attention_kernels(monkeypatch, model_case):
    """CPU parity references must select portable attention before the first model constructor."""
    from importlib import import_module

    native = getattr(type(model_case.config_factory(model_case.architectures[0])), "_hf_config_class", None)
    if native is None:
        pytest.skip("This family has no upstream Transformers reference config")
    modeling = import_module(native.__module__.replace("configuration_", "modeling_"))
    # Prefer architectures[0] (VeOmni's default), but some families add CausalLM
    # wrappers that only exist in VeOmni (e.g. glm5_next_text). Fall back to the
    # first architecture that upstream Transformers actually ships.
    reference_arch = next(
        (arch for arch in model_case.architectures if hasattr(modeling, arch)),
        None,
    )
    if reference_arch is None:
        pytest.skip("No upstream Transformers modeling class for this family's architectures")
    config = model_case.config_factory(reference_arch)
    reference_class = getattr(modeling, reference_arch)

    def forbid_loading(*args, **kwargs):
        raise AssertionError("CPU reference construction must not preload optional attention kernels")

    monkeypatch.setattr("transformers.modeling_utils.lazy_import_flash_attention", forbid_loading)
    monkeypatch.setattr("veomni.ops.install._load_veomni_local_flash_kernel", forbid_loading)
    reference = reference_class(config)
    for module in reference.modules():
        module_config = getattr(module, "config", None)
        if isinstance(module_config, PretrainedConfig):
            assert module_config._attn_implementation in ("eager", "veomni_eager", "sdpa", "veomni_sdpa")


@pytest.mark.launch_plan(provider=_CPU_LAUNCH)
def test_qwen4_moe_checkpoint_config_round_trips_native_registration(tmp_path):
    from transformers.models.qwen4_moe import Qwen4MoeConfig

    native = tiny_qwen4_moe_config()
    native._set_ops_implementation(eager_ops_config())
    native.save_pretrained(tmp_path)
    config = build_config(str(tmp_path), ops_implementation=eager_ops_config())

    for root in (native, config):
        assert isinstance(root, Qwen4MoeConfig)
        for component in (root, root.text_config, root.vision_config):
            assert component.ops_config.moe_implementation == "eager"
    assert config.model_type == "qwen4_moe"
    assert config.text_config.model_type == "qwen4_moe_text"
    assert config.vision_config.model_type == "qwen4_moe_vision"
    assert config.text_config.indexer_head_dim == 8
    assert MODELING_REGISTRY[config.model_type](config.architectures[0]).__name__ == "Qwen4MoeForConditionalGeneration"
