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

"""Canonical tiny configs shared by models registry and parity tests."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import PretrainedConfig

from veomni.models.configuration_base import get_veomni_config_class


IMAGE_TOKEN_ID = 120
VIDEO_TOKEN_ID = 121
AUDIO_TOKEN_ID = 122
VISION_START_TOKEN_ID = 123
VISION_END_TOKEN_ID = 124
AUDIO_START_TOKEN_ID = 125


def tiny_qwen4_moe_config() -> PretrainedConfig:
    """Keep the Qwen4-Exp toy dimensions while exercising the Qwen4 MoE schema."""
    from veomni.models.transformers.qwen4_exp.configuration_qwen4_moe import Qwen4MoeConfig

    config_path = Path(__file__).parents[1] / "toy_config/qwen4_exp_toy/config.json"
    config = json.loads(config_path.read_text())
    config["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    config["model_type"] = "qwen4_moe"
    config["text_config"]["model_type"] = "qwen4_moe_text"
    config["vision_config"]["model_type"] = "qwen4_moe_vision"
    return Qwen4MoeConfig.from_dict(config)


def tiny_deepseek_v3_config(architecture: str = "DeepseekV3ForCausalLM") -> PretrainedConfig:
    """Build a four-layer toy that retains the official dense-to-MoE schedule."""
    from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

    DeepseekV3Config = get_veomni_config_class(DeepseekV3Config)

    return DeepseekV3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=16,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        v_head_dim=16,
        qk_nope_head_dim=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        architectures=[architecture],
        attn_implementation="eager",
        experts_implementation="eager",
    )


def tiny_deepseek_v4_config(architecture: str = "DeepseekV4ForCausalLM") -> PretrainedConfig:
    """Keep DSV4's layer schedules with compression and top-k thresholds scaled for CPU tests."""
    from veomni.models.transformers.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    return DeepseekV4Config(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        q_lora_rank=16,
        num_experts_per_tok=2,
        n_routed_experts=4,
        max_position_embeddings=64,
        o_groups=8,
        o_lora_rank=16,
        index_n_heads=4,
        index_head_dim=16,
        compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 8},
        sliding_window=8,
        index_topk=2,
        architectures=[architecture],
        attn_implementation="eager",
        experts_implementation="eager",
    )


def tiny_flux_config(architecture: str = "FluxModel") -> PretrainedConfig:
    from veomni.models.transformers.flux.config_flux import FluxConfig

    return FluxConfig(
        disable_guidance_embedder=False,
        input_dim=16,
        output_dim=16,
        num_blocks=1,
        num_single_layers=1,
        num_attention_heads=4,
        attention_head_dim=16,
        joint_attention_dim=48,
        pooled_projection_dim=32,
        timestep_embedding_dim=32,
        axes_dims_rope=(4, 6, 6),
        architectures=[architecture],
        tie_word_embeddings=False,
    )


def tiny_glm_moe_dsa_config(architecture: str = "GlmMoeDsaForCausalLM") -> PretrainedConfig:
    """Build a four-layer toy that retains GLM's dense-to-MoE schedule."""
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    GlmMoeDsaConfig = get_veomni_config_class(GlmMoeDsaConfig)

    return GlmMoeDsaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_shared_experts=1,
        n_routed_experts=4,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        v_head_dim=8,
        qk_nope_head_dim=8,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        index_topk=4,
        index_head_dim=16,
        index_n_heads=2,
        architectures=[architecture],
        attn_implementation="eager",
        experts_implementation="eager",
    )


def tiny_glm5_next_text_config(architecture: str = "Glm5NextForCausalLM") -> PretrainedConfig:
    """Four-layer GLM-5.3-Flash text toy with KDA + DSA + sparse MoE."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    Glm5NextTextConfig = get_veomni_config_class(Glm5NextTextConfig)

    return Glm5NextTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=0,
        v_head_dim=16,
        qk_nope_head_dim=16,
        num_experts_per_tok=2,
        max_position_embeddings=64,
        index_topk=4,
        index_kpool=2,
        index_head_dim=16,
        index_n_heads=2,
        linear_head_dim=16,
        linear_num_heads=4,
        linear_conv_kernel_dim=2,
        hc_mult=2,
        hc_sinkhorn_iters=2,
        pad_token_id=0,
        # Cover full→shared DSA top-k reuse (shared must immediately follow a full DSA).
        layer_types=[
            "linear_attention",
            "indexed_attention",
            "indexed_attention",
            "linear_attention",
        ],
        mlp_layer_types=["dense", "dense", "sparse", "sparse"],
        indexer_types=["full", "full", "shared", "full"],
        architectures=[architecture],
        attn_implementation="eager",
        experts_implementation="eager",
    )


def tiny_glm5_next_config(architecture: str = "Glm5NextForConditionalGeneration") -> PretrainedConfig:
    """Tiny multimodal wrapper around :func:`tiny_glm5_next_text_config`."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig, Glm5NextVisionConfig

    Glm5NextConfig = get_veomni_config_class(Glm5NextConfig)
    Glm5NextVisionConfig = get_veomni_config_class(Glm5NextVisionConfig)

    text = tiny_glm5_next_text_config("Glm5NextTextModel")
    vision = Glm5NextVisionConfig(
        depth=2,
        hidden_size=32,
        num_heads=2,
        image_size=28,
        patch_size=14,
        out_hidden_size=64,
        intermediate_size=64,
        projection_intermediate_size=64,
        temporal_patch_size=2,
        spatial_merge_size=2,
        swiglu_limit=10.0,
    )
    return Glm5NextConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        image_start_token_id=VISION_START_TOKEN_ID,
        image_end_token_id=VISION_END_TOKEN_ID,
        video_start_token_id=AUDIO_START_TOKEN_ID,
        video_end_token_id=126,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_gemma3_text_config(
    architecture: str = "Gemma3ForCausalLM",
    *,
    layer_types: list[str] | None = None,
    final_logit_softcapping: float | None = None,
    attn_logit_softcapping: float | None = None,
) -> PretrainedConfig:
    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig

    Gemma3TextConfig = get_veomni_config_class(Gemma3TextConfig)

    if layer_types is None:
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"]
    return Gemma3TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_activation="gelu_pytorch_tanh",
        attention_bias=False,
        attention_dropout=0.0,
        query_pre_attn_scalar=16,
        sliding_window=8,
        layer_types=layer_types,
        final_logit_softcapping=final_logit_softcapping,
        attn_logit_softcapping=attn_logit_softcapping,
        use_bidirectional_attention=False,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_gemma4_text_config(
    architecture: str = "Gemma4ForCausalLM",
    *,
    layer_types: list[str] | None = None,
    final_logit_softcapping: float | None = 30.0,
    num_kv_shared_layers: int = 0,
) -> PretrainedConfig:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    Gemma4TextConfig = get_veomni_config_class(Gemma4TextConfig)

    if layer_types is None:
        layer_types = ["sliding_attention"] * 5 + ["full_attention"]
    return Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_activation="gelu_pytorch_tanh",
        attention_bias=False,
        attention_dropout=0.0,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
        sliding_window=8,
        layer_types=layer_types,
        final_logit_softcapping=final_logit_softcapping,
        # Match the released 26B config: PLE is not implemented, so keep it off.
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=num_kv_shared_layers,
        use_double_wide_mlp=False,
        use_bidirectional_attention=None,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
        tie_word_embeddings=True,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_gpt_oss_config(architecture: str = "GptOssForCausalLM") -> PretrainedConfig:
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig

    GptOssConfig = get_veomni_config_class(GptOssConfig)

    return GptOssConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        attention_bias=True,
        attention_dropout=0.0,
        num_local_experts=4,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.001,
        output_router_logits=False,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
        _experts_implementation="eager",
    )


def tiny_llama_config(architecture: str = "LlamaForCausalLM", **overrides) -> PretrainedConfig:
    from transformers.models.llama.configuration_llama import LlamaConfig

    LlamaConfig = get_veomni_config_class(LlamaConfig)

    kwargs = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "attention_bias": False,
        "mlp_bias": False,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "architectures": [architecture],
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return LlamaConfig(**kwargs)


def tiny_minimax_m3_vl_config(architecture: str = "MiniMaxM3SparseForConditionalGeneration") -> PretrainedConfig:
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import (
        MiniMaxM3VLConfig,
        MiniMaxM3VLTextConfig,
        MiniMaxM3VLVisionConfig,
    )

    MiniMaxM3VLConfig = get_veomni_config_class(MiniMaxM3VLConfig)
    MiniMaxM3VLTextConfig = get_veomni_config_class(MiniMaxM3VLTextConfig)
    MiniMaxM3VLVisionConfig = get_veomni_config_class(MiniMaxM3VLVisionConfig)

    text = MiniMaxM3VLTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=16,
        dense_intermediate_size=64,
        shared_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        index_n_heads=1,
        index_head_dim=8,
        head_dim=8,
        rotary_dim=8,
        num_local_experts=4,
        num_experts_per_tok=1,
        layer_types=["indexed_attention", "full_attention"],
        mlp_layer_types=["sparse", "dense"],
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision = MiniMaxM3VLVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_channels=3,
        patch_size=14,
        temporal_patch_size=2,
        spatial_merge_size=2,
    )
    return MiniMaxM3VLConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_index=IMAGE_TOKEN_ID,
        video_token_index=VIDEO_TOKEN_ID,
        projector_hidden_size=32,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_movqgan_config(architecture: str = "MoVQGAN") -> PretrainedConfig:
    from veomni.models.transformers.movqgan.configuration_movqgan import MoVQGANConfig

    return MoVQGANConfig(
        embed_dim=4,
        n_embed=16,
        double_z=False,
        z_channels=4,
        resolution=8,
        in_channels=3,
        out_ch=3,
        ch=32,
        ch_mult=(1, 2),
        num_res_blocks=1,
        attn_resolutions=(4,),
        dropout=0.0,
        architectures=[architecture],
        tie_word_embeddings=False,
    )


def tiny_seed_oss_config(architecture: str = "SeedOssForCausalLM") -> PretrainedConfig:
    from transformers.models.seed_oss.configuration_seed_oss import SeedOssConfig

    SeedOssConfig = get_veomni_config_class(SeedOssConfig)

    return SeedOssConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=True,
        attention_out_bias=False,
        attention_dropout=0.0,
        residual_dropout=0.0,
        mlp_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_wan_config(architecture: str = "WanModel", **overrides) -> PretrainedConfig:
    from veomni.models.transformers.wan.config_wan import WanConfig

    kwargs = {
        "patch_size": [1, 2, 2],
        "dim": 32,
        "eps": 1e-6,
        "ffn_dim": 64,
        "freq_dim": 16,
        "in_dim": 4,
        "num_heads": 4,
        "num_layers": 2,
        "out_dim": 4,
        "text_dim": 16,
        "text_len": 8,
        "has_image_input": "false",
        "architectures": [architecture],
        "tie_word_embeddings": False,
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return WanConfig(**kwargs)


def tiny_wan_t2v_config(architecture: str = "WanTransformer3DModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.wan_t2v.wan_transformer.configuration_wan_transformer import (
        WanTransformer3DModelConfig,
    )

    kwargs = {
        "patch_size": (1, 2, 2),
        "num_attention_heads": 4,
        "attention_head_dim": 16,
        "in_channels": 4,
        "out_channels": 4,
        "text_dim": 32,
        "freq_dim": 16,
        "ffn_dim": 64,
        "num_layers": 1,
        "cross_attn_norm": True,
        "qk_norm": "rms_norm_across_heads",
        "eps": 1e-6,
        "rope_max_seq_len": 64,
        "architectures": [architecture],
        "tie_word_embeddings": False,
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return WanTransformer3DModelConfig(**kwargs)


def tiny_wan_t2v_condition_config(
    architecture: str = "WanTransformer3DConditionModel", **overrides
) -> PretrainedConfig:
    from veomni.models.diffusers.wan_t2v.wan_condition.configuration_wan_condition import (
        WanTransformer3DConditionModelConfig,
    )

    kwargs = {
        "base_model_path": "",
        "architectures": [architecture],
        "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    return WanTransformer3DConditionModelConfig(**kwargs)


def tiny_ltx2_3_config(architecture: str = "LTXVideoTransformerModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.ltx2_3.ltx_transformer.configuration_ltx2_3_transformer import (
        LTXVideoTransformerModelConfig,
    )

    kwargs = {
        "in_channels": 4,
        "out_channels": 4,
        "num_attention_heads": 2,
        "attention_head_dim": 8,
        "num_layers": 1,
        "cross_attention_dim": 16,
        "caption_channels": 16,
        "positional_embedding_max_pos": [4, 8, 8],
        "frequencies_precision": "float32",
        "caption_proj_before_connector": False,
        "with_audio": False,
        "architectures": [architecture],
        "tie_word_embeddings": False,
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return LTXVideoTransformerModelConfig(**kwargs)


def tiny_ltx2_3_condition_config(architecture: str = "LTXVideoConditionModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.ltx2_3.ltx_condition.configuration_ltx2_3_condition import (
        LTXVideoConditionModelConfig,
    )

    kwargs = {
        "base_model_path": "",
        "max_sequence_length": 16,
        "video_max_size": 32,
        "architectures": [architecture],
        "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    return LTXVideoConditionModelConfig(**kwargs)


def tiny_minimax_h3_config(architecture: str = "MiniMaxH3DiTModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.configuration_minimax_h3_transformer import (
        MiniMaxH3DiTModelConfig,
    )

    kwargs = {
        "hidden_size": 24,
        "num_layers": 1,
        "token_refiner_num_layers": 1,
        "num_attention_heads": 2,
        "attention_head_dim": 12,
        "ffn_hidden_size": 32,
        "latents_dim": 2,
        "audio_latents_dim": 4,
        "patch_size": (1, 1, 1),
        "text_dim": 16,
        "timestep_input_dim": 8,
        "time_embed_hidden_size": 16,
        "time_embed_dim": 12,
        "adaln_out_features": 432,
        "final_adaln_out_features": 48,
        "rope_inv_freq_len": 2,
        "norm_eps": 1e-5,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
        "architectures": [architecture],
        "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    return MiniMaxH3DiTModelConfig(**kwargs)


def tiny_minimax_h3_condition_config(architecture: str = "MiniMaxH3ConditionModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.minimax_h3.minimax_h3_condition.configuration_minimax_h3_condition import (
        MiniMaxH3ConditionModelConfig,
    )

    kwargs = {
        "base_model_path": "",
        "skip_encoder_load": True,
        "num_train_timesteps": 8,
        "architectures": [architecture],
        "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    return MiniMaxH3ConditionModelConfig(**kwargs)


def tiny_minimax_h3_image_config(architecture: str = "MiniMaxH3DiTModel", **overrides) -> PretrainedConfig:
    return tiny_minimax_h3_config(
        architecture=architecture,
        audio_enabled=False,
        num_pdd_heads=2,
        **overrides,
    )


def tiny_minimax_h3_image_condition_config(
    architecture: str = "MiniMaxH3ImageConditionModel", **overrides
) -> PretrainedConfig:
    from veomni.models.diffusers.minimax_h3_image.minimax_h3_image_condition.configuration_minimax_h3_image_condition import (
        MiniMaxH3ImageConditionModelConfig,
    )

    kwargs = {
        "base_model_path": "",
        "skip_encoder_load": True,
        "architectures": [architecture],
        "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    return MiniMaxH3ImageConditionModelConfig(**kwargs)


def tiny_qwen_image_config(architecture: str = "QwenImageTransformer2DModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.qwen_image.qwen_image_transformer.configuration_qwen_image_transformer import (
        QwenImageTransformer2DModelConfig,
    )

    kwargs = {
        "patch_size": 2,
        "in_channels": 16,
        "out_channels": 4,
        "num_layers": 1,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "joint_attention_dim": 32,
        "guidance_embeds": False,
        "axes_dims_rope": (4, 6, 6),
        "zero_cond_t": False,
        "use_additional_t_cond": False,
        "use_layer3d_rope": False,
        "architectures": [architecture],
        "tie_word_embeddings": False,
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return QwenImageTransformer2DModelConfig(**kwargs)


def tiny_qwen_image21_config(architecture: str = "QwenImage21Transformer2DModel", **overrides) -> PretrainedConfig:
    """Keep 2.1's single-stream and shared modulation layout at a small test size."""
    from veomni.models.diffusers.qwen_image21.qwen_image21_transformer.configuration_qwen_image21_transformer import (
        QwenImage21Transformer2DConfig,
    )

    kwargs = {
        "patch_size": 1,
        "in_channels": 8,
        "out_channels": 8,
        "num_layers": 2,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "context_in_dim": 16,
        "mlp_ratio": 2,
        "axes_dims_rope": (4, 6, 6),
        "eps": 1e-6,
        "causal_condition": True,
        "architectures": [architecture],
        "tie_word_embeddings": False,
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return QwenImage21Transformer2DConfig(**kwargs)


def tiny_qwen_image_condition_config(architecture: str = "QwenImageConditionModel", **overrides) -> PretrainedConfig:
    from veomni.models.diffusers.qwen_image.qwen_image_condition.configuration_qwen_image_condition import (
        QwenImageConditionModelConfig,
    )

    kwargs = {
        "base_model_path": "",
        "max_sequence_length": 16,
        "height": 32,
        "width": 32,
        "architectures": [architecture],
        "tie_word_embeddings": False,
    }
    kwargs.update(overrides)
    return QwenImageConditionModelConfig(**kwargs)


def tiny_qwen2_config(architecture: str = "Qwen2ForCausalLM", **overrides) -> PretrainedConfig:
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

    Qwen2Config = get_veomni_config_class(Qwen2Config)

    kwargs = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_dropout": 0.0,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "architectures": [architecture],
        "attn_implementation": "eager",
        "use_sliding_window": False,
    }
    kwargs.update(overrides)
    return Qwen2Config(**kwargs)


def tiny_qwen2_vl_config(architecture: str = "Qwen2VLForConditionalGeneration") -> PretrainedConfig:
    from transformers.models.qwen2_vl.configuration_qwen2_vl import (
        Qwen2VLConfig,
        Qwen2VLTextConfig,
        Qwen2VLVisionConfig,
    )

    Qwen2VLConfig = get_veomni_config_class(Qwen2VLConfig)
    Qwen2VLTextConfig = get_veomni_config_class(Qwen2VLTextConfig)
    Qwen2VLVisionConfig = get_veomni_config_class(Qwen2VLVisionConfig)

    text = Qwen2VLTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        rope_scaling={"mrope_section": [4, 2, 2], "rope_type": "default"},
        tie_word_embeddings=False,
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_sliding_window=False,
    )
    vision = Qwen2VLVisionConfig(
        depth=2,
        embed_dim=64,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        hidden_act="quick_gelu",
    )
    return Qwen2VLConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen2_5_vl_config(architecture: str = "Qwen2_5_VLForConditionalGeneration") -> PretrainedConfig:
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
        Qwen2_5_VLConfig,
        Qwen2_5_VLTextConfig,
        Qwen2_5_VLVisionConfig,
    )

    Qwen2_5_VLConfig = get_veomni_config_class(Qwen2_5_VLConfig)
    Qwen2_5_VLTextConfig = get_veomni_config_class(Qwen2_5_VLTextConfig)
    Qwen2_5_VLVisionConfig = get_veomni_config_class(Qwen2_5_VLVisionConfig)

    text = Qwen2_5_VLTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        rope_scaling={"mrope_section": [4, 2, 2], "rope_type": "default"},
        tie_word_embeddings=False,
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_sliding_window=False,
    )
    vision = Qwen2_5_VLVisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        window_size=32,
        out_hidden_size=64,
        fullatt_block_indexes=[0],
        hidden_act="silu",
    )
    return Qwen2_5_VLConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen2_5_omni_text_config(
    architecture: str = "Qwen2_5OmniThinkerTextModel",
) -> PretrainedConfig:
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniTextConfig

    Qwen2_5OmniTextConfig = get_veomni_config_class(Qwen2_5OmniTextConfig)

    return Qwen2_5OmniTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        rope_scaling={"mrope_section": [4, 2, 2], "rope_type": "default"},
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        use_sliding_window=False,
    )


def tiny_qwen2_5_omni_thinker_config(
    architecture: str = "Qwen2_5OmniThinkerForConditionalGeneration",
) -> PretrainedConfig:
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniAudioEncoderConfig,
        Qwen2_5OmniThinkerConfig,
        Qwen2_5OmniVisionEncoderConfig,
    )

    Qwen2_5OmniAudioEncoderConfig = get_veomni_config_class(Qwen2_5OmniAudioEncoderConfig)
    Qwen2_5OmniThinkerConfig = get_veomni_config_class(Qwen2_5OmniThinkerConfig)
    Qwen2_5OmniVisionEncoderConfig = get_veomni_config_class(Qwen2_5OmniVisionEncoderConfig)

    text = tiny_qwen2_5_omni_text_config()
    vision = Qwen2_5OmniVisionEncoderConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        window_size=32,
        out_hidden_size=64,
        fullatt_block_indexes=[0],
        hidden_act="silu",
    )
    audio = Qwen2_5OmniAudioEncoderConfig(
        num_mel_bins=16,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        d_model=16,
        output_dim=64,
        n_window=4,
        max_source_positions=16,
    )
    return Qwen2_5OmniThinkerConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        audio_config=audio.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        audio_token_id=AUDIO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        vision_end_token_id=VISION_END_TOKEN_ID,
        audio_start_token_id=AUDIO_START_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen2_5_omni_config(
    architecture: str = "Qwen2_5OmniForConditionalGeneration",
) -> PretrainedConfig:
    from veomni.models.transformers.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniConfig

    thinker = tiny_qwen2_5_omni_thinker_config()
    return Qwen2_5OmniConfig(
        thinker_config=thinker.to_dict(),
        enable_audio_output=False,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen3_config(architecture: str = "Qwen3ForCausalLM", **overrides) -> PretrainedConfig:
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    Qwen3Config = get_veomni_config_class(Qwen3Config)

    kwargs = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "architectures": [architecture],
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return Qwen3Config(**kwargs)


def tiny_qwen3_5_text_config(
    architecture: str = "Qwen3_5ForCausalLM",
    *,
    layer_types: list[str] | None = None,
) -> PretrainedConfig:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    Qwen3_5TextConfig = get_veomni_config_class(Qwen3_5TextConfig)

    layer_types = ["linear_attention"] if layer_types is None else layer_types
    return Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=layer_types,
    )


def tiny_qwen3_5_config(
    architecture: str = "Qwen3_5ForConditionalGeneration",
    *,
    layer_types: list[str] | None = None,
) -> PretrainedConfig:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5VisionConfig

    Qwen3_5Config = get_veomni_config_class(Qwen3_5Config)
    Qwen3_5VisionConfig = get_veomni_config_class(Qwen3_5VisionConfig)

    text = tiny_qwen3_5_text_config(layer_types=layer_types)
    vision = Qwen3_5VisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=64,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
    )
    return Qwen3_5Config(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen3_5_moe_text_config(
    architecture: str = "Qwen3_5MoeForCausalLM",
    *,
    layer_types: list[str] | None = None,
) -> PretrainedConfig:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    Qwen3_5MoeTextConfig = get_veomni_config_class(Qwen3_5MoeTextConfig)

    layer_types = ["linear_attention"] if layer_types is None else layer_types
    return Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=layer_types,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        experts_implementation="eager",
    )


def tiny_qwen3_5_moe_config(
    architecture: str = "Qwen3_5MoeForConditionalGeneration",
    *,
    layer_types: list[str] | None = None,
) -> PretrainedConfig:
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeVisionConfig

    Qwen3_5MoeConfig = get_veomni_config_class(Qwen3_5MoeConfig)
    Qwen3_5MoeVisionConfig = get_veomni_config_class(Qwen3_5MoeVisionConfig)

    text = tiny_qwen3_5_moe_text_config(layer_types=layer_types)
    vision = Qwen3_5MoeVisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=64,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
    )
    config = Qwen3_5MoeConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )
    config._experts_implementation = "eager"
    config.text_config._experts_implementation = "eager"
    return config


def tiny_qwen3_moe_config(architecture: str = "Qwen3MoeForCausalLM", **overrides) -> PretrainedConfig:
    from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig

    Qwen3MoeConfig = get_veomni_config_class(Qwen3MoeConfig)

    kwargs = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_bias": False,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "architectures": [architecture],
        "attn_implementation": "eager",
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "output_router_logits": False,
        "router_aux_loss_coef": 0.001,
        "experts_implementation": "eager",
    }
    kwargs.update(overrides)
    return Qwen3MoeConfig(**kwargs)


def tiny_qwen3_omni_moe_text_config(
    architecture: str = "Qwen3OmniMoeThinkerTextModel",
) -> PretrainedConfig:
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig

    Qwen3OmniMoeTextConfig = get_veomni_config_class(Qwen3OmniMoeTextConfig)

    config = Qwen3OmniMoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        architectures=[architecture],
        attn_implementation="eager",
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        output_router_logits=False,
        router_aux_loss_coef=0.001,
    )
    config._experts_implementation = "eager"
    return config


def tiny_qwen3_omni_moe_thinker_config(
    architecture: str = "Qwen3OmniMoeThinkerForConditionalGeneration",
) -> PretrainedConfig:
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoderConfig,
        Qwen3OmniMoeThinkerConfig,
        Qwen3OmniMoeVisionEncoderConfig,
    )

    Qwen3OmniMoeAudioEncoderConfig = get_veomni_config_class(Qwen3OmniMoeAudioEncoderConfig)
    Qwen3OmniMoeThinkerConfig = get_veomni_config_class(Qwen3OmniMoeThinkerConfig)
    Qwen3OmniMoeVisionEncoderConfig = get_veomni_config_class(Qwen3OmniMoeVisionEncoderConfig)

    text = tiny_qwen3_omni_moe_text_config()
    vision = Qwen3OmniMoeVisionEncoderConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=64,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
        hidden_act="gelu_pytorch_tanh",
    )
    audio = Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=16,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        d_model=16,
        output_dim=64,
        downsample_hidden_size=16,
        n_window=4,
        max_source_positions=16,
    )
    return Qwen3OmniMoeThinkerConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        audio_config=audio.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        audio_token_id=AUDIO_TOKEN_ID,
        vision_start_token_id=VISION_START_TOKEN_ID,
        vision_end_token_id=VISION_END_TOKEN_ID,
        audio_start_token_id=AUDIO_START_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen3_omni_moe_config(
    architecture: str = "Qwen3OmniMoeForConditionalGeneration",
) -> PretrainedConfig:
    from veomni.models.transformers.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeConfig,
    )

    thinker = tiny_qwen3_omni_moe_thinker_config()
    return Qwen3OmniMoeConfig(
        thinker_config=thinker.to_dict(),
        enable_audio_output=False,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen3_vl_config(architecture: str = "Qwen3VLForConditionalGeneration") -> PretrainedConfig:
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLVisionConfig,
    )

    Qwen3VLConfig = get_veomni_config_class(Qwen3VLConfig)
    Qwen3VLTextConfig = get_veomni_config_class(Qwen3VLTextConfig)
    Qwen3VLVisionConfig = get_veomni_config_class(Qwen3VLVisionConfig)

    text = Qwen3VLTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        rope_scaling={"mrope_interleaved": True, "mrope_section": [8, 4, 4], "rope_type": "default"},
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=64,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
        hidden_act="gelu_pytorch_tanh",
    )
    return Qwen3VLConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_qwen3_vl_moe_config(
    architecture: str = "Qwen3VLMoeForConditionalGeneration",
) -> PretrainedConfig:
    from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import (
        Qwen3VLMoeConfig,
        Qwen3VLMoeTextConfig,
        Qwen3VLMoeVisionConfig,
    )

    Qwen3VLMoeConfig = get_veomni_config_class(Qwen3VLMoeConfig)
    Qwen3VLMoeTextConfig = get_veomni_config_class(Qwen3VLMoeTextConfig)
    Qwen3VLMoeVisionConfig = get_veomni_config_class(Qwen3VLMoeVisionConfig)

    text = Qwen3VLMoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        rope_scaling={"mrope_interleaved": True, "mrope_section": [8, 4, 4], "rope_type": "default"},
        tie_word_embeddings=False,
        architectures=[architecture],
        attn_implementation="eager",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        _experts_implementation="eager",
    )
    vision = Qwen3VLMoeVisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=64,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
        hidden_act="gelu_pytorch_tanh",
    )
    return Qwen3VLMoeConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        architectures=[architecture],
        attn_implementation="eager",
    )


def tiny_kimi_k3_config(architecture: str = "KimiK3ForConditionalGeneration") -> PretrainedConfig:
    """Load the Kimi K3 VLM toy config (``tests/toy_config/kimi_k3_toy``).

    The vendored K3 config carries the full MoonViT3d vision section and a
    hybrid KDA/MLA text stack; loading the checked-in toy config keeps the
    factory in sync with the layout the bitwise-parity suites build.
    """
    from pathlib import Path

    from veomni.models.transformers.kimi_k3.configuration_kimi_k3 import KimiK3Config

    toy_dir = Path(__file__).resolve().parents[1] / "toy_config" / "kimi_k3_toy"
    config = KimiK3Config.from_pretrained(str(toy_dir))
    config.architectures = [architecture]
    return config


def tiny_kimi_linear_config(architecture: str = "KimiLinearForCausalLM") -> PretrainedConfig:
    """Kimi K3 text stack standalone (the ``kimi_linear`` model type)."""
    config = tiny_kimi_k3_config().text_config
    config.architectures = [architecture]
    return config


def tiny_gemma4_config(architecture: str = "Gemma4ForConditionalGeneration") -> PretrainedConfig:
    """Keep two attention geometries, MoE, axial vision RoPE and padded spatial pooling."""
    from veomni.models.transformers.gemma4.configuration_gemma4 import Gemma4Config

    text = tiny_gemma4_text_config(layer_types=["sliding_attention", "full_attention"])
    text.use_bidirectional_attention = "vision"
    return Gemma4Config(
        architectures=[architecture],
        attn_implementation="eager",
        text_config=text.to_dict(),
        audio_config=None,
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            patch_size=2,
            pooling_kernel_size=2,
            position_embedding_size=32,
            standardize=True,
            rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
        ),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        boi_token_id=VISION_START_TOKEN_ID,
        eoi_token_id=VISION_END_TOKEN_ID,
    )


def tiny_qwen_audio_jev_audio_config(**overrides) -> dict:
    """Tiny Qwen-Audio-3.1-Jev-Tiny audio encoder/adaptor settings."""
    audio = {
        "input_size": 8,
        "encoder_dim": 16,
        "conv_dim": 8,
        "attention_heads": 2,
        "kv_heads": 1,
        "head_dim": 8,
        "num_blocks": 2,
        "intermediate_size": 32,
        "block_causal_size": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "adaptor_downsample_rate": 2,
        "adaptor_ffn_dim": 16,
        "adaptor_num_layers": 0,
        "window_size": 64,
    }
    audio.update(overrides)
    return audio


def tiny_qwen_audio_jev_config(
    architecture: str = "QwenAudioJevForAudioDecision",
    *,
    layer_types: list[str] | None = None,
    audio_config: dict | None = None,
    **overrides,
) -> PretrainedConfig:
    from veomni.models.transformers.qwen_audio_jev.configuration_qwen_audio_jev import QwenAudioJevConfig

    text = tiny_qwen3_5_text_config(layer_types=layer_types)
    kwargs = {
        "text_config": text,
        "audio_config": tiny_qwen_audio_jev_audio_config(**(audio_config or {})),
        "max_choice_options": 8,
        "max_score_levels": 4,
        "architectures": [architecture],
        "attn_implementation": "eager",
    }
    kwargs.update(overrides)
    return QwenAudioJevConfig(**kwargs)
