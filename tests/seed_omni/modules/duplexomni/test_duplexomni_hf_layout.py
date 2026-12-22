"""Tests for ``OMNI_HF_LAYOUT_REGISTRY["duplexomni"]`` and lossless HF <-> Split conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3OmniMoeConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.training_utils import make_eager_ops_config
from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.modules.duplexomni.convert_model import (
    convert_duplexomni_checkpoint,
    export_duplexomni_to_hf,
)
from veomni.models.seed_omni.modules.duplexomni.hf_layout import DUPLEXOMNI_HF_LAYOUT
from veomni.models.seed_omni.utils.hf_layout import OMNI_HF_LAYOUT_REGISTRY


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

AUDIO = "duplexomni_audio"
VISION = "duplexomni_vision"
TEXT_ENCODER = "duplexomni_text_encoder"
LLM = "duplexomni_llm"
TALKER = "duplexomni_talker"
CODEC = "duplexomni_codec"


def _tiny_hf_config_dict() -> dict:
    """Small valid Qwen3OmniMoeConfig dict (fits in CPU RAM in milliseconds)."""
    return {
        "model_type": "qwen3_omni_moe",
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "thinker_config": {
            "model_type": "qwen3_omni_moe_thinker",
            "audio_token_id": 8,
            "position_id_per_seconds": 13,
            "audio_config": {
                "model_type": "qwen3_omni_moe_audio_encoder",
                "d_model": 32,
                "downsample_hidden_size": 16,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 64,
                "encoder_layers": 1,
                "num_hidden_layers": 1,
                "num_mel_bins": 16,
                "output_dim": 32,
                "n_window": 50,
                "n_window_infer": 800,
                "max_source_positions": 100,
                "conv_chunksize": 50,
            },
            "vision_config": {
                "model_type": "qwen3_omni_moe_vision_encoder",
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "out_hidden_size": 32,
                "patch_size": 4,
                "spatial_patch_size": 4,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "deepstack_visual_indexes": [0],
            },
            "text_config": {
                "model_type": "qwen3_omni_moe_text",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 128,
                "tie_word_embeddings": False,
                "rope_scaling": {
                    "type": "default",
                    "rope_type": "default",
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": True,
                    "interleaved": True,
                },
            },
        },
        "talker_config": {
            "model_type": "qwen3_omni_moe_talker",
            "accept_hidden_layer": 1,
            "thinker_hidden_size": 32,
            "num_code_groups": 4,
            "codec_bos_id": 60,
            "codec_eos_token_id": 61,
            "codec_pad_id": 59,
            "codec_nothink_id": 56,
            "codec_think_bos_id": 57,
            "codec_think_eos_id": 58,
            "speaker_id": {"default": 55},
            "spatial_merge_size": 2,
            "position_id_per_seconds": 13,
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 128,
                "rope_scaling": {
                    "type": "default",
                    "rope_type": "default",
                    "mrope_section": [2, 1, 1],
                    "interleaved": True,
                },
            },
            "code_predictor_config": {
                "model_type": "qwen3_omni_moe_talker_code_predictor",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_code_groups": 4,
                "layer_types": ["full_attention"],
            },
        },
        "code2wav_config": {
            "codebook_dim": 16,
            "codebook_size": 64,
            "semantic_codebook_size": 64,
            "decoder_dim": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "num_quantizers": 4,
            "num_semantic_quantizers": 1,
            "upsample_rates": [2, 2],
            "upsampling_ratios": [2],
            "vector_quantization_hidden_dimension": 16,
            "sliding_window": 16,
            "max_position_embeddings": 128,
        },
    }


def _build_toy_modules() -> dict[str, torch.nn.Module]:
    raw = _tiny_hf_config_dict()
    thinker, talker = raw["thinker_config"], raw["talker_config"]
    ops = make_eager_ops_config()
    specs = {
        AUDIO: dict(audio_config=thinker["audio_config"], audio_token_id=thinker["audio_token_id"]),
        VISION: dict(vision_config=thinker["vision_config"]),
        TEXT_ENCODER: dict(
            vocab_size=thinker["text_config"]["vocab_size"],
            hidden_size=thinker["text_config"]["hidden_size"],
            tie_word_embeddings=False,
            lm_head_bias=False,
        ),
        LLM: dict(
            text_config=thinker["text_config"],
            spatial_merge_size=thinker["vision_config"]["spatial_merge_size"],
            position_id_per_seconds=thinker["position_id_per_seconds"],
            accept_hidden_layer=1,
            use_top_hidden=True,
        ),
        TALKER: dict(talker_config=talker, real_codec_tokens_per_turn=4),
        CODEC: dict(code2wav_config=raw["code2wav_config"], allow_missing_mimi_encoder=True),
    }
    torch.manual_seed(1234)
    return {
        name: OMNI_MODEL_REGISTRY[name]()(OMNI_CONFIG_REGISTRY[name]()(ops_implementation=ops, **kwargs))
        for name, kwargs in specs.items()
    }


def test_duplexomni_layout_registration_preserves_qwen3omni():
    valid = set(OMNI_HF_LAYOUT_REGISTRY.valid_keys())
    assert "duplexomni" in valid
    assert "qwen3_omni_moe" in valid
    assert set(DUPLEXOMNI_HF_LAYOUT.modules) == {AUDIO, VISION, TEXT_ENCODER, LLM, TALKER, CODEC}
    assert set(DUPLEXOMNI_HF_LAYOUT.training_graphs) == {"thinker", "talker", "joint"}
    assert set(DUPLEXOMNI_HF_LAYOUT.generation_graphs) == {"duplex_tick"}
    assert DUPLEXOMNI_HF_LAYOUT.infer_type == "duplex_tick"


@pytest.mark.parametrize("spelling", ("current", "pre_5_23"))
def test_duplexomni_layout_routes_both_spellings_and_exports_back(spelling: str):
    layout = DUPLEXOMNI_HF_LAYOUT
    module_keys = {
        AUDIO: "audio_tower.conv2d1.weight",
        VISION: "visual.blocks.0.attn.qkv.weight",
        TEXT_ENCODER: "embed_tokens.weight",
        LLM: "language_model.norm.weight",
        TALKER: "talker.model.norm.weight",
        CODEC: "code2wav.decoder.0.conv.weight",
    }
    source_keys = {layout.source_key(mod, k) for mod, k in module_keys.items()}
    if spelling == "pre_5_23":
        source_keys = {
            key.replace("thinker.model.language_model.", "thinker.model.")
            .replace("thinker.model.audio_tower.", "thinker.audio_tower.")
            .replace("thinker.model.visual.", "thinker.visual.")
            for key in source_keys
        }

    for mod, key in module_keys.items():
        resolved = layout.source_key(mod, key, source_keys)
        assert resolved in source_keys
        assert layout.route(resolved) == (mod, key)


def test_duplexomni_config_defaults():
    upstream = Qwen3OmniMoeConfig()
    assert DUPLEXOMNI_HF_LAYOUT.modules[LLM].build_config(upstream).use_top_hidden is True
    assert DUPLEXOMNI_HF_LAYOUT.modules[LLM].build_config(upstream).collect_thinker_states is False
    assert DUPLEXOMNI_HF_LAYOUT.modules[TEXT_ENCODER].build_config(upstream).add_speech_system_prompt is False
    assert DUPLEXOMNI_HF_LAYOUT.modules[CODEC].build_config(upstream).allow_missing_mimi_encoder is True


def test_duplexomni_hf_to_split_to_hf_bidirectional_lossless_roundtrip(tmp_path: Path):
    """Export Toy DuplexOmni modules -> HF safetensors -> convert to Split -> export back to HF -> exact equality."""
    raw_cfg = _tiny_hf_config_dict()
    orig_modules = _build_toy_modules()

    hf_dir_1 = tmp_path / "hf_orig"
    hf_sd_1 = export_duplexomni_to_hf(orig_modules, hf_dir_1, hf_config=raw_cfg, unfuse_experts=True)
    # Verify MoE experts were unfused to per-expert HF keys (both Thinker LLM and Talker).
    assert any(".mlp.experts.0.gate_proj.weight" in k and k.startswith("thinker.") for k in hf_sd_1)
    assert any(".mlp.experts.0.gate_proj.weight" in k and k.startswith("talker.") for k in hf_sd_1)

    # Convert HF -> Split SeedOmni modules (without Mimi, using precomputed codec mode).
    converted = convert_duplexomni_checkpoint(
        str(hf_dir_1),
        mimi_path=None,
        attach_processors=False,
        ops_implementation=make_eager_ops_config(),
    )
    split_modules = converted["modules"]
    assert set(split_modules) == {AUDIO, VISION, TEXT_ENCODER, LLM, TALKER, CODEC}

    # Save split checkpoint subfolders on disk and export back to HF from the split directory.
    split_dir = tmp_path / "split_ckpt"
    for name, mod in split_modules.items():
        mod_dir = split_dir / name
        mod_dir.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in mod.state_dict().items()}, str(mod_dir / "model.safetensors")
        )
        (mod_dir / "config.json").write_text(json.dumps(mod.config.to_dict()), encoding="utf-8")

    hf_dir_2 = tmp_path / "hf_roundtrip"
    hf_sd_2 = export_duplexomni_to_hf(split_dir, hf_dir_2, hf_config=raw_cfg, unfuse_experts=True)

    # Verify disk safetensors match identically key-for-key and bit-for-bit.
    disk_1 = load_file(str(hf_dir_1 / "model.safetensors"))
    disk_2 = load_file(str(hf_dir_2 / "model.safetensors"))
    assert set(disk_1.keys()) == set(disk_2.keys())
    assert set(hf_sd_1.keys()) == set(hf_sd_2.keys())
    for key in disk_1:
        assert torch.equal(disk_1[key], disk_2[key]), f"Tensor mismatch after round-trip on key {key!r}"
