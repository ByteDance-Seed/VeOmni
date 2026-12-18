"""HF layout detection, key routing round-trip, PDD loading, and export tests for MiniMax-H3."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from veomni.models.seed_omni.modules import read_hf_model_type
from veomni.models.seed_omni.modules.minimax_h3.hf_layout import (
    AUDIO_VAE,
    DIT,
    IMAGE_VAE,
    MINIMAX_H3_HF_LAYOUT,
    MINIMAX_H3_IMAGE_HF_LAYOUT,
    TEXT,
    VIDEO_VAE,
    _av_manifest,
    _image_manifest,
    _load_pdd_generated_tensors,
    is_minimax_h3_av_tree,
    is_minimax_h3_image_tree,
)


def _write_synthetic_av_tree(root: Path) -> None:
    (root / "transformer").mkdir(parents=True)
    (root / "text_encoder").mkdir(parents=True)
    (root / "video_vae" / "source").mkdir(parents=True)
    (root / "audio_vae").mkdir(parents=True)
    (root / "processor").mkdir(parents=True)
    (root / "tokenizer").mkdir(parents=True)

    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3Pipeline",
                "_minimax_h3": {
                    "partition": "fl2va",
                    "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3DiTModel",
                "hidden_size": 32,
                "num_layers": 1,
                "token_refiner_num_layers": 1,
                "num_attention_heads": 2,
                "attention_head_dim": 16,
                "ffn_hidden_size": 64,
                "latents_dim": 24,
                "audio_latents_dim": 32,
                "patch_size": [1, 2, 2],
                "text_dim": 32,
                "timestep_input_dim": 16,
                "time_embed_hidden_size": 32,
                "time_embed_dim": 16,
                "adaln_out_features": 32 * 18,
                "final_adaln_out_features": 32 * 2,
                "rope_inv_freq_len": 4,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "condition_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
            "blocks.0.attn.qkv_proj.weight": torch.zeros(96, 32, dtype=torch.bfloat16),
            "final_layer.video_out.weight": torch.zeros(96, 32, dtype=torch.float32),
            "rope.inv_freq": torch.zeros(4, dtype=torch.float32),
        },
        str(root / "transformer" / "model.safetensors"),
    )
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.zeros(16, 32, dtype=torch.bfloat16),
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
            "model.language_model.layers.64.self_attn.q_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
            "model.language_model.norm.weight": torch.zeros(32, dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros(16, 32, dtype=torch.bfloat16),
            "model.visual.patch_embed.proj.weight": torch.zeros(32, 3, 2, 2, 2, dtype=torch.bfloat16),
        },
        str(root / "text_encoder" / "model.safetensors"),
    )
    save_file(
        {
            "encoder.conv_in.weight": torch.zeros(8, 3, 3, 3, 3, dtype=torch.float32),
            "decoder.register_tokens": torch.zeros(1, 4, 8, dtype=torch.float32),
            "decoder.transformer_blocks.0.scale1": torch.zeros(8, dtype=torch.float32),
            "decoder.transformer_blocks.0.scale2": torch.zeros(8, dtype=torch.float32),
            "decoder.mask_token": torch.zeros(1, 1, 8, dtype=torch.float32),
            "quant_conv.weight": torch.zeros(48, 48, 1, 1, 1, dtype=torch.float32),
        },
        str(root / "video_vae" / "source" / "model.safetensors"),
    )
    save_file(
        {
            "encoder.block.0.attn.q_bias": torch.zeros(8, dtype=torch.float32),
            "encoder.block.0.attn.v_bias": torch.zeros(8, dtype=torch.float32),
            "encoder.block.0.attn.zero_k_bias": torch.zeros(8, dtype=torch.float32),
            "decoder.conv_pre.weight": torch.zeros(8, 32, 3, dtype=torch.float32),
            "mean_proj.weight": torch.zeros(32, 8, 1, dtype=torch.float32),
        },
        str(root / "audio_vae" / "model.safetensors"),
    )


def _write_synthetic_image_tree(root: Path, num_pdd_heads: int = 4) -> None:
    (root / "transformer").mkdir(parents=True)
    (root / "text_encoder").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    (root / "processor").mkdir(parents=True)
    (root / "tokenizer").mkdir(parents=True)

    (root / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "MiniMaxH3DiTModel",
                "hidden_size": 32,
                "num_layers": 1,
                "token_refiner_num_layers": 1,
                "num_attention_heads": 2,
                "attention_head_dim": 16,
                "ffn_hidden_size": 64,
                "latents_dim": 24,
                "patch_size": [1, 2, 2],
                "text_dim": 32,
                "timestep_input_dim": 16,
                "time_embed_hidden_size": 32,
                "time_embed_dim": 16,
                "adaln_out_features": 32 * 18,
                "final_adaln_out_features": 32 * 2,
                "rope_inv_freq_len": 4,
            }
        ),
        encoding="utf-8",
    )
    (root / "vae" / "config.json").write_text(
        json.dumps({"model_type": "MiniMaxH3ImageVAE", "latent_channels": 24}),
        encoding="utf-8",
    )
    (root / "pdd_config.json").write_text(
        json.dumps({"sigmas": [1.0, 0.75, 0.5, 0.25, 0.0]}),
        encoding="utf-8",
    )
    save_file(
        {
            "video_out.weight": torch.arange(num_pdd_heads * 96 * 32, dtype=torch.float32).view(num_pdd_heads, 96, 32),
            "video_out.bias": torch.arange(num_pdd_heads * 96, dtype=torch.float32).view(num_pdd_heads, 96),
        },
        str(root / "pdd_fused_heads.safetensors"),
    )
    save_file(
        {
            "condition_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
            "final_layer.video_out.weight": torch.zeros(96, 32, dtype=torch.float32),
            "rope.inv_freq": torch.zeros(4, dtype=torch.float32),
        },
        str(root / "transformer" / "model.safetensors"),
    )
    save_file(
        {
            "model.language_model.embed_tokens.weight": torch.zeros(16, 32, dtype=torch.bfloat16),
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
            "model.language_model.layers.50.self_attn.q_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros(16, 32, dtype=torch.bfloat16),
        },
        str(root / "text_encoder" / "model.safetensors"),
    )
    save_file(
        {
            "encoder.conv_in.weight": torch.zeros(8, 3, 3, 3, 3, dtype=torch.float32),
            "decoder.proj_out.weight": torch.zeros(3, 8, dtype=torch.float32),
        },
        str(root / "vae" / "diffusion_pytorch_model.safetensors"),
    )


def test_av_hf_layout_detection_routing_and_export(tmp_path: Path):
    root = tmp_path / "MiniMax-H3-FL2VA"
    _write_synthetic_av_tree(root)
    _av_manifest.cache_clear()

    assert is_minimax_h3_av_tree(str(root))
    assert not is_minimax_h3_image_tree(str(root))
    assert read_hf_model_type(str(root)) == "minimax_h3"

    files, dtypes, shapes = _av_manifest(str(root))
    assert dtypes[DIT] == "bfloat16"
    assert dtypes[TEXT] == "bfloat16"
    assert dtypes[VIDEO_VAE] == "float32"
    assert dtypes[AUDIO_VAE] == "float32"

    # Verify unused keys are skipped and all routed keys round-trip cleanly.
    assert MINIMAX_H3_HF_LAYOUT.route("rope.inv_freq") is None
    assert MINIMAX_H3_HF_LAYOUT.route("decoder.mask_token") is None
    assert MINIMAX_H3_HF_LAYOUT.route("lm_head.weight") is None
    assert MINIMAX_H3_HF_LAYOUT.route("model.language_model.layers.64.self_attn.q_proj.weight") is None

    assert MINIMAX_H3_HF_LAYOUT.route("decoder.register_tokens") == (VIDEO_VAE, "vae.decoder.register_tokens.weight")
    assert MINIMAX_H3_HF_LAYOUT.route("decoder.transformer_blocks.0.scale1") == (
        VIDEO_VAE,
        "vae.decoder.transformer_blocks.0.scale1.weight",
    )
    assert MINIMAX_H3_HF_LAYOUT.route("encoder.block.0.attn.q_bias") == (
        AUDIO_VAE,
        "vae.encoder.block.0.attn.q_bias.weight",
    )

    for src_key in files:
        routed = MINIMAX_H3_HF_LAYOUT.route(src_key)
        if routed is None:
            continue
        mod, target = routed
        assert MINIMAX_H3_HF_LAYOUT.source_key(mod, target, available=files) == src_key

    # Verify shard staging and export finalization
    staged = Path(MINIMAX_H3_HF_LAYOUT.resolve_weights_path(str(root)))
    assert (staged / "model.safetensors.index.json").is_file()

    export_dir = tmp_path / "exported_av"
    export_dir.mkdir()
    unique_files = sorted(set(files.values()))
    for i in range(1, len(unique_files) + 1):
        (export_dir / f"model-{i:05d}-of-{len(unique_files):05d}.safetensors").write_bytes(b"stub")
    (export_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    MINIMAX_H3_HF_LAYOUT.finalize_exported_shards(str(root), str(export_dir), files)
    for rel in unique_files:
        assert (export_dir / rel).is_file()
    assert (export_dir / "model_index.json").is_file()
    assert (export_dir / "transformer" / "config.json").is_file()


def test_image_hf_layout_detection_pdd_generated_tensors_and_export(tmp_path: Path):
    root = tmp_path / "MiniMax-H3-Image"
    _write_synthetic_image_tree(root, num_pdd_heads=4)
    _image_manifest.cache_clear()

    assert is_minimax_h3_image_tree(str(root))
    assert not is_minimax_h3_av_tree(str(root))
    assert read_hf_model_type(str(root)) == "minimax_h3_image"

    files, dtypes, _ = _image_manifest(str(root))
    assert set(dtypes.keys()) == {DIT, TEXT, IMAGE_VAE}
    assert MINIMAX_H3_IMAGE_HF_LAYOUT.route("model.language_model.layers.50.self_attn.q_proj.weight") is None

    for src_key in files:
        routed = MINIMAX_H3_IMAGE_HF_LAYOUT.route(src_key)
        if routed is None:
            continue
        mod, target = routed
        assert MINIMAX_H3_IMAGE_HF_LAYOUT.source_key(mod, target, available=files) == src_key

    # PDD generated tensors populate dit.final_layer.pdd_out.{0..3}.{weight,bias},
    # and export_state re-stacks modified PDD weights back to video_out.{weight,bias}.
    configs = MINIMAX_H3_IMAGE_HF_LAYOUT.build_module_configs(str(root))
    assert configs[DIT].audio_enabled is False
    assert configs[DIT].num_pdd_heads == 4
    pdd_tensors = _load_pdd_generated_tensors(str(root), configs[DIT])
    assert len(pdd_tensors) == 8
    assert pdd_tensors["dit.final_layer.pdd_out.3.weight"].shape == (96, 32)
    assert MINIMAX_H3_IMAGE_HF_LAYOUT.source_key(DIT, "dit.final_layer.pdd_out.0.weight", available=files) is None
    assert (
        MINIMAX_H3_IMAGE_HF_LAYOUT.source_key(DIT, "dit.final_layer.pdd_out.weight", available=files)
        == "video_out.weight"
    )
    assert (
        MINIMAX_H3_IMAGE_HF_LAYOUT.source_key(DIT, "dit.final_layer.pdd_out.bias", available=files) == "video_out.bias"
    )

    # Simulate fine-tuned PDD head weights going through export_state
    export_hook = MINIMAX_H3_IMAGE_HF_LAYOUT.modules[DIT].export_state
    assert export_hook is not None
    tuned_state = {k: (v + 1.0) for k, v in pdd_tensors.items()}
    fake_model = type("M", (), {"config": configs[DIT]})()
    exported_state = export_hook(fake_model, tuned_state)
    assert "dit.final_layer.pdd_out.weight" in exported_state
    assert "dit.final_layer.pdd_out.0.weight" not in exported_state
    torch.testing.assert_close(
        exported_state["dit.final_layer.pdd_out.weight"][3],
        pdd_tensors["dit.final_layer.pdd_out.3.weight"] + 1.0,
    )

    # Export writes live pdd_fused_heads.safetensors shard (not overwritten by source) & copies pdd_config.json
    export_dir = tmp_path / "exported_image"
    export_dir.mkdir()
    unique_files = sorted(set(files.values()))
    assert "pdd_fused_heads.safetensors" in unique_files
    for i, rel in enumerate(unique_files, 1):
        payload = b"live-pdd-shard" if rel == "pdd_fused_heads.safetensors" else b"stub"
        (export_dir / f"model-{i:05d}-of-{len(unique_files):05d}.safetensors").write_bytes(payload)
    MINIMAX_H3_IMAGE_HF_LAYOUT.finalize_exported_shards(str(root), str(export_dir), files)
    assert (export_dir / "pdd_fused_heads.safetensors").read_bytes() == b"live-pdd-shard"
    assert (export_dir / "pdd_config.json").is_file()
    assert (export_dir / "vae" / "config.json").is_file()
