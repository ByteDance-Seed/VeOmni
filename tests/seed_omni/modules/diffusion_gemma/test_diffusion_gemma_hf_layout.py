"""HF layout, direct ``OmniModel.from_pretrained``, and ``save_hf_source_checkpoint`` tests for DiffusionGemma."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import Gemma4VisionConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.diffusion_gemma.hf_layout import DIFFUSION_GEMMA_HF_LAYOUT
from veomni.models.seed_omni.utils.hf_layout import (
    OMNI_HF_LAYOUT_REGISTRY,
    read_hf_source,
    resolve_omni_checkpoint_root,
    save_hf_source_checkpoint,
)
from veomni.models.transformers.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
    DiffusionGemmaTextConfig,
)
from veomni.models.transformers.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaForBlockDiffusion


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _tiny_dg_config(*, with_vision: bool = False, tie_word_embeddings: bool = True) -> DiffusionGemmaConfig:
    text_cfg = DiffusionGemmaTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=8,
        global_head_dim=8,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        final_logit_softcapping=30.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    vision_cfg = (
        Gemma4VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            patch_size=4,
            pooling_kernel_size=2,
            position_embedding_size=16,
            default_output_length=4,
        )
        if with_vision
        else None
    )
    cfg = DiffusionGemmaConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=60,
        canvas_length=4,
        canvas_batching="serial",
        self_conditioning_prob=0.0,
        encoder_ar_loss=True,
        tie_word_embeddings=tie_word_embeddings,
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    if cfg.vision_config is not None:
        cfg.vision_config._attn_implementation = "eager"
    return cfg


def _save_tiny_dg_hf(
    tmp_path: Path,
    *,
    with_vision: bool = False,
    tie_word_embeddings: bool = True,
) -> tuple[Path, DiffusionGemmaForBlockDiffusion]:
    torch.manual_seed(42)
    cfg = _tiny_dg_config(with_vision=with_vision, tie_word_embeddings=tie_word_embeddings)
    hf_model = DiffusionGemmaForBlockDiffusion(cfg)
    ckpt = tmp_path / f"dg_hf_v{int(with_vision)}_t{int(tie_word_embeddings)}"
    hf_model.save_pretrained(ckpt, safe_serialization=True)
    return ckpt, hf_model


def test_diffusion_gemma_hf_layout_registered_and_routes_cleanly():
    assert "diffusion_gemma" in OMNI_HF_LAYOUT_REGISTRY
    layout = DIFFUSION_GEMMA_HF_LAYOUT

    assert layout.route("model.encoder.vision_tower.encoder.layers.0.mlp.weight") == (
        "diffusion_gemma_vision",
        "vision_tower.encoder.layers.0.mlp.weight",
    )
    assert layout.route("model.encoder.embed_vision.embedding_projection.weight") == (
        "diffusion_gemma_vision",
        "embed_vision.embedding_projection.weight",
    )
    assert layout.route("model.decoder.embed_tokens.weight") == (
        "diffusion_gemma_text_encoder",
        "embed_tokens.weight",
    )
    assert layout.route("lm_head.weight") == (
        "diffusion_gemma_text_encoder",
        "lm_head.weight",
    )
    assert layout.route("model.decoder.layers.0.self_attn.q_proj.weight") == (
        "diffusion_gemma_llm",
        "model.decoder.layers.0.self_attn.q_proj.weight",
    )
    assert layout.route("model.decoder.self_conditioning.weight") == (
        "diffusion_gemma_llm",
        "model.decoder.self_conditioning.weight",
    )
    assert layout.route("model.encoder.language_model.layers.0.layer_scalar") == (
        "diffusion_gemma_llm",
        "model.encoder.language_model.layers.0.layer_scalar",
    )
    # Encoder embed_tokens is a tied duplicate of decoder.embed_tokens and must NOT route into llm.
    assert layout.route("model.encoder.language_model.embed_tokens.weight") is None
    assert layout.tied_source_keys["lm_head.weight"] == "model.decoder.embed_tokens.weight"
    assert layout.tied_source_keys["model.encoder.language_model.embed_tokens.weight"] == (
        "model.decoder.embed_tokens.weight"
    )


def test_diffusion_gemma_hf_layout_rejects_untied_embeddings():
    """Untied checkpoints with distinct encoder embeddings must fail loudly rather than drop weights."""
    untied_cfg = _tiny_dg_config(with_vision=False, tie_word_embeddings=False)
    with pytest.raises(ValueError, match="tie_word_embeddings=True"):
        DIFFUSION_GEMMA_HF_LAYOUT.modules["diffusion_gemma_text_encoder"].config_for(untied_cfg)


@pytest.mark.parametrize("with_vision", [False, True])
def test_diffusion_gemma_direct_load_and_export_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_vision: bool,
):
    """Direct ``OmniModel.from_pretrained(hf_ckpt)`` -> forward parity -> ``save_hf_source_checkpoint`` round-trip."""
    ckpt, hf_model = _save_tiny_dg_hf(tmp_path, with_vision=with_vision, tie_word_embeddings=True)

    # Stub tokenizer asset loading (tiny synthetic ckpt has no tokenizer.json on disk).
    monkeypatch.setattr(
        "veomni.models.seed_omni.modules.diffusion_gemma.hf_layout._load_tokenizer",
        lambda model_path: {},
    )

    omni = OmniModel.from_pretrained(str(ckpt), attn_implementation="eager")
    assert set(omni.modules_dict.keys()) == {
        "diffusion_gemma_vision",
        "diffusion_gemma_text_encoder",
        "diffusion_gemma_llm",
    }

    vision = omni.modules_dict["diffusion_gemma_vision"]
    te = omni.modules_dict["diffusion_gemma_text_encoder"]
    llm = omni.modules_dict["diffusion_gemma_llm"]

    if with_vision:
        assert vision.vision_tower is not None
        assert vision.embed_vision is not None
    else:
        assert vision.vision_tower is None
        assert vision.embed_vision is None
        assert sum(p.numel() for p in vision.parameters()) == 0

    # Verify loaded weights match HF source identically.
    assert torch.equal(te.embed_tokens.weight, hf_model.model.decoder.embed_tokens.weight)
    assert te.lm_head is None  # tied
    assert torch.equal(llm.model.decoder.norm.weight, hf_model.model.decoder.norm.weight)
    assert llm.model.encoder.language_model.norm.weight is llm.model.decoder.norm.weight

    # Mutate weights, export back to HF layout, and verify round-trip fidelity.
    with torch.no_grad():
        te.embed_tokens.weight.add_(0.25)
        llm.model.decoder.norm.weight.add_(0.5)
        if vision.embed_vision is not None:
            for p in vision.embed_vision.parameters():
                p.add_(0.125)

    view_root = resolve_omni_checkpoint_root(str(ckpt))
    source = read_hf_source(view_root)
    assert source is not None
    export_dir = tmp_path / f"exported_v{int(with_vision)}"
    save_hf_source_checkpoint(
        source,
        {name: (mod, None) for name, mod in omni.modules_dict.items()},
        str(export_dir),
    )

    exported_sd = load_file(str(export_dir / "model.safetensors"))
    orig_sd = load_file(str(ckpt / "model.safetensors"))
    assert set(exported_sd.keys()) == set(orig_sd.keys())
    assert torch.allclose(exported_sd["model.decoder.embed_tokens.weight"], te.embed_tokens.weight)
    assert torch.allclose(exported_sd["model.decoder.norm.weight"], llm.model.decoder.norm.weight)
    if with_vision:
        for k, v in vision.embed_vision.state_dict().items():
            assert torch.allclose(exported_sd[f"model.encoder.embed_vision.{k}"], v)
