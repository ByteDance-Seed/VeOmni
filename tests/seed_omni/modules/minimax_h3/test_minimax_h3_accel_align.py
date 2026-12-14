"""Accelerator hooks, FSDP2 mixed precision, and standalone DiT numerical alignment tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from veomni.models.seed_omni.modules.minimax_h3.dit.configuration import MiniMaxH3DiTConfig
from veomni.models.seed_omni.modules.minimax_h3.dit.modeling import (
    MiniMaxH3DiT,
    MiniMaxH3DiTModule,
    MiniMaxH3PDDHeads,
    MiniMaxH3StandaloneFP32Linear,
    unpack_audio,
    unpatchify_video,
)
from veomni.models.seed_omni.modules.minimax_h3.item_meta import (
    AUDIO_LATENT_KEY,
    COND_KIND_KEY,
    HAS_AUDIO_KEY,
    IMAGE_LATENT_KEY,
    KEYFRAME_INDICES_KEY,
    NUM_FRAMES_KEY,
    REF_INDEX_KEY,
    TEXT_ENCODED_KEY,
    TEXT_TOKEN_TAGS_KEY,
    VIDEO_LATENT_KEY,
)
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.utils.device import get_device_type, get_torch_device


def _shared_arch_kwargs(*, audio_enabled: bool = True, num_pdd_heads: int = 0) -> dict:
    return dict(
        num_layers=2,
        token_refiner_num_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_hidden_size=64,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=32,
        timestep_input_dim=16,
        time_embed_hidden_size=32,
        time_embed_dim=16,
        adaln_out_features=32 * 18,
        final_adaln_out_features=32 * 2,
        rope_inv_freq_len=2,
        audio_enabled=audio_enabled,
        num_pdd_heads=num_pdd_heads,
    )


def test_fsdp2_hooks_and_gradient_checkpointing_contract():
    cfg = MiniMaxH3DiTConfig(**_shared_arch_kwargs(audio_enabled=True))
    cfg.ops_config.attn_implementation = "eager"
    dit = MiniMaxH3DiTModule(cfg)

    assert "MiniMaxH3DiTBlock" in dit._no_split_modules
    assert "MiniMaxH3DiT" in dit._no_split_modules
    assert dit.get_ignore_modules_in_mixed_precision() == (MiniMaxH3StandaloneFP32Linear, MiniMaxH3PDDHeads)

    with pytest.raises(ValueError, match="reentrant"):
        dit.gradient_checkpointing_enable({"use_reentrant": True})
    dit.gradient_checkpointing_enable({"use_reentrant": False})
    assert dit.gradient_checkpointing is True


def test_numerical_parity_against_standalone_minimax_h3_dit_av():
    """SeedOmni MiniMaxH3DiTModule matches direct MiniMaxH3DiT forward/backward bit-for-bit on AV."""
    torch.manual_seed(123)
    arch = _shared_arch_kwargs(audio_enabled=True, num_pdd_heads=0)
    omni_cfg = MiniMaxH3DiTConfig(**arch)
    omni_cfg.ops_config.attn_implementation = "eager"
    omni_cfg.ops_config.rms_norm_implementation = "eager"
    omni_cfg.ops_config.rotary_pos_emb_implementation = "eager"

    omni = MiniMaxH3DiTModule(omni_cfg)
    ref = MiniMaxH3DiT(**arch, config=omni_cfg)
    ref.load_state_dict(omni.dit.state_dict(), strict=True)

    g = torch.Generator().manual_seed(99)
    conv = [
        ConversationItem(
            type="text",
            value=torch.randn(6, 32, generator=g),
            role="user",
            meta={TEXT_ENCODED_KEY: True, TEXT_TOKEN_TAGS_KEY: torch.ones(6, dtype=torch.long)},
        ),
        ConversationItem(
            type="video",
            value=torch.randn(1, 24, 2, 4, 4, generator=g),
            role="assistant",
            meta={VIDEO_LATENT_KEY: True, NUM_FRAMES_KEY: 5},
        ),
        ConversationItem(
            type="audio",
            value=torch.randn(2, 32, 4, generator=g),
            role="assistant",
            meta={AUDIO_LATENT_KEY: True, HAS_AUDIO_KEY: True},
        ),
        ConversationItem(
            type="image",
            value=torch.randn(1, 24, 1, 4, 4, generator=g),
            role="user",
            meta={VIDEO_LATENT_KEY: True, COND_KIND_KEY: "keyframe", KEYFRAME_INDICES_KEY: 0, REF_INDEX_KEY: 0},
        ),
    ]
    sample = omni._prepare_av_training_sample(conv)
    assert sample is not None

    omni_out = omni.forward(samples=[sample])
    (omni_out["loss"]["mse_video"] + omni_out["loss"]["mse_audio"]).backward()

    video_toks, audio_toks = ref(
        x=sample["x"],
        audio_x=sample["audio_x"],
        img_position_ids=sample["img_position_ids"],
        unique_timesteps=sample["unique_timesteps"],
        inverse_indices=sample["inverse_indices"],
        update_mask=sample.get("update_mask"),
        token_tags=sample["token_tags"],
        prompt_embeds=sample["prompt_embeds"],
        img_pos_info=sample["img_pos_info"],
        audio_pos_info=sample["audio_pos_info"],
        text_pos_info=sample["text_pos_info"],
        img_pos_for_infer_output_info=sample["img_pos_for_infer_output_info"],
        packed_seq_params=sample["packed_seq_params"],
        refiner_packed_seq_params=sample["refiner_packed_seq_params"],
        skip_mask_out_condition=sample["skip_mask_out_condition"],
    )
    t_v, hp, wp = sample["video_latent_shape"]
    c_a, t_a = sample["audio_latent_shape"]
    ref_v_pred = -unpatchify_video(video_toks[sample["cond_rows"] :], t_v, hp * 2, wp * 2)
    ref_a_pred = -unpack_audio(audio_toks[sample["audio_cond_rows"] :], c_a, t_a)
    ref_v_loss = F.mse_loss(ref_v_pred.float(), sample["training_target"].float()) * sample["video_weight"]
    ref_a_loss = F.mse_loss(ref_a_pred.float(), sample["training_target_audio"].float()) * sample["audio_weight"]
    (ref_v_loss + ref_a_loss).backward()

    torch.testing.assert_close(omni_out["loss"]["mse_video"], ref_v_loss, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(omni_out["loss"]["mse_audio"], ref_a_loss, atol=1e-6, rtol=1e-6)
    for (k, p_o), (_, p_r) in zip(omni.dit.named_parameters(), ref.named_parameters()):
        if p_o.grad is not None or p_r.grad is not None:
            torch.testing.assert_close(p_o.grad, p_r.grad, atol=1e-5, rtol=1e-5, msg=f"Grad mismatch on {k}")


def test_numerical_parity_against_standalone_minimax_h3_dit_image():
    """Exact loss and gradient parity for MiniMax-H3-Image with PDD heads."""
    torch.manual_seed(456)
    arch = _shared_arch_kwargs(audio_enabled=False, num_pdd_heads=4)
    omni_cfg = MiniMaxH3DiTConfig(**arch, pdd_sigmas=(1.0, 0.75, 0.5, 0.25, 0.0))
    omni_cfg.ops_config.attn_implementation = "eager"
    omni_cfg.ops_config.rms_norm_implementation = "eager"
    omni_cfg.ops_config.rotary_pos_emb_implementation = "eager"

    omni = MiniMaxH3DiTModule(omni_cfg)
    ref = MiniMaxH3DiT(**arch, config=omni_cfg)
    ref.load_state_dict(omni.dit.state_dict(), strict=True)

    g = torch.Generator().manual_seed(77)
    conv = [
        ConversationItem(
            type="text",
            value=torch.randn(5, 32, generator=g),
            role="user",
            meta={TEXT_ENCODED_KEY: True, TEXT_TOKEN_TAGS_KEY: torch.ones(5, dtype=torch.long)},
        ),
        ConversationItem(
            type="image",
            value=torch.randn(1, 24, 4, 4, generator=g),
            role="assistant",
            meta={IMAGE_LATENT_KEY: True},
        ),
        ConversationItem(
            type="image",
            value=torch.randn(1, 24, 4, 4, generator=g),
            role="user",
            meta={IMAGE_LATENT_KEY: True},
        ),
    ]
    sample = omni._prepare_image_training_sample(conv)
    assert sample is not None

    omni_out = omni.forward(samples=[sample])
    omni_out["loss"]["mse_image"].backward()

    ref_toks, _ = ref(
        x=sample["x"],
        audio_x=None,
        img_position_ids=sample["img_position_ids"],
        unique_timesteps=sample["unique_timesteps"],
        inverse_indices=sample["inverse_indices"],
        update_mask=sample.get("update_mask"),
        token_tags=sample["token_tags"],
        prompt_embeds=sample["prompt_embeds"],
        img_pos_info=sample["img_pos_info"],
        audio_pos_info=None,
        text_pos_info=sample["text_pos_info"],
        img_pos_for_infer_output_info=sample["img_pos_for_infer_output_info"],
        packed_seq_params=sample.get("packed_seq_params"),
        refiner_packed_seq_params=sample.get("refiner_packed_seq_params"),
        skip_mask_out_condition=sample.get("skip_mask_out_condition", False),
        pdd_step_index=sample["pdd_step_index"],
    )
    ref_pred = -ref_toks[sample["cond_rows"] :]
    ref_loss = F.mse_loss(ref_pred.float(), sample["training_target"].float()) * float(
        sample.get("image_loss_weight", 1.0)
    )
    ref_loss.backward()

    torch.testing.assert_close(omni_out["loss"]["mse_image"], ref_loss, atol=1e-6, rtol=1e-6)
    for (k, p_o), (_, p_r) in zip(omni.dit.named_parameters(), ref.named_parameters()):
        if p_o.grad is not None or p_r.grad is not None:
            torch.testing.assert_close(p_o.grad, p_r.grad, atol=1e-5, rtol=1e-5, msg=f"Grad mismatch on {k}")


@pytest.mark.skipif(not get_torch_device().is_available(), reason="Accelerator required for GC parity")
def test_gpu_non_reentrant_gc_parity():
    torch.manual_seed(0)
    arch = _shared_arch_kwargs(audio_enabled=True)
    cfg = MiniMaxH3DiTConfig(**arch)
    cfg.ops_config.attn_implementation = "eager"
    cfg.ops_config.rms_norm_implementation = "eager"
    cfg.ops_config.rotary_pos_emb_implementation = "eager"

    device = torch.device(get_device_type())
    m_plain = MiniMaxH3DiTModule(cfg).to(device=device, dtype=torch.bfloat16)
    m_gc = MiniMaxH3DiTModule(cfg).to(device=device, dtype=torch.bfloat16)
    m_gc.load_state_dict(m_plain.state_dict())
    m_gc.gradient_checkpointing_enable({"use_reentrant": False})

    g = torch.Generator().manual_seed(11)
    conv = [
        ConversationItem(
            type="text",
            value=torch.randn(5, 32, generator=g),
            role="user",
            meta={TEXT_ENCODED_KEY: True, TEXT_TOKEN_TAGS_KEY: torch.ones(5, dtype=torch.long)},
        ),
        ConversationItem(
            type="video",
            value=torch.randn(1, 24, 2, 4, 4, generator=g),
            role="assistant",
            meta={VIDEO_LATENT_KEY: True, NUM_FRAMES_KEY: 5},
        ),
        ConversationItem(
            type="audio",
            value=torch.randn(2, 32, 4, generator=g),
            role="assistant",
            meta={AUDIO_LATENT_KEY: True, HAS_AUDIO_KEY: True},
        ),
    ]
    pre_p = m_plain.pre_forward(method="forward", conversation_list=[conv])
    out_p = m_plain.post_forward(method="forward", **m_plain(**pre_p))
    (out_p["_loss"]["mse_video"] + out_p["_loss"]["mse_audio"]).backward()

    pre_g = m_gc.pre_forward(method="forward", conversation_list=[conv])
    out_g = m_gc.post_forward(method="forward", **m_gc(**pre_g))
    (out_g["_loss"]["mse_video"] + out_g["_loss"]["mse_audio"]).backward()

    torch.testing.assert_close(out_p["_loss"]["mse_video"], out_g["_loss"]["mse_video"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_p["_loss"]["mse_audio"], out_g["_loss"]["mse_audio"], atol=1e-4, rtol=1e-4)
