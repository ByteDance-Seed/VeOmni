"""Unit and integration tests for MiniMax-H3 (AV + Image) SeedOmni modules."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch
import yaml
from PIL import Image

from veomni.data.seed_omni.preprocess import SEED_OMNI_PREPROCESSOR_REGISTRY
from veomni.data.seed_omni.utils.audio import load_audio, save_audio
from veomni.data.seed_omni.utils.media_metadata import AUDIO_METADATA_KEY, VIDEO_METADATA_KEY, AudioMetadata
from veomni.data.seed_omni.utils.video import VideoInputs
from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
from veomni.models.seed_omni.graphs.training_graph import TrainingGraph
from veomni.models.seed_omni.modules import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY
from veomni.models.seed_omni.modules.minimax_h3.audio_vae.configuration import MiniMaxH3AudioVaeConfig
from veomni.models.seed_omni.modules.minimax_h3.dit.configuration import MiniMaxH3DiTConfig
from veomni.models.seed_omni.modules.minimax_h3.dit.modeling import MiniMaxH3DiTModule
from veomni.models.seed_omni.modules.minimax_h3.image_vae.configuration import MiniMaxH3ImageVaeConfig
from veomni.models.seed_omni.modules.minimax_h3.image_vae.modeling import MiniMaxH3ImageVaeModule
from veomni.models.seed_omni.modules.minimax_h3.item_meta import (
    AUDIO_LATENT_KEY,
    COND_KIND_KEY,
    HAS_AUDIO_KEY,
    IMAGE_LATENT_KEY,
    KEYFRAME_INDICES_KEY,
    NEG_TEXT_TOKEN_TAGS_KEY,
    NUM_FRAMES_KEY,
    REF_INDEX_KEY,
    TEXT_ENCODED_KEY,
    TEXT_TOKEN_TAGS_KEY,
    VIDEO_LATENT_KEY,
)
from veomni.models.seed_omni.modules.minimax_h3.text_encoder.configuration import MiniMaxH3TextEncoderConfig
from veomni.models.seed_omni.modules.minimax_h3.text_encoder.modeling import MiniMaxH3TextEncoderModule
from veomni.models.seed_omni.modules.minimax_h3.video_vae.configuration import MiniMaxH3VideoVaeConfig
from veomni.models.seed_omni.utils.conversation import ConversationItem
from veomni.utils.loss_utils import scale_omni_micro_batch_loss


REPO_ROOT = Path(__file__).resolve().parents[4]
CONFIG_ROOT = REPO_ROOT / "configs" / "seed_omni" / "MiniMaxH3"


def _tiny_dit_config(*, audio_enabled: bool = True, num_pdd_heads: int = 0, **extra) -> MiniMaxH3DiTConfig:
    cfg = MiniMaxH3DiTConfig(
        num_layers=1,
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
        pdd_sigmas=(1.0, 0.75, 0.5, 0.25, 0.0) if num_pdd_heads == 4 else None,
        seed=42,
        **extra,
    )
    cfg.ops_config.attn_implementation = "eager"
    cfg.ops_config.rms_norm_implementation = "eager"
    cfg.ops_config.rotary_pos_emb_implementation = "eager"
    return cfg


def _tiny_qwen_config() -> dict:
    return {
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 3, 3]},
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
    }


def _tiny_image_vae_config() -> dict:
    return {
        "in_channels": 3,
        "out_channels": 3,
        "latent_channels": 24,
        "block_out_channels": (8, 8, 8, 8, 8, 8),
        "layers_per_block": 1,
        "spatial_downsample_factors": (2, 2, 2, 2, 1, 1),
        "temporal_downsample_factors": (1, 1, 1, 1, 1, 1),
        "norm_num_groups": 4,
        "decoder_num_layers": 1,
        "decoder_num_attention_heads": 2,
        "decoder_attention_head_dim": 8,
        "decoder_num_register_tokens": 2,
        "decoder_ffn_mult": 2,
        "latents_mean": (0.0,) * 24,
        "latents_std": (1.0,) * 24,
    }


def _make_av_encoded_sample(
    *,
    seed: int = 0,
    with_keyframes: bool = True,
    with_audio: bool = True,
    with_negative: bool = False,
    with_refs: bool = False,
    text_len: int = 6,
) -> list[ConversationItem]:
    g = torch.Generator().manual_seed(seed)
    prompt_val = torch.randn(text_len, 32, generator=g)
    tags = torch.ones(text_len, dtype=torch.long)
    text_meta: dict = {TEXT_ENCODED_KEY: True, TEXT_TOKEN_TAGS_KEY: tags}
    if with_negative:
        neg_val = torch.randn(4, 32, generator=g)
        text_val: object = {"prompt_embeds": prompt_val, "unconditional_prompt_embeds": neg_val}
        text_meta[NEG_TEXT_TOKEN_TAGS_KEY] = torch.ones(4, dtype=torch.long)
    else:
        text_val = prompt_val

    items = [
        ConversationItem(type="text", value=text_val, role="user", meta=text_meta),
        ConversationItem(
            type="video",
            value=torch.randn(1, 24, 2, 4, 4, generator=g),
            role="assistant",
            meta={VIDEO_LATENT_KEY: True, NUM_FRAMES_KEY: 5},
        ),
    ]
    if with_audio:
        items.append(
            ConversationItem(
                type="audio",
                value=torch.randn(2, 32, 4, generator=g),
                role="assistant",
                meta={AUDIO_LATENT_KEY: True, HAS_AUDIO_KEY: True},
            )
        )
    if with_refs:
        items.append(
            ConversationItem(
                type="image",
                value=torch.randn(1, 24, 1, 4, 4, generator=g),
                role="user",
                meta={VIDEO_LATENT_KEY: True, COND_KIND_KEY: "ref_image", REF_INDEX_KEY: 0},
            )
        )
        items.append(
            ConversationItem(
                type="audio",
                value=torch.randn(2, 32, 2, generator=g),
                role="user",
                meta={AUDIO_LATENT_KEY: True, COND_KIND_KEY: "ref_audio", REF_INDEX_KEY: 1},
            )
        )
    elif with_keyframes:
        for pos, kf_idx in enumerate((0, -1)):
            items.append(
                ConversationItem(
                    type="image",
                    value=torch.randn(1, 24, 1, 4, 4, generator=g),
                    role="user",
                    meta={
                        VIDEO_LATENT_KEY: True,
                        COND_KIND_KEY: "keyframe",
                        KEYFRAME_INDICES_KEY: kf_idx,
                        REF_INDEX_KEY: pos,
                    },
                )
            )
    return items


def _make_image_encoded_sample(*, seed: int = 0, with_ref: bool = False, text_len: int = 5) -> list[ConversationItem]:
    g = torch.Generator().manual_seed(seed)
    items = [
        ConversationItem(
            type="text",
            value=torch.randn(text_len, 32, generator=g),
            role="user",
            meta={TEXT_ENCODED_KEY: True, TEXT_TOKEN_TAGS_KEY: torch.ones(text_len, dtype=torch.long)},
        ),
        ConversationItem(
            type="image",
            value=torch.randn(1, 24, 4, 4, generator=g),
            role="assistant",
            meta={IMAGE_LATENT_KEY: True},
        ),
    ]
    if with_ref:
        items.append(
            ConversationItem(
                type="image",
                value=torch.randn(1, 24, 4, 4, generator=g),
                role="user",
                meta={IMAGE_LATENT_KEY: True},
            )
        )
    return items


def test_registries_and_preprocessors():
    for name in (
        "minimax_h3_text_encoder",
        "minimax_h3_video_vae",
        "minimax_h3_audio_vae",
        "minimax_h3_image_vae",
        "minimax_h3_dit",
    ):
        assert name in OMNI_CONFIG_REGISTRY.valid_keys()
        assert name in OMNI_MODEL_REGISTRY.valid_keys()
    for name in ("minimax_h3_text_encoder", "minimax_h3_video_vae", "minimax_h3_audio_vae", "minimax_h3_image_vae"):
        assert name in OMNI_PROCESSOR_REGISTRY.valid_keys()
    assert "minimax_h3_av" in SEED_OMNI_PREPROCESSOR_REGISTRY.valid_keys()
    assert "minimax_h3_image" in SEED_OMNI_PREPROCESSOR_REGISTRY.valid_keys()

    av_fn = SEED_OMNI_PREPROCESSOR_REGISTRY["minimax_h3_av"]
    turns, media = av_fn({"prompt": "a cat", "video": "clip.mp4", "input_audio": "clip.mp4"}, {})
    assert turns[0][0] == "user" and turns[1][0] == "assistant"
    assert media["video"] == ["clip.mp4"] and media["audio"] == ["clip.mp4"]

    img_fn = SEED_OMNI_PREPROCESSOR_REGISTRY["minimax_h3_image"]
    turns_img, media_img = img_fn({"prompt": "a teapot", "image": "target.png", "reference_images": ["ref.png"]}, {})
    assert turns_img[0][0] == "user" and turns_img[1][0] == "assistant"
    assert media_img["image"] == ["ref.png", "target.png"]


def _run_node(module: torch.nn.Module, method: str, **batch):
    inputs = module.pre_forward(method=method, **batch) if hasattr(module, "pre_forward") else batch
    outputs = module(**inputs) if method == "forward" else getattr(module, method)(**inputs)
    return module.post_forward(method=method, **outputs) if hasattr(module, "post_forward") else outputs


def test_av_training_variants_and_cfg_loss():
    torch.manual_seed(0)
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True, training_cfg_scale=1.0))

    # FL2VA
    out = _run_node(dit, "forward", conversation_list=[_make_av_encoded_sample(seed=1, with_keyframes=True)])
    assert set(out["_loss"].keys()) == {"mse_video", "mse_audio"}
    assert int(out["_loss_tokens"]["mse_video"].item()) == 1
    (out["_loss"]["mse_video"] + out["_loss"]["mse_audio"]).backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dit.parameters() if p.requires_grad)

    # T2VA (no keyframes) + silent no-audio sample -> mse_audio == 0
    dit.zero_grad()
    out_silent = _run_node(
        dit, "forward", conversation_list=[_make_av_encoded_sample(seed=2, with_keyframes=False, with_audio=False)]
    )
    assert out_silent["_loss"]["mse_audio"].item() == 0.0
    assert out_silent["_loss"]["mse_video"].item() > 0.0

    # Ref2VA (ref image + ref audio)
    dit.zero_grad()
    out_ref = _run_node(
        dit, "forward", conversation_list=[_make_av_encoded_sample(seed=3, with_keyframes=False, with_refs=True)]
    )
    assert torch.isfinite(out_ref["_loss"]["mse_video"]) and torch.isfinite(out_ref["_loss"]["mse_audio"])

    # CFG-calibrated FM (training_cfg_scale > 1)
    dit_cfg = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True, training_cfg_scale=3.0))
    out_cfg = _run_node(dit_cfg, "forward", conversation_list=[_make_av_encoded_sample(seed=4, with_negative=True)])
    assert torch.isfinite(out_cfg["_loss"]["mse_video"]) and torch.isfinite(out_cfg["_loss"]["mse_audio"])
    (out_cfg["_loss"]["mse_video"] + out_cfg["_loss"]["mse_audio"]).backward()


def test_image_training_t2i_i2i_and_frozen_output_heads():
    torch.manual_seed(0)
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=False, num_pdd_heads=4, freeze_image_output_heads=True))
    dit.freeze_model()
    assert all(not p.requires_grad for p in dit.dit.final_layer.pdd_out.parameters())
    assert all(not p.requires_grad for p in dit.dit.final_layer.video_out.parameters())
    assert any(p.requires_grad for p in dit.dit.blocks.parameters())

    out_t2i = _run_node(dit, "forward", conversation_list=[_make_image_encoded_sample(seed=1, with_ref=False)])
    assert set(out_t2i["_loss"].keys()) == {"mse_image"}
    out_t2i["_loss"]["mse_image"].backward()

    dit.zero_grad()
    out_i2i = _run_node(dit, "forward", conversation_list=[_make_image_encoded_sample(seed=2, with_ref=True)])
    out_i2i["_loss"]["mse_image"].backward()
    assert all(p.grad is None for p in dit.dit.final_layer.pdd_out.parameters())


def test_packed_batch_isolation_av_and_image():
    # AV: packed M=2 vs sequential M=1 with identical RNG state
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True))
    dit.eval()
    s1 = _make_av_encoded_sample(seed=10, text_len=5)
    s2 = _make_av_encoded_sample(seed=11, text_len=7)
    init_rng = dit.rng_state_dict()

    with torch.no_grad():
        out_packed = _run_node(dit, "forward", conversation_list=[s1, s2])
        dit.load_rng_state_dict(init_rng)
        o1 = _run_node(dit, "forward", conversation_list=[s1])
        o2 = _run_node(dit, "forward", conversation_list=[s2])

    expected_v = 0.5 * (o1["_loss"]["mse_video"] + o2["_loss"]["mse_video"])
    expected_a = 0.5 * (o1["_loss"]["mse_audio"] + o2["_loss"]["mse_audio"])
    torch.testing.assert_close(out_packed["_loss"]["mse_video"], expected_v, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_packed["_loss"]["mse_audio"], expected_a, atol=1e-4, rtol=1e-4)

    # Image: packed M=2 vs sequential M=1
    dit_img = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=False, num_pdd_heads=4))
    dit_img.eval()
    i1 = _make_image_encoded_sample(seed=20, with_ref=False, text_len=4)
    i2 = _make_image_encoded_sample(seed=21, with_ref=True, text_len=6)
    init_img_rng = dit_img.rng_state_dict()
    with torch.no_grad():
        out_p = _run_node(dit_img, "forward", conversation_list=[i1, i2])
        dit_img.load_rng_state_dict(init_img_rng)
        r1 = _run_node(dit_img, "forward", conversation_list=[i1])
        r2 = _run_node(dit_img, "forward", conversation_list=[i2])
    expected_img = 0.5 * (r1["_loss"]["mse_image"] + r2["_loss"]["mse_image"])
    torch.testing.assert_close(out_p["_loss"]["mse_image"], expected_img, atol=1e-4, rtol=1e-4)


def test_zero_supervision_and_token_mean_accounting():
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True))
    dummy = [ConversationItem(type="text", value="pad", role="user", is_dummy=True)]
    out = _run_node(dit, "forward", conversation_list=[dummy])
    assert out["_loss"]["mse_video"].item() == 0.0
    assert out["_loss"]["mse_audio"].item() == 0.0
    assert out["_loss_tokens"]["mse_video"].item() == 0
    (out["_loss"]["mse_video"] + out["_loss"]["mse_audio"]).backward()

    # count_loss_tokens + scale_omni_micro_batch_loss across 2 uneven microbatches,
    # including raw (pre-forward online_training) samples and silent AV samples.
    mb1 = {"conversation_list": [_make_av_encoded_sample(seed=1)]}
    mb2 = {
        "conversation_list": [
            _make_av_encoded_sample(seed=2),
            _make_av_encoded_sample(seed=3, with_audio=False),
        ]
    }
    window = dit.count_loss_tokens(method="forward", micro_batches=[mb1, mb2])
    assert window["mse_video"].item() == 3 and window["mse_audio"].item() == 2

    # Online training: count_loss_tokens runs BEFORE encoders attach TEXT_ENCODED_KEY / *_LATENT_KEY.
    raw_av_mb = {
        "conversation_list": [
            [
                ConversationItem(type="text", value="raw prompt", role="user"),
                ConversationItem(type="video", value=torch.zeros(5, 3, 16, 16, dtype=torch.uint8), role="assistant"),
            ]
        ]
    }
    raw_win = dit.count_loss_tokens(method="forward", micro_batches=[raw_av_mb])
    assert raw_win["mse_video"].item() == 1 and raw_win["mse_audio"].item() == 0

    # Packed mixed audio + silent AV micro-batch reports audio_count=1 (not diluted by silent sample).
    out_mixed = _run_node(dit, "forward", **mb2)
    assert out_mixed["_loss_tokens"]["mse_video"].item() == 2
    assert out_mixed["_loss_tokens"]["mse_audio"].item() == 1

    out1 = _run_node(dit, "forward", **mb1)
    scaled, _ = scale_omni_micro_batch_loss(
        out1["_loss"]["mse_video"] + out1["_loss"]["mse_audio"],
        out1["_loss"],
        out1["_loss_tokens"],
        loss_reduction="token_mean",
        num_micro_steps=2,
        window_loss_tokens=window,
    )
    expected = out1["_loss"]["mse_video"] / 3.0 + out1["_loss"]["mse_audio"] / 2.0
    torch.testing.assert_close(scaled, expected)

    # Packed image training with num_pdd_heads == 0 must keep pdd_step_index=None (not [(None, L1), ...]).
    dit_img_no_pdd = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=False, num_pdd_heads=0))
    out_img_packed = _run_node(
        dit_img_no_pdd,
        "forward",
        conversation_list=[_make_image_encoded_sample(seed=40), _make_image_encoded_sample(seed=41)],
    )
    assert torch.isfinite(out_img_packed["_loss"]["mse_image"])


def test_module_rng_state_bit_for_bit_resume():
    """Saving and restoring rng_state_dict must replay identical timestep/noise draws and grads."""
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True))
    s1 = _make_av_encoded_sample(seed=30)
    s2 = _make_av_encoded_sample(seed=31)

    # Step 1 advances generator
    _ = _run_node(dit, "forward", conversation_list=[s1])
    saved_rng = {k: v.clone() for k, v in dit.rng_state_dict().items()}

    # Step 2 (original run)
    dit.zero_grad()
    out_a = _run_node(dit, "forward", conversation_list=[s2])
    (out_a["_loss"]["mse_video"] + out_a["_loss"]["mse_audio"]).backward()
    grads_a = {k: p.grad.clone() for k, p in dit.named_parameters() if p.grad is not None}

    # Advance generator further, then restore saved state and replay Step 2
    _ = _run_node(dit, "forward", conversation_list=[s1])
    dit.load_rng_state_dict(saved_rng)
    dit.zero_grad()
    out_b = _run_node(dit, "forward", conversation_list=[s2])
    (out_b["_loss"]["mse_video"] + out_b["_loss"]["mse_audio"]).backward()
    grads_b = {k: p.grad.clone() for k, p in dit.named_parameters() if p.grad is not None}

    assert torch.equal(out_a["_loss"]["mse_video"], out_b["_loss"]["mse_video"])
    assert torch.equal(out_a["_loss"]["mse_audio"], out_b["_loss"]["mse_audio"])
    for k in grads_a:
        assert torch.equal(grads_a[k], grads_b[k]), f"Grad mismatch on {k} after RNG restore"


def test_compute_endpoint_delegation_and_wrapped_dispatch():
    """Every graph endpoint must route through self.forward (and outer wrapper.forward when DDP/FSDP wrapped)."""
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True))
    forward_calls = 0
    orig_forward = dit.forward

    def spy_forward(*args, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        return orig_forward(*args, **kwargs)

    dit.forward = spy_forward  # type: ignore[method-assign]
    _run_node(dit, "forward", conversation_list=[_make_av_encoded_sample(seed=40)])
    assert forward_calls == 1

    # Wrapped module (simulating DDP/FSDP)
    dit2 = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True))

    class FakeWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.module = inner
            self.outer_calls = 0

        def forward(self, *args, **kwargs):
            self.outer_calls += 1
            return self.module(*args, **kwargs)

    wrapped = FakeWrapper(dit2)
    pre = dit2.forward_pre(conversation_list=[_make_av_encoded_sample(seed=41)])
    res = wrapped(**pre)
    dit2.forward_post(**res)
    assert wrapped.outer_calls == 1

    # Text encoder encode & encode_prompt delegate through self.forward
    te_cfg = MiniMaxH3TextEncoderConfig(num_retained_layers=1, qwen_config=_tiny_qwen_config())
    te_cfg.ops_config.attn_implementation = "eager"
    te = MiniMaxH3TextEncoderModule(te_cfg)
    te_calls = 0
    orig_te_fwd = te.forward

    def spy_te_fwd(*args, **kwargs):
        nonlocal te_calls
        te_calls += 1
        return orig_te_fwd(*args, **kwargs)

    te.forward = spy_te_fwd  # type: ignore[method-assign]
    payload = {
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "text_token_tags": torch.ones(4, dtype=torch.long),
    }
    sample = [ConversationItem(type="text", value=payload, role="user")]
    _run_node(te, "encode", conversation_list=[sample])
    assert te_calls == 1
    sample_inf = [ConversationItem(type="text", value=payload, role="user")]
    te.encode_prompt(conversation_list=[sample_inf], generation_kwargs={"cfg_scale": 1.0})
    assert te_calls == 2


def test_generation_graph_fsm_av_and_image():
    # AV T2VA + CFG GenerationGraph FSM
    dit_av = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True))
    dit_av.eval()
    fsm_av = GenerationGraph(yaml.safe_load((CONFIG_ROOT / "av" / "graphs" / "infer_t2va.yaml").read_text()))
    fsm_av.reset()

    te_mock = MagicMock()
    te_mock.encode_prompt.return_value = {
        "prompt_embeds": torch.randn(5, 32),
        "text_token_tags": torch.ones(5, dtype=torch.long),
        "negative_prompt_embeds": torch.randn(3, 32),
        "negative_text_token_tags": torch.ones(3, dtype=torch.long),
    }
    vv_mock = MagicMock()
    vv_mock.decode_generated.side_effect = lambda generated_video_latent, video_fps=24.0, **kw: {
        "decoded_video_frames": torch.zeros(5, 3, 64, 64, dtype=torch.uint8),
        "decoded_video_meta": {VIDEO_METADATA_KEY: MagicMock(fps=video_fps)},
        "video_fps": video_fps,
    }
    av_mock = MagicMock()
    av_mock.decode_generated.side_effect = (
        lambda generated_audio_latent, decoded_video_frames=None, decoded_video_meta=None, **kw: {
            "generated": {
                "type": "video",
                "value": VideoInputs(video=decoded_video_frames, audio=torch.zeros(2, 1600)),
                "meta": {
                    **(decoded_video_meta or {}),
                    AUDIO_METADATA_KEY: AudioMetadata(sampling_rate=32000, num_samples=1600),
                },
            }
        }
    )
    modules = {
        "minimax_h3_text_encoder": te_mock,
        "minimax_h3_video_vae": vv_mock,
        "minimax_h3_audio_vae": av_mock,
        "minimax_h3_dit": dit_av,
    }
    ctx: dict = {
        "conversation_list": [[ConversationItem(type="text", value="waves", role="user")]],
        "generation_kwargs": {
            "num_inference_steps": 2,
            "height": 64,
            "width": 64,
            "num_frames": 5,
            "cfg_scale": 2.0,
            "seed": 7,
        },
    }
    denoise_iters = 0
    while not fsm_av.is_done():
        for node in fsm_av.iter_nodes(ctx):
            if node.module == "minimax_h3_dit":
                denoise_iters += 1
            out = getattr(modules[node.module], node.method)(**ctx)
            ctx.update(out)
        fsm_av.maybe_transition(ctx)
    assert denoise_iters == 2
    assert ctx["generated"]["type"] == "video"
    assert isinstance(ctx["generated"]["value"], VideoInputs)
    assert ctx["generated"]["value"].audio.shape == (2, 1600)

    # Image T2I 4-step PDD GenerationGraph FSM (using real tiny Image VAE!)
    dit_img = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=False, num_pdd_heads=4))
    dit_img.eval()
    img_vae = MiniMaxH3ImageVaeModule(
        MiniMaxH3ImageVaeConfig(height=64, width=64, vae_config=_tiny_image_vae_config())
    )
    img_vae.eval()
    fsm_img = GenerationGraph(yaml.safe_load((CONFIG_ROOT / "image" / "graphs" / "infer_t2i.yaml").read_text()))
    fsm_img.reset()
    ctx_i: dict = {
        "conversation_list": [[ConversationItem(type="text", value="teapot", role="user")]],
        "generation_kwargs": {"height": 64, "width": 64, "min_generation_area": 64 * 64, "seed": 3},
    }
    img_modules = {
        "minimax_h3_text_encoder": te_mock,
        "minimax_h3_image_vae": img_vae,
        "minimax_h3_dit": dit_img,
    }
    pdd_iters = 0
    while not fsm_img.is_done():
        for node in fsm_img.iter_nodes(ctx_i):
            if node.module == "minimax_h3_dit":
                pdd_iters += 1
            out = getattr(img_modules[node.module], node.method)(**ctx_i)
            ctx_i.update(out)
        fsm_img.maybe_transition(ctx_i)
    assert pdd_iters == 4
    assert ctx_i["generated"]["type"] == "image"
    assert isinstance(ctx_i["generated"]["value"], Image.Image)
    assert ctx_i["generated"]["value"].size == (64, 64)


def test_all_yaml_graphs_parse_cleanly():
    train_graphs = [
        CONFIG_ROOT / "av" / "graphs" / "train_online.yaml",
        CONFIG_ROOT / "av" / "graphs" / "train_offline_embedding.yaml",
        CONFIG_ROOT / "av" / "graphs" / "train_offline_training.yaml",
        CONFIG_ROOT / "image" / "graphs" / "train_online.yaml",
        CONFIG_ROOT / "image" / "graphs" / "train_offline_embedding.yaml",
        CONFIG_ROOT / "image" / "graphs" / "train_offline_training.yaml",
    ]
    for path in train_graphs:
        g = TrainingGraph(yaml.safe_load(path.read_text()))
        assert list(g.iter_nodes()), f"Empty training graph: {path}"

    infer_graphs = [
        CONFIG_ROOT / "av" / "graphs" / "infer_t2va.yaml",
        CONFIG_ROOT / "av" / "graphs" / "infer_fl2va.yaml",
        CONFIG_ROOT / "av" / "graphs" / "infer_ref2va.yaml",
        CONFIG_ROOT / "image" / "graphs" / "infer_t2i.yaml",
        CONFIG_ROOT / "image" / "graphs" / "infer_i2i.yaml",
    ]
    for path in infer_graphs:
        g = GenerationGraph(yaml.safe_load(path.read_text()))
        assert not g.is_done()


def test_all_launch_yamls_and_lora_targets():
    import re

    config_classes = {
        "minimax_h3_text_encoder": MiniMaxH3TextEncoderConfig,
        "minimax_h3_video_vae": MiniMaxH3VideoVaeConfig,
        "minimax_h3_audio_vae": MiniMaxH3AudioVaeConfig,
        "minimax_h3_image_vae": MiniMaxH3ImageVaeConfig,
        "minimax_h3_dit": MiniMaxH3DiTConfig,
    }
    repo_root = CONFIG_ROOT.parents[2]
    launch_yamls = [
        CONFIG_ROOT / "av" / "fl2va" / "offline_embedding" / "base.yaml",
        CONFIG_ROOT / "av" / "fl2va" / "offline_training" / "base.yaml",
        CONFIG_ROOT / "av" / "fl2va" / "online" / "base.yaml",
        CONFIG_ROOT / "av" / "fl2va" / "infer" / "base.yaml",
        CONFIG_ROOT / "av" / "ref2va" / "offline_embedding" / "base.yaml",
        CONFIG_ROOT / "av" / "ref2va" / "cfg_lora_offline" / "base.yaml",
        CONFIG_ROOT / "av" / "ref2va" / "infer" / "base.yaml",
        CONFIG_ROOT / "av" / "t2va" / "infer" / "base.yaml",
        CONFIG_ROOT / "image" / "t2i" / "offline_embedding" / "base.yaml",
        CONFIG_ROOT / "image" / "t2i" / "offline_training" / "base.yaml",
        CONFIG_ROOT / "image" / "t2i" / "online" / "base.yaml",
        CONFIG_ROOT / "image" / "t2i" / "infer" / "base.yaml",
        CONFIG_ROOT / "image" / "i2i" / "offline_embedding" / "base.yaml",
        CONFIG_ROOT / "image" / "i2i" / "offline_training" / "base.yaml",
        CONFIG_ROOT / "image" / "i2i" / "online" / "base.yaml",
        CONFIG_ROOT / "image" / "i2i" / "infer" / "base.yaml",
    ]
    for path in launch_yamls:
        doc = yaml.safe_load(path.read_text())
        # Ensure all configured paths are relative (no hardcoded absolute paths).
        for field_val in (
            doc["model"].get("model_path"),
            doc.get("data", {}).get("train_path"),
            (doc.get("data", {}).get("mm_configs") or {}).get("data_dir"),
            doc.get("train", {}).get("offline_cache_dir"),
            (doc.get("train", {}).get("checkpoint") or {}).get("output_dir"),
            doc.get("infer", {}).get("output_dir"),
        ):
            if isinstance(field_val, str):
                assert not field_val.startswith("/"), f"Absolute path {field_val!r} found in {path}"

        model_cfg = doc["model"]["model_config"]
        modules_path = repo_root / model_cfg["modules"]
        assert modules_path.is_file(), f"Missing modules YAML {modules_path} referenced by {path}"
        modules_doc = yaml.safe_load(modules_path.read_text())
        assert modules_doc
        for mod_name, mod_spec in modules_doc.items():
            assert mod_name in config_classes, f"Unknown module {mod_name} in {modules_path}"
            cfg_cls = config_classes[mod_name]
            cfg_kwargs = {k: v for k, v in (mod_spec.get("model_config") or {}).items() if k != "freeze"}
            cfg_cls(**cfg_kwargs)
        if "train_graph" in model_cfg:
            assert (repo_root / model_cfg["train_graph"]).is_file(), f"Missing train_graph in {path}"
        if "infer_graph" in model_cfg:
            ig = model_cfg["infer_graph"]
            ig_paths = ig.values() if isinstance(ig, dict) else [ig]
            for rel in ig_paths:
                assert (repo_root / rel).is_file(), f"Missing infer_graph {rel} in {path}"

    # Verify Ref2VA CFG+LoRA regex matches MiniMaxH3DiTModule main blocks only (not refiner).
    ref2va_cfg = yaml.safe_load((CONFIG_ROOT / "av" / "ref2va" / "cfg_lora_offline" / "base.yaml").read_text())
    lora_pattern = re.compile(ref2va_cfg["model"]["lora_config"]["lora_modules"])
    dit = MiniMaxH3DiTModule(_tiny_dit_config(audio_enabled=True, num_pdd_heads=0))
    matched = [
        name
        for name, mod in dit.named_modules()
        if isinstance(mod, torch.nn.Linear) and lora_pattern.search(name) is not None
    ]
    assert len(matched) == 4 * len(dit.dit.blocks)
    assert all(name.startswith("dit.blocks.") for name in matched)
    assert not any("txt_in" in name for name in matched)


def test_stereo_audio_save_and_load_roundtrip(tmp_path: Path):
    sr = 32000
    t = np.linspace(0, 0.1, sr // 10, dtype=np.float32)
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.cos(2 * np.pi * 880 * t)], axis=0)
    wav_path = tmp_path / "stereo.wav"
    save_audio(
        str(wav_path),
        torch.from_numpy(stereo),
        meta={AUDIO_METADATA_KEY: AudioMetadata(sampling_rate=sr, num_samples=stereo.shape[1], num_channels=2)},
    )
    loaded_stereo, loaded_sr = load_audio(str(wav_path), audio_sampling_rate=sr, audio_mono=False)
    assert loaded_stereo.ndim == 2 and loaded_stereo.shape[0] == 2
    assert loaded_sr == sr
    loaded_mono, _ = load_audio(str(wav_path), audio_sampling_rate=sr, audio_mono=True)
    assert loaded_mono.ndim == 1


def test_review_edge_cases():
    import pytest

    from veomni.models.seed_omni.modules.minimax_h3.audio_vae.modeling import MiniMaxH3AudioVaeModule
    from veomni.models.seed_omni.modules.minimax_h3.text_encoder.processing import MiniMaxH3TextEncoderPreprocessor
    from veomni.models.seed_omni.modules.minimax_h3.video_vae.modeling import MiniMaxH3VideoVaeModule
    from veomni.models.seed_omni.modules.minimax_h3.video_vae.processing import MiniMaxH3VideoVaePreprocessor

    # 1. Frozen VAEs keep _no_split_modules empty so FSDP2 does not shard child non-forward calls,
    #    and text encoder excludes Qwen3VLVisionBlock to avoid heterogeneous-batch FSDP2 skew.
    assert MiniMaxH3VideoVaeModule._no_split_modules == []
    assert MiniMaxH3AudioVaeModule._no_split_modules == []
    assert MiniMaxH3ImageVaeModule._no_split_modules == []
    assert "Qwen3VLVisionBlock" not in MiniMaxH3TextEncoderModule._no_split_modules

    # 2. MiniMaxH3DiTConfig validates defaulted pdd_sigmas against num_pdd_heads != 6.
    with pytest.raises(ValueError, match="PDD heads"):
        MiniMaxH3DiTConfig(audio_enabled=False, num_pdd_heads=4, pdd_sigmas=None)

    # 3. Ref2VA inference: user images without COND_KIND_KEY stay ref_image (not cropped as keyframes).
    vv_pre = MiniMaxH3VideoVaePreprocessor(MiniMaxH3VideoVaeConfig(height=64, width=64, use_keyframe_condition=False))
    raw_ref = torch.randint(0, 255, (3, 48, 80), dtype=torch.uint8)
    conv = [[ConversationItem(type="image", value=raw_ref, role="user")]]
    vv_pre({"conversation_list": conv}, inference=True)
    assert tuple(conv[0][0].value.shape[-2:]) == (48, 80)

    # 4. Text encoder preprocessor: explicit FL2VA keyframes resized to (height, width);
    #    silent ref_video_audio defaults ref_audio_t=0 without KeyError.
    te_pre = MiniMaxH3TextEncoderPreprocessor(
        MiniMaxH3TextEncoderConfig(task_mode="fl2va", height=64, width=96, use_keyframe_condition=True)
    )
    kfs = te_pre._collect_fl2va_keyframes(
        [ConversationItem(type="image", value=torch.randint(0, 255, (3, 128, 128), dtype=torch.uint8), role="user")],
        inference=True,
    )
    assert kfs is not None and kfs[0].size == (96, 64)

    te_ref = MiniMaxH3TextEncoderPreprocessor(
        MiniMaxH3TextEncoderConfig(task_mode="ref2va", min_frames=5, max_frames=5, height=32, width=32)
    )
    blocks = te_ref._collect_ref_blocks(
        [
            ConversationItem(
                type="video",
                value=torch.randint(0, 255, (5, 3, 32, 32), dtype=torch.uint8),
                role="user",
                meta={COND_KIND_KEY: "ref_video_audio", REF_INDEX_KEY: 0},
            )
        ]
    )
    assert len(blocks) == 1 and blocks[0]["ref_audio_t"] == 0
