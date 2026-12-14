"""Configuration for the unified MiniMax-H3 DiT SeedOmni module (AV + Image)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from ...module_configuration_base import OmniModuleConfig


DEFAULT_SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)


def validate_pdd_sigmas(sigmas: Any, num_pdd_heads: int | None = None) -> tuple[float, ...]:
    """Validate the PDD sigma schedule, including the extra terminal 0.0 sigma."""
    sigmas = tuple(sigmas)
    if num_pdd_heads is not None and len(sigmas) - 1 != num_pdd_heads:
        raise ValueError(
            f"Sigma schedule has {len(sigmas) - 1} transitions but the checkpoint has {num_pdd_heads} PDD heads."
        )
    if (
        len(sigmas) < 2
        or sigmas[0] != 1.0
        or sigmas[-1] != 0.0
        or not all(end < start for start, end in zip(sigmas, sigmas[1:]))
    ):
        raise ValueError("PDD sigmas must strictly decrease from 1 to 0.")
    return sigmas


def load_pdd_release(model_dir: str | Path, *, require_sigmas: bool = False):
    """Read fused PDD heads and their sigma schedule from a MiniMax-H3-Image release tree."""
    model_dir = Path(model_dir)
    state = load_file(model_dir / "pdd_fused_heads.safetensors", device="cpu")
    if state.keys() != {"video_out.weight", "video_out.bias"}:
        raise ValueError("Expected only video_out.weight and video_out.bias in pdd_fused_heads.safetensors.")
    weight, bias = state["video_out.weight"], state["video_out.bias"]
    if weight.ndim != 3 or bias.shape != weight.shape[:2]:
        raise ValueError("PDD video_out.weight and video_out.bias must have matching head and output dimensions.")
    pdd_config_path = model_dir / "pdd_config.json"
    sigmas: Any = DEFAULT_SIGMAS
    if require_sigmas or pdd_config_path.is_file():
        pdd_config = json.loads(pdd_config_path.read_text(encoding="utf-8"))
        if require_sigmas and "sigmas" not in pdd_config:
            raise ValueError(f"{pdd_config_path} must define 'sigmas' to prepare a training checkpoint.")
        sigmas = pdd_config.get("sigmas", DEFAULT_SIGMAS)
    return state, validate_pdd_sigmas(sigmas, weight.shape[0])


class MiniMaxH3DiTConfig(OmniModuleConfig):
    """Unified configuration for MiniMax-H3 AV and MiniMax-H3-Image DiT."""

    model_type = "minimax_h3_dit"

    def __init__(
        self,
        # Core MiniMaxH3DiT architecture
        num_layers: int = 50,
        token_refiner_num_layers: int = 2,
        hidden_size: int = 4096,
        num_attention_heads: int = 32,
        attention_head_dim: int = 128,
        ffn_hidden_size: int = 12288,
        latents_dim: int = 24,
        audio_latents_dim: int = 32,
        patch_size: list[int] | tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        timestep_input_dim: int = 256,
        time_embed_hidden_size: int = 1024,
        time_embed_dim: int = 4096,
        adaln_out_features: int = 24576,
        final_adaln_out_features: int = 8192,
        rope_inv_freq_len: int = 16,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        audio_enabled: bool = True,
        num_pdd_heads: int = 0,
        # AV FlowMatch & CFG-calibrated FM training settings
        num_train_timesteps: int = 1000,
        sigma_shift_video: float = 12.0,
        sigma_shift_audio: float = 3.0,
        imgvid_cond_noise_aug: float = 0.999,
        audio_cond_noise_aug: float = 1.0,
        use_keyframe_condition: bool = True,
        keyframe_indices: list[int] | None = None,
        training_cfg_scale: float = 1.0,
        training_cfg_schedule: str = "constant",
        training_cfg_curvature_power: float = 2.0,
        video_loss_weight: float = 1.0,
        audio_loss_weight: float = 1.0,
        # Image PDD SFT & inference settings
        pdd_sigmas: list[float] | tuple[float, ...] | None = None,
        image_training_shift: float = 2.22,
        image_reference_noise_aug: float = 0.999,
        freeze_image_output_heads: bool = True,
        min_generation_area: int = 2048 * 2048,
        vae_spatial_compression_ratio: int = 16,
        fps: float = 24.0,
        # Per-rank sampling RNG seed (saved/restored via rng_state_dict)
        seed: int = 42,
        freeze: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_layers = int(num_layers)
        self.token_refiner_num_layers = int(token_refiner_num_layers)
        self.hidden_size = int(hidden_size)
        self.num_attention_heads = int(num_attention_heads)
        self.attention_head_dim = int(attention_head_dim)
        self.ffn_hidden_size = int(ffn_hidden_size)
        self.latents_dim = int(latents_dim)
        self.audio_latents_dim = int(audio_latents_dim)
        self.patch_size = list(patch_size)
        self.text_dim = int(text_dim)
        self.timestep_input_dim = int(timestep_input_dim)
        self.time_embed_hidden_size = int(time_embed_hidden_size)
        self.time_embed_dim = int(time_embed_dim)
        self.adaln_out_features = int(adaln_out_features)
        self.final_adaln_out_features = int(final_adaln_out_features)
        self.rope_inv_freq_len = int(rope_inv_freq_len)
        self.norm_eps = float(norm_eps)
        self.qk_norm_eps = float(qk_norm_eps)
        self.final_norm_eps = float(final_norm_eps)
        self.audio_enabled = bool(audio_enabled)
        self.num_pdd_heads = int(num_pdd_heads)

        if self.audio_enabled and self.num_pdd_heads > 0:
            raise ValueError("MiniMax-H3 audio/video mode does not support PDD heads (set num_pdd_heads=0).")

        self.num_train_timesteps = int(num_train_timesteps)
        self.sigma_shift_video = float(sigma_shift_video)
        self.sigma_shift_audio = float(sigma_shift_audio)
        self.imgvid_cond_noise_aug = float(imgvid_cond_noise_aug)
        self.audio_cond_noise_aug = float(audio_cond_noise_aug)
        self.use_keyframe_condition = bool(use_keyframe_condition)
        self.keyframe_indices = [0, -1] if keyframe_indices is None else [int(i) for i in keyframe_indices]
        self.training_cfg_scale = float(training_cfg_scale)
        self.training_cfg_schedule = str(training_cfg_schedule)
        self.training_cfg_curvature_power = float(training_cfg_curvature_power)
        self.video_loss_weight = float(video_loss_weight)
        self.audio_loss_weight = float(audio_loss_weight)

        raw_sigmas = DEFAULT_SIGMAS if pdd_sigmas is None else pdd_sigmas
        validated = validate_pdd_sigmas(
            raw_sigmas,
            num_pdd_heads=self.num_pdd_heads if self.num_pdd_heads > 0 else None,
        )
        self.pdd_sigmas = list(validated)
        self.image_training_shift = float(image_training_shift)
        self.image_reference_noise_aug = float(image_reference_noise_aug)
        self.freeze_image_output_heads = bool(freeze_image_output_heads)
        self.min_generation_area = int(min_generation_area)
        self.vae_spatial_compression_ratio = int(vae_spatial_compression_ratio)
        self.fps = float(fps)
        self.seed = int(seed)
        self.freeze = bool(freeze)
