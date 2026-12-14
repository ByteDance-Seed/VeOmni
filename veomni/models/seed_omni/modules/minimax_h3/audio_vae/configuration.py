"""Configuration for the MiniMax-H3 Audio VAE SeedOmni module."""

from __future__ import annotations

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class MiniMaxH3AudioVaeConfig(OmniModuleConfig):
    model_type = "minimax_h3_audio_vae"

    def __init__(
        self,
        sample_rate: int = 32000,
        fps: float = 24.0,
        min_frames: int = 22,
        max_frames: int = 22,
        latent_channels: int = 32,
        output_channel: int = 2,
        audio_latent_rate: float = 40.0,
        vae_kwargs: dict[str, Any] | None = None,
        freeze: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.sample_rate = int(sample_rate)
        self.fps = float(fps)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.latent_channels = int(latent_channels)
        self.output_channel = int(output_channel)
        self.audio_latent_rate = float(audio_latent_rate)
        self.vae_kwargs = dict(vae_kwargs) if vae_kwargs is not None else None
        self.freeze = bool(freeze)
