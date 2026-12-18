"""Configuration for the MiniMax-H3-Image VAE SeedOmni module."""

from __future__ import annotations

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class MiniMaxH3ImageVaeConfig(OmniModuleConfig):
    model_type = "minimax_h3_image_vae"

    def __init__(
        self,
        height: int = 1024,
        width: int = 1024,
        ref_min_short_edge: int = 1024,
        ref_max_short_edge: int = 2048,
        spatial_compression_ratio: int = 16,
        patch_size: list[int] | tuple[int, int, int] = (1, 2, 2),
        latent_channels: int = 24,
        vae_config: dict[str, Any] | None = None,
        freeze: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.height = int(height)
        self.width = int(width)
        self.ref_min_short_edge = int(ref_min_short_edge)
        self.ref_max_short_edge = int(ref_max_short_edge)
        self.spatial_compression_ratio = int(spatial_compression_ratio)
        self.patch_size = list(patch_size)
        self.latent_channels = int(latent_channels)
        self.vae_config = dict(vae_config) if vae_config is not None else {}
        self.freeze = bool(freeze)
