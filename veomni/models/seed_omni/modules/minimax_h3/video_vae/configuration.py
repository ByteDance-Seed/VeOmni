"""Configuration for the MiniMax-H3 Video VAE SeedOmni module."""

from __future__ import annotations

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class MiniMaxH3VideoVaeConfig(OmniModuleConfig):
    model_type = "minimax_h3_video_vae"

    def __init__(
        self,
        fps: float = 24.0,
        min_frames: int = 22,
        max_frames: int = 22,
        height: int = 192,
        width: int = 320,
        use_keyframe_condition: bool = True,
        keyframe_indices: list[int] | None = None,
        spatial_compression_ratio: int = 16,
        temporal_compression_ratio: int = 4,
        patch_size: list[int] | tuple[int, int, int] = (1, 2, 2),
        latent_channels: int = 24,
        tiled: bool = True,
        tile_size: int = 256,
        tile_overlap: int = 64,
        vae_kwargs: dict[str, Any] | None = None,
        freeze: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fps = float(fps)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.height = int(height)
        self.width = int(width)
        self.use_keyframe_condition = bool(use_keyframe_condition)
        self.keyframe_indices = [0, -1] if keyframe_indices is None else [int(i) for i in keyframe_indices]
        self.spatial_compression_ratio = int(spatial_compression_ratio)
        self.temporal_compression_ratio = int(temporal_compression_ratio)
        self.patch_size = list(patch_size)
        self.latent_channels = int(latent_channels)
        self.tiled = bool(tiled)
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.vae_kwargs = dict(vae_kwargs) if vae_kwargs is not None else None
        self.freeze = bool(freeze)
