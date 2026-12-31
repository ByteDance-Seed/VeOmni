"""Configuration for the MiniMax-H3 Qwen3-VL text encoder SeedOmni module."""

from __future__ import annotations

from typing import Any

from ...module_configuration_base import OmniModuleConfig


class MiniMaxH3TextEncoderConfig(OmniModuleConfig):
    model_type = "minimax_h3_text_encoder"

    def __init__(
        self,
        num_retained_layers: int = 64,
        task_mode: str = "fl2va",
        use_keyframe_condition: bool = True,
        keyframe_indices: list[int] | None = None,
        fps: float = 24.0,
        min_frames: int = 22,
        max_frames: int = 22,
        height: int = 192,
        width: int = 320,
        max_sequence_length: int = 4096,
        enable_unconditional: bool = False,
        negative_prompt: str = " ",
        drop_visual_in_negative: bool = False,
        qwen_config: dict[str, Any] | None = None,
        freeze: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if task_mode not in ("t2va", "fl2va", "ref2va", "t2i", "i2i"):
            raise ValueError(f"Unsupported minimax_h3_text_encoder task_mode: {task_mode!r}")
        self.num_retained_layers = int(num_retained_layers)
        self.task_mode = task_mode
        self.use_keyframe_condition = bool(use_keyframe_condition)
        self.keyframe_indices = [0, -1] if keyframe_indices is None else [int(i) for i in keyframe_indices]
        self.fps = float(fps)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.height = int(height)
        self.width = int(width)
        self.max_sequence_length = int(max_sequence_length)
        self.enable_unconditional = bool(enable_unconditional)
        self.negative_prompt = str(negative_prompt)
        self.drop_visual_in_negative = bool(drop_visual_in_negative)
        self.qwen_config = dict(qwen_config) if qwen_config is not None else None
        self.freeze = bool(freeze)
