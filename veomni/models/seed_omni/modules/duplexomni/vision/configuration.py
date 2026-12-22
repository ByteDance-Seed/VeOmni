"""Configuration for the DuplexOmni vision encoder module."""

from ...qwen3omni.vision.configuration import Qwen3OmniVisionEncoderConfig


class DuplexOmniVisionEncoderConfig(Qwen3OmniVisionEncoderConfig):
    """DuplexOmni vision tower config (reuses Qwen3-Omni ViT + DeepStack mergers)."""

    model_type = "duplexomni_vision"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


__all__ = ["DuplexOmniVisionEncoderConfig"]
