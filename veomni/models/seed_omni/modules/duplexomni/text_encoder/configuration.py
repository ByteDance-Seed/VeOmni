"""Configuration for the DuplexOmni text encoder module."""

from ...qwen3omni.text_encoder.configuration import Qwen3OmniTextEncoderConfig


class DuplexOmniTextEncoderConfig(Qwen3OmniTextEncoderConfig):
    """DuplexOmni thinker text encoder config.

    Reuses Qwen3-Omni's untied ``embed_tokens`` + ``lm_head`` layout. Unlike
    turn-based Qwen3-Omni speech recipes, ``add_speech_system_prompt`` defaults
    to ``False`` because DuplexOmni carries its own full-duplex system prompt
    inside the dataset/session.
    """

    model_type = "duplexomni_text_encoder"

    def __init__(self, add_speech_system_prompt: bool = False, **kwargs):
        super().__init__(add_speech_system_prompt=add_speech_system_prompt, **kwargs)


__all__ = ["DuplexOmniTextEncoderConfig"]
