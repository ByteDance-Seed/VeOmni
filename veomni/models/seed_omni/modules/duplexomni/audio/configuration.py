"""Configuration for the DuplexOmni causal time-sliced audio encoder module."""

from ...qwen3omni.audio.configuration import Qwen3OmniAudioEncoderConfig


class DuplexOmniAudioEncoderConfig(Qwen3OmniAudioEncoderConfig):
    """DuplexOmni audio tower config (reuses Qwen3-Omni audio tower architecture).

    Each 480 ms user slice arrives as its own ``ConversationItem(type="audio", role="user")``
    so the tower encodes slices causally without cross-slice lookahead.
    """

    model_type = "duplexomni_audio"

    def __init__(self, slice_ms: int = 480, **kwargs):
        super().__init__(**kwargs)
        self.slice_ms = int(slice_ms)


__all__ = ["DuplexOmniAudioEncoderConfig"]
