"""CPU preprocessor for the DuplexOmni causal 480 ms audio encoder."""

from ...qwen3omni.audio.processing import Qwen3OmniAudioPreprocessor


class DuplexOmniAudioPreprocessor(Qwen3OmniAudioPreprocessor):
    """Extracts Whisper mel features independently per 480 ms user audio slice.

    Because every 480 ms slice is a separate ``ConversationItem``, mel extraction
    is strictly causal per slice with zero leakage from future slices.
    """


__all__ = ["DuplexOmniAudioPreprocessor"]
