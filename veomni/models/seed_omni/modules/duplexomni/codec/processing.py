"""CPU preprocessor for DuplexOmniCodec — skips resampling when precomputed codes exist."""

from __future__ import annotations

from typing import List

from ......data.seed_omni.utils.duplex_time_slice import DUPLEX_PRECOMPUTED_CODEC_KEY
from ....utils.conversation import ConversationItem
from ...qwen3omni.codec.processing import Qwen3OmniCodecPreprocessor


class DuplexOmniCodecPreprocessor(Qwen3OmniCodecPreprocessor):
    """Resamples raw assistant waveforms to 24 kHz only when precomputed codes are absent."""

    def preprocess(self, conversation_list: List[ConversationItem]) -> List[ConversationItem]:
        has_precomputed = any(DUPLEX_PRECOMPUTED_CODEC_KEY in item.meta for item in conversation_list)
        if has_precomputed:
            return conversation_list
        return super().preprocess(conversation_list)


__all__ = ["DuplexOmniCodecPreprocessor"]
