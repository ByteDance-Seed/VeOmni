"""DuplexOmni audio tower — causal per-slice training + incremental tick inference."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ....utils.conversation import ConversationItem
from ...qwen3omni.audio.modeling import Qwen3OmniAudioEncoder, encode_qwen3omni_audio_items
from ..carrier import DUPLEX_ENCODED_FLAG
from .configuration import DuplexOmniAudioEncoderConfig
from .processing import DuplexOmniAudioPreprocessor


class DuplexOmniAudioEncoder(Qwen3OmniAudioEncoder):
    """DuplexOmni audio tower reusing Qwen3-Omni's Whisper-style audio encoder.

    * **Training**: inherits ``Qwen3OmniAudioEncoder``'s exact packed-slice forward
      (each 480 ms slice is encoded independently via per-slice ``feature_lens``,
      guaranteeing strict causal isolation between slices) and FSDP2/SP hooks.
    * **Tick-Driven Inference**: only encodes newly appended user audio slices
      that have not yet been marked with :data:`DUPLEX_ENCODED_FLAG`, leaving
      already-encoded history slices untouched across live-KV-cache ticks.
    """

    config_class = DuplexOmniAudioEncoderConfig
    preprocessor_class = DuplexOmniAudioPreprocessor

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        items = [
            p
            for p in conversation_list
            if p.type == "audio" and p.role == "user" and not p.meta.get(DUPLEX_ENCODED_FLAG)
        ]
        if items:
            encode_qwen3omni_audio_items(self, items)
            for item in items:
                item.meta[DUPLEX_ENCODED_FLAG] = True
        return {"conversation_list": conversation_list}


__all__ = ["DuplexOmniAudioEncoder"]
