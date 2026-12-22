"""Worker-side preprocessor for :class:`DuplexOmniTextEncoder`."""

from __future__ import annotations

from typing import Any

from ......data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
    DUPLEX_PRECOMPUTED_CODEC_KEY,
)
from .....auto import build_tokenizer
from ....utils.conversation import ConversationItem
from ...text_encoder.chat_template import TextEncoderChatTemplate
from ...text_encoder.processing import TextEncoderPreprocessor
from .chat_template import DuplexOmniChatTemplate
from .configuration import DuplexOmniTextEncoderConfig


_SAMPLE_META_KEYS = (DUPLEX_PRECOMPUTED_CODEC_KEY, DUPLEX_ASSISTANT_TOTAL_COUNT_KEY)


class DuplexOmniTextEncoderPreprocessor(TextEncoderPreprocessor):
    """DuplexOmni ChatML chat template + tokenize worker.

    Preserves sample-level duplex metadata (``DUPLEX_PRECOMPUTED_CODEC_KEY``,
    ``DUPLEX_ASSISTANT_TOTAL_COUNT_KEY``) across ``merge_text_embeds``.
    """

    @classmethod
    def build_chat_template(
        cls,
        module_path: str,
        *,
        config_overrides: dict[str, Any] | None = None,
    ) -> TextEncoderChatTemplate:
        config = DuplexOmniTextEncoderConfig.from_pretrained(module_path, **(config_overrides or {}))
        return DuplexOmniChatTemplate(
            build_tokenizer(module_path),
            add_speech_system_prompt=config.add_speech_system_prompt,
        )

    def _preprocess_sample(self, sample: list[ConversationItem]) -> list[ConversationItem]:
        saved_meta: dict[str, Any] = {}
        for item in sample:
            for key in _SAMPLE_META_KEYS:
                if key in item.meta and key not in saved_meta:
                    saved_meta[key] = item.meta[key]

        processed = super()._preprocess_sample(sample)
        if saved_meta:
            for item in processed:
                if not item.is_dummy and not (item.role == "assistant" and item.type == "audio"):
                    item.meta.update(saved_meta)
                    break
        return processed


__all__ = ["DuplexOmniTextEncoderPreprocessor"]
