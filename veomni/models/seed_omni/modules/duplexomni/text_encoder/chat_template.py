"""DuplexOmni ChatML chat template — time-sliced full-duplex formatting + loss masks.

Extends :class:`Qwen3OmniChatTemplate` with three full-duplex capabilities while
keeping Qwen3-Omni's exact ChatML token layout:

1. **Per-item ``loss_mask`` preservation**: honors explicit ``meta["loss_mask"]``
   (e.g., ``0`` on ``[CUT]`` ghost-text spans or suppressed slices) instead of
   unconditionally overwriting with ``int(role == "assistant")``.
2. **Sample-level duplex metadata preservation**: keeps
   ``DUPLEX_PRECOMPUTED_CODEC_KEY`` and ``DUPLEX_ASSISTANT_TOTAL_COUNT_KEY``
   attached to the rendered sample across templating and text-segment merging.
3. **Incremental per-tick templating**: :meth:`apply_incremental_tick_template`
   renders ONLY a newly arrived 480 ms user slice + ``<|im_start|>assistant\\n``
   generation prompt without re-templating prior ticks in a live-KV-cache
   streaming session.
"""

from __future__ import annotations

from typing import Any

from ......data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
    DUPLEX_LOSS_MASK_KEY,
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    DUPLEX_SLICE_META_KEY,
    DUPLEX_TURN_ID_KEY,
)
from ....utils.conversation import ConversationItem
from ...qwen3omni.text_encoder.chat_template import Qwen3OmniChatTemplate


_PRESERVED_SAMPLE_META_KEYS = (
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
)


class DuplexOmniChatTemplate(Qwen3OmniChatTemplate):
    """ChatML template for DuplexOmni 480 ms time-sliced conversations."""

    def apply_chat_template(self, sample: list[ConversationItem]) -> list[ConversationItem]:
        """Apply Qwen3-Omni ChatML while respecting per-turn ids, loss masks, and duplex metadata."""
        markers = self.chat_markers
        out: list[ConversationItem] = []
        dummy_parts: list[ConversationItem] = []
        deferred_parts: list[ConversationItem] = []
        sample_meta: dict[str, Any] = {}

        prev_turn_key: tuple[str, Any] | None = None
        prev_role: str | None = None

        def close_turn(role: str, turn_loss_mask: int) -> None:
            out.append(
                self._build_conversation_item(
                    "text",
                    markers.im_end_token + "\n",
                    role,
                    loss_mask=turn_loss_mask if role == "assistant" else 0,
                )
            )

        def wrap_media(item: ConversationItem, role: str, start: str, end: str) -> None:
            out.append(self._build_conversation_item("text", start, role, loss_mask=0))
            out.append(item)
            out.append(self._build_conversation_item("text", end, role, loss_mask=0))

        prev_turn_loss_mask = 1

        for item in sample:
            # Harvest sample-level duplex metadata so it survives templating & text merge.
            for key in _PRESERVED_SAMPLE_META_KEYS:
                if key in item.meta and key not in sample_meta:
                    sample_meta[key] = item.meta[key]

            role = item.role
            if item.is_dummy:
                dummy_parts.append(item)
                continue
            if role == "assistant" and item.type == "audio":
                deferred_parts.append(item)
                continue

            turn_id = item.meta.get(DUPLEX_TURN_ID_KEY)
            turn_key = (role, turn_id) if turn_id is not None else (role, None)
            should_open_new_turn = (prev_turn_key is None) or (
                turn_key != prev_turn_key if turn_id is not None else role != prev_role
            )
            if should_open_new_turn:
                if prev_role is not None:
                    close_turn(prev_role, prev_turn_loss_mask)
                out.append(
                    self._build_conversation_item("text", markers.im_start_token + role + "\n", role, loss_mask=0)
                )
                prev_turn_key = turn_key
                prev_role = role
                prev_turn_loss_mask = int(role == "assistant")

            if item.type == "text":
                explicit_mask = item.meta.get(DUPLEX_LOSS_MASK_KEY)
                loss_mask = int(explicit_mask) if explicit_mask is not None else int(role == "assistant")
                if role == "assistant":
                    # If the whole turn was explicitly masked (all parts 0), mask closing `<|im_end|>\n` too;
                    # if any part of the turn is supervised (e.g. partial ghost-text mask), keep `<|im_end|>\n`
                    # supervised unless the entire turn is suppressed.
                    prev_turn_loss_mask = max(prev_turn_loss_mask if explicit_mask is None else 0, loss_mask)
                built = self._build_conversation_item("text", str(item.value), role, loss_mask=loss_mask)
                if DUPLEX_SLICE_META_KEY in item.meta:
                    built.meta[DUPLEX_SLICE_META_KEY] = item.meta[DUPLEX_SLICE_META_KEY]
                out.append(built)
            elif item.type in ("image", "video"):
                wrap_media(item, role, markers.vision_start_token, markers.vision_end_token)
            elif item.type == "audio":
                wrap_media(item, role, markers.audio_start_token, markers.audio_end_token)
            else:
                raise ValueError(
                    f"DuplexOmni text encoder only supports text/image/video/audio items, got {item.type!r}"
                )

        if prev_role is not None:
            close_turn(prev_role, prev_turn_loss_mask)

        out = self._maybe_prepend_speech_system(out)

        # Re-attach harvested sample-level metadata onto the first thinker-input row.
        if sample_meta:
            for item in out:
                if not item.is_dummy and not (item.role == "assistant" and item.type == "audio"):
                    item.meta.update(sample_meta)
                    break

        out.extend(deferred_parts)
        out.extend(dummy_parts)
        return out

    def apply_incremental_tick_template(
        self,
        tick_items: list[ConversationItem],
        *,
        include_generation_prompt: bool = True,
    ) -> list[ConversationItem]:
        """Template a single newly arrived tick (e.g. system + user slice, or user slice)
        and optionally append ``<|im_start|>assistant\\n`` for incremental KV-cache prefill.
        """
        templated = self.apply_chat_template(tick_items)
        if include_generation_prompt:
            templated = self.apply_generation_prompt(templated)
        return templated


__all__ = ["DuplexOmniChatTemplate"]
