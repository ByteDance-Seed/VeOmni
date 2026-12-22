# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tick-Driven (480 ms) full-duplex inference session & pluggable System-2 protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np

from .....data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_DEFAULT_AUDIO_SR,
    DUPLEX_SLICE_MS,
    DuplexControlSignals,
    format_user_slice_content,
)
from .....data.seed_omni.utils.media_metadata import AUDIO_METADATA_KEY, AudioMetadata
from ...modeling_omni import OmniModel
from ...utils.conversation import _IMG_TAG_KEY, ConversationItem
from .carrier import DUPLEX_CONTROL_SIGNALS_KEY, DUPLEX_PENDING_S2_KEY, TALKER_CODES_KEY
from .text_encoder.chat_template import DuplexOmniChatTemplate


@runtime_checkable
class AsyncSystem2Callback(Protocol):
    """Pluggable asynchronous System-2 reasoning interface for Tick-Driven full-duplex inference.

    Implementations receive Thinker control signals (``[THINK]`` / ``[WAIT]``)
    and return completed background reasoning fragments on subsequent ticks via
    :meth:`poll_thinking`.
    """

    def on_think(self, ctx: Dict[str, Any], signals: DuplexControlSignals) -> None:
        """Called when the Thinker emits ``[THINK]`` to launch/update background reasoning."""
        ...

    def on_wait(self, ctx: Dict[str, Any], signals: DuplexControlSignals) -> None:
        """Called when the Thinker emits ``[WAIT]`` to pause/abort background reasoning."""
        ...

    def poll_thinking(self) -> Optional[str]:
        """Non-blocking poll returning any completed System-2 thought string for the next tick."""
        ...


@dataclass
class TickOutput:
    """Structured output of one 480 ms full-duplex tick."""

    tick_idx: int
    text: str = ""
    signals: Optional[DuplexControlSignals] = None
    codes: Any = None
    waveform: Any = None
    audio_sampling_rate: Optional[int] = None
    artefacts: List[Dict[str, Any]] = field(default_factory=list)


class DuplexTickSession:
    """Stateful 480 ms Tick-Driven full-duplex inference driver over :class:`OmniModel`.

    Keeps Thinker and Talker KV-Caches live across ticks:
    1. Call :meth:`reset` once at session start.
    2. For each 480 ms tick, call :meth:`step` with ``(audio_chunk, video_frame, async_thinking_chunk)``.
       - Only the newly arrived slice is preprocessed, tokenized, embedded, and
         prefilled into the live Thinker KV-Cache.
       - Thinker generates the slice's control signals + ASR + TTS text.
       - Talker incrementally advances its live KV-Cache with ``[C_t, BOS, Q_t, EOS]``
         (or skips vocoding on ``[STOP]`` / ``[CUT]``).
       - ``system2_callback`` is notified on ``[THINK]`` / ``[WAIT]`` and its
         completed output is injected into ``from_s2`` on subsequent ticks.
    """

    def __init__(
        self,
        model: OmniModel,
        *,
        chat_template: DuplexOmniChatTemplate,
        audio_preprocessor: Any = None,
        vision_preprocessor: Any = None,
        system_prompt: Optional[str] = None,
        system2_callback: Optional[AsyncSystem2Callback] = None,
        slice_ms: int = DUPLEX_SLICE_MS,
    ):
        self.model = model
        self.chat_template = chat_template
        self.audio_preprocessor = audio_preprocessor
        self.vision_preprocessor = vision_preprocessor
        self.system_prompt = system_prompt
        self.system2_callback = system2_callback
        self.slice_ms = int(slice_ms)
        self.ctx: Dict[str, Any] = {}
        self.tick_idx: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset session state and clear all live KV-Caches."""
        self.model.reset()
        self.ctx = {"conversation_list": []}
        self.tick_idx = 0

    def _build_tick_items(
        self,
        *,
        audio_chunk: Optional[np.ndarray] = None,
        audio_sampling_rate: int = DUPLEX_DEFAULT_AUDIO_SR,
        video_frame: Any = None,
        async_thinking_chunk: str = "",
        extra_text: Optional[str] = None,
    ) -> List[ConversationItem]:
        raw_items: List[ConversationItem] = []
        if self.tick_idx == 0 and self.system_prompt:
            raw_items.append(ConversationItem(type="text", value=self.system_prompt, role="system"))

        if extra_text is not None:
            raw_items.append(ConversationItem(type="text", value=extra_text, role="user"))
        else:
            audio_tag = "<audio>" if audio_chunk is not None else ""
            video_tag = "<image>" if video_frame is not None else None
            content = format_user_slice_content(
                audio_tag=audio_tag,
                from_s2=async_thinking_chunk,
                video_tag=video_tag,
            )
            # Split around media tags so audio/image items land in their exact positions.
            if "<audio>" in content and audio_chunk is not None:
                before, after = content.split("<audio>", 1)
                if before:
                    raw_items.append(ConversationItem(type="text", value=before, role="user"))
                arr = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
                raw_items.append(
                    ConversationItem(
                        type="audio",
                        value=arr,
                        role="user",
                        meta={
                            AUDIO_METADATA_KEY: AudioMetadata(
                                sampling_rate=int(audio_sampling_rate), num_samples=int(arr.size)
                            )
                        },
                    )
                )
                if video_frame is not None and "<image>" in after:
                    mid, tail = after.split("<image>", 1)
                    if mid:
                        raw_items.append(ConversationItem(type="text", value=mid, role="user"))
                    raw_items.append(
                        ConversationItem(type="image", value=video_frame, role="user", meta={_IMG_TAG_KEY: "und"})
                    )
                    if tail:
                        raw_items.append(ConversationItem(type="text", value=tail, role="user"))
                elif after:
                    raw_items.append(ConversationItem(type="text", value=after, role="user"))
            else:
                if video_frame is not None:
                    raw_items.append(
                        ConversationItem(type="image", value=video_frame, role="user", meta={_IMG_TAG_KEY: "und"})
                    )
                raw_items.append(ConversationItem(type="text", value=content, role="user"))

        # Run media preprocessors on ONLY this tick's newly created items.
        if self.audio_preprocessor is not None and any(i.type == "audio" for i in raw_items):
            self.audio_preprocessor.preprocess_conversations([raw_items], inference=True)
        if self.vision_preprocessor is not None and any(i.type in ("image", "video") for i in raw_items):
            self.vision_preprocessor.preprocess_conversations([raw_items], inference=True)

        return self.chat_template.apply_incremental_tick_template(raw_items, include_generation_prompt=True)

    def step(
        self,
        *,
        audio_chunk: Optional[np.ndarray] = None,
        audio_sampling_rate: int = DUPLEX_DEFAULT_AUDIO_SR,
        video_frame: Any = None,
        async_thinking_chunk: Optional[str] = None,
        extra_text: Optional[str] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> TickOutput:
        """Execute one 480 ms tick over the persistent live KV-Cache session."""
        # Collect System-2 thinking fragment: explicit arg overrides pending callback output.
        s2_text = async_thinking_chunk
        if s2_text is None:
            s2_text = self.ctx.pop(DUPLEX_PENDING_S2_KEY, None)
        if s2_text is None and self.system2_callback is not None:
            s2_text = self.system2_callback.poll_thinking()
        s2_text = str(s2_text or "")

        tick_items = self._build_tick_items(
            audio_chunk=audio_chunk,
            audio_sampling_rate=audio_sampling_rate,
            video_frame=video_frame,
            async_thinking_chunk=s2_text,
            extra_text=extra_text,
        )
        self.ctx["conversation_list"].extend(tick_items)

        artefacts = self.model.step_tick(
            self.ctx,
            generation_kwargs=generation_kwargs,
            system2_callback=self.system2_callback,
        )

        text_out = ""
        waveform_out = None
        audio_sr = None
        for art in artefacts:
            if art["type"] == "text":
                text_out = art["value"]
            elif art["type"] == "audio":
                waveform_out = art["value"]
                meta = art.get("meta") or {}
                audio_meta = meta.get(AUDIO_METADATA_KEY)
                if audio_meta is not None:
                    audio_sr = audio_meta.sampling_rate

        codes_out = None
        for item in reversed(self.ctx["conversation_list"]):
            if item.type == "output" and item.meta.get(TALKER_CODES_KEY):
                codes_out = item.value
                break

        signals = self.ctx.get(DUPLEX_CONTROL_SIGNALS_KEY)
        result = TickOutput(
            tick_idx=self.tick_idx,
            text=text_out,
            signals=signals,
            codes=codes_out,
            waveform=waveform_out,
            audio_sampling_rate=audio_sr,
            artefacts=artefacts,
        )
        self.tick_idx += 1
        return result


__all__ = ["AsyncSystem2Callback", "DuplexTickSession", "TickOutput"]
