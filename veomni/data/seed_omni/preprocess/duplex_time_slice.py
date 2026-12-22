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

"""Full-duplex 480 ms time-sliced (TDM) dataset preprocessor for SeedOmni.

Natively consumes ``MuyeHuang/DuplexOmni-Data`` (``train_e2e_codec_*.parquet``)
rows as well as raw time-sliced audio/video dict rows:

1. **480 ms causal per-slice user audio**: each ``<audio>`` tag inside a user
   slice becomes its own ``("audio", None, {"duplex_slice_meta": ...})`` entry
   flanked by the exact prefix/suffix text of the slice dict, so the audio tower
   encodes each 480 ms slice causally with zero lookahead into later slices.
2. **Optional video frames** (e.g., 1 frame every 4 slices in the video branch):
   ``<image>`` / ``<video>`` tags inside user turns expand into per-slice visual
   entries tagged ``_img_tag="und"``.
3. **Offline precomputed Mimi RVQ pass-through + online fallback**:
   * When ``example["codec"]`` is present (``train_e2e_codec_*.parquet``), the
     decoded ``{codes, turn_boundaries, assistant_turn_indices}`` payload is
     attached to the conversation via ``DUPLEX_PRECOMPUTED_CODEC_KEY`` so
     training skips redundant Mimi encoding.
   * When ``example["codec"]`` is absent and raw assistant waveforms are
     provided (via ``example["assistant_audios"]`` or interleaved
     ``[user_0, self_0, user_1, self_1, ...]`` ``audios``), each supervised
     assistant slice emits an ``("audio", None, {"assistant_turn_idx": ...})``
     entry under ``role="assistant"`` so ``duplexomni_codec.encode`` encodes it
     online via Mimi.
4. **Control-token & ``[CUT]`` ghost-text loss masking**:
   * By default matches upstream DuplexOmni (all assistant turns supervised,
     user/system masked with ``loss_mask=0``; upstream already removes un-uttered
     ghost text from audio and emits ``tts_control: "[STOP]"`` on ``[CUT]``).
   * When a slice carries explicit ``ghost_text`` or ``mask_ghost_text=True`` is
     enabled (or a message sets ``loss_mask=0`` / ``suppress_loss=True``), the
     ghost-text substring (or suppressed turn) is split into a masked
     ``loss_mask=0`` text span so the Thinker is never trained to hallucinate
     post-cut text.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ....models.seed_omni.utils.conversation import _IMG_TAG_KEY
from ..utils.duplex_time_slice import (
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
    DUPLEX_DEFAULT_AUDIO_SR,
    DUPLEX_LOSS_MASK_KEY,
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    DUPLEX_SLICE_META_KEY,
    DUPLEX_SLICE_MS,
    DUPLEX_TURN_ID_KEY,
    decode_codec_payload,
    normalize_raw_audio_ref,
    parse_assistant_slice_content,
)
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_MEDIA_TAG_PATTERN = re.compile(r"(<audio>|<image>|<video>)")


def _extract_messages(conversations: Any, example: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize ``messages`` / ``conversations`` into ``[{"role": ..., "content": ..., ...}]``."""
    raw = example.get("messages")
    if raw is None:
        raw = (
            conversations
            if isinstance(conversations, Sequence) and not isinstance(conversations, (str, bytes))
            else []
        )
    if isinstance(raw, (bytes, bytearray)):
        raw = json.loads(raw.decode("utf-8"))
    if isinstance(raw, str):
        raw = json.loads(raw)

    messages: list[dict[str, Any]] = []
    for msg in raw:
        if not isinstance(msg, Mapping):
            raise ValueError(f"duplexomni_time_slice: expected message mapping, got {type(msg).__name__}")
        role = msg.get("role")
        if role is None:
            speaker = msg.get("from")
            role = {"human": "user", "gpt": "assistant", "system": "system"}.get(speaker, speaker)
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"duplexomni_time_slice: unexpected message role {role!r}")
        content = msg.get("content") if "content" in msg else msg.get("value", "")
        entry = dict(msg)
        entry["role"] = role
        entry["content"] = "" if content is None else str(content)
        messages.append(entry)

    # Prepend top-level ``system_prompt`` (present in ``train_e2e_codec_*.parquet``)
    # when the message list does not already start with a system turn.
    system_prompt = example.get("system_prompt")
    if system_prompt and (not messages or messages[0]["role"] != "system"):
        messages.insert(0, {"role": "system", "content": str(system_prompt)})
    return messages


def _split_user_content_with_media(
    content: str,
    slice_idx: int,
    turn_id: int,
    slice_ms: int,
) -> tuple[list[tuple], int, int, int]:
    """Split a user turn string around ``<audio>``, ``<image>``, and ``<video>`` tags."""
    entries: list[tuple] = []
    audio_slots = 0
    image_slots = 0
    video_slots = 0

    parts = _MEDIA_TAG_PATTERN.split(content)
    for part in parts:
        if not part:
            continue
        if part == "<audio>":
            entries.append(
                (
                    "audio",
                    None,
                    {
                        DUPLEX_TURN_ID_KEY: turn_id,
                        DUPLEX_SLICE_META_KEY: {"slice_idx": slice_idx, "slice_ms": slice_ms, "causal": True},
                    },
                )
            )
            audio_slots += 1
        elif part == "<image>":
            entries.append(
                (
                    "image",
                    None,
                    {
                        _IMG_TAG_KEY: "und",
                        DUPLEX_TURN_ID_KEY: turn_id,
                        DUPLEX_SLICE_META_KEY: {"slice_idx": slice_idx, "slice_ms": slice_ms},
                    },
                )
            )
            image_slots += 1
        elif part == "<video>":
            entries.append(
                (
                    "video",
                    None,
                    {
                        DUPLEX_TURN_ID_KEY: turn_id,
                        DUPLEX_SLICE_META_KEY: {"slice_idx": slice_idx, "slice_ms": slice_ms},
                    },
                )
            )
            video_slots += 1
        else:
            entries.append(
                (
                    "text",
                    part,
                    {
                        DUPLEX_TURN_ID_KEY: turn_id,
                        DUPLEX_LOSS_MASK_KEY: 0,
                        DUPLEX_SLICE_META_KEY: {"slice_idx": slice_idx, "slice_ms": slice_ms},
                    },
                )
            )
    return entries, audio_slots, image_slots, video_slots


def _build_assistant_entries(
    msg: Mapping[str, Any],
    assistant_idx: int,
    turn_id: int,
    slice_ms: int,
    *,
    mask_ghost_text: bool,
) -> list[tuple]:
    """Emit assistant text entry (or split entries when ghost-text loss masking applies)."""
    content = str(msg["content"])
    signals = parse_assistant_slice_content(content)
    base_meta: dict[str, Any] = {
        DUPLEX_TURN_ID_KEY: turn_id,
        DUPLEX_SLICE_META_KEY: {
            "slice_idx": assistant_idx,
            "slice_ms": slice_ms,
            "assistant_idx": assistant_idx,
            "tts_control": signals.tts_control,
            "system2_control": signals.system2_control,
            "is_stop": signals.is_stop,
            "is_think": signals.is_think,
            "is_wait": signals.is_wait,
            "is_cut": signals.is_cut,
        },
    }

    # Explicit per-message loss mask override (e.g. warmup or suppressed slice).
    if msg.get("suppress_loss") or msg.get("loss_mask") == 0:
        meta = dict(base_meta)
        meta[DUPLEX_LOSS_MASK_KEY] = 0
        return [("text", content, meta)]

    # Optional ``[CUT]`` ghost-text masking: if an explicit ``ghost_text`` span
    # is declared on the message or parsed from the slice dict and appears in
    # ``content``, mask only that un-uttered tail with ``loss_mask=0`` while
    # keeping control signals (e.g. ``[STOP]``) and spoken text supervised.
    ghost_text = str(msg.get("ghost_text") or signals.ghost_text or "")
    if mask_ghost_text and ghost_text and ghost_text in content:
        idx = content.index(ghost_text)
        entries: list[tuple] = []
        before = content[:idx]
        after = content[idx + len(ghost_text) :]
        if before:
            m_before = dict(base_meta)
            m_before[DUPLEX_LOSS_MASK_KEY] = 1
            entries.append(("text", before, m_before))
        m_ghost = dict(base_meta)
        m_ghost[DUPLEX_LOSS_MASK_KEY] = 0
        entries.append(("text", ghost_text, m_ghost))
        if after:
            m_after = dict(base_meta)
            m_after[DUPLEX_LOSS_MASK_KEY] = 1
            entries.append(("text", after, m_after))
        return entries

    meta = dict(base_meta)
    meta[DUPLEX_LOSS_MASK_KEY] = 1
    return [("text", content, meta)]


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("duplexomni_time_slice")
@SEED_OMNI_PREPROCESSOR_REGISTRY.register("duplex_time_slice")
def duplexomni_time_slice_preprocess(conversations, example, **kwargs):
    """Preprocess a 480 ms time-sliced full-duplex conversation for SeedOmni.

    Supported kwargs (forwarded from ``data.mm_configs`` or tests):
    * ``slice_ms`` (int, default ``480``): duration of each TDM slice.
    * ``audio_sampling_rate`` (int, default ``24000``): fallback rate for raw PCM bytes.
    * ``mask_ghost_text`` (bool, default ``True``): mask explicit ``ghost_text`` spans
      on ``[CUT]`` slices with ``loss_mask=0``.
    * ``strict_audio_count`` (bool, default ``True``): validate exact count alignment
      between ``<audio>`` placeholders and supplied audio clips.
    """
    slice_ms = int(kwargs.get("slice_ms", DUPLEX_SLICE_MS))
    default_sr = int(kwargs.get("audio_sampling_rate", DUPLEX_DEFAULT_AUDIO_SR))
    mask_ghost_text = bool(kwargs.get("mask_ghost_text", True))
    strict_audio_count = bool(kwargs.get("strict_audio_count", True))

    messages = _extract_messages(conversations, example)
    if not messages:
        raise ValueError("duplexomni_time_slice: sample contains no messages")

    raw_audios = list(example.get("audios") or [])
    raw_assistant_audios = list(example.get("assistant_audios") or [])
    raw_images = list(example.get("images") or [])
    raw_videos = list(example.get("videos") or [])
    raw_codec = example.get("codec")

    codec_payload = decode_codec_payload(raw_codec) if raw_codec is not None else None

    # Count user audio slots up front to distinguish stripped user-only `audios`
    # (final `train_e2e_codec_*.parquet`) vs unstripped alternating `[user_0, self_0, ...]`.
    user_audio_slots = sum(
        len(_MEDIA_TAG_PATTERN.findall(m["content"])) - m["content"].count("<image>") - m["content"].count("<video>")
        for m in messages
        if m["role"] == "user"
    )
    assistant_count = sum(1 for m in messages if m["role"] == "assistant")

    # Resolve user audio refs vs optional online assistant audio refs.
    user_audio_refs: list[Any]
    online_assistant_audio_map: dict[int, Any] = {}

    if codec_payload is not None:
        # Precomputed Mimi RVQ path: Talker targets come from `codec_payload`,
        # so only user audio enters `media_refs["audio"]`.
        if len(raw_audios) == user_audio_slots:
            user_audio_refs = raw_audios
        elif user_audio_slots > 0 and len(raw_audios) == 2 * user_audio_slots:
            # Unstripped `[user_0, self_0, user_1, self_1, ...]` parquet row -> strip self audio.
            user_audio_refs = raw_audios[::2]
        elif not strict_audio_count:
            user_audio_refs = raw_audios[:user_audio_slots]
        else:
            raise ValueError(
                f"duplexomni_time_slice: found {user_audio_slots} user <audio> slot(s) but {len(raw_audios)} "
                f"audio entry/entries in sample (expected {user_audio_slots} stripped or {2 * user_audio_slots} "
                f"interleaved)."
            )
    else:
        # Online codec fallback path (no precomputed `codec` column):
        # 1) explicit `assistant_audios` (+ optional `assistant_turn_indices`), OR
        # 2) interleaved `[user_0, self_0, user_1, self_1, ...]` in `audios` where
        #    `audios[1]` is the invalid warmup self-audio and supervised turns start at `audios[3]`.
        if raw_assistant_audios:
            user_audio_refs = raw_audios
            turn_indices = example.get("assistant_turn_indices")
            if turn_indices is None:
                # Default: align with last `len(raw_assistant_audios)` assistant turns
                # (or 0..N-1 when counts match).
                start_idx = max(0, assistant_count - len(raw_assistant_audios))
                turn_indices = list(range(start_idx, start_idx + len(raw_assistant_audios)))
            if len(turn_indices) != len(raw_assistant_audios):
                raise ValueError(
                    f"duplexomni_time_slice: len(assistant_turn_indices)={len(turn_indices)} != "
                    f"len(assistant_audios)={len(raw_assistant_audios)}."
                )
            for idx, wav_ref in zip(turn_indices, raw_assistant_audios, strict=True):
                online_assistant_audio_map[int(idx)] = wav_ref
        elif user_audio_slots > 0 and len(raw_audios) == 2 * user_audio_slots:
            user_audio_refs = raw_audios[::2]
            # Upstream `05_mimi_codec`: `audios[1]` is invalid warmup self-audio;
            # supervised assistant audio starts at `audios[3]` -> assistant_idx = (audio_idx - 3) // 2.
            for audio_idx in range(3, len(raw_audios), 2):
                a_idx = (audio_idx - 3) // 2
                if a_idx < assistant_count:
                    online_assistant_audio_map[a_idx] = raw_audios[audio_idx]
        else:
            user_audio_refs = raw_audios

    if strict_audio_count and len(user_audio_refs) != user_audio_slots:
        raise ValueError(
            f"duplexomni_time_slice: sample has {user_audio_slots} user <audio> slot(s) "
            f"but resolved {len(user_audio_refs)} user clip(s)."
        )

    constructed: list[list[Any]] = []
    ordered_audio_refs: list[Any] = []
    user_audio_cursor = 0
    user_slice_idx = 0
    assistant_idx = 0
    total_image_slots = 0
    total_video_slots = 0

    for turn_id, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            constructed.append(
                [
                    "system",
                    ("text", content, {DUPLEX_TURN_ID_KEY: turn_id, DUPLEX_LOSS_MASK_KEY: 0}),
                ]
            )
        elif role == "user":
            entries, n_audio, n_img, n_vid = _split_user_content_with_media(
                content, slice_idx=user_slice_idx, turn_id=turn_id, slice_ms=slice_ms
            )
            if not entries:
                entries = [("text", "", {DUPLEX_TURN_ID_KEY: turn_id, DUPLEX_LOSS_MASK_KEY: 0})]
            constructed.append(["user", *entries])
            for _ in range(n_audio):
                ordered_audio_refs.append(normalize_raw_audio_ref(user_audio_refs[user_audio_cursor], default_sr))
                user_audio_cursor += 1
            total_image_slots += n_img
            total_video_slots += n_vid
            user_slice_idx += 1
        elif role == "assistant":
            entries = _build_assistant_entries(
                msg,
                assistant_idx=assistant_idx,
                turn_id=turn_id,
                slice_ms=slice_ms,
                mask_ghost_text=mask_ghost_text,
            )
            if assistant_idx in online_assistant_audio_map:
                entries.append(
                    (
                        "audio",
                        None,
                        {
                            DUPLEX_TURN_ID_KEY: turn_id,
                            DUPLEX_SLICE_META_KEY: {
                                "slice_idx": assistant_idx,
                                "slice_ms": slice_ms,
                                "assistant_idx": assistant_idx,
                            },
                        },
                    )
                )
                ordered_audio_refs.append(
                    normalize_raw_audio_ref(online_assistant_audio_map[assistant_idx], default_sr)
                )
            constructed.append(["assistant", *entries])
            assistant_idx += 1

    if total_image_slots != len(raw_images):
        raise ValueError(
            f"duplexomni_time_slice: sample has {total_image_slots} <image> slot(s) but {len(raw_images)} image(s)."
        )
    if total_video_slots != len(raw_videos):
        raise ValueError(
            f"duplexomni_time_slice: sample has {total_video_slots} <video> slot(s) but {len(raw_videos)} video(s)."
        )

    # Attach sample-level duplex metadata onto the first text entry so it rides
    # through `_build_conversation_list` and `DuplexOmniChatTemplate` cleanly
    # without adding any extra sequence positions.
    sample_meta: dict[str, Any] = {
        DUPLEX_ASSISTANT_TOTAL_COUNT_KEY: int(example.get("assistant_total_count", assistant_count)),
    }
    if codec_payload is not None:
        sample_meta[DUPLEX_PRECOMPUTED_CODEC_KEY] = codec_payload

    for turn in constructed:
        for i in range(1, len(turn)):
            entry = turn[i]
            if entry[0] == "text":
                meta = dict(entry[2]) if len(entry) == 3 else {}
                meta.update(sample_meta)
                turn[i] = (entry[0], entry[1], meta)
                sample_meta = {}
                break
        if not sample_meta:
            break

    media_refs: dict[str, list[Any]] = {}
    if ordered_audio_refs:
        media_refs["audio"] = ordered_audio_refs
    if raw_images:
        media_refs["image"] = raw_images
    if raw_videos:
        media_refs["video"] = raw_videos
    return constructed, media_refs


__all__ = ["duplexomni_time_slice_preprocess"]
