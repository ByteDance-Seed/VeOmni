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

"""Model-agnostic time-sliced full-duplex (TDM) data utilities for SeedOmni.

Provides reusable data structures, control-signal parsing, causal 480 ms audio
slicing, and precomputed Mimi RVQ codec serialization shared across full-duplex
models (starting with DuplexOmni and reusable for MiniCPM-o 4.5+).

Upstream DuplexOmni (``MuyeHuang/DuplexOmni-Data`` / ``train_e2e_codec_*.parquet``)
organizes conversations into fixed **480 ms** slices:

* User turn content:
  ``"{'audio_input': '<audio>', 'from_s2': '...'}"`` (optional video frame).
* Assistant turn content:
  ``"{'tts_control': '...', 'system2_control': '...', 'asr': '...', 'tts': '...'}"``
  with control tokens ``[THINK]``, ``[WAIT]``, ``[STOP]``, ``[CUT]``,
  ``[PENDNS]`` / ``[PENDXS]``, and continuation marker ``^``.
* Precomputed codec payload (``codec`` column, ``torch.save`` bytes):
  ``{"codes": LongTensor[16, T], "turn_boundaries": LongTensor[N+1],
  "assistant_turn_indices": LongTensor[N]}`` at 12.5 Hz (80 ms/frame -> 6 frames
  per 480 ms supervised assistant turn).
"""

from __future__ import annotations

import ast
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


# Fixed 480 ms TDM slice constants (Mimi 12.5 Hz -> 80 ms/frame -> 6 frames/slice).
DUPLEX_SLICE_MS = 480
DUPLEX_MIMI_FRAME_MS = 80
DUPLEX_FRAMES_PER_SLICE = DUPLEX_SLICE_MS // DUPLEX_MIMI_FRAME_MS  # 6
DUPLEX_NUM_MIMI_LAYERS = 16
DUPLEX_DEFAULT_AUDIO_SR = 24000

# Carrier metadata keys (model-agnostic so future full-duplex families share them).
DUPLEX_PRECOMPUTED_CODEC_KEY = "duplex_precomputed_codec"
DUPLEX_SLICE_META_KEY = "duplex_slice_meta"
DUPLEX_ASSISTANT_TOTAL_COUNT_KEY = "duplex_assistant_total_count"
DUPLEX_TURN_ID_KEY = "duplex_turn_id"
DUPLEX_LOSS_MASK_KEY = "loss_mask"

# Upstream DuplexOmni duplex control strings (ordinary text tokens; no new vocab ids).
CTRL_THINK = "[THINK]"
CTRL_WAIT = "[WAIT]"
CTRL_STOP = "[STOP]"
CTRL_CUT = "[CUT]"
CTRL_PENDNS = "[PENDNS]"
CTRL_PENDXS = "[PENDXS]"
CTRL_CONTINUE = "^"

_KNOWN_AUDIO_CONTAINER_MAGICS = (b"RIFF", b"fLaC", b"OggS", b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")


@dataclass(frozen=True)
class DuplexControlSignals:
    """Structured duplex control signals parsed from one assistant 480 ms slice."""

    tts_control: str = ""
    system2_control: str = ""
    asr: str = ""
    tts: str = ""
    raw_text: str = ""
    is_stop: bool = False
    is_think: bool = False
    is_wait: bool = False
    is_cut: bool = False
    is_pending: bool = False
    is_continuation: bool = False
    ghost_text: str = ""


def parse_assistant_slice_content(content: str) -> DuplexControlSignals:
    """Parse an assistant slice string (dict literal, JSON, or raw text) into control signals.

    Upstream DuplexOmni formats assistant turns as Python dict strings, e.g.::

        "{'tts_control': '', 'system2_control': '[THINK]', 'asr': 'hello', 'tts': ''}"
        "{'tts_control': '[STOP]', 'system2_control': '', 'asr': 'wait', 'tts': ''}"

    Plain strings containing control markers (``[THINK]``, ``[WAIT]``, ``[STOP]``,
    ``[CUT]``, ``[PENDNS]``, ``[PENDXS]``, ``^``) are also parsed gracefully so
    streaming inference outputs that emit partial or malformed dicts never crash.
    """
    text = str(content or "").strip()
    parsed: Mapping[str, Any] | None = None

    if text.startswith("{") and text.endswith("}"):
        try:
            obj = ast.literal_eval(text)
            if isinstance(obj, Mapping):
                parsed = obj
        except (SyntaxError, ValueError):
            try:
                obj = json.loads(text)
                if isinstance(obj, Mapping):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = None

    if parsed is not None:
        tts_control = str(parsed.get("tts_control", "") or "")
        system2_control = str(parsed.get("system2_control", "") or "")
        asr = str(parsed.get("asr", "") or "")
        tts = str(parsed.get("tts", "") or "")
        ghost_text = str(parsed.get("ghost_text", "") or "")
    else:
        tts_control = ""
        system2_control = ""
        asr = ""
        tts = text
        ghost_text = ""
        if CTRL_STOP in text:
            tts_control = CTRL_STOP
        elif CTRL_CUT in text:
            tts_control = CTRL_CUT
        if CTRL_THINK in text:
            system2_control = CTRL_THINK
        elif CTRL_WAIT in text:
            system2_control = CTRL_WAIT

    combined = f"{tts_control} {system2_control} {tts} {text}"
    is_cut = (CTRL_CUT in combined) or (CTRL_STOP in tts_control)
    is_stop = (CTRL_STOP in tts_control) or (CTRL_STOP in text) or (CTRL_CUT in tts_control)
    is_think = (CTRL_THINK in system2_control) or (CTRL_THINK in text)
    is_wait = (CTRL_WAIT in system2_control) or (CTRL_WAIT in text)
    is_pending = (CTRL_PENDNS in combined) or (CTRL_PENDXS in combined)
    is_continuation = tts.strip().startswith(CTRL_CONTINUE) or text.startswith(CTRL_CONTINUE)

    return DuplexControlSignals(
        tts_control=tts_control,
        system2_control=system2_control,
        asr=asr,
        tts=tts,
        raw_text=text,
        is_stop=is_stop,
        is_think=is_think,
        is_wait=is_wait,
        is_cut=is_cut,
        is_pending=is_pending,
        is_continuation=is_continuation,
        ghost_text=ghost_text,
    )


def format_user_slice_content(
    audio_tag: str = "<audio>",
    from_s2: str = "",
    video_tag: str | None = None,
) -> str:
    """Format a user 480 ms slice dict matching upstream ``train_e2e_codec_*.parquet``."""
    payload: dict[str, str] = {"audio_input": audio_tag, "from_s2": from_s2}
    if video_tag is not None:
        payload["video_input"] = video_tag
    return str(payload)


def format_assistant_slice_content(
    tts_control: str = "",
    system2_control: str = "",
    asr: str = "",
    tts: str = "",
) -> str:
    """Format an assistant 480 ms slice dict matching upstream ``train_e2e_codec_*.parquet``."""
    return str(
        {
            "tts_control": tts_control,
            "system2_control": system2_control,
            "asr": asr,
            "tts": tts,
        }
    )


def slice_waveform_causal(
    waveform: np.ndarray,
    sampling_rate: int,
    slice_ms: int = DUPLEX_SLICE_MS,
    *,
    pad_last: bool = True,
) -> list[np.ndarray]:
    """Split a mono waveform into non-overlapping causal ``slice_ms`` chunks.

    Each returned slice covers ``[t * slice_ms, (t + 1) * slice_ms)`` with zero
    lookahead into future slices. When ``pad_last=True``, a trailing partial
    chunk is zero-padded on the right to exact ``slice_samples``.
    """
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    slice_samples = int(round(sampling_rate * slice_ms / 1000.0))
    if slice_samples <= 0:
        raise ValueError(f"slice_waveform_causal: invalid slice_samples={slice_samples} for sr={sampling_rate}")
    if arr.size == 0:
        return [np.zeros(slice_samples, dtype=np.float32)]

    chunks: list[np.ndarray] = []
    for start in range(0, arr.size, slice_samples):
        chunk = arr[start : start + slice_samples]
        if pad_last and chunk.size < slice_samples:
            padded = np.zeros(slice_samples, dtype=np.float32)
            padded[: chunk.size] = chunk
            chunk = padded
        chunks.append(chunk)
    return chunks


def normalize_raw_audio_ref(audio_ref: Any, default_sampling_rate: int = DUPLEX_DEFAULT_AUDIO_SR) -> Any:
    """Normalize a parquet audio entry into a form accepted by ``fetch_audios``.

    Handles:
    * Standard WAV / FLAC / OGG / MP3 bytes (passed through untouched).
    * Raw int16 mono PCM bytes (not starting with a container header) ->
      converted to ``{"array": float32, "sampling_rate": default_sampling_rate}``.
    * Bare numpy arrays -> wrapped with ``default_sampling_rate``.
    * Dicts / paths -> passed through.
    """
    if isinstance(audio_ref, (bytes, bytearray, memoryview)):
        raw = bytes(audio_ref)
        if not raw:
            raise ValueError("normalize_raw_audio_ref: received empty audio bytes")
        if raw.startswith(_KNOWN_AUDIO_CONTAINER_MAGICS):
            return raw
        # Fallback: raw 16-bit little-endian mono PCM (upstream 24 kHz PCM convention).
        if len(raw) % 2 != 0:
            raise ValueError(
                f"normalize_raw_audio_ref: unrecognized audio bytes of odd length {len(raw)} "
                f"(head={raw[:8]!r}); expected WAV/FLAC/OGG or int16 PCM."
            )
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return {"array": samples, "sampling_rate": int(default_sampling_rate)}

    if isinstance(audio_ref, np.ndarray):
        arr = audio_ref
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.float32) / float(np.iinfo(audio_ref.dtype).max + 1)
        else:
            arr = arr.astype(np.float32, copy=False)
        return {"array": arr, "sampling_rate": int(default_sampling_rate)}

    return audio_ref


def decode_codec_payload(raw_codec: bytes | bytearray | memoryview | Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Decode a precomputed Mimi RVQ codec payload from ``train_e2e_codec_*.parquet``.

    Returns a validated dict with CPU ``torch.long`` tensors:
    * ``codes``: shape ``(num_code_groups, T_total)``
    * ``turn_boundaries``: shape ``(N_turns + 1,)``, non-decreasing from ``0`` to ``T_total``
    * ``assistant_turn_indices``: shape ``(N_turns,)``, 0-based assistant turn indices
    """
    if isinstance(raw_codec, (bytes, bytearray, memoryview)):
        payload = torch.load(io.BytesIO(bytes(raw_codec)), map_location="cpu", weights_only=True)
    elif isinstance(raw_codec, Mapping):
        payload = raw_codec
    else:
        raise TypeError(f"decode_codec_payload: expected bytes or mapping, got {type(raw_codec).__name__}")

    if not isinstance(payload, Mapping):
        raise ValueError(f"decode_codec_payload: decoded payload must be a dict, got {type(payload).__name__}")

    missing = [k for k in ("codes", "turn_boundaries", "assistant_turn_indices") if k not in payload]
    if missing:
        raise ValueError(f"decode_codec_payload: missing required key(s) {missing}; keys={sorted(payload)}")

    codes = torch.as_tensor(payload["codes"], dtype=torch.long).cpu()
    turn_boundaries = torch.as_tensor(payload["turn_boundaries"], dtype=torch.long).cpu().reshape(-1)
    assistant_turn_indices = torch.as_tensor(payload["assistant_turn_indices"], dtype=torch.long).cpu().reshape(-1)

    if codes.ndim == 3 and codes.shape[0] == 1:
        codes = codes.squeeze(0)
    if codes.ndim != 2:
        raise ValueError(f"decode_codec_payload: expected 2-D codes (G, T), got shape {tuple(codes.shape)}")

    num_turns = int(assistant_turn_indices.numel())
    if int(turn_boundaries.numel()) != num_turns + 1:
        raise ValueError(
            f"decode_codec_payload: turn_boundaries length ({int(turn_boundaries.numel())}) must equal "
            f"len(assistant_turn_indices) + 1 ({num_turns + 1})."
        )
    if num_turns > 0:
        if int(turn_boundaries[0]) < 0 or int(turn_boundaries[-1]) > int(codes.shape[1]):
            raise ValueError(
                f"decode_codec_payload: turn_boundaries [{int(turn_boundaries[0])}..{int(turn_boundaries[-1])}] "
                f"out of bounds for codes length {int(codes.shape[1])}."
            )
        if bool((turn_boundaries[1:] < turn_boundaries[:-1]).any()):
            raise ValueError(f"decode_codec_payload: turn_boundaries must be non-decreasing, got {turn_boundaries}.")

    return {
        "codes": codes,
        "turn_boundaries": turn_boundaries,
        "assistant_turn_indices": assistant_turn_indices,
    }


def encode_codec_payload(
    codes: torch.Tensor,
    turn_boundaries: torch.Tensor | list[int],
    assistant_turn_indices: torch.Tensor | list[int],
) -> bytes:
    """Serialize a precomputed Mimi RVQ codec payload in ``train_e2e_codec_*.parquet`` format."""
    buf = io.BytesIO()
    torch.save(
        {
            "codes": torch.as_tensor(codes, dtype=torch.long).cpu(),
            "turn_boundaries": torch.as_tensor(turn_boundaries, dtype=torch.long).cpu(),
            "assistant_turn_indices": torch.as_tensor(assistant_turn_indices, dtype=torch.long).cpu(),
        },
        buf,
    )
    return buf.getvalue()


__all__ = [
    "CTRL_CONTINUE",
    "CTRL_CUT",
    "CTRL_PENDNS",
    "CTRL_PENDXS",
    "CTRL_STOP",
    "CTRL_THINK",
    "CTRL_WAIT",
    "DUPLEX_ASSISTANT_TOTAL_COUNT_KEY",
    "DUPLEX_DEFAULT_AUDIO_SR",
    "DUPLEX_FRAMES_PER_SLICE",
    "DUPLEX_LOSS_MASK_KEY",
    "DUPLEX_MIMI_FRAME_MS",
    "DUPLEX_NUM_MIMI_LAYERS",
    "DUPLEX_PRECOMPUTED_CODEC_KEY",
    "DUPLEX_SLICE_META_KEY",
    "DUPLEX_SLICE_MS",
    "DUPLEX_TURN_ID_KEY",
    "DuplexControlSignals",
    "decode_codec_payload",
    "encode_codec_payload",
    "format_assistant_slice_content",
    "format_user_slice_content",
    "normalize_raw_audio_ref",
    "parse_assistant_slice_content",
    "slice_waveform_causal",
]
