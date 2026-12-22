"""Tests for DuplexOmni 480 ms time-sliced (TDM) data pipeline, parquet IO, control tokens & loss mask."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.seed_omni.seedomni_transform import process_seedomni_example
from veomni.data.seed_omni.utils.duplex_time_slice import (
    CTRL_CUT,
    CTRL_PENDNS,
    CTRL_STOP,
    CTRL_THINK,
    CTRL_WAIT,
    DUPLEX_ASSISTANT_TOTAL_COUNT_KEY,
    DUPLEX_FRAMES_PER_SLICE,
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    DUPLEX_SLICE_META_KEY,
    decode_codec_payload,
    encode_codec_payload,
    format_assistant_slice_content,
    format_user_slice_content,
    parse_assistant_slice_content,
    slice_waveform_causal,
)
from veomni.models.seed_omni.modules.duplexomni.text_encoder.chat_template import DuplexOmniChatTemplate
from veomni.utils.constants import IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _FakeDuplexTokenizer:
    eos_token_id = 0
    _MARKERS = {
        "<|im_end|>": 1,
        "<|im_start|>": 2,
        "system": 3,
        "user": 4,
        "assistant": 5,
        "<|audio_start|>": 6,
        "<|audio_end|>": 7,
        "<|audio_pad|>": 8,
        "<|image_pad|>": 9,
        "<|video_pad|>": 10,
        "<tts_text_bos>": 11,
        "<tts_text_eod>": 12,
        "<tts_pad>": 13,
        "<|vision_start|>": 14,
        "<|vision_end|>": 15,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._MARKERS.get(token, 0)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        del add_special_tokens
        if text in self._MARKERS:
            return {"input_ids": [self._MARKERS[text]]}
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._MARKERS.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(20 + (ord(text[i]) % 40))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids) -> str:
        return "".join(str(int(x)) for x in ids)


def _wav_bytes(num_samples: int = 11520, sr: int = 24000, freq: float = 440.0) -> bytes:
    t = np.arange(num_samples, dtype=np.float32) / float(sr)
    wav = 0.25 * np.sin(2.0 * np.pi * freq * t)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _raw_pcm16_bytes(num_samples: int = 11520) -> bytes:
    arr = (0.1 * np.sin(np.linspace(0, 10, num_samples)) * 32767.0).astype("<i2")
    return arr.tobytes()


def test_parse_duplex_control_signals():
    s_think = parse_assistant_slice_content(
        format_assistant_slice_content(system2_control=CTRL_THINK, asr="weather?", tts="")
    )
    assert s_think.is_think and not s_think.is_wait and not s_think.is_stop and s_think.asr == "weather?"

    s_wait = parse_assistant_slice_content(
        format_assistant_slice_content(system2_control=CTRL_WAIT, asr="hold on", tts="")
    )
    assert s_wait.is_wait and not s_wait.is_think

    s_stop = parse_assistant_slice_content(format_assistant_slice_content(tts_control=CTRL_STOP, asr="stop!", tts=""))
    assert s_stop.is_stop and s_stop.is_cut

    s_plain = parse_assistant_slice_content(f"^{CTRL_PENDNS} hello {CTRL_CUT}")
    assert s_plain.is_continuation and s_plain.is_pending and s_plain.is_cut


def test_causal_audio_slicing_has_zero_future_leakage():
    sr = 24000
    slice_samples = int(sr * 0.48)  # 11520 samples per 480 ms
    wav = np.zeros(slice_samples * 3, dtype=np.float32)
    wav[slice_samples : 2 * slice_samples] = 1.0
    wav[2 * slice_samples :] = -1.0

    chunks = slice_waveform_causal(wav, sr, slice_ms=480)
    assert len(chunks) == 3
    assert all(c.shape == (slice_samples,) for c in chunks)
    # Perturbing slice 2 must not alter slice 0 or slice 1.
    wav_perturbed = wav.copy()
    wav_perturbed[2 * slice_samples :] = 42.0
    chunks_perturbed = slice_waveform_causal(wav_perturbed, sr, slice_ms=480)
    assert np.array_equal(chunks[0], chunks_perturbed[0])
    assert np.array_equal(chunks[1], chunks_perturbed[1])


def test_parquet_schema_roundtrip_and_seedomni_transform(tmp_path: Path):
    """Write a real ``train_e2e_codec_*.parquet`` row with Arrow, read it back, and run SeedOmni transform."""
    codes = torch.randint(0, 2048, (16, 2 * DUPLEX_FRAMES_PER_SLICE), dtype=torch.long)
    codec_bytes = encode_codec_payload(codes, turn_boundaries=[0, 6, 12], assistant_turn_indices=[0, 1])

    row = {
        "session_id": "sess_001",
        "sample_id": "samp_001",
        "split": "inbound",
        "system_prompt": "You are DuplexOmni.",
        "voice_plan": "default",
        "agent_speaker": "agent",
        "user_speaker": "user",
        "messages": [
            {"role": "user", "content": format_user_slice_content("<audio>", from_s2="")},
            {
                "role": "assistant",
                "content": format_assistant_slice_content(system2_control=CTRL_THINK, asr="hi", tts="Hello"),
            },
            {"role": "user", "content": format_user_slice_content("<audio>", from_s2="search result: sunny")},
            {
                "role": "assistant",
                "content": format_assistant_slice_content(tts_control=CTRL_STOP, asr="stop", tts="It is"),
            },
        ],
        "audios": [_wav_bytes(11520, 24000, 300.0), _raw_pcm16_bytes(11520)],
        "codec": codec_bytes,
    }

    parquet_path = tmp_path / "train_e2e_codec_000000.parquet"
    table = pa.Table.from_pylist([row])
    pq.write_table(table, parquet_path)

    loaded = pq.read_table(parquet_path).to_pylist()[0]
    samples = process_seedomni_example(loaded, source_name="duplexomni_time_slice")
    assert len(samples) == 1
    conv = samples[0]["conversation_list"]

    # Check causal per-slice user audio items (2 slices, 24 kHz, 11520 samples each).
    user_audio_items = [item for item in conv if item.type == "audio" and item.role == "user"]
    assert len(user_audio_items) == 2
    for idx, item in enumerate(user_audio_items):
        assert item.value.shape == (11520,)
        assert item.meta["audio_metadata"].sampling_rate == 24000
        assert item.meta[DUPLEX_SLICE_META_KEY]["slice_idx"] == idx
        assert item.meta[DUPLEX_SLICE_META_KEY]["causal"] is True

    # Check precomputed Mimi RVQ codec payload pass-through.
    codec_hosts = [item for item in conv if DUPLEX_PRECOMPUTED_CODEC_KEY in item.meta]
    assert len(codec_hosts) == 1
    decoded = decode_codec_payload(codec_hosts[0].meta[DUPLEX_PRECOMPUTED_CODEC_KEY])
    assert torch.equal(decoded["codes"], codes)
    assert decoded["turn_boundaries"].tolist() == [0, 6, 12]
    assert decoded["assistant_turn_indices"].tolist() == [0, 1]
    assert codec_hosts[0].meta[DUPLEX_ASSISTANT_TOTAL_COUNT_KEY] == 2


def test_cut_ghost_text_loss_mask_and_chat_template():
    """Verify `[CUT]` ghost text is masked to IGNORE_INDEX while control signals stay supervised."""
    example = {
        "messages": [
            {"role": "user", "content": format_user_slice_content("<audio>")},
            {
                "role": "assistant",
                "content": "{'tts_control': '[STOP]', 'system2_control': '', 'asr': 'wait', 'tts': 'spoken GHOST_TAIL'}",
                "ghost_text": "GHOST_TAIL",
            },
        ],
        "audios": [_wav_bytes(11520, 24000)],
        "codec": encode_codec_payload(torch.zeros((16, 6), dtype=torch.long), [0, 6], [0]),
    }

    conv = process_seedomni_example(example, source_name="duplexomni_time_slice", mask_ghost_text=True)[0][
        "conversation_list"
    ]
    template = DuplexOmniChatTemplate(_FakeDuplexTokenizer(), add_speech_system_prompt=False)
    templated = template.apply_chat_template(conv)

    # Confirm ghost-text span got loss_mask=0 while surrounding assistant spans got loss_mask=1.
    ghost_items = [item for item in templated if item.type == "text" and item.value == "GHOST_TAIL"]
    assert len(ghost_items) == 1
    assert ghost_items[0].meta["loss_mask"] == 0

    spoken_items = [
        item for item in templated if item.type == "text" and item.role == "assistant" and "[STOP]" in str(item.value)
    ]
    assert len(spoken_items) == 1
    assert spoken_items[0].meta["loss_mask"] == 1

    # Tokenize in place and verify exact IGNORE_INDEX on the ghost-text tokens.
    template.tokenize(templated)
    ghost_tok_len = len(_FakeDuplexTokenizer()("GHOST_TAIL")["input_ids"])
    # Locate the masked segment inside the assistant turn.
    assistant_text_items = [item for item in templated if item.type == "text" and item.role == "assistant"]
    masked_ghost_found = any(
        int(item.meta["labels"].numel()) == ghost_tok_len and bool((item.meta["labels"] == IGNORE_INDEX).all())
        for item in assistant_text_items
    )
    assert masked_ghost_found, "Expected ghost_text token labels to be masked to IGNORE_INDEX"


def test_unstripped_interleaved_audio_online_fallback():
    """Without precomputed `codec`, interleaved `[user_0, self_0, user_1, self_1, user_2, self_2]`
    strips warmup `self_0` (`audios[1]`) and maps `audios[3]` -> assistant_idx=0, `audios[5]` -> assistant_idx=1."""
    example = {
        "messages": [
            {"role": "user", "content": format_user_slice_content("<audio>")},
            {"role": "assistant", "content": format_assistant_slice_content(tts="turn 0")},
            {"role": "user", "content": format_user_slice_content("<audio>")},
            {"role": "assistant", "content": format_assistant_slice_content(tts="turn 1")},
            {"role": "user", "content": format_user_slice_content("<audio>")},
            {"role": "assistant", "content": format_assistant_slice_content(tts="turn 2")},
        ],
        "audios": [_wav_bytes(11520, 24000, f) for f in (100, 150, 200, 250, 300, 350)],
    }
    conv = process_seedomni_example(example, source_name="duplexomni_time_slice")[0]["conversation_list"]
    user_audios = [item for item in conv if item.type == "audio" and item.role == "user"]
    assistant_audios = [item for item in conv if item.type == "audio" and item.role == "assistant"]
    assert len(user_audios) == 3
    assert len(assistant_audios) == 2
    assert [item.meta[DUPLEX_SLICE_META_KEY]["assistant_idx"] for item in assistant_audios] == [0, 1]
