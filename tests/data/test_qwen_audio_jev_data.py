# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Qwen-Audio-3.1-Jev data transform and packed-metadata tests."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_collator import MainCollator
from veomni.data.data_transform import process_sample_qwen_audio_jev
from veomni.models.transformers.qwen_audio_jev.modeling_qwen_audio_jev import (
    AUDIO_INPUT_INDEX,
    IGNORE_INDEX,
    QwenAudioJevForAudioDecision,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>", "<decide>"]
_CHAR_OFFSET = 800000
_AUDIO_PAD_TEXT = "<audio_pad>"


class _StubTokenizer:
    """Deterministic character-level tokenizer that preserves special tokens and text."""

    def __init__(self, root: str):
        self.name_or_path = root
        self._special = {token: index for index, token in enumerate(_SPECIAL_TOKENS)}
        self._special_re = re.compile("|".join(re.escape(token) for token in _SPECIAL_TOKENS))

    def get_vocab(self):
        return dict(self._special)

    def convert_tokens_to_ids(self, token: str):
        return self._special.get(token)

    def encode(self, text: str, add_special_tokens: bool = True):
        ids = []
        cursor = 0
        for match in self._special_re.finditer(text):
            ids.extend(_CHAR_OFFSET + ord(char) for char in text[cursor : match.start()])
            ids.append(self._special[match.group()])
            cursor = match.end()
        ids.extend(_CHAR_OFFSET + ord(char) for char in text[cursor:])
        return ids

    def decode(self, ids) -> str:
        pieces = []
        for token in ids:
            token = int(token)
            if token == AUDIO_INPUT_INDEX:
                pieces.append(_AUDIO_PAD_TEXT)
            elif token in self._special.values():
                pieces.append(next(name for name, value in self._special.items() if value == token))
            elif token >= _CHAR_OFFSET:
                pieces.append(chr(token - _CHAR_OFFSET))
            else:
                raise AssertionError(f"unexpected token id {token}")
        return "".join(pieces)


class _NoDecideTokenizer(_StubTokenizer):
    def convert_tokens_to_ids(self, token: str):
        if token == "<decide>":
            return None
        return self._special.get(token)


@pytest.fixture
def audio_env(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    pytest.importorskip("librosa")

    def _write(name: str, seconds: float) -> str:
        samples = int(seconds * 16000)
        time = np.arange(samples) / 16000.0
        waveform = (0.2 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32)
        path = tmp_path / name
        soundfile.write(str(path), waveform, 16000)
        return name

    np.savez(
        tmp_path / "mel_filters.npz",
        mel_128=np.full((128, 201), 1.0 / 201, dtype=np.float32),
    )
    return SimpleNamespace(
        root=tmp_path,
        tokenizer=_StubTokenizer(str(tmp_path)),
        wav=_write,
    )


def _choice_row(audio: str, **overrides) -> dict:
    row = {
        "id": "clip-1",
        "split": "train",
        "request": {
            "task": "choice",
            "question": "Which sound is most prominent in audio_0?",
            "criteria": ["dog", "rain"],
            "audio": [audio],
        },
        "target": "rain",
    }
    row.update(overrides)
    return row


def _run_transform(audio_env, row, **kwargs):
    kwargs.setdefault("max_seq_len", 2048)
    kwargs.setdefault("mel_filters_path", str(audio_env.root / "mel_filters.npz"))
    kwargs.setdefault("audio_root", str(audio_env.root))
    return process_sample_qwen_audio_jev(row, tokenizer=audio_env.tokenizer, **kwargs)[0]


def test_qwen_audio_jev_transform_packs_upstream_choice_prompt(audio_env):
    audio = audio_env.wav("clip.wav", 0.32)
    sample = _run_transform(audio_env, _choice_row(audio))

    frames = 0.32 * 16000 / 160
    assert frames == 32
    token_count = 2  # ceil(32 / 16) with the default frames_per_token=16
    expected_system = (
        "You are an audio decision model. Base each answer on the supplied audio.\n\n"
        '{"state":{"audio":[{"id":"audio_0","role":"input"}]},"model":"qwen-audio-jev",'
        '"questions":{"q1":{"type":"choice","instructions":"Which sound is most prominent in audio_0?",'
        '"criteria":{"dog":"dog","rain":"rain"}}}}'
    )
    expected_text = (
        f"<|im_start|>system\n{expected_system}<|im_end|>\n<|im_start|>user\n"
        f"<|audio_start|>{_AUDIO_PAD_TEXT * token_count}<|audio_end|><decide>"
    )
    assert audio_env.tokenizer.decode(sample["input_ids"]) == expected_text
    assert sample["input_ids"].numel() == sample["audio_sample_length"].item()
    assert sample["audio_spans"].tolist() == [[sample["input_ids"].numel() - token_count - 2, token_count]]
    assert sample["position_ids"].tolist() == list(range(sample["input_ids"].numel()))
    assert torch.equal(sample["labels"], torch.full_like(sample["input_ids"], IGNORE_INDEX))
    assert torch.equal(sample["attention_mask"], torch.ones_like(sample["input_ids"]))
    assert sample["choice_labels"].tolist() == [1]
    assert sample["choice_counts"].tolist() == [2]
    assert sample["jev_labels"].tolist() == [0]
    assert sample["noul_labels"].item() == IGNORE_INDEX
    assert sample["score_labels"].item() == IGNORE_INDEX
    assert sample["score_counts"].tolist() == [0]
    assert sample["audio_features"].shape == (32, 128)
    assert torch.isfinite(sample["audio_features"]).all()
    assert sample["audio_feature_lengths"].tolist() == [32]
    assert sample["audio_num_attachments"].tolist() == [1]


def test_qwen_audio_jev_transform_handles_noul_score_and_paired_audio(audio_env):
    audio_a = audio_env.wav("a.wav", 0.32)
    audio_b = audio_env.wav("b.wav", 0.56)

    noul_row = {
        "id": "noul-1",
        "split": "train",
        "request": {
            "task": "noul",
            "question": "Is the audio speech?",
            "audio": [audio_a],
        },
        "target": 1,
    }
    noul = _run_transform(audio_env, noul_row)
    text = audio_env.tokenizer.decode(noul["input_ids"])
    assert (
        '"criteria":{"true":"The proposition in the question is true.","false":"The proposition in the question is false."}'
        in text
    )
    assert noul["noul_labels"].item() == 1.0
    assert noul["choice_labels"].item() == IGNORE_INDEX
    assert noul["score_labels"].item() == IGNORE_INDEX

    score_row = {
        "id": "score-1",
        "split": "train",
        "request": {
            "task": "score",
            "question": "Rate the quality.",
            "criteria": ["bad", "fair", "good"],
            "audio": [audio_a, audio_b],
            "audio_roles": ["reference", "comparison"],
        },
        "target": 1.25,
    }
    score = _run_transform(audio_env, score_row, window_size=64, frames_per_token=8)
    text = audio_env.tokenizer.decode(score["input_ids"])
    assert '"state":{"audio":[{"id":"audio_0","role":"reference"},{"id":"audio_1","role":"comparison"}]}' in text
    assert (
        f"<|audio_start|>{_AUDIO_PAD_TEXT * 4}<|audio_end|><|audio_start|>{_AUDIO_PAD_TEXT * 7}<|audio_end|><decide>"
        in text
    )
    last = score["input_ids"].numel() - 2
    assert score["audio_spans"].tolist() == [[last - 7 - 2 - 4, 4], [last - 7, 7]]
    assert score["audio_feature_lengths"].tolist() == [32, 56]
    assert score["audio_features"].shape == (88, 128)
    assert score["audio_num_attachments"].tolist() == [2]
    assert score["score_labels"].item() == pytest.approx(1.25)
    assert score["score_counts"].tolist() == [3]
    assert score["noul_labels"].item() == IGNORE_INDEX
    assert score["choice_labels"].item() == IGNORE_INDEX


def test_qwen_audio_jev_transform_handles_arrow_nulls_and_per_row_criteria(audio_env):
    audio = audio_env.wav("clip.wav", 0.32)
    # datasets/Arrow fills nested keys that other rows define with None.
    row = _choice_row(audio)
    row["request"].update({"type": None, "instructions": None, "range": None, "question_id": None})
    sample = _run_transform(audio_env, row)
    assert '"questions":{"q1":{"type":"choice"' in audio_env.tokenizer.decode(sample["input_ids"])
    assert sample["choice_counts"].tolist() == [2]

    noul_row = {
        "id": "noul-arrow",
        "split": "train",
        "request": {
            "task": "noul",
            "question": "Is it speech?",
            "criteria": None,
            "audio": [audio],
            "audio_roles": None,
        },
        "target": 0.5,
    }
    noul = _run_transform(audio_env, noul_row)
    assert '"criteria":{"true":"The proposition in the question is true."' in audio_env.tokenizer.decode(
        noul["input_ids"]
    )
    assert noul["noul_labels"].item() == 0.5

    # Per-row option sets stay intact with list-of-records or JSON-string criteria.
    records_row = {
        "id": "records",
        "split": "train",
        "request": {
            "task": "choice",
            "question": "Which sound?",
            "criteria": [
                {"name": "cat", "description": "Cat"},
                {"name": "bird", "description": "Bird"},
            ],
            "audio": [audio],
        },
        "target": "bird",
    }
    records = _run_transform(audio_env, records_row)
    assert records["choice_labels"].tolist() == [1]
    assert records["choice_counts"].tolist() == [2]
    assert '"criteria":{"cat":"Cat","bird":"Bird"}' in audio_env.tokenizer.decode(records["input_ids"])

    string_row = _choice_row(audio)
    string_row["request"]["criteria"] = '{"dog":"Dog","rain":"Rain"}'
    string_row["target"] = "dog"
    encoded_string = _run_transform(audio_env, string_row)
    assert encoded_string["choice_labels"].tolist() == [0]
    assert encoded_string["choice_counts"].tolist() == [2]

    # A raw mapping-form criteria can gain keys from other Arrow rows; reject it
    # and require a per-row representation (list or JSON-encoded string).
    dict_row = _choice_row(audio)
    dict_row["request"]["criteria"] = {"dog": "Dog", "rain": "Rain"}
    with pytest.raises(ValueError, match="Raw mapping-form Choice criteria"):
        _run_transform(audio_env, dict_row)

    conflict_row = _choice_row(audio)
    conflict_row["request"]["type"] = "noul"
    with pytest.raises(ValueError, match="Conflicting"):
        _run_transform(audio_env, conflict_row)


@pytest.mark.parametrize(
    ("row_overrides", "match"),
    [
        ({"split": "validation"}, "split=train"),
        ({"request": {"task": "noul", "question": "q", "audio": ["clip.wav"], "streaming": True}}, "Streaming"),
        (
            {"request": {"task": "choice", "question": "q", "criteria": ["dog", "rain"], "audio": ["missing.wav"]}},
            "missing or empty",
        ),
        ({"target": "cat"}, "exact criteria key"),
        ({"request": {"task": "noul", "question": "q", "audio": ["clip.wav"]}, "target": 2}, "target must be finite"),
        (
            {"request": {"task": "score", "question": "q", "criteria": ["only"], "audio": ["clip.wav"]}, "target": 0},
            "2-10 ordered",
        ),
        (
            {
                "request": {
                    "task": "choice",
                    "question": "q",
                    "criteria": ["dog", "rain"],
                    "audio": ["clip.wav"],
                    "extra": 1,
                }
            },
            "Unknown request fields",
        ),
        (
            {
                "request": {
                    "task": "choice",
                    "question": "q <decide>",
                    "criteria": ["dog", "rain"],
                    "audio": ["clip.wav"],
                }
            },
            "reserved decision",
        ),
    ],
)
def test_qwen_audio_jev_transform_rejects_invalid_rows(audio_env, row_overrides, match):
    audio = audio_env.wav("clip.wav", 0.32)
    row = _choice_row(audio)
    row.update(row_overrides)
    if "request" in row_overrides and "audio" in row["request"]:
        row["request"] = dict(
            row["request"], audio=[audio if path == "clip.wav" else path for path in row["request"]["audio"]]
        )
    with pytest.raises(ValueError, match=match):
        _run_transform(audio_env, row)


def test_qwen_audio_jev_transform_checks_length_and_decision_token(audio_env):
    audio = audio_env.wav("clip.wav", 0.32)
    with pytest.raises(ValueError, match="Audio packing failed"):
        _run_transform(audio_env, _choice_row(audio), max_seq_len=32)

    row = _choice_row(audio)
    with pytest.raises(ValueError, match="<decide> as one trained token"):
        process_sample_qwen_audio_jev(
            row,
            tokenizer=_NoDecideTokenizer(str(audio_env.root)),
            max_seq_len=2048,
            mel_filters_path=str(audio_env.root / "mel_filters.npz"),
            audio_root=str(audio_env.root),
        )
    with pytest.raises(ValueError, match="mel_filters.npz"):
        _run_transform(audio_env, row, mel_filters_path=str(audio_env.root / "missing.npz"))


def test_qwen_audio_jev_packed_collation_builds_metadata(monkeypatch, audio_env):
    monkeypatch.setattr(
        "veomni.data.data_collator.get_parallel_state",
        lambda: SimpleNamespace(sp_enabled=False, sp_size=1, sp_rank=0, cp_enabled=False, ulysses_enabled=False),
    )
    audio_short = audio_env.wav("short.wav", 0.32)
    audio_long = audio_env.wav("long.wav", 0.64)
    first = _run_transform(audio_env, _choice_row(audio_short), window_size=64, frames_per_token=8)
    second_row = {
        "id": "clip-2",
        "split": "train",
        "request": {
            "task": "noul",
            "question": "Is the audio speech?",
            "audio": [audio_long],
        },
        "target": 0,
    }
    second = _run_transform(audio_env, second_row, window_size=64, frames_per_token=8)
    collator = MainCollator(
        data_collate_info=QwenAudioJevForAudioDecision.get_extra_collate_infos(None),
        metadata_collate_func=QwenAudioJevForAudioDecision.get_metadata_collate_func(
            SimpleNamespace(
                config=SimpleNamespace(
                    audio_config={"window_size": 64, "adaptor_downsample_rate": 2},
                    max_choice_options=8,
                    max_score_levels=4,
                )
            )
        ),
    )
    batch = collator([first, second])

    metadata = batch["multimodal_metadata"]
    first_length = first["input_ids"].numel()
    second_length = second["input_ids"].numel()
    assert metadata["decision_positions"] == [first_length - 1, first_length + second_length - 1]
    assert metadata["feature_beg"] == [
        first["audio_spans"][0, 0].item(),
        first_length + second["audio_spans"][0, 0].item(),
    ]
    assert metadata["feature_len"] == [4, 8]
    assert metadata["speech_lengths"].tolist() == [32, 64]
    assert metadata["speech_features"].shape == (2, 64, 128)
    assert torch.equal(metadata["speech_features"][0, 32:], torch.zeros(32, 128))
    assert torch.equal(metadata["speech_features"][1], second["audio_features"])
    assert "audio_features" not in batch and "audio_spans" not in batch
    assert batch["choice_labels"].tolist() == [1, IGNORE_INDEX]
    assert batch["choice_counts"].tolist() == [2, 0]
    assert batch["jev_labels"].tolist() == [0, 0]
    assert batch["noul_labels"].tolist() == [float(IGNORE_INDEX), 0.0]
    assert batch["score_counts"].tolist() == [0, 0]
    assert batch["attention_mask"].shape == (1, first_length + second_length)
    assert batch["cu_seq_lens_q"].tolist() == [0, first_length, first_length + second_length]
