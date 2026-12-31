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

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_transform import process_sample_qwen_audio_jev
from veomni.models.transformers.qwen_audio_jev.modeling_qwen_audio_jev import AUDIO_INPUT_INDEX, IGNORE_INDEX


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

_SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>", "<decide>"]
_CHAR_OFFSET = 800000
_AUDIO_PAD_TEXT = "<audio_pad>"


class _StubTokenizer:
    """Character-level tokenizer that keeps the special tokens intact."""

    def __init__(self, root: str):
        self.name_or_path = root
        self._special = {token: index for index, token in enumerate(_SPECIAL_TOKENS)}
        self._special_re = re.compile("|".join(re.escape(token) for token in _SPECIAL_TOKENS))

    def convert_tokens_to_ids(self, token: str):
        return self._special.get(token)

    def encode(self, text: str, add_special_tokens: bool = True):
        ids, cursor = [], 0
        for match in self._special_re.finditer(text):
            ids.extend(_CHAR_OFFSET + ord(char) for char in text[cursor : match.start()])
            ids.append(self._special[match.group()])
            cursor = match.end()
        return ids + [_CHAR_OFFSET + ord(char) for char in text[cursor:]]

    def decode(self, ids) -> str:
        names = {value: name for name, value in self._special.items()}
        return "".join(
            _AUDIO_PAD_TEXT
            if int(token) == AUDIO_INPUT_INDEX
            else names[int(token)]
            if int(token) in names
            else chr(int(token) - _CHAR_OFFSET)
            for token in ids
        )


class _NoDecideTokenizer(_StubTokenizer):
    def convert_tokens_to_ids(self, token: str):
        return None if token == "<decide>" else self._special.get(token)


@pytest.fixture
def audio_env(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    pytest.importorskip("librosa")

    def write(name: str, seconds: float) -> str:
        time = np.arange(int(seconds * 16000)) / 16000.0
        soundfile.write(str(tmp_path / name), (0.2 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32), 16000)
        return name

    np.savez(tmp_path / "mel_filters.npz", mel_128=np.full((128, 201), 1.0 / 201, dtype=np.float32))
    return SimpleNamespace(root=tmp_path, tokenizer=_StubTokenizer(str(tmp_path)), wav=write)


def _request(task: str = "choice", **overrides) -> dict:
    request = {"task": task, "question": "q", "audio": ["clip.wav"], **overrides}
    if task == "choice":
        request.setdefault("criteria", ["dog", "rain"])
    elif task == "score":
        request.setdefault("criteria", ["bad", "fair", "good"])
    return request


def _choice_row(audio: str, **overrides) -> dict:
    row = {
        "id": "clip-1",
        "split": "train",
        "request": _request(
            question="Which sound is most prominent in audio_0?", audio=[audio], criteria=["dog", "rain"]
        ),
        "target": "rain",
    }
    row.update(overrides)
    return row


def _run_transform(audio_env, row, **kwargs):
    kwargs.setdefault("max_seq_len", 2048)
    kwargs.setdefault("mel_filters_path", str(audio_env.root / "mel_filters.npz"))
    kwargs.setdefault("audio_root", str(audio_env.root))
    tokenizer = kwargs.pop("tokenizer", audio_env.tokenizer)
    return process_sample_qwen_audio_jev(row, tokenizer=tokenizer, **kwargs)[0]


def test_qwen_audio_jev_transform_packs_upstream_choice_prompt(audio_env):
    audio = audio_env.wav("clip.wav", 0.32)
    sample = _run_transform(audio_env, _choice_row(audio))
    expected_system = (
        "You are an audio decision model. Base each answer on the supplied audio.\n\n"
        '{"state":{"audio":[{"id":"audio_0","role":"input"}]},"model":"qwen-audio-jev",'
        '"questions":{"q1":{"type":"choice","instructions":"Which sound is most prominent in audio_0?",'
        '"criteria":{"dog":"dog","rain":"rain"}}}}'
    )
    expected_text = (
        f"<|im_start|>system\n{expected_system}<|im_end|>\n<|im_start|>user\n"
        f"<|audio_start|>{_AUDIO_PAD_TEXT * 2}<|audio_end|><decide>"
    )
    assert audio_env.tokenizer.decode(sample["input_ids"]) == expected_text
    length = sample["input_ids"].numel()
    assert sample["audio_spans"].tolist() == [[length - 4, 2]]
    assert torch.equal(sample["labels"], torch.full_like(sample["input_ids"], IGNORE_INDEX))
    assert torch.equal(sample["attention_mask"], torch.ones_like(sample["input_ids"]))
    assert sample["choice_labels"].tolist() == [1] and sample["choice_counts"].tolist() == [2]
    assert sample["jev_labels"].tolist() == [0] and sample["score_counts"].tolist() == [0]
    assert sample["noul_labels"].item() == IGNORE_INDEX and sample["score_labels"].item() == IGNORE_INDEX
    assert sample["audio_features"].shape == (32, 128) and torch.isfinite(sample["audio_features"]).all()
    assert sample["audio_feature_lengths"].tolist() == [32]


def test_qwen_audio_jev_transform_handles_noul_score_and_paired_audio(audio_env):
    audio_a, audio_b = audio_env.wav("a.wav", 0.32), audio_env.wav("b.wav", 0.56)
    noul = _run_transform(
        audio_env, {"id": "n-1", "split": "train", "request": _request("noul", audio=[audio_a]), "target": 1}
    )
    assert '"criteria":{"true":"The proposition in the question is true."' in audio_env.tokenizer.decode(
        noul["input_ids"]
    )
    assert noul["noul_labels"].item() == 1.0
    assert noul["choice_labels"].item() == IGNORE_INDEX and noul["score_labels"].item() == IGNORE_INDEX

    score = _run_transform(
        audio_env,
        {
            "id": "s-1",
            "split": "train",
            "request": _request("score", audio=[audio_a, audio_b], audio_roles=["reference", "comparison"]),
            "target": 1.25,
        },
        window_size=64,
        frames_per_token=8,
    )
    text = audio_env.tokenizer.decode(score["input_ids"])
    assert '"state":{"audio":[{"id":"audio_0","role":"reference"},{"id":"audio_1","role":"comparison"}]}' in text
    assert (
        f"<|audio_start|>{_AUDIO_PAD_TEXT * 4}<|audio_end|><|audio_start|>{_AUDIO_PAD_TEXT * 7}<|audio_end|><decide>"
        in text
    )
    last = score["input_ids"].numel() - 2
    assert score["audio_spans"].tolist() == [[last - 13, 4], [last - 7, 7]]
    assert score["audio_feature_lengths"].tolist() == [32, 56]
    assert score["audio_features"].shape == (88, 128) and score["audio_num_attachments"].tolist() == [2]
    assert score["score_labels"].item() == pytest.approx(1.25) and score["score_counts"].tolist() == [3]
    assert score["noul_labels"].item() == IGNORE_INDEX and score["choice_labels"].item() == IGNORE_INDEX


def test_qwen_audio_jev_transform_handles_arrow_nulls_and_per_row_criteria(audio_env):
    audio = audio_env.wav("clip.wav", 0.32)
    row = _choice_row(audio)
    row["request"].update({"type": None, "instructions": None, "range": None, "question_id": None})
    sample = _run_transform(audio_env, row)
    assert '"questions":{"q1":{"type":"choice"' in audio_env.tokenizer.decode(sample["input_ids"])
    assert sample["choice_counts"].tolist() == [2]
    assert _run_transform(audio_env, {k: v for k, v in _choice_row(audio).items() if k != "split"})[
        "choice_labels"
    ].tolist() == [1]
    assert _run_transform(audio_env, dict(_choice_row(audio), split=None))["choice_labels"].tolist() == [1]

    noul = _run_transform(
        audio_env,
        {
            "id": "n-arrow",
            "split": "train",
            "request": _request("noul", criteria=None, audio_roles=None),
            "target": 0.5,
        },
    )
    assert '"criteria":{"true":"The proposition in the question is true."' in audio_env.tokenizer.decode(
        noul["input_ids"]
    )
    assert noul["noul_labels"].item() == 0.5

    records = _run_transform(
        audio_env,
        {
            "id": "rec",
            "split": "train",
            "request": _request(
                criteria=[{"name": "cat", "description": "Cat"}, {"name": "bird", "description": "Bird"}]
            ),
            "target": "bird",
        },
    )
    assert records["choice_labels"].tolist() == [1] and records["choice_counts"].tolist() == [2]
    assert '"criteria":{"cat":"Cat","bird":"Bird"}' in audio_env.tokenizer.decode(records["input_ids"])

    string_row = _choice_row(audio)
    string_row["request"]["criteria"] = '{"dog":"Dog","rain":"Rain"}'
    string_row["target"] = "dog"
    encoded_string = _run_transform(audio_env, string_row)
    assert encoded_string["choice_labels"].tolist() == [0] and encoded_string["choice_counts"].tolist() == [2]


@pytest.mark.parametrize(
    ("row_overrides", "kwargs", "match"),
    [
        ({"split": "validation"}, {}, "split=train"),
        ({"request": _request("noul", streaming=True)}, {}, "Streaming"),
        ({"request": _request(audio=["missing.wav"])}, {}, "missing or empty"),
        ({"target": "cat"}, {}, "exact criteria key"),
        ({"request": _request("noul"), "target": 2}, {}, "target must be finite"),
        ({"request": _request("score", criteria=["only"]), "target": 0}, {}, "2-10 ordered"),
        ({"request": _request(extra=1)}, {}, "Unknown request fields"),
        ({"request": _request(question="q <decide>")}, {}, "reserved decision"),
        ({"request": _request(criteria={"dog": "Dog", "rain": "Rain"}), "target": "dog"}, {}, "Raw mapping-form"),
        ({"request": _request(type="noul")}, {}, "Conflicting"),
        ({}, {"max_seq_len": 32}, "Audio packing failed"),
        ({}, {"mel_filters_path": "missing.npz"}, "mel_filters.npz"),
        ({}, {"bad_tokenizer": True}, "<decide> as one trained token"),
    ],
)
def test_qwen_audio_jev_transform_rejects_invalid_rows(audio_env, row_overrides, kwargs, match):
    audio = audio_env.wav("clip.wav", 0.32)
    row = _choice_row(audio)
    row.update(row_overrides)
    if "request" in row_overrides and "audio" in row["request"]:
        row["request"] = dict(
            row["request"], audio=[audio if path == "clip.wav" else path for path in row["request"]["audio"]]
        )
    kwargs = dict(kwargs)
    if kwargs.pop("bad_tokenizer", False):
        kwargs["tokenizer"] = _NoDecideTokenizer(str(audio_env.root))
    with pytest.raises(ValueError, match=match):
        _run_transform(audio_env, row, **kwargs)
