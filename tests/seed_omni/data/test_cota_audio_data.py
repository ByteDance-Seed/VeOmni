"""Audio MCQ data: the ESC-50 / CoTA preprocessors and the shard converter.

Two halves, because the contract spans both:

* the SeedOmni preprocessors in ``veomni/data/seed_omni/preprocess/audio_choice.py``
  turn a prepared row into a conversation carrier — one audio span per human
  turn, the question text after it, and the answer on the assistant turn (with
  CoTA's reasoning on ``meta["reasoning_content"]``, which is where the
  DeepSeek-V4.1 chat template reads the text it puts inside its think block);
* ``scripts/multimodal/convert_data/audio_mcq_to_parquet.py`` builds those rows
  for CoTA, ESC-50, and MMAU-mini — preserving each clip's native sampling rate,
  splitting by clip hash or official fold, rebalancing options per clip, and
  rewriting every in-reasoning reference to follow.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import pathlib

import numpy as np
import pytest
import soundfile

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.seed_omni.preprocess import (
    SEED_OMNI_PREPROCESSOR_REGISTRY,
    cota_choice_chat_preprocess,
    cota_choice_preprocess,
    esc50_choice_chat_preprocess,
    esc50_choice_preprocess,
)
from veomni.data.seed_omni.seedomni_transform import _build_conversation_list, process_seedomni_example
from veomni.data.seed_omni.utils.audio import AUDIO_METADATA_KEY


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

CONVERT_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3] / "scripts" / "multimodal" / "convert_data" / "audio_mcq_to_parquet.py"
)

ESC_QUESTION = "Which of the following sound events is present?\n(A) breathing\n(B) dog\n(C) cat\n(D) mouse_click"
COTA_QUESTION = "Which scenario fits?\n(a) Formal\n(b) Lighthearted\n(c) Somber\n(d) Heated"
COTA_ASSISTANT = (
    "<THINK><PLANNING>compare the options</PLANNING><CAPTION>a calm voice</CAPTION>"
    "<REASONING>I choose (b).</REASONING></THINK><RESPONSE>The answer is B.</RESPONSE>"
)


def _convert_module():
    """Import ``scripts/multimodal/convert_data/audio_mcq_to_parquet.py``."""
    spec = importlib.util.spec_from_file_location("audio_mcq_to_parquet", CONVERT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wav(samples, rate: int) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, np.asarray(samples, dtype=np.float32), rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _write_parquet(pyarrow, records: list[dict], path: pathlib.Path):
    """Write ``records`` as one parquet shard, inferring the schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pyarrow.parquet.write_table(pyarrow.Table.from_pylist(records), path)
    return path


# ── preprocessor contract ─────────────────────────────────────────────────────


def test_esc50_puts_the_clip_before_the_question_it_answers():
    """The audio span precedes the text, so the instruction the model reads comes
    after the sound it is about."""
    conversations = [
        {"from": "human", "value": f"<audio>{ESC_QUESTION}"},
        {"from": "gpt", "value": "B"},
    ]
    constructed, media = esc50_choice_preprocess(conversations, {"audios": [b"wav"]})

    assert media == {"audio": [b"wav"]}
    assert constructed == [
        ["user", ("audio", None, {"thinking_mode": "chat"}), ("text", ESC_QUESTION)],
        ["assistant", ("text", "B", {"thinking_mode": "chat"})],
    ]


def test_cota_keeps_the_reasoning_on_the_assistant_turn():
    """The chain of thought rides in ``meta``, not in the answer text: that is the
    key the chat template renders inside ``think``, so the target stays
    "reason first, then answer" rather than the reasoning becoming ordinary
    supervised text."""
    conversations = [
        {"from": "human", "value": f"<audio>{COTA_QUESTION}"},
        {"from": "gpt", "value": "B", "reasoning_content": "Planning: I hear a calm voice."},
    ]
    constructed, media = cota_choice_preprocess(conversations, {"audios": [b"wav"]})

    assert media == {"audio": [b"wav"]}
    assert constructed[0] == ["user", ("audio", None, {"thinking_mode": "thinking"}), ("text", COTA_QUESTION)]
    assert constructed[1] == [
        "assistant",
        ("text", "B", {"thinking_mode": "thinking", "reasoning_content": "Planning: I hear a calm voice."}),
    ]


def test_cota_refuses_a_row_without_reasoning():
    """A row with no reasoning is not a worse version of this sample — it is a
    different one. Training it silently would only surface later as a model that
    stopped reasoning."""
    with pytest.raises(ValueError, match="reasoning_content"):
        cota_choice_preprocess(
            [{"from": "human", "value": "<audio>q"}, {"from": "gpt", "value": "B"}],
            {"audios": [b"wav"]},
        )


@pytest.mark.parametrize("name", ["esc50_choice", "cota_choice"])
def test_an_audio_mcq_refuses_a_clip_count_mismatch(name):
    """Pairing is positional, so a count that does not match would attach the
    wrong clip — or leave one unused — without failing on its own."""
    preprocess = esc50_choice_preprocess if name == "esc50_choice" else cota_choice_preprocess
    conversations = [
        {"from": "human", "value": "<audio>q"},
        {"from": "gpt", "value": "B", "reasoning_content": "r"},
    ]
    with pytest.raises(ValueError, match=f"{name}: sample has 1 audio turn"):
        preprocess(conversations, {"audios": []})


@pytest.mark.parametrize("name", ["esc50_choice", "cota_choice", "esc50_choice_chat", "cota_choice_chat"])
def test_an_audio_mcq_refuses_an_unknown_speaker(name):
    preprocess = {
        "esc50_choice": esc50_choice_preprocess,
        "cota_choice": cota_choice_preprocess,
        "esc50_choice_chat": esc50_choice_chat_preprocess,
        "cota_choice_chat": cota_choice_chat_preprocess,
    }[name]
    with pytest.raises(ValueError, match=f"{name}: unexpected speaker"):
        preprocess(
            [{"from": "human", "value": "<audio>q"}, {"from": "system", "value": "be brief"}],
            {"audios": [b"wav"]},
        )


def test_chat_layouts_state_the_answer_in_natural_language():
    """A bare letter shifts the output distribution away from what the checkpoint
    emits under ``thinking_mode: chat``, and a short greedy decode then misses
    the answer in its first sentence."""
    esc_constructed, esc_media = esc50_choice_chat_preprocess(
        [{"from": "human", "value": ESC_QUESTION}, {"from": "gpt", "value": "B"}],
        {"audios": [b"wav"]},
    )
    assert esc_media == {"audio": [b"wav"]}
    assert esc_constructed[1] == [
        "assistant",
        ("text", "Based on the audio, the correct answer is **(B) dog**.", {"thinking_mode": "chat"}),
    ]

    cota_constructed, cota_media = cota_choice_chat_preprocess(
        [
            {"from": "human", "value": COTA_QUESTION},
            {
                "from": "gpt",
                "value": "B",
                "reasoning_content": "Planning: p\nSummary: Calm tone suggests lightheartedness. The answer is B.",
            },
        ],
        {"audios": [b"wav"]},
    )
    assert cota_media == {"audio": [b"wav"]}
    assert cota_constructed[1] == [
        "assistant",
        (
            "text",
            "Based on the audio, the correct answer is **(B) Lighthearted**.\n\nCalm tone suggests lightheartedness.",
            {"thinking_mode": "chat"},
        ),
    ]


def test_the_chat_layout_survives_the_conversation_carrier():
    """End to end through ``_build_conversation_list``: one audio item, then the
    question text, then the assistant sentence — the order each module reads."""
    conversations = [{"from": "human", "value": ESC_QUESTION}, {"from": "gpt", "value": "B"}]
    constructed, media_refs = esc50_choice_chat_preprocess(conversations, {"audios": [b"wav"]})
    items = _build_conversation_list(constructed, {"audio": [(b"clip", {})]})

    assert media_refs == {"audio": [b"wav"]}
    assert [(item.type, item.role) for item in items] == [
        ("audio", "user"),
        ("text", "user"),
        ("text", "assistant"),
    ]
    assert items[0].value == b"clip"
    assert items[2].value.startswith("Based on the audio")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("esc50_choice", esc50_choice_preprocess),
        ("esc50_choice_chat", esc50_choice_chat_preprocess),
        ("cota_choice", cota_choice_preprocess),
        ("cota_choice_chat", cota_choice_chat_preprocess),
    ],
)
def test_each_layout_is_reachable_by_its_source_name(name, expected):
    assert SEED_OMNI_PREPROCESSOR_REGISTRY[name] is expected


def test_the_thinking_mode_is_pinned_on_both_turns_of_each_layout():
    esc_conversations = [{"from": "human", "value": ESC_QUESTION}, {"from": "gpt", "value": "B"}]
    cota_conversations = [
        {"from": "human", "value": COTA_QUESTION},
        {"from": "gpt", "value": "B", "reasoning_content": "Planning: p"},
    ]
    expected = {
        "esc50_choice": "chat",
        "esc50_choice_chat": "chat",
        "cota_choice": "thinking",
        "cota_choice_chat": "chat",
    }
    preprocess = {
        "esc50_choice": esc50_choice_preprocess,
        "esc50_choice_chat": esc50_choice_chat_preprocess,
        "cota_choice": cota_choice_preprocess,
        "cota_choice_chat": cota_choice_chat_preprocess,
    }
    for name, mode in expected.items():
        conversations = cota_conversations if name.startswith("cota") else esc_conversations
        constructed, _ = preprocess[name](conversations, {"audios": [b"w"]})
        assert constructed[0][1][2] == {"thinking_mode": mode}, name
        assert constructed[1][1][2]["thinking_mode"] == mode, name


# ── CoTA shard converter ──────────────────────────────────────────────────────


def test_parse_row_splits_the_question_and_strips_the_think_tags():
    conv = _convert_module()
    parsed = conv.parse_cota_row(f"<audio>{COTA_QUESTION}", COTA_ASSISTANT)

    assert parsed["preamble"] == "Which scenario fits?"
    assert parsed["options"] == {"a": "Formal", "b": "Lighthearted", "c": "Somber", "d": "Heated"}
    assert parsed["letter"] == "b"
    assert parsed["reasoning"] == ("Planning: compare the options\nCaption: a calm voice\nReasoning: I choose (b).")


@pytest.mark.parametrize(
    "user,assistant,match",
    [
        ("<audio>no options here", f"{COTA_ASSISTANT}", "expected four \\(a\\)-\\("),
        (f"<audio>{COTA_QUESTION}", "no think block. The answer is A.", "no </THINK>"),
        (f"<audio>{COTA_QUESTION}", "<THINK><PLANNING>p</PLANNING></THINK>I am not sure.", "no 'the answer is X'"),
        (f"<audio>{COTA_QUESTION}", "<THINK>   </THINK>The answer is A.", "empty <THINK> body"),
    ],
    ids=["no-options", "no-think", "no-answer", "empty-think"],
)
def test_parse_row_names_why_a_row_cannot_be_used(user, assistant, match):
    conv = _convert_module()
    with pytest.raises(ValueError, match=match):
        conv.parse_cota_row(user, assistant)


def test_option_shuffle_moves_the_answer_and_rewrites_every_reference():
    conv = _convert_module()
    assistant = (
        "<THINK><PLANNING>compare the options</PLANNING>"
        "<REASONING>Option (b) fits, so option b is best.</REASONING>"
        "<SUMMARY>It sounds light. The answer is B.</SUMMARY></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>"
    )
    parsed = conv.parse_cota_row(f"<audio>{COTA_QUESTION}", assistant)
    source_text = parsed["options"]["b"]

    moved = 0
    for index in range(40):
        remapped = conv.remap_cota_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"].lower()
        moved += letter != "b"

        assert conv.OPTION_SPLIT_RE.findall(remapped["question"]) == ["a", "b", "c", "d"]
        for option in ("Formal", "Lighthearted", "Somber", "Heated"):
            assert option in remapped["question"]
        assert f"({letter}) {source_text}" in remapped["question"]
        assert f"({letter})" in remapped["reasoning"]
        assert f"option {letter}" in remapped["reasoning"]
        assert f"answer is {remapped['letter']}" in remapped["reasoning"]
        if letter != "b":
            assert "(b)" not in remapped["reasoning"]

    assert moved >= 20, moved


def test_reasoning_references_are_rewritten_in_every_spelling():
    conv = _convert_module()
    assistant = (
        "<THINK><PLANNING>compare</PLANNING>"
        "<REASONING>Option (B) fits, and [b] is the only one that does.</REASONING>"
        "<SUMMARY>It is option b. The answer is B.</SUMMARY></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>"
    )
    parsed = conv.parse_cota_row(f"<audio>{COTA_QUESTION}", assistant)

    for index in range(40):
        remapped = conv.remap_cota_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"]
        reasoning = remapped["reasoning"]
        assert f"({letter})" in reasoning
        assert f"[{letter.lower()}]" in reasoning
        assert f"option {letter.lower()}" in reasoning
        assert f"answer is {letter}" in reasoning
        if letter != "B":
            assert "(B)" not in reasoning
            assert "[b]" not in reasoning
            assert "option b" not in reasoning
            assert "answer is B" not in reasoning


@pytest.mark.parametrize("verdict", ["The answer is a dog.", "The answer is an apple."])
def test_the_verdict_parser_rejects_an_article(verdict):
    conv = _convert_module()
    with pytest.raises(ValueError, match="after </THINK>"):
        conv.parse_cota_row(
            f"<audio>{COTA_QUESTION}",
            f"<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>{verdict}</RESPONSE>",
        )


def test_bare_and_bracketed_verdicts_are_both_read():
    conv = _convert_module()
    for verdict, expected in [("The answer is A.", "a"), ("The answer is (b).", "b"), ("The answer is [c]", "c")]:
        parsed = conv.parse_cota_row(
            f"<audio>{COTA_QUESTION}", f"<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>{verdict}</RESPONSE>"
        )
        assert parsed["letter"] == expected, verdict


@pytest.mark.parametrize("verdict", ["The answer is A", "The answer is B", "The answer is d"])
def test_an_unpunctuated_verdict_inside_the_response_wrapper_is_read(verdict):
    conv = _convert_module()
    parsed = conv.parse_cota_row(
        f"<audio>{COTA_QUESTION}",
        f"<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>{verdict}</RESPONSE>",
    )
    assert parsed["letter"] == verdict[-1].lower()


def test_a_bare_verdict_is_read_without_the_response_wrapper():
    conv = _convert_module()
    parsed = conv.parse_cota_row(f"<audio>{COTA_QUESTION}", "<THINK><PLANNING>p</PLANNING></THINK>The answer is B")
    assert parsed["letter"] == "b"


def test_an_explained_verdict_in_the_reasoning_is_rewritten_with_the_shuffle():
    conv = _convert_module()
    assistant = (
        "<THINK><PLANNING>p</PLANNING>"
        "<REASONING>The answer is B because the voice is lighthearted.</REASONING></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>"
    )
    parsed = conv.parse_cota_row(f"<audio>{COTA_QUESTION}", assistant)

    moved = 0
    for index in range(40):
        remapped = conv.remap_cota_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"]
        reasoning = remapped["reasoning"]
        assert f"answer is {letter} because" in reasoning
        if letter != "B":
            moved += 1
            assert "answer is B" not in reasoning
    assert moved >= 20, moved


@pytest.mark.parametrize("prose", ["the answer is a dog", "the answer is an apple", "the answer is a lot lighter"])
def test_prose_after_answer_is_is_not_rewritten(prose):
    conv = _convert_module()
    parsed = conv.parse_cota_row(
        f"<audio>{COTA_QUESTION}",
        f"<THINK><REASONING>{prose}, so no.</REASONING></THINK><RESPONSE>The answer is B.</RESPONSE>",
    )
    for index in range(20):
        remapped = conv.remap_cota_options(parsed, seed=7, audio_sha=f"{index:064x}")
        assert prose in remapped["reasoning"], remapped["reasoning"]


def test_a_lower_case_letter_followed_by_prose_is_left_alone():
    conv = _convert_module()
    parsed = conv.parse_cota_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK><REASONING>the answer is b is what a careless reader assumes.</REASONING>"
        "</THINK><RESPONSE>The answer is B.</RESPONSE>",
    )
    for index in range(20):
        remapped = conv.remap_cota_options(parsed, seed=11, audio_sha=f"{index:064x}")
        assert "the answer is b is" in remapped["reasoning"], remapped["reasoning"]


def test_a_lower_case_punctuated_verdict_reference_is_rewritten():
    conv = _convert_module()
    parsed = conv.parse_cota_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK><REASONING>The answer is b.</REASONING></THINK><RESPONSE>The answer is B.</RESPONSE>",
    )

    moved = 0
    for index in range(40):
        remapped = conv.remap_cota_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"].lower()
        assert f"answer is {letter}." in remapped["reasoning"], remapped["reasoning"]
        if letter != "b":
            moved += 1
            assert "answer is b." not in remapped["reasoning"]
    assert moved >= 20, moved


def test_a_verdict_outside_the_wrapper_wins_over_one_inside_it():
    conv = _convert_module()
    for assistant, expected in [
        ("<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is B.</RESPONSE>The answer is C.", "c"),
        ("<THINK><PLANNING>p</PLANNING></THINK>The answer is C. <RESPONSE>The answer is B.</RESPONSE>", "c"),
        ("<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is B</RESPONSE>", "b"),
        ("<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is B.</RESPONSE>", "b"),
    ]:
        assert conv.parse_cota_row(f"<audio>{COTA_QUESTION}", assistant)["letter"] == expected, assistant


def test_reasoning_outside_the_section_tags_is_kept_in_order():
    conv = _convert_module()
    parsed = conv.parse_cota_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK>I hear a calm voice first. <PLANNING>p</PLANNING> then a pause "
        "<REASONING>r</REASONING> and finally a sigh.</THINK>The answer is B.",
    )
    assert parsed["reasoning"] == (
        "I hear a calm voice first.\nPlanning: p\nthen a pause\nReasoning: r\nand finally a sigh."
    )


def test_the_answer_parser_requires_a_letter_not_a_word():
    conv = _convert_module()
    with pytest.raises(ValueError, match="no 'the answer is X' after </THINK>"):
        conv.parse_cota_row(
            f"<audio>{COTA_QUESTION}",
            "<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is correct.</RESPONSE>",
        )


def test_the_answer_comes_from_the_response_not_the_reasoning():
    conv = _convert_module()
    with pytest.raises(ValueError, match="after </THINK>"):
        conv.parse_cota_row(
            f"<audio>{COTA_QUESTION}",
            "<THINK><REASONING>only (c) is plausible, the answer is c</REASONING></THINK>",
        )


def test_option_shuffle_is_reproducible_per_clip():
    conv = _convert_module()
    parsed = conv.parse_cota_row(f"<audio>{COTA_QUESTION}", COTA_ASSISTANT)
    first = conv.remap_cota_options(parsed, seed=42, audio_sha="a" * 64)
    again = conv.remap_cota_options(parsed, seed=42, audio_sha="a" * 64)
    other_seed = conv.remap_cota_options(parsed, seed=7, audio_sha="a" * 64)

    assert first == again
    assert first != other_seed


def test_the_split_is_a_function_of_the_clip_hash_so_a_clip_stays_on_one_side():
    conv = _convert_module()
    shas = [f"{index:064x}" for index in range(200)]
    splits = {sha: conv.split_of(sha, seed=42, val_ratio=0.2) for sha in shas}

    assert set(splits.values()) == {"train", "val"}
    assert all(conv.split_of(sha, seed=42, val_ratio=0.2) == split for sha, split in splits.items())
    val_fraction = sum(split == "val" for split in splits.values()) / len(shas)
    assert 0.1 < val_fraction < 0.32, val_fraction


def test_the_shard_round_trips_through_seedomni_transform_at_native_rate(tmp_path):
    """Converted rows feed straight into ``process_seedomni_example`` with native
    ``AudioMetadata.sampling_rate`` intact (no forced 16 kHz resampling)."""
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    frames = 4410  # 0.1 s at 44.1 kHz
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frames) / 44100)
    records = [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            "audio": {"bytes": _wav(tone[: frames - 10 * index], 44100)},
        }
        for index in range(10)
    ]
    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    prepared = tmp_path / "prepared"
    conv.build_cota([input_path], prepared, seed=42, val_ratio=0.3)

    row = pyarrow.parquet.read_table(prepared / "train" / "train-00000.parquet").to_pylist()[0]
    assert row["source_name"] == "cota_choice"
    items = process_seedomni_example(row)[0]["conversation_list"]
    audio_item = next(item for item in items if item.type == "audio")
    assistant_item = next(item for item in items if item.role == "assistant")

    assert audio_item.meta[AUDIO_METADATA_KEY].sampling_rate == 44100
    assert assistant_item.meta["thinking_mode"] == "thinking"
    assert "reasoning_content" in assistant_item.meta


def test_encoded_bytes_preserve_native_rate_and_container_verbatim():
    """Encoded audio bytes are validated and kept verbatim without resampling."""
    conv = _convert_module()

    frames = 4410  # 0.1 s at 44.1 kHz
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frames) / 44100)
    raw_wav = _wav(tone, 44100)
    out = conv.extract_clip_bytes({"bytes": raw_wav})

    assert out == raw_wav
    samples, rate = soundfile.read(io.BytesIO(out), dtype="float32")
    assert rate == 44100
    assert len(samples) == frames


def test_raw_array_column_is_encoded_at_its_native_rate():
    """HF ``{"array": [...], "sampling_rate": N}`` columns keep their declared rate."""
    conv = _convert_module()

    frames = 8000  # 1 s at 8 kHz
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frames) / 8000)
    wav_from_array = conv.extract_clip_bytes({"array": tone.tolist(), "sampling_rate": 8000})
    samples, rate = soundfile.read(io.BytesIO(wav_from_array), dtype="float32")

    assert rate == 8000
    assert len(samples) == frames
    assert np.allclose(samples, tone, atol=1e-4)


def test_converter_refuses_an_empty_clip():
    conv = _convert_module()
    with pytest.raises(ValueError, match="empty clip"):
        conv.extract_clip_bytes({"array": [], "sampling_rate": 16000})


def test_an_integer_waveform_is_refused_rather_than_rescaled():
    conv = _convert_module()
    with pytest.raises(ValueError, match="integer waveform"):
        conv.extract_clip_bytes({"array": [0, 12000, -12000], "sampling_rate": 16000})


def test_a_bare_waveform_must_declare_its_rate():
    conv = _convert_module()
    with pytest.raises(ValueError, match="declares no sampling_rate"):
        conv.extract_clip_bytes([0.0, 0.1, 0.2])


def test_an_undecodable_clip_is_dropped_rather_than_aborting_the_run(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    records = [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            "audio": {"bytes": _wav(0.2 * np.ones(1600 + 40 * index), 22050)},
        }
        for index in range(40)
    ]
    records.append(
        {"user": f"<audio>{COTA_QUESTION}", "assistant": COTA_ASSISTANT, "audio": {"bytes": b"ftypM4A\x00\x00"}}
    )

    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    manifest = conv.build_cota([input_path], tmp_path / "prepared", seed=42, val_ratio=0.5)

    assert sum(manifest["counts"].values()) == 40
    assert sum(manifest["dropped"].values()) == 1


# ── ESC-50 shard converter ────────────────────────────────────────────────────


def _esc50_records(categories: list[str], folds: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[dict]:
    records = []
    for fold in folds:
        for index, category in enumerate(categories):
            records.append(
                {
                    "audio": {"bytes": _wav(0.05 * np.ones(800 + 80 * index + 8 * fold), 44100)},
                    "category": category,
                    "filename": f"fold{fold}/{category}.wav",
                    "fold": fold,
                }
            )
    return records


def test_esc50_splits_on_its_official_folds_and_keeps_native_rate(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()
    categories = ["dog", "rain", "siren", "chirping", "engine"]

    records = _esc50_records(categories)
    input_path = _write_parquet(pyarrow, records, tmp_path / "esc50.parquet")
    prepared = tmp_path / "prepared"
    manifest = conv.build_esc50([input_path], prepared, seed=42)

    assert manifest["splits"]["train"]["rows"] == 4 * len(categories)
    assert manifest["splits"]["val"]["rows"] == len(categories)
    assert manifest["folds"] == {"train": [1, 2, 3, 4], "val": [5]}

    train = pyarrow.parquet.read_table(prepared / "train" / "train-00000.parquet").to_pylist()
    val = pyarrow.parquet.read_table(prepared / "val" / "val-00000.parquet").to_pylist()
    assert not ({row["audio_sha256"] for row in train} & {row["audio_sha256"] for row in val})

    assert {row["source_name"] for row in train + val} == {"esc50_choice"}
    assert {row["category"] for row in train + val} == set(categories)

    row = train[0]
    conversation = json.loads(row["conversations"])
    assert row["category"] in categories
    assert f"({row['answer_letter']}) {row['category']}" in conversation[0]["value"]
    assert conversation[1]["value"] == row["answer_letter"]
    options = [line for line in conversation[0]["value"].splitlines() if line.startswith("(")]
    assert len(options) == 4
    assert sum(row["category"] in line for line in options) == 1
    # ESC-50 native 44.1 kHz rate is preserved.
    _, rate = soundfile.read(io.BytesIO(row["audios"][0]), dtype="float32")
    assert rate == 44100


def test_the_esc50_option_shuffle_is_per_clip_and_reproducible():
    conv = _convert_module()
    categories = ["dog", "rain", "siren", "chirping", "engine", "footsteps"]
    records = _esc50_records(categories, folds=(1,))

    letters = [conv.build_esc50_row(record, categories, seed=42)[0]["answer_letter"] for record in records]
    assert letters == [conv.build_esc50_row(record, categories, seed=42)[0]["answer_letter"] for record in records]
    assert len(set(letters)) > 1, letters


def test_esc50_refuses_a_shard_too_small_to_ask_four_options():
    conv = _convert_module()
    categories = ["dog", "rain", "siren"]
    with pytest.raises(ValueError, match="three distinct distractors"):
        conv.build_esc50_row({"category": "dog", "filename": "a.wav", "fold": 1}, categories, seed=42)


# ── MMAU shard converter ──────────────────────────────────────────────────────


def test_mmau_moves_the_answer_letter_with_its_option():
    conv = _convert_module()
    row = {
        "instruction": "What can be heard?",
        "choices": ["(A) alpha", "(B) beta", "(C) gamma", "(D) delta"],
        "answer": "(A)",
    }
    for index in range(20):
        parsed = conv.parse_mmau_row(row, seed=42, audio_sha=f"{index:064x}")
        assert f"({parsed['letter']}) alpha" in parsed["question"]
        for text in ("alpha", "beta", "gamma", "delta"):
            assert text in parsed["question"]


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"choices": ["(A) a"]}, "expected between 2 and 26 choices"),
        ({"choices": ["(A) a", "(B) b", "(C) c", "(C) d"]}, "duplicate choice prefix"),
        ({"choices": ["a", "(B) b", "(C) c", "(D) d"]}, "missing its \\(A\\)-\\(D\\) prefix"),
        ({"answer": "cannot tell"}, "unparseable answer"),
    ],
    ids=["one-choice", "duplicate-prefix", "missing-prefix", "prose-answer"],
)
def test_mmau_names_why_a_row_cannot_be_used(patch, match):
    conv = _convert_module()
    row = {
        "instruction": "q",
        "choices": ["(A) a", "(B) b", "(C) c", "(D) d"],
        "answer": "(A)",
        **patch,
    }
    with pytest.raises(ValueError, match=match):
        conv.parse_mmau_row(row, seed=42, audio_sha="0" * 64)


@pytest.mark.parametrize("answer", ["A dog", "an apple", "(A) wrong", "(A) alpha", "A."])
def test_mmau_resolves_full_labeled_answer_and_rejects_mismatched_text(answer):
    conv = _convert_module()
    row = {"instruction": "q", "choices": ["(A) alpha", "(B) beta", "(C) gamma", "(D) delta"], "answer": answer}
    if answer in ("A.", "(A) alpha"):
        parsed = conv.parse_mmau_row(row, seed=42, audio_sha="f" * 64)
        assert parsed["letter"] in conv.LETTERS_UPPER
        assert f"({parsed['letter']}) alpha" in parsed["question"]
    else:
        with pytest.raises(ValueError, match="unparseable answer"):
            conv.parse_mmau_row(row, seed=42, audio_sha="f" * 64)


def test_mmau_supports_questions_with_more_than_four_choices():
    """Published MMAU-mini includes questions with up to 8 choices (A-H)."""
    conv = _convert_module()
    labels = "ABCDEFGH"
    row = {
        "instruction": "Which instrument plays?",
        "choices": [f"({label}) opt_{label}" for label in labels],
        "answer": "(F) opt_F",
    }
    for index in range(10):
        parsed = conv.parse_mmau_row(row, seed=42, audio_sha=f"{index:064x}")
        assert parsed["letter"] in labels
        assert f"({parsed['letter']}) opt_F" in parsed["question"]


@pytest.mark.parametrize("answer", ["(A)", "A", "(c)", "d)"])
def test_mmau_accepts_the_answer_letter_spellings_the_release_uses(answer):
    conv = _convert_module()
    row = {"instruction": "q", "choices": ["(A) a", "(B) b", "(C) c", "(D) d"], "answer": answer}
    parsed = conv.parse_mmau_row(row, seed=42, audio_sha="f" * 64)
    assert parsed["letter"] in conv.LETTERS_UPPER


def test_mmau_maps_the_answer_by_its_letter_not_its_list_position():
    conv = _convert_module()
    row = {
        "instruction": "What can be heard?",
        "choices": ["(B) beta", "(A) alpha", "(C) gamma", "(D) delta"],
        "answer": "(A)",
    }
    for index in range(20):
        parsed = conv.parse_mmau_row(row, seed=42, audio_sha=f"{index:064x}")
        assert f"({parsed['letter']}) alpha" in parsed["question"]


def test_mmau_keeps_a_non_string_attribute_out_of_the_table_write(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    def record(index: int, attributes) -> dict:
        return {
            "context": {"bytes": _wav(0.2 * np.ones(800 + 40 * index), 24000)},
            "instruction": f"clip {index}",
            "choices": [f"(A) a{index}", f"(B) b{index}", f"(C) c{index}", f"(D) d{index}"],
            "answer": "(B)",
            "other_attributes": attributes,
        }

    struct_input = _write_parquet(
        pyarrow,
        [record(0, {"category": 7, "task": "sound"}), record(1, {"category": 9, "task": "music"})],
        tmp_path / "struct.parquet",
    )
    manifest = conv.build_mmau(struct_input, tmp_path / "prepared", seed=42)

    assert manifest["rows"] == 2
    rows = pyarrow.parquet.read_table(tmp_path / "prepared" / "test-00000.parquet").to_pylist()
    assert [row["category"] for row in rows] == ["7", "9"]
    assert [row["task"] for row in rows] == ["sound", "music"]

    string_input = _write_parquet(
        pyarrow,
        [record(2, '{"category": "speech", "task": "speech"}'), record(3, "not json at all")],
        tmp_path / "string.parquet",
    )
    manifest = conv.build_mmau(string_input, tmp_path / "prepared_string", seed=42)

    assert manifest["rows"] == 2
    rows = pyarrow.parquet.read_table(tmp_path / "prepared_string" / "test-00000.parquet").to_pylist()
    assert rows[0]["category"] == "speech" and rows[0]["task"] == "speech"
    assert rows[1]["category"] is None and rows[1]["task"] is None


def test_mmau_writes_one_test_shard_and_counts_what_it_dropped(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    records = [
        {
            "context": {"bytes": _wav(0.2 * np.ones(800 + 40 * index), 24000)},
            "instruction": f"What can be heard in clip {index}?",
            "choices": [f"(A) a{index}", f"(B) b{index}", f"(C) c{index}", f"(D) d{index}"],
            "answer": "(A)",
            "other_attributes": {"category": "sound", "task": "sound"},
        }
        for index in range(4)
    ]
    records.append({**records[0], "context": {"bytes": _wav(0.2 * np.ones(999), 24000)}, "answer": "cannot tell"})

    input_path = _write_parquet(pyarrow, records, tmp_path / "mmau.parquet")
    prepared = tmp_path / "prepared"
    manifest = conv.build_mmau(input_path, prepared, seed=42)

    assert manifest["rows"] == 4
    assert manifest["dropped"] == {"unparseable answer": 1}
    rows = pyarrow.parquet.read_table(prepared / "test-00000.parquet").to_pylist()
    assert [row["source_name"] for row in rows] == ["mmau_mini"] * 4
    assert all(row["task"] == "sound" for row in rows)


def test_cota_keeps_every_question_about_one_clip_on_the_same_side(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    clip = _wav(0.2 * np.ones(1600), 22050)
    other_question = "Which mood is this?\n(a) Calm\n(b) Tense\n(c) Joyful\n(d) Sad"
    records = [
        {"user": f"<audio>{COTA_QUESTION}", "assistant": COTA_ASSISTANT, "audio": {"bytes": clip}},
        {"user": f"<audio>{other_question}", "assistant": COTA_ASSISTANT, "audio": {"bytes": clip}},
        {"user": f"<audio>{COTA_QUESTION}", "assistant": COTA_ASSISTANT, "audio": {"bytes": clip}},
    ]
    records += [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            "audio": {"bytes": _wav(0.2 * np.ones(1700 + 80 * index), 22050)},
        }
        for index in range(9)
    ]
    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    prepared = tmp_path / "prepared"
    manifest = conv.build_cota([input_path], prepared, seed=42, val_ratio=0.25)

    assert manifest["dropped"] == {"duplicate clip + question": 1}
    assert sum(manifest["counts"].values()) == 11
    assert manifest["audio_sha256_overlap"] == 0
    assert all(manifest["counts"].values()), manifest["counts"]

    train = pyarrow.parquet.read_table(prepared / "train" / "train-00000.parquet").to_pylist()
    val = pyarrow.parquet.read_table(prepared / "val" / "val-00000.parquet").to_pylist()
    train_shas = {row["audio_sha256"] for row in train}
    assert not (train_shas & {row["audio_sha256"] for row in val})

    shared_sha = hashlib.sha256(clip).hexdigest()
    assert sum(row["audio_sha256"] == shared_sha for row in train + val) == 2
    assert not (
        any(row["audio_sha256"] == shared_sha for row in train)
        and any(row["audio_sha256"] == shared_sha for row in val)
    )

    for row in train:
        conversation = json.loads(row["conversations"])
        reasoning = conversation[1]["reasoning_content"]
        assert conversation[1]["value"] == row["answer_letter"]
        if row["answer_letter"].lower() != "b":
            assert "(b)" not in reasoning


def test_cota_drops_null_text_columns_without_aborting(tmp_path):
    """Null ``user`` / ``assistant`` parquet cells must be counted and skipped, not raise AttributeError."""
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    records = [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            "audio": {"bytes": _wav(0.2 * np.ones(1600 + 40 * index), 16000)},
        }
        for index in range(10)
    ]
    records.append({"user": None, "assistant": COTA_ASSISTANT, "audio": {"bytes": _wav(0.2 * np.ones(1600), 16000)}})
    records.append(
        {"user": f"<audio>{COTA_QUESTION}", "assistant": None, "audio": {"bytes": _wav(0.2 * np.ones(1600), 16000)}}
    )

    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    manifest = conv.build_cota([input_path], tmp_path / "prepared", seed=42, val_ratio=0.4)

    assert sum(manifest["counts"].values()) == 10
    assert manifest["dropped"] == {"invalid user column": 1, "invalid assistant column": 1}


def test_lowercase_verdict_at_section_newline_boundary_is_rewritten():
    """``the answer is b\\nSummary: ...`` ends on a section boundary and must follow the shuffle."""
    conv = _convert_module()
    parsed = conv.parse_cota_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK><REASONING>So the answer is b</REASONING><SUMMARY>Light tone.</SUMMARY></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>",
    )

    moved = 0
    for index in range(40):
        remapped = conv.remap_cota_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"].lower()
        assert f"the answer is {letter}\nSummary:" in remapped["reasoning"], remapped["reasoning"]
        if letter != "b":
            moved += 1
            assert "the answer is b\nSummary:" not in remapped["reasoning"]
    assert moved >= 20, moved


def test_identical_waveforms_with_different_wav_metadata_share_clip_identity():
    """Two WAV containers with identical PCM samples and rate differing only in metadata
    chunks must yield the same clip identity so they cannot leak across train/val."""
    conv = _convert_module()
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(1600) / 16000).astype(np.float32)

    buf_a = io.BytesIO()
    soundfile.write(buf_a, tone, 16000, format="WAV", subtype="PCM_16")
    wav_a = buf_a.getvalue()

    buf_b = io.BytesIO()
    with soundfile.SoundFile(buf_b, mode="w", samplerate=16000, channels=1, format="WAV", subtype="PCM_16") as sf_out:
        sf_out.title = "different-metadata-tag"
        sf_out.write(tone)
    wav_b = buf_b.getvalue()

    assert wav_a != wav_b
    bytes_a, id_a = conv.extract_clip({"bytes": wav_a})
    bytes_b, id_b = conv.extract_clip({"bytes": wav_b})
    assert bytes_a == wav_a and bytes_b == wav_b
    assert id_a == id_b

    # A raw float array and the PCM_16 WAV encoded from it must also share identity.
    wav_from_array, id_from_array = conv.extract_clip({"array": tone, "sampling_rate": 16000})
    _, id_from_wav = conv.extract_clip({"bytes": wav_from_array})
    assert id_from_array == id_from_wav == id_a


def test_cota_empty_split_does_not_clobber_existing_shards(tmp_path):
    """If a rerun produces an empty split, existing train/val shards must remain untouched."""
    pyarrow = pytest.importorskip("pyarrow")
    conv = _convert_module()

    prepared = tmp_path / "prepared"
    (prepared / "train").mkdir(parents=True)
    (prepared / "val").mkdir(parents=True)
    sentinel_train = prepared / "train" / "train-00000.parquet"
    sentinel_val = prepared / "val" / "val-00000.parquet"
    sentinel_train.write_bytes(b"old-train")
    sentinel_val.write_bytes(b"old-val")

    # Single clip cannot populate both train and val.
    only_one = _write_parquet(
        pyarrow,
        [
            {
                "user": f"<audio>{COTA_QUESTION}",
                "assistant": COTA_ASSISTANT,
                "audio": {"bytes": _wav(0.2 * np.ones(1600), 16000)},
            }
        ],
        tmp_path / "one.parquet",
    )
    with pytest.raises(SystemExit, match="no rows for split"):
        conv.build_cota([only_one], prepared, seed=42, val_ratio=0.5)

    assert sentinel_train.read_bytes() == b"old-train"
    assert sentinel_val.read_bytes() == b"old-val"


def test_mapping_multisource_dataset_overrides_shard_source_name(tmp_path):
    """``build_interleave_dataset(..., datasets_type="mapping")`` must replace an
    existing ``source_name`` column instead of failing with a duplicate column error."""
    pyarrow = pytest.importorskip("pyarrow")
    yaml = pytest.importorskip("yaml")
    from veomni.data.dataset import build_interleave_dataset

    conv = _convert_module()
    records = [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            "audio": {"bytes": _wav(0.2 * np.ones(1600 + 40 * index), 22050)},
        }
        for index in range(10)
    ]
    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    prepared = tmp_path / "prepared"
    conv.build_cota([input_path], prepared, seed=42, val_ratio=0.3)

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "sources": [str(prepared / "train")],
                "names": ["cota_choice_chat"],
                "schedule": [{"schedule_type": "const", "weights": [1.0]}],
            }
        )
    )
    ds = build_interleave_dataset(
        str(data_yaml),
        datasets_type="mapping",
        transform=process_seedomni_example,
        seed=42,
    )
    sample = ds[0][0]["conversation_list"]
    assistant = next(item for item in sample if item.role == "assistant")
    assert assistant.value.startswith("Based on the audio")
    assert assistant.meta["thinking_mode"] == "chat"
