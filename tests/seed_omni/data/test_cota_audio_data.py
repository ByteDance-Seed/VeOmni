"""Audio MCQ data: the ESC-50 / CoTA preprocessors and the shard builders.

Two halves, because the contract spans both:

* the SeedOmni preprocessors in ``veomni/data/seed_omni/preprocess/audio_choice.py``
  turn a prepared row into a conversation carrier — one audio span per human
  turn, the question text after it, and the answer on the assistant turn (with
  CoTA's reasoning on ``meta["reasoning_content"]``, which is where the
  DeepSeek-V4.1 chat template reads the text it puts inside its think block);
* ``scripts/audio/prepare_cota.py`` (with its ESC-50 and MMAU siblings) builds
  those rows — split by clip or by official fold, options rebalanced per clip,
  every in-reasoning reference rewritten to follow.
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
from veomni.data.seed_omni.seedomni_transform import _build_conversation_list


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

SCRIPTS = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "audio"

ESC_QUESTION = "Which of the following sound events is present?\n(A) breathing\n(B) dog\n(C) cat\n(D) mouse_click"
COTA_QUESTION = "Which scenario fits?\n(a) Formal\n(b) Lighthearted\n(c) Somber\n(d) Heated"
COTA_ASSISTANT = (
    "<THINK><PLANNING>compare the options</PLANNING><CAPTION>a calm voice</CAPTION>"
    "<REASONING>I choose (b).</REASONING></THINK><RESPONSE>The answer is B.</RESPONSE>"
)


def _prepare_module(name: str = "prepare_cota"):
    """Import ``scripts/audio/<name>.py``, which is a script rather than a package module."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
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
    # The trailing verdict is dropped: the sentence above already states it, and
    # two answers in one turn read as a contradiction when they disagree.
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
    """The pipeline dispatches on the dataset's ``source_name``, never on the
    function object — so a key that drifted from the documented name fails at
    training time and nowhere earlier."""
    assert SEED_OMNI_PREPROCESSOR_REGISTRY[name] is expected


def test_the_thinking_mode_is_pinned_on_both_turns_of_each_layout():
    """A chain-of-thought row trained under ``thinking_mode: chat`` would emit the
    answer alone and drop the whole chain, and a chainless row trained under
    ``thinking`` would open a reasoning block and fill it with nothing. The mode
    has to be on the *audio* turn as well as the answer: this layout's first item
    is the audio turn, and that is what the template reads for the system block
    and the reasoning-effort preamble around the sample."""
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


# ── CoTA shard builder ────────────────────────────────────────────────────────


def test_parse_row_splits_the_question_and_strips_the_think_tags():
    prepare = _prepare_module()
    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", COTA_ASSISTANT)

    assert parsed["preamble"] == "Which scenario fits?"
    assert parsed["options"] == {"a": "Formal", "b": "Lighthearted", "c": "Somber", "d": "Heated"}
    assert parsed["letter"] == "b"
    # Section names are kept as prefixes; the tags themselves are gone.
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
    prepare = _prepare_module()
    with pytest.raises(ValueError, match=match):
        prepare.parse_row(user, assistant)


def test_option_shuffle_moves_the_answer_and_rewrites_every_reference():
    """CoTA's own letter distribution is exploitable by always answering the
    majority letter, so the permutation has to carry the reasoning with it — a
    reasoning chain that still argues for the old letter supervises the model to
    contradict its own answer.

    Checked over many clips rather than one, because whether a given clip's answer
    moves at all is the shuffle's own business; what must hold for every clip is
    that the lettered option under the answer still carries the same text and
    that no reference in the reasoning points anywhere else.
    """
    prepare = _prepare_module()
    assistant = (
        "<THINK><PLANNING>compare the options</PLANNING>"
        "<REASONING>Option (b) fits, so option b is best.</REASONING>"
        "<SUMMARY>It sounds light. The answer is B.</SUMMARY></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>"
    )
    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", assistant)
    source_text = parsed["options"]["b"]

    moved = 0
    for index in range(40):
        remapped = prepare.remap_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"].lower()
        moved += letter != "b"

        # Positions are always (a)-(d) in that order, with every option's text kept.
        assert prepare.OPTION_SPLIT_RE.findall(remapped["question"]) == ["a", "b", "c", "d"]
        for option in ("Formal", "Lighthearted", "Somber", "Heated"):
            assert option in remapped["question"]
        # The answer letter still points at the option that was correct.
        assert f"({letter}) {source_text}" in remapped["question"]
        # Every in-reasoning reference follows the answer, in all three spellings.
        assert f"({letter})" in remapped["reasoning"]
        assert f"option {letter}" in remapped["reasoning"]
        assert f"answer is {remapped['letter']}" in remapped["reasoning"]
        if letter != "b":
            # The old reference is gone, so the chain does not argue for a letter
            # that now holds a different option.
            assert "(b)" not in remapped["reasoning"]

    # Not a fixed permutation: different clips land on different letters.
    assert moved >= 20, moved


def test_reasoning_references_are_rewritten_in_every_spelling():
    """CoTA refers to an option as ``(b)``, ``[b]`` or ``option b``, in either
    case, and its verdict repeats the letter. A spelling the rewrite misses leaves
    the chain arguing for whatever now sits under the old letter — worse than a
    dropped row, because the target then contradicts itself."""
    prepare = _prepare_module()
    assistant = (
        "<THINK><PLANNING>compare</PLANNING>"
        "<REASONING>Option (B) fits, and [b] is the only one that does.</REASONING>"
        "<SUMMARY>It is option b. The answer is B.</SUMMARY></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>"
    )
    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", assistant)

    for index in range(40):
        remapped = prepare.remap_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"]
        reasoning = remapped["reasoning"]
        assert f"({letter})" in reasoning
        assert f"[{letter.lower()}]" in reasoning
        assert f"option {letter.lower()}" in reasoning
        assert f"answer is {letter}" in reasoning
        if letter != "B":
            # No stale reference survives, in any of the four spellings.
            assert "(B)" not in reasoning
            assert "[b]" not in reasoning
            assert "option b" not in reasoning
            assert "answer is B" not in reasoning


@pytest.mark.parametrize("verdict", ["The answer is a dog.", "The answer is an apple."])
def test_the_verdict_parser_rejects_an_article(verdict):
    """A bare letter has to end the verdict. Without that, the article in "The
    answer is a dog." reads as option A and the row is relabelled rather than
    dropped."""
    prepare = _prepare_module()
    with pytest.raises(ValueError, match="after </THINK>"):
        prepare.parse_row(
            f"<audio>{COTA_QUESTION}",
            f"<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>{verdict}</RESPONSE>",
        )


def test_bare_and_bracketed_verdicts_are_both_read():
    prepare = _prepare_module()
    for verdict, expected in [("The answer is A.", "a"), ("The answer is (b).", "b"), ("The answer is [c]", "c")]:
        parsed = prepare.parse_row(
            f"<audio>{COTA_QUESTION}", f"<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>{verdict}</RESPONSE>"
        )
        assert parsed["letter"] == expected, verdict


@pytest.mark.parametrize("verdict", ["The answer is A", "The answer is B", "The answer is d"])
def test_an_unpunctuated_verdict_inside_the_response_wrapper_is_read(verdict):
    """CoTA does not always punctuate the verdict, so in ``<RESPONSE>The answer is
    B</RESPONSE>`` the letter is followed by ``<`` and the "ends the verdict"
    lookahead rejected the row — a drop for a verdict that is unambiguous once the
    wrapper the corpus itself added is taken off."""
    prepare = _prepare_module()
    parsed = prepare.parse_row(
        f"<audio>{COTA_QUESTION}",
        f"<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>{verdict}</RESPONSE>",
    )
    assert parsed["letter"] == verdict[-1].lower()


def test_a_bare_verdict_is_read_without_the_response_wrapper():
    """The wrapper is optional in CoTA, so the same row without it must parse to
    the same letter — and prose must still be rejected either way."""
    prepare = _prepare_module()
    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", "<THINK><PLANNING>p</PLANNING></THINK>The answer is B")
    assert parsed["letter"] == "b"


def test_an_explained_verdict_in_the_reasoning_is_rewritten_with_the_shuffle():
    """A chain that states the answer and argues for it in one sentence — "the
    answer is B because the voice is light" — has to follow the permutation like
    any other reference. Holding it to the final-verdict rule left it pointing at
    the old letter, so the row supervised two contradictory answers."""
    prepare = _prepare_module()
    assistant = (
        "<THINK><PLANNING>p</PLANNING>"
        "<REASONING>The answer is B because the voice is lighthearted.</REASONING></THINK>"
        "<RESPONSE>The answer is B.</RESPONSE>"
    )
    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", assistant)

    moved = 0
    for index in range(40):
        remapped = prepare.remap_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"]
        reasoning = remapped["reasoning"]
        assert f"answer is {letter} because" in reasoning
        if letter != "B":
            moved += 1
            assert "answer is B" not in reasoning
    assert moved >= 20, moved


@pytest.mark.parametrize("prose", ["the answer is a dog", "the answer is an apple", "the answer is a lot lighter"])
def test_prose_after_answer_is_is_not_rewritten(prose):
    """Only a letter that names an option is remapped. Rewriting the article in
    "the answer is a dog" would turn ordinary reasoning into a reference to a
    letter the chain never mentioned."""
    prepare = _prepare_module()
    parsed = prepare.parse_row(
        f"<audio>{COTA_QUESTION}",
        f"<THINK><REASONING>{prose}, so no.</REASONING></THINK><RESPONSE>The answer is B.</RESPONSE>",
    )
    for index in range(20):
        remapped = prepare.remap_options(parsed, seed=7, audio_sha=f"{index:064x}")
        assert prose in remapped["reasoning"], remapped["reasoning"]


def test_a_lower_case_letter_followed_by_prose_is_left_alone():
    """A lower-case letter after "answer is" that runs into prose is not a
    reference — it looks exactly like the article in "the answer is a dog", and
    deciding which one it is would mean guessing. Only an upper-case letter, or a
    lower-case one that ends the verdict, is rewritten."""
    prepare = _prepare_module()
    parsed = prepare.parse_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK><REASONING>the answer is b is what a careless reader assumes.</REASONING>"
        "</THINK><RESPONSE>The answer is B.</RESPONSE>",
    )
    for index in range(20):
        remapped = prepare.remap_options(parsed, seed=11, audio_sha=f"{index:064x}")
        # The lower-case reference is left exactly as written, whatever the answer did.
        assert "the answer is b is" in remapped["reasoning"], remapped["reasoning"]


def test_a_lower_case_punctuated_verdict_reference_is_rewritten():
    """``The answer is b.`` is a complete, unambiguous mention of option b — the
    same shape as a bare verdict — so it has to follow the permutation. Leaving it
    alone stored reasoning that contradicted the remapped answer."""
    prepare = _prepare_module()
    parsed = prepare.parse_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK><REASONING>The answer is b.</REASONING></THINK><RESPONSE>The answer is B.</RESPONSE>",
    )

    moved = 0
    for index in range(40):
        remapped = prepare.remap_options(parsed, seed=42, audio_sha=f"{index:064x}")
        letter = remapped["letter"].lower()
        # Case is preserved: a lower-case reference stays lower case.
        assert f"answer is {letter}." in remapped["reasoning"], remapped["reasoning"]
        if letter != "b":
            moved += 1
            assert "answer is b." not in remapped["reasoning"]
    assert moved >= 20, moved


def test_a_verdict_outside_the_wrapper_wins_over_one_inside_it():
    """The text outside a complete ``<RESPONSE>`` block is searched first. A plain
    search over the turn would take the B that happens to come first, inside the
    wrapper, and store it as the label even though the row states C afterwards."""
    prepare = _prepare_module()
    for assistant, expected in [
        ("<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is B.</RESPONSE>The answer is C.", "c"),
        ("<THINK><PLANNING>p</PLANNING></THINK>The answer is C. <RESPONSE>The answer is B.</RESPONSE>", "c"),
        # Wrapper-only rows still parse, punctuated or not.
        ("<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is B</RESPONSE>", "b"),
        ("<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is B.</RESPONSE>", "b"),
    ]:
        assert prepare.parse_row(f"<audio>{COTA_QUESTION}", assistant)["letter"] == expected, assistant


def test_reasoning_outside_the_section_tags_is_kept_in_order():
    """A chain often opens with a sentence before its first section. ``findall``
    over the section pattern drops exactly that, and a chain with one tagged
    section still looks complete, so the loss is silent."""
    prepare = _prepare_module()
    parsed = prepare.parse_row(
        f"<audio>{COTA_QUESTION}",
        "<THINK>I hear a calm voice first. <PLANNING>p</PLANNING> then a pause "
        "<REASONING>r</REASONING> and finally a sigh.</THINK>The answer is B.",
    )
    assert parsed["reasoning"] == (
        "I hear a calm voice first.\nPlanning: p\nthen a pause\nReasoning: r\nand finally a sigh."
    )


def test_the_answer_parser_requires_a_letter_not_a_word():
    """``The answer is correct.`` would otherwise parse as letter C and be
    relabelled by the permutation — a silently wrong label, which nothing in the
    manifest would record."""
    prepare = _prepare_module()
    with pytest.raises(ValueError, match="no 'the answer is X' after </THINK>"):
        prepare.parse_row(
            f"<audio>{COTA_QUESTION}",
            "<THINK><PLANNING>p</PLANNING></THINK><RESPONSE>The answer is correct.</RESPONSE>",
        )


def test_the_answer_comes_from_the_response_not_the_reasoning():
    """A chain that merely discusses a letter is not a verdict; taking it as one
    would label the row from prose that was never meant to state the answer."""
    prepare = _prepare_module()
    with pytest.raises(ValueError, match="after </THINK>"):
        prepare.parse_row(
            f"<audio>{COTA_QUESTION}",
            "<THINK><REASONING>only (c) is plausible, the answer is c</REASONING></THINK>",
        )


def test_option_shuffle_is_reproducible_per_clip():
    prepare = _prepare_module()
    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", COTA_ASSISTANT)
    first = prepare.remap_options(parsed, seed=42, audio_sha="a" * 64)
    again = prepare.remap_options(parsed, seed=42, audio_sha="a" * 64)
    other_seed = prepare.remap_options(parsed, seed=7, audio_sha="a" * 64)

    assert first == again
    assert first != other_seed


def test_the_split_is_a_function_of_the_clip_hash_so_a_clip_stays_on_one_side():
    prepare = _prepare_module()
    shas = [f"{index:064x}" for index in range(200)]
    splits = {sha: prepare.split_of(sha, seed=42, val_ratio=0.2) for sha in shas}

    assert set(splits.values()) == {"train", "val"}
    # Same hash, same side, whatever order it is asked in.
    assert all(prepare.split_of(sha, seed=42, val_ratio=0.2) == split for sha, split in splits.items())
    # Roughly the requested proportion. Hashing rather than splitting by row index
    # is what keeps that true when clips are added later.
    val_fraction = sum(split == "val" for split in splits.values()) / len(shas)
    assert 0.1 < val_fraction < 0.32, val_fraction


def test_the_shard_round_trips_through_the_preprocessor():
    """The bytes the script writes are what the preprocessor reads: conversations
    as JSON bytes, and the reasoning where the chat template looks for it."""
    pyarrow = pytest.importorskip("pyarrow")
    prepare = _prepare_module()

    parsed = prepare.parse_row(f"<audio>{COTA_QUESTION}", COTA_ASSISTANT)
    remapped = prepare.remap_options(parsed, seed=42, audio_sha="b" * 64)
    payload = json.dumps(
        [
            {"from": "human", "value": remapped["question"]},
            {"from": "gpt", "value": remapped["letter"], "reasoning_content": remapped["reasoning"]},
        ],
        ensure_ascii=False,
    ).encode("utf-8")

    table = pyarrow.table({"conversations": pyarrow.array([payload], type=pyarrow.binary())})
    buffer = io.BytesIO()
    pyarrow.parquet.write_table(table, buffer)
    buffer.seek(0)

    (record,) = pyarrow.parquet.read_table(buffer).to_pylist()
    conversations = json.loads(record["conversations"].decode("utf-8"))
    constructed, media = cota_choice_preprocess(conversations, {"audios": [b"wav"]})

    assert media == {"audio": [b"wav"]}
    assert constructed[1] == [
        "assistant",
        (
            "text",
            remapped["letter"],
            {"thinking_mode": "thinking", "reasoning_content": remapped["reasoning"]},
        ),
    ]


def test_the_cota_script_reencodes_a_clip_to_one_rate_and_container():
    """One container and one rate for every prepared shard, so the audio tower has
    a single decode path and a clip's declared length cannot drift between
    corpora."""
    pytest.importorskip("librosa")  # the resample path below is what needs it
    prepare = _prepare_module()

    frames = 4410  # 0.1 s at 44.1 kHz
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frames) / 44100)
    wav = prepare.wav_16k(*prepare.clip_samples({"bytes": _wav(tone, 44100)}))
    samples, rate = soundfile.read(io.BytesIO(wav), dtype="float32")

    assert rate == prepare.SAMPLE_RATE
    assert len(samples) == pytest.approx(frames * prepare.SAMPLE_RATE / 44100, rel=0.02)


def test_the_cota_script_refuses_an_empty_clip():
    prepare = _prepare_module()
    with pytest.raises(ValueError, match="empty clip"):
        prepare.clip_samples({"array": [], "sampling_rate": 16000})


def test_both_parquet_audio_shapes_decode_to_the_same_16k_clip():
    """A parquet audio column is either what ``pyarrow`` hands back
    (``{"bytes": ...}``, an encoded container) or what ``datasets`` materialises
    for the HF ``Audio`` feature (``{"array": [...], "sampling_rate": N}``). Both
    are real inputs to these scripts, and each carries its own rate — the shard is
    re-encoded to 16 kHz, so a rate that is assumed rather than read would
    stretch every clip."""
    prepare = _prepare_module()

    frames = 8000  # 1 s at 8 kHz
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frames) / 8000)

    from_bytes, rate_from_bytes = prepare.clip_samples({"bytes": _wav(tone, 8000)})
    from_array, rate_from_array = prepare.clip_samples({"array": tone.tolist(), "sampling_rate": 8000})

    assert rate_from_bytes == rate_from_array == 8000
    assert np.allclose(from_bytes, from_array, atol=1e-4)
    # Re-encoded, both land at the tower's rate with the clip's duration intact.
    assert len(soundfile.read(io.BytesIO(prepare.wav_16k(from_array, rate_from_array)))[0]) == pytest.approx(
        frames * prepare.SAMPLE_RATE / 8000, rel=0.02
    )


def test_an_integer_waveform_is_refused_rather_than_rescaled():
    """How an int waveform is scaled — PCM16, PCM32, full-scale or not — is not
    recorded in the row, so casting it would turn a quiet clip into a square wave
    and a loud one into noise."""
    prepare = _prepare_module()
    with pytest.raises(ValueError, match="integer waveform"):
        prepare.clip_samples({"array": [0, 12000, -12000], "sampling_rate": 16000})


def test_a_bare_waveform_must_declare_its_rate():
    """A list of samples carries no header, and the shard is re-encoded, so there
    is no safe guess: a 22.05 kHz clip read as 16 kHz claims a 38% longer
    duration."""
    prepare = _prepare_module()
    with pytest.raises(ValueError, match="declares no sampling_rate"):
        prepare.clip_samples([0.0, 0.1, 0.2])


def test_an_undecodable_clip_is_dropped_rather_than_aborting_the_run(tmp_path):
    """A corpus of thousands of clips will contain one libsndfile cannot read; the
    docstring promises that row is counted and skipped. ``LibsndfileError`` is a
    ``RuntimeError``, so it has to be in the caught tuple — otherwise a single bad
    clip ends a long preparation run."""
    pyarrow = pytest.importorskip("pyarrow")
    prepare = _prepare_module()

    records = [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            # Distinct lengths, so every good row hashes differently.
            "audio": {"bytes": _wav(0.2 * np.ones(1600 + 40 * index), 16000)},
        }
        for index in range(40)
    ]
    # Not an audio container at all, so every decoder refuses it.
    records.append(
        {"user": f"<audio>{COTA_QUESTION}", "assistant": COTA_ASSISTANT, "audio": {"bytes": b"ftypM4A\x00\x00"}}
    )

    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    manifest = prepare.build([input_path], tmp_path / "prepared", seed=42, val_ratio=0.5)

    assert sum(manifest["counts"].values()) == 40
    assert sum(manifest["dropped"].values()) == 1


# ── ESC-50 shard builder ──────────────────────────────────────────────────────


def _esc50_records(categories: list[str], folds: tuple[int, ...] = (1, 2, 3, 4, 5)) -> list[dict]:
    """One clip per (fold, category), each a distinct tone so hashes are unique."""
    records = []
    for fold in folds:
        for index, category in enumerate(categories):
            records.append(
                {
                    "audio": {"bytes": _wav(0.05 * np.ones(800 + 80 * index + 8 * fold), 16000)},
                    "category": category,
                    "filename": f"fold{fold}/{category}.wav",
                    "fold": fold,
                }
            )
    return records


def test_esc50_splits_on_its_official_folds(tmp_path):
    """Folds 1-4 train and fold 5 validates, because that is ESC-50's own
    protocol — any other cut makes the val score incomparable with published
    numbers."""
    pyarrow = pytest.importorskip("pyarrow")
    esc50 = _prepare_module("prepare_esc50")
    categories = ["dog", "rain", "siren", "chirping", "engine"]

    records = _esc50_records(categories)
    input_path = _write_parquet(pyarrow, records, tmp_path / "esc50.parquet")
    prepared = tmp_path / "prepared"
    manifest = esc50.build([input_path], prepared, seed=42)

    assert manifest["splits"]["train"]["rows"] == 4 * len(categories)
    assert manifest["splits"]["val"]["rows"] == len(categories)
    assert manifest["folds"] == {"train": [1, 2, 3, 4], "val": [5]}

    train = pyarrow.parquet.read_table(prepared / "train" / "train-00000.parquet").to_pylist()
    val = pyarrow.parquet.read_table(prepared / "val" / "val-00000.parquet").to_pylist()
    assert not ({row["audio_sha256"] for row in train} & {row["audio_sha256"] for row in val})

    # The row's own `source` is a dispatch key when a sample lacks `source_name`,
    # so it has to name the registry entry rather than the corpus.
    assert {row["source"] for row in train + val} == {"esc50_choice"}
    assert {row["category"] for row in train + val} == set(categories)

    row = train[0]
    conversation = json.loads(row["conversations"])
    assert row["category"] in categories
    # The true category is on the question under the letter the answer names.
    assert f"({row['answer_letter']}) {row['category']}" in conversation[0]["value"]
    assert conversation[1]["value"] == row["answer_letter"]
    # Four options, three of them distractors from the same category space.
    options = [line for line in conversation[0]["value"].splitlines() if line.startswith("(")]
    assert len(options) == 4
    assert sum(row["category"] in line for line in options) == 1


def test_the_esc50_option_shuffle_is_per_clip_and_reproducible():
    esc50 = _prepare_module("prepare_esc50")
    categories = ["dog", "rain", "siren", "chirping", "engine", "footsteps"]
    records = _esc50_records(categories, folds=(1,))

    letters = [esc50.build_row(record, categories, seed=42)["answer_letter"] for record in records]
    assert letters == [esc50.build_row(record, categories, seed=42)["answer_letter"] for record in records]
    # Six clips, so a fixed assignment would show up as one repeated letter.
    assert len(set(letters)) > 1, letters


def test_esc50_refuses_a_shard_too_small_to_ask_four_options():
    """Three categories cannot build a four-way question. Refusing beats padding
    by repeating a distractor, which would make the row ambiguous — and the row
    is an evaluation item, so ambiguity is a scoring bug."""
    esc50 = _prepare_module("prepare_esc50")
    categories = ["dog", "rain", "siren"]
    with pytest.raises(ValueError, match="three distinct distractors"):
        esc50.build_row({"category": "dog", "filename": "a.wav", "fold": 1}, categories, seed=42)


# ── MMAU shard builder ────────────────────────────────────────────────────────


def test_mmau_moves_the_answer_letter_with_its_option():
    """The release puts the correct option first far more often than chance (A is
    38%), so the letter is only meaningful together with the permutation."""
    mmau = _prepare_module("prepare_mmau")
    row = {
        "instruction": "What can be heard?",
        "choices": ["(A) alpha", "(B) beta", "(C) gamma", "(D) delta"],
        "answer": "(A)",
    }
    for index in range(20):
        parsed = mmau.parse_row(row, seed=42, audio_sha=f"{index:064x}")
        assert f"({parsed['letter']}) alpha" in parsed["question"]
        for text in ("alpha", "beta", "gamma", "delta"):
            assert text in parsed["question"]


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"choices": ["(A) a", "(B) b", "(C) c"]}, "expected four choices"),
        ({"choices": ["(A) a", "(B) b", "(C) c", "(C) d"]}, "expected \\(A\\)-\\(D\\)"),
        ({"choices": ["a", "(B) b", "(C) c", "(D) d"]}, "missing its \\(A\\)-\\(D\\) prefix"),
        ({"answer": "cannot tell"}, "unparseable answer"),
    ],
    ids=["three-choices", "duplicate-prefix", "missing-prefix", "prose-answer"],
)
def test_mmau_names_why_a_row_cannot_be_used(patch, match):
    mmau = _prepare_module("prepare_mmau")
    row = {
        "instruction": "q",
        "choices": ["(A) a", "(B) b", "(C) c", "(D) d"],
        "answer": "(A)",
        **patch,
    }
    with pytest.raises(ValueError, match=match):
        mmau.parse_row(row, seed=42, audio_sha="0" * 64)


@pytest.mark.parametrize("answer", ["A dog", "an apple", "(A) alpha", "A."])
def test_mmau_rejects_an_answer_that_is_more_than_a_letter(answer):
    """A prefix match reads "A dog" as option A and scores the row against text it
    does not answer; a mislabelled row is worse than a dropped one because nothing
    records it."""
    mmau = _prepare_module("prepare_mmau")
    row = {"instruction": "q", "choices": ["(A) a", "(B) b", "(C) c", "(D) d"], "answer": answer}
    if answer == "A.":
        # Punctuation after the letter is still a bare letter.
        assert mmau.parse_row(row, seed=42, audio_sha="f" * 64)["letter"] in mmau.LETTERS
    else:
        with pytest.raises(ValueError, match="unparseable answer"):
            mmau.parse_row(row, seed=42, audio_sha="f" * 64)


@pytest.mark.parametrize("answer", ["(A)", "A", "(c)", "d)"])
def test_mmau_accepts_the_answer_letter_spellings_the_release_uses(answer):
    mmau = _prepare_module("prepare_mmau")
    row = {"instruction": "q", "choices": ["(A) a", "(B) b", "(C) c", "(D) d"], "answer": answer}
    parsed = mmau.parse_row(row, seed=42, audio_sha="f" * 64)
    assert parsed["letter"] in mmau.LETTERS


def test_mmau_maps_the_answer_by_its_letter_not_its_list_position():
    """The answer column names a letter. Reading the option by list position
    instead would relabel any row whose choices are not listed A-D in order — and
    the row would stay self-consistent, so nothing downstream could catch it."""
    mmau = _prepare_module("prepare_mmau")
    row = {
        "instruction": "What can be heard?",
        "choices": ["(B) beta", "(A) alpha", "(C) gamma", "(D) delta"],
        "answer": "(A)",
    }
    for index in range(20):
        parsed = mmau.parse_row(row, seed=42, audio_sha=f"{index:064x}")
        # (A) is "alpha" however the release ordered the list.
        assert f"({parsed['letter']}) alpha" in parsed["question"]


def test_mmau_keeps_a_non_string_attribute_out_of_the_table_write(tmp_path):
    """The metadata blob is release-defined. A numeric category id would fail the
    ``string`` column at ``write_table`` — outside the row loop, so only after the
    whole corpus had been decoded — and a column that arrives as a JSON string
    rather than a struct would otherwise raise on ``.get``."""
    pyarrow = pytest.importorskip("pyarrow")
    mmau = _prepare_module("prepare_mmau")

    def record(index: int, attributes) -> dict:
        return {
            "context": {"bytes": _wav(0.2 * np.ones(800 + 40 * index), 16000)},
            "instruction": f"clip {index}",
            "choices": [f"(A) a{index}", f"(B) b{index}", f"(C) c{index}", f"(D) d{index}"],
            "answer": "(B)",
            "other_attributes": attributes,
        }

    # A struct whose values are not all strings.
    struct_input = _write_parquet(
        pyarrow,
        [record(0, {"category": 7, "task": "sound"}), record(1, {"category": 9, "task": "music"})],
        tmp_path / "struct.parquet",
    )
    manifest = mmau.build(struct_input, tmp_path / "prepared", seed=42)

    assert manifest["rows"] == 2
    rows = pyarrow.parquet.read_table(tmp_path / "prepared" / "test-00000.parquet").to_pylist()
    assert [row["category"] for row in rows] == ["7", "9"]
    assert [row["task"] for row in rows] == ["sound", "music"]

    # The same blob stored as a JSON string, which is how a metadata column often
    # lands: it is decoded, so the eval columns survive rather than going null.
    string_input = _write_parquet(
        pyarrow,
        [record(2, '{"category": "speech", "task": "speech"}'), record(3, "not json at all")],
        tmp_path / "string.parquet",
    )
    manifest = mmau.build(string_input, tmp_path / "prepared_string", seed=42)

    assert manifest["rows"] == 2
    rows = pyarrow.parquet.read_table(tmp_path / "prepared_string" / "test-00000.parquet").to_pylist()
    assert rows[0]["category"] == "speech" and rows[0]["task"] == "speech"
    # A blob that is not JSON is ignored rather than failing the run.
    assert rows[1]["category"] is None and rows[1]["task"] is None


def test_mmau_writes_one_test_shard_and_counts_what_it_dropped(tmp_path):
    """MMAU is an evaluation set: one ``test`` shard, and a dropped row is
    reported rather than silently shrinking the denominator a score is
    computed over."""
    pyarrow = pytest.importorskip("pyarrow")
    mmau = _prepare_module("prepare_mmau")

    records = [
        {
            "context": {"bytes": _wav(0.2 * np.ones(800 + 40 * index), 16000)},
            "instruction": f"What can be heard in clip {index}?",
            "choices": [f"(A) a{index}", f"(B) b{index}", f"(C) c{index}", f"(D) d{index}"],
            "answer": "(A)",
            "other_attributes": {"category": "sound", "task": "sound"},
        }
        for index in range(4)
    ]
    # One unusable row: its answer is prose rather than a letter.
    records.append({**records[0], "context": {"bytes": _wav(0.2 * np.ones(999), 16000)}, "answer": "cannot tell"})

    input_path = _write_parquet(pyarrow, records, tmp_path / "mmau.parquet")
    prepared = tmp_path / "prepared"
    manifest = mmau.build(input_path, prepared, seed=42)

    assert manifest["rows"] == 4
    assert manifest["dropped"] == {"unparseable answer": 1}
    rows = pyarrow.parquet.read_table(prepared / "test-00000.parquet").to_pylist()
    assert [row["source"] for row in rows] == ["mmau_mini"] * 4
    assert all(row["task"] == "sound" for row in rows)


def test_cota_keeps_every_question_about_one_clip_on_the_same_side(tmp_path):
    """The split is by clip, so a clip that carries several questions keeps them
    all — they are distinct samples — and all of them land on one side. Only an
    exact repeat of the same (clip, question) pair is a duplicate, and keeping it
    would weight that pair twice."""
    pyarrow = pytest.importorskip("pyarrow")
    prepare = _prepare_module()

    clip = _wav(0.2 * np.ones(1600), 16000)
    other_question = "Which mood is this?\n(a) Calm\n(b) Tense\n(c) Joyful\n(d) Sad"
    records = [
        # Three rows share one clip: two distinct questions, one exact repeat.
        {"user": f"<audio>{COTA_QUESTION}", "assistant": COTA_ASSISTANT, "audio": {"bytes": clip}},
        {"user": f"<audio>{other_question}", "assistant": COTA_ASSISTANT, "audio": {"bytes": clip}},
        {"user": f"<audio>{COTA_QUESTION}", "assistant": COTA_ASSISTANT, "audio": {"bytes": clip}},
    ]
    records += [
        {
            "user": f"<audio>{COTA_QUESTION} v{index}",
            "assistant": COTA_ASSISTANT,
            # Distinct lengths, so none of these collides with the shared clip.
            "audio": {"bytes": _wav(0.2 * np.ones(1700 + 80 * index), 16000)},
        }
        for index in range(9)
    ]
    input_path = _write_parquet(pyarrow, records, tmp_path / "cota.parquet")
    prepared = tmp_path / "prepared"
    manifest = prepare.build([input_path], prepared, seed=42, val_ratio=0.25)

    assert manifest["dropped"] == {"duplicate audio_sha256 + question": 1}
    assert sum(manifest["counts"].values()) == 11
    assert manifest["audio_sha256_overlap"] == 0
    assert all(manifest["counts"].values()), manifest["counts"]

    train = pyarrow.parquet.read_table(prepared / "train" / "train-00000.parquet").to_pylist()
    val = pyarrow.parquet.read_table(prepared / "val" / "val-00000.parquet").to_pylist()
    train_shas = {row["audio_sha256"] for row in train}
    assert not (train_shas & {row["audio_sha256"] for row in val})

    # The shared clip contributed two rows, and both are on the same side.
    shared_sha = hashlib.sha256(prepare.wav_16k(*prepare.clip_samples({"bytes": clip}))).hexdigest()
    assert sum(row["audio_sha256"] == shared_sha for row in train + val) == 2
    assert not (
        any(row["audio_sha256"] == shared_sha for row in train)
        and any(row["audio_sha256"] == shared_sha for row in val)
    )

    # Every row's answer letter points at the option the reasoning argues for.
    for row in train:
        conversation = json.loads(row["conversations"])
        reasoning = conversation[1]["reasoning_content"]
        assert conversation[1]["value"] == row["answer_letter"]
        if row["answer_letter"].lower() != "b":
            # The source answered "b"; a permutation that moved it has to have
            # moved the reasoning's reference too.
            assert "(b)" not in reasoning
