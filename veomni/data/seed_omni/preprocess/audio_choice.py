"""Audio multiple-choice layouts: ESC-50 sound events and CoTA audio reasoning.

Both corpora are prepared as one row per clip: a question with four lettered
options and the answer letter in the ``gpt`` turn. Two layouts are registered
per corpus:

* the training layout (``esc50_choice`` / ``cota_choice``) — the user turn is
  the audio span followed by the question text, so the clip precedes the
  instruction it answers; the assistant turn is the bare answer letter. A CoTA
  row also carries a chain of thought, which rides on
  ``meta["reasoning_content"]`` — the key the DeepSeek-V4.1 chat template reads
  when it renders the text inside ``think``.
* the chat layout (``esc50_choice_chat`` / ``cota_choice_chat``) — the same
  rows restated as the sentence a served model produces. A bare letter is the
  right target when the point is to align an audio span, but under
  ``thinking_mode: chat`` it shifts the output distribution away from the
  natural language the checkpoint emits, and a short greedy decode then misses
  the answer in its first sentence.

Shards for both corpora come from ``scripts/audio/prepare_esc50.py`` and
``scripts/audio/prepare_cota.py``.
"""

from __future__ import annotations

import re

from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_CHAT_ANSWER = "Based on the audio, the correct answer is **({letter}) {option}**."
_CHAT_ANSWER_BARE = "Based on the audio, the correct answer is **({letter})**."
_SUMMARY_RE = re.compile(r"Summary:\s*(.*?)$", re.S)

# A trailing verdict sentence inside CoTA's ``Summary:`` paragraph. The chat
# layout already states the answer, so repeating it there reads as two answers.
_VERDICT_RE = re.compile(r"(?i)\s*(?:therefore,?\s*|thus,?\s*)?the\s+(?:correct\s+)?answer\s+is\s+\(?[A-D]\)?\.?$")


def _question(value) -> str:
    """The human turn's text with the audio placeholder removed."""
    return str(value).replace("<audio>", "").strip()


def _option_text(question: str, letter: str) -> str:
    """The text following ``(A)`` / ``(a)`` in ``question``, or ``""``."""
    match = re.search(rf"\({re.escape(letter)}\)\s*(.*)", question, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _chat_sentence(letter: str, question: str) -> str:
    """``"Based on the audio, the correct answer is **(B) dog**."`` for ``letter``."""
    option = _option_text(question, letter)
    template = _CHAT_ANSWER if option else _CHAT_ANSWER_BARE
    return template.format(letter=letter, option=option)


def _answer(value, *, mode: str, reasoning: str | None = None) -> tuple:
    """The assistant ``text`` entry for an audio MCQ, tagged with its thinking mode.

    The mode is pinned per sample rather than inherited from the run because the
    layouts here are not interchangeable and the run config silently picks one of
    them. DeepSeek-V4.1 renders ``reasoning_content`` inside ``think`` only when
    the turn's mode is ``thinking``; under ``chat`` it emits the answer alone, so
    a ``cota_choice`` shard trained in chat mode would discard every chain of
    thought while its rows still carried one. Every other layout here has no
    chain to render, and training one of those in thinking mode teaches the model
    to open a reasoning block and think nothing — so only ``cota_choice`` is
    pinned to thinking.

    ``meta`` rides the 3-tuple channel into ``ConversationItem.meta``, where the
    chat template reads it through ``_turn_thinking_mode``.
    """
    meta = {"thinking_mode": mode}
    if reasoning is not None:
        meta["reasoning_content"] = reasoning
    return ("text", value, meta)


def _audio_turns(conversations, source: str, mode: str, format_answer) -> tuple[list, int]:
    """Turn list for an audio MCQ, plus the number of audio turns it lays out.

    ``format_answer(message, question)`` returns the assistant turn's ``text``
    entry, which is the only part the four layouts disagree on. The user side is
    shared: one audio span per human turn, then that turn's question text.

    ``mode`` is stamped on both the audio turn and the assistant turn, and it has
    to be on both. The assistant turn is what decides the body the template
    renders; the *first* item of the sample is what decides the prompt around it
    (the system block and the reasoning-effort preamble), and this layout's first
    item is the audio turn. Pinning only one of the two leaves a chat target under
    a thinking prompt.
    """
    turns = []
    spoken = 0
    question = ""
    for message in conversations:
        speaker = message["from"]
        if speaker == "human":
            question = _question(message["value"])
            turns.append(["user", ("audio", None, {"thinking_mode": mode}), ("text", question)])
            spoken += 1
        elif speaker == "gpt":
            turns.append(["assistant", format_answer(message, question)])
        else:
            raise ValueError(f"{source}: unexpected speaker {speaker!r}")
    return turns, spoken


def _audio_refs(source: str, example: dict, spoken: int) -> dict[str, list]:
    """``media_refs`` for an audio MCQ, after checking the clip count.

    Pairing downstream is positional, so a count that does not match does not
    fail there — it attaches the wrong clip to the wrong turn, or leaves one
    unused. Refusing here names the sample's own source instead.
    """
    audio_refs = list(example.get("audios", []) or [])
    if spoken != len(audio_refs):
        raise ValueError(
            f"{source}: sample has {spoken} audio turn(s) but carries {len(audio_refs)} clip(s); "
            "they are paired by position, so an unequal count would misattach them."
        )
    return {"audio": audio_refs}


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("esc50_choice")
def esc50_choice_preprocess(conversations, example, **kwargs):
    """Audio MCQ whose answer cannot be read off the question: ESC-50 events.

    The question names four candidate sound-event categories only, so the clip's
    content is what decides the letter. The assistant turn is that bare letter —
    this source exists to align the audio span, not to teach a chain of thought,
    so it is pinned to ``chat``: a thinking-mode run would render an empty
    ``think`` block around that letter.
    """
    del kwargs
    turns, spoken = _audio_turns(
        conversations,
        "esc50_choice",
        "chat",
        lambda message, _question: _answer(str(message["value"]), mode="chat"),
    )
    return turns, _audio_refs("esc50_choice", example, spoken)


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("cota_choice")
def cota_choice_preprocess(conversations, example, **kwargs):
    """Audio MCQ with a chain of thought, supervised through ``reasoning_content``.

    The prepared row keeps the reasoning under ``reasoning_content`` on the
    ``gpt`` turn rather than inside its text. It is forwarded in the item's
    ``meta``, which is where the DeepSeek-V4.1 chat template looks for the text
    it puts inside ``think``: the target becomes "reason first, then answer",
    matching what the checkpoint does natively, instead of a reasoning chain
    concatenated onto the answer as ordinary text.

    A row without reasoning is refused rather than trained as a plain MCQ — the
    whole point of this source is the chain of thought, and silently dropping it
    would only show up as a model that stopped reasoning.
    """
    del kwargs

    def letter_with_reasoning(message, _question):
        reasoning = message.get("reasoning_content")
        if not reasoning:
            raise ValueError("cota_choice: the assistant turn carries no reasoning_content")
        return _answer(str(message["value"]), mode="thinking", reasoning=str(reasoning))

    turns, spoken = _audio_turns(conversations, "cota_choice", "thinking", letter_with_reasoning)
    return turns, _audio_refs("cota_choice", example, spoken)


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("esc50_choice_chat")
def esc50_choice_chat_preprocess(conversations, example, **kwargs):
    """ESC-50 MCQ restated as a natural-language answer for ``thinking_mode: chat``.

    The assistant turn becomes ``"Based on the audio, the correct answer is
    **(B) <option>**."``, with the option text taken from the question. The
    letter stays in parentheses because that is how the evaluation harness parses
    a reply; the sentence around it is what keeps a short greedy decode
    producing something a parser can read.
    """
    del kwargs

    def sentence(message, question):
        return _answer(_chat_sentence(str(message["value"]).strip().upper(), question), mode="chat")

    turns, spoken = _audio_turns(conversations, "esc50_choice_chat", "chat", sentence)
    return turns, _audio_refs("esc50_choice_chat", example, spoken)


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("cota_choice_chat")
def cota_choice_chat_preprocess(conversations, example, **kwargs):
    """CoTA MCQ restated as answer + summary for ``thinking_mode: chat``.

    The answer sentence comes first and CoTA's ``Summary:`` paragraph follows, so
    a short greedy decode sees the parsed answer immediately while the
    audio-grounded explanation is still supervised. The summary loses a trailing
    "the answer is X" verdict, which the sentence above already states.
    """
    del kwargs

    def answer_with_summary(message, question):
        header = _chat_sentence(str(message["value"]).strip().upper(), question)
        match = _SUMMARY_RE.search(str(message.get("reasoning_content") or ""))
        summary = _VERDICT_RE.sub("", match.group(1)).strip() if match else ""
        return _answer(f"{header}\n\n{summary}" if summary else header, mode="chat")

    turns, spoken = _audio_turns(conversations, "cota_choice_chat", "chat", answer_with_summary)
    return turns, _audio_refs("cota_choice_chat", example, spoken)
