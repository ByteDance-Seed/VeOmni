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

"""Turn CoTA ``choice`` parquet rows into SeedOmni audio-CoT training shards.

Audio-Reasoner-CoTA (``zhifeixie/Audio-Reasoner-CoTA``) stores each sample as an
inline clip plus a question with four lettered options and an assistant turn
whose ``<THINK>`` block reasons towards a letter. This rewrites one such row
into the layout the SeedOmni ``cota_choice`` preprocessor reads::

    conversations  JSON bytes: [{"from": "human", ...}, {"from": "gpt", ...}]
    audios         list<binary>: one 16 kHz PCM wav per row
    audio_sha256   string: hash of the wav bytes, also the split key
    answer_letter  string: rebalanced letter, upper case
    source         string: "cota_choice"

The reasoning chain loses CoTA's ``<PLANNING>``-style tags and is stored as
plain prose under ``reasoning_content`` on the ``gpt`` turn — that is the text
the DeepSeek-V4.1 chat template puts inside its ``think`` block, so training
supervises "reason first, then answer" instead of a chain concatenated onto the
answer.

Three properties are what make the shard usable:

* **Split by clip.** The train/val assignment is a hash of the wav bytes, so one
  clip never lands on both sides. A clip carrying several questions keeps them
  all — they are distinct samples and all land on the same side with it — while
  an exact repeat of the same (clip, question) pair is dropped.
* **Balanced letters.** CoTA's own answers favour one letter (54% C on its MELD
  subset), which a model can exploit by always answering it. Option positions
  are permuted per clip and every reference in the reasoning — ``(x)``, ``[x]``,
  ``option x`` or the verdict itself, in either case — is rewritten to match.
* **Reproducible.** The permutation and the split both derive from a seed plus
  the clip hash, so re-running the script reproduces the shard byte for byte.

Expected columns: ``user`` and ``assistant`` strings, plus ``audio`` in either
shape a parquet audio column comes in — ``{"bytes": ...}`` (plain ``pyarrow``) or
``{"array": [...], "sampling_rate": N}`` (the HF ``Audio`` feature as ``datasets``
materialises it). Both are re-encoded to 16 kHz.

Rows that cannot be used — no four-option question, no ``<THINK>`` block, no
answer sentence after ``</THINK>``, an empty or undecodable clip — are counted by
reason in the manifest and skipped rather than aborting the run.

Usage::

    python scripts/audio/prepare_cota.py \
        --inputs 'cota/*/choice.parquet' \
        --output_dir prepared/cota
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16000
LETTERS = "abcd"

# CoTA wraps its reasoning in ``<THINK>`` and delimits sections such as
# ``<PLANNING>`` / ``<CAPTION>`` / ``<REASONING>`` inside it.
SECTION_RE = re.compile(r"<(PLANNING|CAPTION|REASONING|SUMMARY)>(.*?)</\1>", re.S)
TAG_RE = re.compile(r"<[^>]+>")
# The optional wrapper CoTA puts around the final verdict, outside ``</THINK>``.
RESPONSE_RE = re.compile(r"<RESPONSE>(.*?)</RESPONSE>", re.S)

# "(a) option text" — the marker that separates the four options. Case
# insensitive because a corpus that upper-cases its labels is the same corpus.
OPTION_SPLIT_RE = re.compile(r"\(([a-dA-D])\)\s*")

# What may end a letter that is meant as an option rather than as a word. A bare
# letter followed by anything else is prose — the article in "the answer is a dog"
# is not option A, and rewriting it would corrupt the sentence.
VERDICT_TERMINATORS = ".,;:!?)]}"
VERDICT_END = "[" + re.escape(VERDICT_TERMINATORS) + "]"
_VERDICT_WORDS = r"(?i:(?P<verdict>(?:the\s+)?(?:correct\s+)?answer\s+is\s*))"

# The verdict itself. A bare letter has to *end* the verdict — bracketed, or
# followed only by punctuation or end of text. A looser pattern reads the article
# in "The answer is a dog." as option A and the one in "The answer is correct."
# as C, and a mislabelled row is worse than a dropped one because nothing records
# it: the row stays self-consistent and the permutation carries the wrong letter
# into the target.
VERDICT_RE = re.compile(
    r"(?i)(?:the\s+)?(?:correct\s+)?answer\s+is\s*"
    r"(?:\((?P<bracketed>[a-d])\)"
    r"|\[(?P<square>[a-d])\]"
    r"|(?P<bare>[a-d])(?=" + VERDICT_END + r"|\s*$))"
)

# Every letter a reasoning chain can point at an option with: "(b)", "[b]",
# "option b", and the verdict's own "answer is B". Rewritten through one pass of
# this alternation rather than three successive ``sub`` calls — successive passes
# would rescan each other's output and remap the same letter twice, which is
# exactly the silent contradiction this rewrite exists to avoid.
#
# The verdict form deliberately uses a *looser* lookahead than VERDICT_RE. A
# verdict has to be the last thing in the turn, but a reference inside the
# reasoning is usually argued for in the same sentence — "the answer is B because
# the voice is light" — and holding it to the verdict's rule would leave it
# pointing at the old letter after the permutation moved the answer, which is the
# silent contradiction this rewrite exists to prevent. Which matches are really
# references is decided by ``_is_option_reference``.
OPTION_REFERENCE_RE = re.compile(
    _VERDICT_WORDS + r"(?P<verdict_letter>[a-dA-D])(?=\s|" + VERDICT_END + r"|$)"
    r"|(?P<bracket>[\[(])(?P<bracket_letter>[a-dA-D])(?=[)\]])"
    r"|(?i:(?P<word>\boption\s+))(?P<word_letter>[a-dA-D])\b"
)


def _is_option_reference(letter: str, terminated: bool) -> bool:
    """Whether a bare letter after "answer is" names an option rather than a word.

    An upper-case letter is a reference wherever it appears, because that is how
    CoTA spells an option — "the answer is B because the voice is light" states the
    answer and argues for it in one sentence. A lower-case letter is a reference
    only when it *ends* the verdict ("the answer is b."), which is an unambiguous
    mention; lower case followed by prose is left alone, because deciding which
    "answer is a ..." is an article and which is option A would mean guessing.
    """
    return letter.isupper() or terminated


# The three prepare_*.py scripts are run standalone (they get copied to whichever
# box holds the corpus), so each keeps its own copy of the clip handling rather
# than importing a sibling. Keep this block identical across them: a shard has to
# mean the same thing whichever script produced it.


def drop_key(exc: Exception) -> str:
    """The short reason a row was dropped, for the manifest's ``dropped`` counts.

    Every raise site spells its message as ``"<reason>: <detail>"``, so the key
    stays stable when a detail changes while the detail stays on the exception
    for whoever inspects one bad sample.
    """
    return str(exc).split(":", 1)[0]


def _to_mono(samples) -> np.ndarray:
    """Mono float32; channels are averaged because the audio tower takes mono."""
    raw = np.asarray(samples)
    if np.issubdtype(raw.dtype, np.integer):
        # An int waveform is scaled by its own dtype, and how (PCM16 / 32,
        # full-scale or not) is not written down anywhere in the row. Casting
        # would turn a quiet clip into a square wave and a loud one into noise,
        # so this refuses rather than guesses.
        raise ValueError(f"integer waveform of dtype {raw.dtype}: expected float samples in [-1, 1]")
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0:
        raise ValueError("empty clip")
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D samples: got shape {tuple(array.shape)}")
    # Decoders return ``(frames, channels)``, and a bare waveform is read the
    # same way — a real clip has far more frames than channels. Guessing the
    # other orientation collapses the clip to one value per channel.
    axis = 1 if array.shape[1] <= array.shape[0] else 0
    return array.mean(axis=axis, dtype=np.float32)


def _decode(blob: bytes) -> tuple[np.ndarray, int]:
    """Decode an encoded container into ``(mono samples, rate)``."""
    import soundfile

    # ``always_2d=False`` keeps a mono file 1-D, and ``sf.read`` never resamples,
    # so the returned rate is the file's own.
    try:
        samples, rate = soundfile.read(io.BytesIO(bytes(blob)), dtype="float32", always_2d=False)
    except RuntimeError as exc:
        # ``LibsndfileError`` is a ``RuntimeError``, and a corpus of thousands of
        # clips will contain one the decoder refuses. Re-raised as a ValueError
        # with a stable message: the underlying one names the BytesIO object, so
        # using it as the manifest's drop key would put a memory address in it.
        raise ValueError(f"undecodable audio: {type(exc).__name__}") from exc
    return _to_mono(samples), int(rate)


def clip_samples(value, declared_rate: int | None = None) -> tuple[np.ndarray, int]:
    """``(mono samples, rate)`` for one row's clip column.

    A parquet audio column arrives in two shapes and both are real:

    * ``{"bytes": ...}`` — what plain ``pyarrow`` hands back for an encoded
      container (wav / flac / ogg / m4a ...);
    * ``{"array": [...], "sampling_rate": N}`` — what ``datasets`` materialises
      for a column declared as the HF ``Audio`` feature.

    A bare ``bytes`` / list column is accepted too, and a bare list then needs
    ``declared_rate``: every shard is re-encoded to 16 kHz, so guessing an input
    rate would silently stretch or shorten the clip.
    """
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return _decode(value["bytes"])
        if value.get("array") is not None:
            rate = value.get("sampling_rate") or declared_rate
            if not rate:
                raise ValueError("audio declares no sampling_rate")
            return _to_mono(value["array"]), int(rate)
        raise ValueError(f"unsupported audio column keys: {sorted(value)}")
    if isinstance(value, (bytes, bytearray)):
        return _decode(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        if not declared_rate:
            raise ValueError("audio declares no sampling_rate")
        return _to_mono(value), int(declared_rate)
    raise ValueError(f"unsupported audio column type: {type(value).__name__}")


def clip_wav(record: dict, column: str) -> bytes:
    """The row's clip as mono 16 kHz wav bytes."""
    samples, rate = clip_samples(record[column], record.get("sampling_rate"))
    return wav_16k(samples, rate)


def wav_16k(samples, rate: int) -> bytes:
    """Re-encode a clip as mono 16 kHz PCM wav.

    One container and one rate for every shard this repository prepares, so the
    audio tower has a single decode path and a clip's declared length cannot
    drift between corpora.
    """
    import librosa
    import soundfile

    if rate != SAMPLE_RATE:
        samples = librosa.resample(np.asarray(samples, dtype=np.float32), orig_sr=rate, target_sr=SAMPLE_RATE)

    buffer = io.BytesIO()
    soundfile.write(buffer, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def split_reasoning(assistant: str) -> str:
    """CoTA's ``<THINK>`` body as plain prose, with its tags stripped.

    The section names are kept as prefixes (``Planning: ...``) because they say
    which part of the reasoning a sentence belongs to, and the chat template
    only ever sees one string.
    """
    think = assistant.split("<THINK>", 1)
    if len(think) != 2:
        raise ValueError("no <THINK> block")
    body = think[1].split("</THINK>", 1)[0]

    # Walked rather than collected with ``findall``, so prose that sits outside
    # the recognised tags survives in its original order. A chain that opens with
    # a sentence before its first section is common, and ``findall`` would drop
    # exactly that — silently, since a chain with one tagged section still looks
    # complete.
    parts = []
    cursor = 0
    for match in SECTION_RE.finditer(body):
        lead = " ".join(TAG_RE.sub(" ", body[cursor : match.start()]).split())
        if lead:
            parts.append(lead)
        cleaned = " ".join(TAG_RE.sub(" ", match.group(2)).split())
        if cleaned:
            parts.append(f"{match.group(1).capitalize()}: {cleaned}")
        cursor = match.end()
    tail = " ".join(TAG_RE.sub(" ", body[cursor:]).split())
    if tail:
        parts.append(tail)

    if not parts:
        raise ValueError("empty <THINK> body")
    return "\n".join(parts)


def _outside_responses(tail: str) -> str:
    """The turn with every complete ``<RESPONSE>`` block removed.

    Searching this first is what gives a verdict stated outside the wrapper
    precedence: in ``<RESPONSE>The answer is B.</RESPONSE>The answer is C.`` the
    row's own verdict is the C, and a plain search over the turn would take the B
    that happens to come first.
    """
    return RESPONSE_RE.sub(" ", tail)


def _inside_response(tail: str) -> str | None:
    """The contents of the first complete ``<RESPONSE>`` block, if there is one."""
    wrapped = RESPONSE_RE.search(tail)
    return " ".join(wrapped.group(1).split()) if wrapped else None


def parse_row(user: str, assistant: str) -> dict:
    """Split one CoTA row into preamble, options, reasoning, and answer letter."""
    question = user.replace("<audio>", "").strip()
    matches = list(OPTION_SPLIT_RE.finditer(question))
    labels = [match.group(1).lower() for match in matches]
    if sorted(labels) != list(LETTERS):
        raise ValueError(f"expected four (a)-(d) options: got {labels}")

    preamble = question[: matches[0].start()].strip()
    options = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        options[match.group(1).lower()] = question[match.end() : end].strip()

    # The verdict is the part after ``</THINK>``. Searching the whole turn
    # instead would let a chain that merely discusses a letter become the label,
    # which is the difference between a dropped row and a mislabelled one — and
    # ``rsplit`` returns the *whole* turn when the closer is missing, so the
    # closer is required rather than assumed.
    if "</THINK>" not in assistant:
        raise ValueError("no </THINK> to close the reasoning block")
    tail = assistant.rsplit("</THINK>", 1)[-1]
    # The text outside any ``<RESPONSE>`` wrapper is searched first, so a verdict
    # the row states there wins over one inside the wrapper. Only when nothing
    # outside matches is the wrapper read — which is the common case, and the one
    # where a bare letter before ``</RESPONSE>`` would otherwise be rejected.
    match = VERDICT_RE.search(_outside_responses(tail))
    if not match:
        inside = _inside_response(tail)
        match = VERDICT_RE.search(inside) if inside is not None else None
    if not match:
        raise ValueError("no 'the answer is X' after </THINK>")

    return {
        "preamble": preamble,
        "options": options,
        "reasoning": split_reasoning(assistant),
        "letter": next(letter for letter in match.groups() if letter is not None).lower(),
    }


def remap_options(parsed: dict, seed: int, audio_sha: str) -> dict:
    """Shuffle option positions and rewrite every answer reference to match.

    The permutation is derived from the clip hash, so the same clip always comes
    out with the same letters: the split and the shuffle are reproducible
    together, and the letter distribution over the shard stops tracking CoTA's.
    """
    order = random.Random(f"{seed}:{audio_sha}").sample(LETTERS, len(LETTERS))  # new position -> old label
    old_to_new = {old: new for new, old in zip(LETTERS, order, strict=True)}

    def remap(letter: str) -> str:
        """The new letter, in the case the source used."""
        new = old_to_new[letter.lower()]
        return new.upper() if letter.isupper() else new

    def rewrite(match: re.Match) -> str:
        letter = match.group("verdict_letter")
        if letter is not None:
            # A lower-case letter followed by prose ("the answer is a dog") is not
            # a reference; returning the match verbatim keeps the sentence as the
            # corpus wrote it.
            following = match.string[match.end("verdict_letter") : match.end("verdict_letter") + 1]
            if not _is_option_reference(letter, terminated=following in ("", *VERDICT_TERMINATORS)):
                return match.group(0)
            return match.group("verdict") + remap(letter)

        for prefix, group in (("bracket", "bracket_letter"), ("word", "word_letter")):
            if match.group(group) is not None:
                # The prefix is whatever the source wrote — "(x)", "[x]" or
                # "option x" — so the rewrite keeps each form's spelling and only
                # the letter moves.
                return match.group(prefix) + remap(match.group(group))
        raise AssertionError(f"unmatched option reference: {match.group(0)!r}")

    question = (
        parsed["preamble"]
        + "\n"
        + "\n".join(f"({new}) {parsed['options'][old]}" for new, old in zip(LETTERS, order, strict=True))
    )
    reasoning = OPTION_REFERENCE_RE.sub(rewrite, parsed["reasoning"])
    return {
        "question": question,
        "reasoning": reasoning,
        "letter": old_to_new[parsed["letter"]].upper(),
    }


def split_of(audio_sha: str, seed: int, val_ratio: float) -> str:
    """``"val"`` or ``"train"`` for a clip hash, in the requested proportion."""
    digest = hashlib.sha256(f"{seed}:{audio_sha}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 0xFFFFFFFF < val_ratio else "train"


def expand_inputs(patterns: list[str]) -> list[Path]:
    """Resolve the ``--inputs`` arguments, expanding any that are globs."""
    paths: list[Path] = []
    for pattern in patterns:
        matched = sorted(glob.glob(pattern))
        if not matched:
            raise SystemExit(f"--inputs: {pattern!r} matched no files")
        paths.extend(Path(path) for path in matched)
    return paths


def build(inputs: list[Path], output_dir: Path, *, seed: int = 42, val_ratio: float = 0.2) -> dict:
    """Write ``train`` / ``val`` shards plus ``manifest.json``; return the manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not 0.0 < val_ratio < 1.0:
        raise SystemExit(f"--val_ratio must be in (0, 1), got {val_ratio}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for part in ("train", "val"):
        (output_dir / part).mkdir(exist_ok=True)

    rows: dict[str, list[dict]] = {"train": [], "val": []}
    dropped: Counter = Counter()
    seen: set[tuple[str, str]] = set()
    for path in inputs:
        for record in pq.read_table(path).to_pylist():
            try:
                parsed = parse_row(record["user"], record["assistant"])
                wav = clip_wav(record, "audio")
            except (KeyError, TypeError, ValueError) as exc:
                # Grouped by reason, so the manifest says how many rows hit each
                # distinct problem rather than one bucket for all of them.
                dropped[drop_key(exc)] += 1
                continue

            sha = hashlib.sha256(wav).hexdigest()
            # Keyed on the clip *and* its question: CoTA asks several questions
            # about one recording, and those are distinct samples that belong on
            # the same side of the split. Only an exact repeat of a pair is a
            # duplicate, and keeping it would weight that pair twice.
            key = (sha, parsed["preamble"] + str(parsed["options"]))
            if key in seen:
                dropped["duplicate audio_sha256 + question"] += 1
                continue
            seen.add(key)

            remapped = remap_options(parsed, seed, sha)
            conversations = [
                {"from": "human", "value": remapped["question"]},
                {"from": "gpt", "value": remapped["letter"], "reasoning_content": remapped["reasoning"]},
            ]
            rows[split_of(sha, seed, val_ratio)].append(
                {
                    "conversations": json.dumps(conversations, ensure_ascii=False).encode("utf-8"),
                    "audios": [wav],
                    "audio_sha256": sha,
                    "answer_letter": remapped["letter"],
                    "source": "cota_choice",
                }
            )

    schema = pa.schema(
        [
            ("conversations", pa.binary()),
            ("audios", pa.list_(pa.binary())),
            ("audio_sha256", pa.string()),
            ("answer_letter", pa.string()),
            ("source", pa.string()),
        ]
    )
    for part, part_rows in rows.items():
        if not part_rows:
            raise SystemExit(f"no rows for split {part!r}; lower --val_ratio or pass more inputs")
        pq.write_table(pa.Table.from_pylist(part_rows, schema=schema), output_dir / part / f"{part}-00000.parquet")

    # Reported rather than asserted: the split is a pure function of the clip hash
    # and every row sharing a clip carries the same one, so an overlap cannot
    # arise here — but the number is what a val score's credibility rests on, and
    # it costs one set intersection to publish it.
    shas = {part: {row["audio_sha256"] for row in part_rows} for part, part_rows in rows.items()}
    overlap = shas["train"] & shas["val"]

    manifest = {
        "sources": [str(path) for path in inputs],
        "seed": seed,
        "val_ratio": val_ratio,
        "counts": {part: len(part_rows) for part, part_rows in rows.items()},
        "dropped": dict(dropped),
        "audio_sha256_overlap": len(overlap),
        "files": {
            str(path.relative_to(output_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output_dir.rglob("*.parquet"))
        },
        "letter_distribution": {
            part: dict(Counter(row["answer_letter"] for row in part_rows).most_common())
            for part, part_rows in rows.items()
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python scripts/audio/prepare_cota.py \\\n"
            "      --inputs 'cota/*/choice.parquet' \\\n"
            "      --output_dir prepared/cota\n"
        ),
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="PATH|GLOB",
        help="CoTA choice parquet file(s); a glob is expanded.",
    )
    parser.add_argument("--output_dir", required=True, metavar="DIR", help="Directory for the prepared shards.")
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for the option shuffle and the split (default: 42)."
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Fraction of distinct clips held out for validation (default: 0.2).",
    )
    args = parser.parse_args()

    manifest = build(expand_inputs(args.inputs), Path(args.output_dir), seed=args.seed, val_ratio=args.val_ratio)
    print(json.dumps({"counts": manifest["counts"], "dropped": manifest["dropped"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
