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

"""Prepare MMAU-mini as a SeedOmni audio-MCQ evaluation shard.

MMAU-mini is the out-of-domain transfer set: a thousand audio questions that
never appear in training, spanning sound, music and speech. Its options cannot
be answered from the wording alone, which is what makes a score on it mean
something — an audio-blind model has to guess.

Output rows match the CoTA / ESC-50 prepared shards, so one loader and one
evaluation harness read all three::

    conversations  JSON bytes: [{"from": "human", ...}, {"from": "gpt", ...}]
    audios         list<binary>: one 16 kHz PCM wav per row
    audio_sha256   string: hash of the wav bytes
    answer_letter  string: upper-case letter, A-D
    source         string: "mmau_mini"
    category       string: parent category from ``other_attributes``
    task           string: "sound" / "music" / "speech"

The release orders the correct option first far more often than chance (A is
38%), so option positions are permuted per clip and the answer letter follows
the permutation. The permutation is derived from the clip hash and the seed, so
the shard is reproducible.

Expected input columns: ``context`` (``{"bytes": ...}`` or raw bytes),
``instruction``, ``choices`` (four strings, each prefixed ``(A)`` … ``(D)``),
``answer`` (the correct letter, bare or parenthesised), and optionally
``other_attributes`` (``{"category": ..., "task": ...}``).

Usage::

    python scripts/audio/prepare_mmau.py \
        --input mmau_mini.parquet \
        --output_dir prepared/mmau_mini/test
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np


LETTERS = "ABCD"
SAMPLE_RATE = 16000
# "(A) option text" — the prefix MMAU puts on every choice.
CHOICE_RE = re.compile(r"^\(([A-Da-d])\)\s*")
# The answer column holds a letter and nothing else — "(A)", "A", "b)", "(c)".
# Matched whole rather than by prefix: a prefix match accepts "A dog" or the "a"
# in a prose answer and scores the row against the wrong option, and a mislabelled
# row is worse than a dropped one because nothing records it.
ANSWER_RE = re.compile(r"^\s*\(?([A-Da-d])\)?[\s.,;:]*$")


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


def _as_str(value) -> str | None:
    """A metadata attribute as a string, or ``None`` when it is absent."""
    return None if value is None else str(value)


def parse_row(row: dict, seed: int, audio_sha: str) -> dict:
    """One question with shuffled options, and the letter it now answers to."""
    choices = [str(choice) for choice in row["choices"]]
    if len(choices) != len(LETTERS):
        raise ValueError(f"expected four choices: got {len(choices)}")

    # Keyed by the label the release wrote, then read back in A-D order: the
    # answer column names a *letter*, so mapping it to an option by list position
    # would silently relabel a row whose choices are not listed in order — and
    # the row would stay self-consistent, so nothing downstream could catch it.
    by_letter = {}
    for choice in choices:
        match = CHOICE_RE.match(choice)
        if match is None:
            raise ValueError(f"choice is missing its (A)-(D) prefix: {choice!r}")
        by_letter[match.group(1).upper()] = CHOICE_RE.sub("", choice).strip()
    if sorted(by_letter) != list(LETTERS):
        raise ValueError(f"expected (A)-(D) prefixes: got {sorted(by_letter)}")
    texts = [by_letter[letter] for letter in LETTERS]

    answer = str(row["answer"]).strip()
    match = ANSWER_RE.search(answer)
    if match is None or match.group(1).upper() not in LETTERS:
        raise ValueError(f"unparseable answer: {answer!r}")
    answer_index = LETTERS.index(match.group(1).upper())

    # ``order[position] = index into the release's options``, so the correct one
    # lands wherever ``order`` puts ``answer_index``.
    order = random.Random(f"{seed}:{audio_sha}").sample(range(len(LETTERS)), len(LETTERS))
    question = (
        str(row["instruction"]).strip()
        + "\n"
        + "\n".join(f"({LETTERS[position]}) {texts[index]}" for position, index in enumerate(order))
    )
    return {"question": question, "letter": LETTERS[order.index(answer_index)]}


def build(input_path: Path, output_dir: Path, *, seed: int = 42) -> dict:
    """Write one ``test`` shard plus ``manifest.json``; return the manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    dropped: Counter = Counter()
    for record in pq.read_table(input_path).to_pylist():
        try:
            wav = clip_wav(record, "context")
            sha = hashlib.sha256(wav).hexdigest()
            parsed = parse_row(record, seed, sha)
        except (KeyError, TypeError, ValueError) as exc:
            # Grouped by message, so the manifest says how many rows hit each
            # distinct problem rather than one bucket for all of them.
            dropped[drop_key(exc)] += 1
            continue

        attributes = record.get("other_attributes")
        if isinstance(attributes, (str, bytes, bytearray)):
            # The column is a metadata blob and lands as JSON rather than a
            # struct in some exports. Decoded here so the eval columns survive; a
            # blob that does not decode to an object is ignored, not fatal.
            try:
                attributes = json.loads(attributes)
            except (TypeError, ValueError):
                attributes = {}
        if not isinstance(attributes, dict):
            attributes = {}
        rows.append(
            {
                "conversations": json.dumps(
                    [
                        {"from": "human", "value": parsed["question"]},
                        {"from": "gpt", "value": parsed["letter"]},
                    ],
                    ensure_ascii=False,
                ).encode("utf-8"),
                "audios": [wav],
                "audio_sha256": sha,
                "answer_letter": parsed["letter"],
                "source": "mmau_mini",
                # Coerced or dropped, never passed through: the column is
                # ``string``, so a numeric id from the release would fail the
                # table write outside the row loop and kill the whole run.
                "category": _as_str(attributes.get("category")),
                "task": _as_str(attributes.get("task")),
            }
        )
    if not rows:
        raise SystemExit(f"no usable rows in {input_path}; dropped: {dict(dropped)}")
    if dropped:
        # This release's column layout cannot be checked from this repository, so
        # an input in a different shape would otherwise show up only as a shard
        # quietly smaller than the corpus — and as a score computed over a fraction
        # of it. Naming the top reason points at the column to look at.
        reason, count = dropped.most_common(1)[0]
        print(
            f"warning: dropped {sum(dropped.values())} row(s), kept {len(rows)}; "
            f"most common reason {reason!r} ({count}). Check the input's columns against "
            f"this script's docstring.",
            file=sys.stderr,
        )

    schema = pa.schema(
        [
            ("conversations", pa.binary()),
            ("audios", pa.list_(pa.binary())),
            ("audio_sha256", pa.string()),
            ("answer_letter", pa.string()),
            ("source", pa.string()),
            ("category", pa.string()),
            ("task", pa.string()),
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "test-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out_path)

    manifest = {
        "source": str(input_path),
        "seed": seed,
        "rows": len(rows),
        "dropped": dict(dropped),
        "answer_distribution": dict(Counter(row["answer_letter"] for row in rows).most_common()),
        "task_distribution": dict(Counter(row["task"] for row in rows).most_common()),
        "files": {out_path.name: hashlib.sha256(out_path.read_bytes()).hexdigest()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  python scripts/audio/prepare_mmau.py \\\n"
            "      --input mmau_mini.parquet \\\n"
            "      --output_dir prepared/mmau_mini/test\n"
        ),
    )
    parser.add_argument("--input", required=True, metavar="PATH", help="MMAU-mini parquet file.")
    parser.add_argument("--output_dir", required=True, metavar="DIR", help="Directory for the prepared shard.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the option shuffle (default: 42).")
    args = parser.parse_args()

    manifest = build(Path(args.input), Path(args.output_dir), seed=args.seed)
    print(json.dumps({"rows": manifest["rows"], "dropped": manifest["dropped"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
