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

"""Prepare ESC-50 as an audio-necessary four-way MCQ shard.

The question names four candidate sound-event categories and nothing else, so
the clip's content is what decides the answer letter — a model that ignores the
audio cannot do better than chance. That property is the point of this source:
it keeps a frozen backbone from finding an "answer from the wording" optimum.

Split follows ESC-50's own official folds, so no clip crosses the boundary::

    folds 1-4 -> train (3200 clips)
    fold 5    -> val   (800 clips)

The four options are the true category plus three distractors sampled from the
categories present in the input, with positions permuted per file name. The
permutation is seeded, so re-running the script reproduces the shard.

Output rows match the CoTA shard, so one loader reads both::

    conversations  JSON bytes: [{"from": "human", ...}, {"from": "gpt", ...}]
    audios         list<binary>: one 16 kHz PCM wav per row
    audio_sha256   string: hash of the wav bytes
    answer_letter  string: upper-case letter, A-D
    source         string: "esc50_choice"
    category       string: the clip's true sound-event label

Expected input columns: ``audio`` (``{"bytes": ..., "path": ...}`` or raw
bytes), ``category``, ``filename``, ``fold`` (1-5).

Usage::

    python scripts/audio/prepare_esc50.py \
        --inputs 'esc50/*.parquet' \
        --output_dir prepared/esc50
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np


LETTERS = "ABCD"
SAMPLE_RATE = 16000
QUESTION = "Which of the following sound events is present in this audio clip?"
TRAIN_FOLDS = frozenset({1, 2, 3, 4})
VAL_FOLDS = frozenset({5})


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


def build_row(record: dict, categories: list[str], seed: int) -> dict:
    """One MCQ row: four categories in shuffled positions, answer letter derived."""
    true = str(record["category"])
    name = str(record["filename"])
    if true not in categories:
        raise ValueError(f"unknown category: {true!r} is not among the input's categories")

    rng = random.Random(f"{seed}:{name}")
    pool = [category for category in categories if category != true]
    if len(pool) < 3:
        # A four-way question needs three distinct distractors. Repeating one
        # would make the row ambiguous, so the input is the problem.
        raise ValueError(f"too few categories: a four-way question needs three distinct distractors, got {len(pool)}")
    distractors = rng.sample(pool, 3)
    # ``order[position] = index into [true, *distractors]``, so the true option
    # lands wherever ``order`` puts index 0 and the letter follows from that.
    order = rng.sample(range(4), 4)
    choices = [true, *distractors]
    letter = LETTERS[order.index(0)]
    question = (
        QUESTION + "\n" + "\n".join(f"({LETTERS[position]}) {choices[index]}" for position, index in enumerate(order))
    )

    wav = clip_wav(record, "audio")
    return {
        "conversations": json.dumps(
            [{"from": "human", "value": question}, {"from": "gpt", "value": letter}], ensure_ascii=False
        ).encode("utf-8"),
        "audios": [wav],
        "audio_sha256": hashlib.sha256(wav).hexdigest(),
        "answer_letter": letter,
        "source": "esc50_choice",
        "category": true,
    }


def build(inputs: list[Path], output_dir: Path, *, seed: int = 42) -> dict:
    """Write the ``train`` / ``val`` shards plus ``manifest.json``; return the manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    records = []
    for path in inputs:
        table = pq.read_table(path)
        missing = [column for column in ("audio", "category", "filename", "fold") if column not in table.column_names]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {missing}; ESC-50 shards carry audio/category/filename/fold")
        records.extend(table.to_pylist())
    if not records:
        raise SystemExit("no rows in the given inputs")

    categories = sorted({str(record["category"]) for record in records})
    if len(categories) < 4:
        raise SystemExit(
            f"ESC-50 needs at least four distinct categories to build a four-way question, got {len(categories)}"
        )
    try:
        folds_present = Counter(int(record["fold"]) for record in records)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"the fold column is not an integer: {exc}") from exc
    if not folds_present.keys() & TRAIN_FOLDS or not folds_present.keys() & VAL_FOLDS:
        # One side would be empty, so the run would either fail later with a less
        # useful message or produce a shard with no val split at all.
        raise SystemExit(f"the fold column holds {sorted(folds_present)}; ESC-50 folds run 1-5")

    schema = pa.schema(
        [
            ("conversations", pa.binary()),
            ("audios", pa.list_(pa.binary())),
            ("audio_sha256", pa.string()),
            ("answer_letter", pa.string()),
            ("source", pa.string()),
            ("category", pa.string()),
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_split: dict[str, list[dict]] = {}
    dropped_by_split: dict[str, Counter] = {}
    stats: dict[str, dict] = {}
    for split, folds in (("train", TRAIN_FOLDS), ("val", VAL_FOLDS)):
        rows: list[dict] = []
        dropped: Counter = Counter()
        for record in records:
            if int(record["fold"]) not in folds:
                continue
            try:
                rows.append(build_row(record, categories, seed))
            except (KeyError, TypeError, ValueError) as exc:
                dropped[drop_key(exc)] += 1
        if not rows:
            raise SystemExit(f"no rows for split {split!r}; does the input carry fold column values {sorted(folds)}?")
        rows_by_split[split] = rows
        dropped_by_split[split] = dropped

    # ESC-50's folds are disjoint by construction, so an overlap here means the
    # input repeats a clip under two folds — which would make the val score
    # partly a training-set score.
    overlap = {row["audio_sha256"] for row in rows_by_split["train"]} & {
        row["audio_sha256"] for row in rows_by_split["val"]
    }
    if overlap:
        raise SystemExit(f"audio hash overlap between folds: {len(overlap)} clips appear in both train and val")

    for split, rows in rows_by_split.items():
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        out_path = split_dir / f"{split}-00000.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), out_path)
        stats[split] = {
            "rows": len(rows),
            "dropped": dict(dropped_by_split[split]),
            "answer_distribution": dict(Counter(row["answer_letter"] for row in rows).most_common()),
            "categories": len(categories),
            "path": str(out_path),
        }

    manifest = {
        "seed": seed,
        "folds": {"train": sorted(TRAIN_FOLDS), "val": sorted(VAL_FOLDS)},
        "splits": stats,
        "files": {
            str(path.relative_to(output_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output_dir.rglob("*.parquet"))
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
            "  python scripts/audio/prepare_esc50.py \\\n"
            "      --inputs 'esc50/*.parquet' \\\n"
            "      --output_dir prepared/esc50\n"
        ),
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="PATH|GLOB",
        help="ESC-50 parquet shard(s); a glob is expanded.",
    )
    parser.add_argument("--output_dir", required=True, metavar="DIR", help="Directory for the prepared shards.")
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for the distractor and option shuffle (default: 42)."
    )
    args = parser.parse_args()

    paths: list[Path] = []
    for pattern in args.inputs:
        matched = sorted(glob.glob(pattern))
        if not matched:
            raise SystemExit(f"--inputs: {pattern!r} matched no files")
        paths.extend(Path(path) for path in matched)

    manifest = build(paths, Path(args.output_dir), seed=args.seed)
    print(json.dumps({split: stats["rows"] for split, stats in manifest["splits"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
