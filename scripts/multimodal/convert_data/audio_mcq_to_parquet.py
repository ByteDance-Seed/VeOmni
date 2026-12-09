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

"""Convert audio MCQ datasets (CoTA, ESC-50, MMAU-mini) into SeedOmni parquet shards.

Each corpus is written to the standard SeedOmni conversation row layout::

    source_name    string: "cota_choice" | "esc50_choice" | "mmau_mini"
    conversations  JSON bytes: [{"from": "human", ...}, {"from": "gpt", ...}]
    audios         list<binary>: native-rate audio bytes (no resampling)
    audio_sha256   string: sha256 of the stored audio bytes
    answer_letter  string: rebalanced upper-case answer letter (A-D)

Audio clips keep their **native sampling rate**: encoded containers
(wav / flac / ogg / mp3) are validated and kept verbatim, and raw HF ``Audio``
arrays (``{"array": [...], "sampling_rate": N}``) are wrapped as WAV at their
declared ``sampling_rate``. SeedOmni's ``veomni/data/seed_omni/utils/audio.py``
loads each clip at its native rate and attaches ``AudioMetadata``, letting each
downstream module resample to its own target rate.

Corpora supported via ``--corpus``:

* ``cota`` — Audio-Reasoner-CoTA ``choice`` parquets (``user``, ``assistant``,
  ``audio``). Splits train/val by clip hash, deduplicates exact
  ``(audio_sha256, question)`` pairs, rebalances options per clip while
  rewriting option references in ``reasoning_content``.
* ``esc50`` — ESC-50 parquets (``audio``, ``category``, ``filename``, ``fold``).
  Splits on official folds 1-4 (train) vs 5 (val), sampling three distinct
  distractor categories per clip.
* ``mmau`` — MMAU-mini evaluation parquet (``context``, ``instruction``,
  ``choices``, ``answer``, optional ``other_attributes``). Writes one ``test``
  shard with rebalanced option positions and ``category`` / ``task`` columns.

Usage::

    python scripts/multimodal/convert_data/audio_mcq_to_parquet.py \
        --corpus cota \
        --inputs 'cota/*/choice.parquet' \
        --output_dir prepared/cota

    python scripts/multimodal/convert_data/audio_mcq_to_parquet.py \
        --corpus esc50 \
        --inputs 'esc50/*.parquet' \
        --output_dir prepared/esc50

    python scripts/multimodal/convert_data/audio_mcq_to_parquet.py \
        --corpus mmau \
        --inputs mmau_mini.parquet \
        --output_dir prepared/mmau_mini/test
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np


LETTERS_LOWER = "abcd"
LETTERS_UPPER = "ABCD"

# ── CoTA parsing constants ────────────────────────────────────────────────────

SECTION_RE = re.compile(r"<(PLANNING|CAPTION|REASONING|SUMMARY)>(.*?)</\1>", re.S)
TAG_RE = re.compile(r"<[^>]+>")
RESPONSE_RE = re.compile(r"<RESPONSE>(.*?)</RESPONSE>", re.S)
OPTION_SPLIT_RE = re.compile(r"\(([a-dA-D])\)\s*")

VERDICT_TERMINATORS = ".,;:!?)]}"
VERDICT_END = "[" + re.escape(VERDICT_TERMINATORS) + "]"
_VERDICT_WORDS = r"(?i:(?P<verdict>(?:the\s+)?(?:correct\s+)?answer\s+is\s*))"

VERDICT_RE = re.compile(
    r"(?i)(?:the\s+)?(?:correct\s+)?answer\s+is\s*"
    r"(?:\((?P<bracketed>[a-d])\)"
    r"|\[(?P<square>[a-d])\]"
    r"|(?P<bare>[a-d])(?=" + VERDICT_END + r"|\s*$))"
)

OPTION_REFERENCE_RE = re.compile(
    _VERDICT_WORDS + r"(?P<verdict_letter>[a-dA-D])(?=\s|" + VERDICT_END + r"|$)"
    r"|(?P<bracket>[\[(])(?P<bracket_letter>[a-dA-D])(?=[)\]])"
    r"|(?i:(?P<word>\boption\s+))(?P<word_letter>[a-dA-D])\b"
)

# ── ESC-50 / MMAU constants ───────────────────────────────────────────────────

ESC50_QUESTION = "Which of the following sound events is present in this audio clip?"
ESC50_TRAIN_FOLDS = frozenset({1, 2, 3, 4})
ESC50_VAL_FOLDS = frozenset({5})

MMAU_CHOICE_RE = re.compile(r"^\(([A-Da-d])\)\s*")
MMAU_ANSWER_RE = re.compile(r"^\s*\(?([A-Da-d])\)?[\s.,;:]*$")


# ── Shared audio & IO helpers ─────────────────────────────────────────────────


def drop_key(exc: Exception) -> str:
    """Short drop reason prefix for manifest counters."""
    return str(exc).split(":", 1)[0]


def _to_mono_float32(samples) -> np.ndarray:
    """Validate float waveform samples and downmix multi-channel arrays to mono."""
    raw = np.asarray(samples)
    if np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"integer waveform of dtype {raw.dtype}: expected float samples in [-1, 1]")
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0:
        raise ValueError("empty clip")
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D samples: got shape {tuple(array.shape)}")
    axis = 1 if array.shape[1] <= array.shape[0] else 0
    return array.mean(axis=axis, dtype=np.float32)


def _validate_encoded_bytes(blob: bytes | bytearray) -> bytes:
    """Verify encoded audio container bytes decode to non-empty samples; keep original bytes."""
    import soundfile

    raw = bytes(blob)
    try:
        samples, rate = soundfile.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except RuntimeError as exc:
        raise ValueError(f"undecodable audio: {type(exc).__name__}") from exc
    if int(rate) <= 0:
        raise ValueError(f"invalid sampling_rate: {rate}")
    _to_mono_float32(samples)
    return raw


def _encode_native_wav(samples, rate: int) -> bytes:
    """Wrap float samples as PCM_16 WAV at their native ``rate`` (no resampling)."""
    import soundfile

    rate_int = int(rate)
    if rate_int <= 0:
        raise ValueError(f"invalid sampling_rate: {rate}")
    mono = _to_mono_float32(samples)
    buffer = io.BytesIO()
    soundfile.write(buffer, mono, rate_int, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def extract_clip_bytes(value, declared_rate: int | None = None) -> bytes:
    """Return validated native-rate audio bytes from a parquet audio column.

    Encoded containers (``{"bytes": ...}`` or raw ``bytes``) are validated and
    preserved verbatim at their native rate and container format. Raw float
    waveforms (``{"array": [...], "sampling_rate": N}`` or list/ndarray with
    ``declared_rate``) are wrapped as WAV at their declared ``sampling_rate``.
    """
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return _validate_encoded_bytes(value["bytes"])
        if value.get("array") is not None:
            rate = value.get("sampling_rate") or declared_rate
            if not rate:
                raise ValueError("audio declares no sampling_rate")
            return _encode_native_wav(value["array"], int(rate))
        raise ValueError(f"unsupported audio column keys: {sorted(value)}")
    if isinstance(value, (bytes, bytearray)):
        return _validate_encoded_bytes(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        if not declared_rate:
            raise ValueError("audio declares no sampling_rate")
        return _encode_native_wav(value, int(declared_rate))
    raise ValueError(f"unsupported audio column type: {type(value).__name__}")


def clip_bytes(record: dict, column: str) -> bytes:
    """Extract validated native-rate audio bytes from ``record[column]``."""
    return extract_clip_bytes(record[column], record.get("sampling_rate"))


def expand_inputs(patterns: list[str]) -> list[Path]:
    """Resolve CLI ``--inputs`` arguments, expanding glob patterns."""
    paths: list[Path] = []
    for pattern in patterns:
        matched = sorted(glob.glob(pattern))
        if not matched:
            raise SystemExit(f"--inputs: {pattern!r} matched no files")
        paths.extend(Path(path) for path in matched)
    return paths


def _as_str(value) -> str | None:
    return None if value is None else str(value)


# ── CoTA ──────────────────────────────────────────────────────────────────────


def _is_option_reference(letter: str, terminated: bool) -> bool:
    """Upper-case letters or punctuated/end-of-text lower-case letters name an option."""
    return letter.isupper() or terminated


def split_reasoning(assistant: str) -> str:
    """Extract CoTA's ``<THINK>`` body as plain prose, preserving section prefixes."""
    think = assistant.split("<THINK>", 1)
    if len(think) != 2:
        raise ValueError("no <THINK> block")
    body = think[1].split("</THINK>", 1)[0]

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
    return RESPONSE_RE.sub(" ", tail)


def _inside_response(tail: str) -> str | None:
    wrapped = RESPONSE_RE.search(tail)
    return " ".join(wrapped.group(1).split()) if wrapped else None


def parse_cota_row(user: str, assistant: str) -> dict:
    """Split one CoTA row into preamble, options, reasoning, and answer letter."""
    question = user.replace("<audio>", "").strip()
    matches = list(OPTION_SPLIT_RE.finditer(question))
    labels = [match.group(1).lower() for match in matches]
    if sorted(labels) != list(LETTERS_LOWER):
        raise ValueError(f"expected four (a)-(d) options: got {labels}")

    preamble = question[: matches[0].start()].strip()
    options = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        options[match.group(1).lower()] = question[match.end() : end].strip()

    if "</THINK>" not in assistant:
        raise ValueError("no </THINK> to close the reasoning block")
    tail = assistant.rsplit("</THINK>", 1)[-1]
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


def remap_cota_options(parsed: dict, seed: int, audio_sha: str) -> dict:
    """Shuffle option positions per clip and rewrite option references in reasoning."""
    order = random.Random(f"{seed}:{audio_sha}").sample(LETTERS_LOWER, len(LETTERS_LOWER))
    old_to_new = {old: new for new, old in zip(LETTERS_LOWER, order, strict=True)}

    def remap(letter: str) -> str:
        new = old_to_new[letter.lower()]
        return new.upper() if letter.isupper() else new

    def rewrite(match: re.Match) -> str:
        letter = match.group("verdict_letter")
        if letter is not None:
            following = match.string[match.end("verdict_letter") : match.end("verdict_letter") + 1]
            if not _is_option_reference(letter, terminated=following in ("", *VERDICT_TERMINATORS)):
                return match.group(0)
            return match.group("verdict") + remap(letter)

        for prefix, group in (("bracket", "bracket_letter"), ("word", "word_letter")):
            if match.group(group) is not None:
                return match.group(prefix) + remap(match.group(group))
        raise AssertionError(f"unmatched option reference: {match.group(0)!r}")

    question = (
        parsed["preamble"]
        + "\n"
        + "\n".join(f"({new}) {parsed['options'][old]}" for new, old in zip(LETTERS_LOWER, order, strict=True))
    )
    reasoning = OPTION_REFERENCE_RE.sub(rewrite, parsed["reasoning"])
    return {
        "question": question,
        "reasoning": reasoning,
        "letter": old_to_new[parsed["letter"]].upper(),
    }


def split_of(audio_sha: str, seed: int, val_ratio: float) -> str:
    """Assign ``"val"`` or ``"train"`` deterministically from a clip hash."""
    digest = hashlib.sha256(f"{seed}:{audio_sha}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 0xFFFFFFFF < val_ratio else "train"


def build_cota(inputs: list[Path], output_dir: Path, *, seed: int = 42, val_ratio: float = 0.2) -> dict:
    """Write CoTA ``train`` / ``val`` shards plus ``manifest.json``."""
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
                parsed = parse_cota_row(record["user"], record["assistant"])
                audio = clip_bytes(record, "audio")
            except (KeyError, TypeError, ValueError) as exc:
                dropped[drop_key(exc)] += 1
                continue

            sha = hashlib.sha256(audio).hexdigest()
            key = (sha, parsed["preamble"] + str(parsed["options"]))
            if key in seen:
                dropped["duplicate audio_sha256 + question"] += 1
                continue
            seen.add(key)

            remapped = remap_cota_options(parsed, seed, sha)
            conversations = [
                {"from": "human", "value": remapped["question"]},
                {"from": "gpt", "value": remapped["letter"], "reasoning_content": remapped["reasoning"]},
            ]
            rows[split_of(sha, seed, val_ratio)].append(
                {
                    "conversations": json.dumps(conversations, ensure_ascii=False).encode("utf-8"),
                    "audios": [audio],
                    "audio_sha256": sha,
                    "answer_letter": remapped["letter"],
                    "source_name": "cota_choice",
                }
            )

    schema = pa.schema(
        [
            ("conversations", pa.binary()),
            ("audios", pa.list_(pa.binary())),
            ("audio_sha256", pa.string()),
            ("answer_letter", pa.string()),
            ("source_name", pa.string()),
        ]
    )
    for part, part_rows in rows.items():
        if not part_rows:
            raise SystemExit(f"no rows for split {part!r}; lower --val_ratio or pass more inputs")
        pq.write_table(pa.Table.from_pylist(part_rows, schema=schema), output_dir / part / f"{part}-00000.parquet")

    shas = {part: {row["audio_sha256"] for row in part_rows} for part, part_rows in rows.items()}
    overlap = shas["train"] & shas["val"]

    manifest = {
        "corpus": "cota",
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


# ── ESC-50 ────────────────────────────────────────────────────────────────────


def build_esc50_row(record: dict, categories: list[str], seed: int) -> dict:
    """Build one ESC-50 four-way MCQ row with three distinct distractor categories."""
    true = str(record["category"])
    name = str(record["filename"])
    if true not in categories:
        raise ValueError(f"unknown category: {true!r} is not among the input's categories")

    rng = random.Random(f"{seed}:{name}")
    pool = [category for category in categories if category != true]
    if len(pool) < 3:
        raise ValueError(f"too few categories: a four-way question needs three distinct distractors, got {len(pool)}")
    distractors = rng.sample(pool, 3)
    order = rng.sample(range(4), 4)
    choices = [true, *distractors]
    letter = LETTERS_UPPER[order.index(0)]
    question = (
        ESC50_QUESTION
        + "\n"
        + "\n".join(f"({LETTERS_UPPER[position]}) {choices[index]}" for position, index in enumerate(order))
    )

    audio = clip_bytes(record, "audio")
    return {
        "conversations": json.dumps(
            [{"from": "human", "value": question}, {"from": "gpt", "value": letter}], ensure_ascii=False
        ).encode("utf-8"),
        "audios": [audio],
        "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "answer_letter": letter,
        "source_name": "esc50_choice",
        "category": true,
    }


def build_esc50(inputs: list[Path], output_dir: Path, *, seed: int = 42) -> dict:
    """Write ESC-50 ``train`` (folds 1-4) and ``val`` (fold 5) shards plus ``manifest.json``."""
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
    if not folds_present.keys() & ESC50_TRAIN_FOLDS or not folds_present.keys() & ESC50_VAL_FOLDS:
        raise SystemExit(f"the fold column holds {sorted(folds_present)}; ESC-50 folds run 1-5")

    schema = pa.schema(
        [
            ("conversations", pa.binary()),
            ("audios", pa.list_(pa.binary())),
            ("audio_sha256", pa.string()),
            ("answer_letter", pa.string()),
            ("source_name", pa.string()),
            ("category", pa.string()),
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_split: dict[str, list[dict]] = {}
    dropped_by_split: dict[str, Counter] = {}
    stats: dict[str, dict] = {}
    for split, folds in (("train", ESC50_TRAIN_FOLDS), ("val", ESC50_VAL_FOLDS)):
        rows: list[dict] = []
        dropped: Counter = Counter()
        for record in records:
            if int(record["fold"]) not in folds:
                continue
            try:
                rows.append(build_esc50_row(record, categories, seed))
            except (KeyError, TypeError, ValueError) as exc:
                dropped[drop_key(exc)] += 1
        if not rows:
            raise SystemExit(f"no rows for split {split!r}; does the input carry fold column values {sorted(folds)}?")
        rows_by_split[split] = rows
        dropped_by_split[split] = dropped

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
        "corpus": "esc50",
        "seed": seed,
        "folds": {"train": sorted(ESC50_TRAIN_FOLDS), "val": sorted(ESC50_VAL_FOLDS)},
        "splits": stats,
        "files": {
            str(path.relative_to(output_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output_dir.rglob("*.parquet"))
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


# ── MMAU-mini ─────────────────────────────────────────────────────────────────


def parse_mmau_row(row: dict, seed: int, audio_sha: str) -> dict:
    """Parse one MMAU-mini row and shuffle its four options reproducibly."""
    choices = [str(choice) for choice in row["choices"]]
    if len(choices) != len(LETTERS_UPPER):
        raise ValueError(f"expected four choices: got {len(choices)}")

    by_letter = {}
    for choice in choices:
        match = MMAU_CHOICE_RE.match(choice)
        if match is None:
            raise ValueError(f"choice is missing its (A)-(D) prefix: {choice!r}")
        by_letter[match.group(1).upper()] = MMAU_CHOICE_RE.sub("", choice).strip()
    if sorted(by_letter) != list(LETTERS_UPPER):
        raise ValueError(f"expected (A)-(D) prefixes: got {sorted(by_letter)}")
    texts = [by_letter[letter] for letter in LETTERS_UPPER]

    answer = str(row["answer"]).strip()
    match = MMAU_ANSWER_RE.search(answer)
    if match is None or match.group(1).upper() not in LETTERS_UPPER:
        raise ValueError(f"unparseable answer: {answer!r}")
    answer_index = LETTERS_UPPER.index(match.group(1).upper())

    order = random.Random(f"{seed}:{audio_sha}").sample(range(len(LETTERS_UPPER)), len(LETTERS_UPPER))
    question = (
        str(row["instruction"]).strip()
        + "\n"
        + "\n".join(f"({LETTERS_UPPER[position]}) {texts[index]}" for position, index in enumerate(order))
    )
    return {"question": question, "letter": LETTERS_UPPER[order.index(answer_index)]}


def build_mmau(inputs: Path | list[Path], output_dir: Path, *, seed: int = 42) -> dict:
    """Write MMAU-mini ``test`` shard plus ``manifest.json``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    input_paths = [inputs] if isinstance(inputs, Path) else list(inputs)
    rows = []
    dropped: Counter = Counter()
    for input_path in input_paths:
        for record in pq.read_table(input_path).to_pylist():
            try:
                audio = clip_bytes(record, "context")
                sha = hashlib.sha256(audio).hexdigest()
                parsed = parse_mmau_row(record, seed, sha)
            except (KeyError, TypeError, ValueError) as exc:
                dropped[drop_key(exc)] += 1
                continue

            attributes = record.get("other_attributes")
            if isinstance(attributes, (str, bytes, bytearray)):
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
                    "audios": [audio],
                    "audio_sha256": sha,
                    "answer_letter": parsed["letter"],
                    "source_name": "mmau_mini",
                    "category": _as_str(attributes.get("category")),
                    "task": _as_str(attributes.get("task")),
                }
            )
    if not rows:
        raise SystemExit(f"no usable rows in {input_paths}; dropped: {dict(dropped)}")
    if dropped:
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
            ("source_name", pa.string()),
            ("category", pa.string()),
            ("task", pa.string()),
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "test-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out_path)

    manifest = {
        "corpus": "mmau",
        "sources": [str(path) for path in input_paths],
        "seed": seed,
        "rows": len(rows),
        "dropped": dict(dropped),
        "answer_distribution": dict(Counter(row["answer_letter"] for row in rows).most_common()),
        "task_distribution": dict(Counter(row["task"] for row in rows).most_common()),
        "files": {out_path.name: hashlib.sha256(out_path.read_bytes()).hexdigest()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--corpus",
        required=True,
        choices=("cota", "esc50", "mmau"),
        help="Input corpus schema to convert.",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="PATH|GLOB",
        help="Input parquet file(s); globs are expanded.",
    )
    parser.add_argument("--output_dir", required=True, metavar="DIR", help="Directory for the prepared shards.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for option shuffling and splits (default: 42).")
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Validation split fraction for --corpus cota (default: 0.2).",
    )
    args = parser.parse_args()

    paths = expand_inputs(args.inputs)
    output_dir = Path(args.output_dir)
    if args.corpus == "cota":
        manifest = build_cota(paths, output_dir, seed=args.seed, val_ratio=args.val_ratio)
        print(json.dumps({"counts": manifest["counts"], "dropped": manifest["dropped"]}, ensure_ascii=False))
    elif args.corpus == "esc50":
        manifest = build_esc50(paths, output_dir, seed=args.seed)
        print(json.dumps({split: stats["rows"] for split, stats in manifest["splits"].items()}, ensure_ascii=False))
    else:
        manifest = build_mmau(paths, output_dir, seed=args.seed)
        print(json.dumps({"rows": manifest["rows"], "dropped": manifest["dropped"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
