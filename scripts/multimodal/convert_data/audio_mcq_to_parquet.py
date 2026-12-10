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
    answer_letter  string: rebalanced upper-case answer letter

Audio clips keep their **native sampling rate**: encoded containers
(wav / flac / ogg / mp3) are validated and kept verbatim, and raw HF ``Audio``
arrays (``{"array": [...], "sampling_rate": N}``) are wrapped as WAV at their
declared ``sampling_rate``. SeedOmni's ``veomni/data/seed_omni/utils/audio.py``
loads each clip at its native rate and attaches ``AudioMetadata``, letting each
downstream module resample to its own target rate.

Corpora supported via ``--corpus``:

* ``cota`` — Audio-Reasoner-CoTA ``choice`` parquets (``user``, ``assistant``,
  ``audio``). Splits train/val by decoded clip identity (waveform + rate, so
  container metadata differences do not leak a clip across splits), deduplicates
  exact ``(clip_id, question)`` pairs, and rebalances options per clip while
  rewriting option references in ``reasoning_content``.
* ``esc50`` — ESC-50 parquets (``audio``, ``category``, ``filename``, ``fold``).
  Splits on official folds 1-4 (train) vs 5 (val), sampling three distinct
  distractor categories per clip.
* ``mmau`` — MMAU-mini evaluation parquet (``context``, ``instruction``,
  ``choices``, ``answer``, optional ``other_attributes``). Writes one ``test``
  shard with rebalanced option positions and ``category`` / ``task`` columns.
  ``mmau_mini`` is evaluation-only and has no dedicated training preprocessor;
  to load it through ``process_seedomni_example`` / multisource ``data.yaml``,
  override ``source_name`` to ``esc50_choice``.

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
import os
import random
import re
import shutil
import string
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


LETTERS_LOWER = "abcd"
LETTERS_UPPER = "ABCD"
BATCH_SIZE = 256
_MAX_WAV_SAMPLE_RATE = 2**31 - 1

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

MMAU_CHOICE_RE = re.compile(r"^\(([A-Za-z])\)\s*")
MMAU_ANSWER_RE = re.compile(r"^\s*\(?([A-Za-z])\)?[\s.,;:]*$")


# ── Shared audio & IO helpers ─────────────────────────────────────────────────


def drop_key(exc: Exception) -> str:
    """Short drop reason prefix for manifest counters."""
    return str(exc).split(":", 1)[0]


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream-hash a file without loading it into memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_rate(rate) -> int:
    if rate is None:
        raise ValueError("audio declares no sampling_rate")
    if isinstance(rate, bool) or not isinstance(rate, (int, np.integer)):
        raise ValueError(f"invalid sampling_rate: {rate!r}")
    rate_int = int(rate)
    if rate_int <= 0 or rate_int > _MAX_WAV_SAMPLE_RATE:
        raise ValueError(f"invalid sampling_rate: {rate_int}")
    return rate_int


def _to_mono_float32(samples, channel_axis: int | None = None) -> np.ndarray:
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
    axis = channel_axis if channel_axis is not None else (1 if array.shape[1] <= array.shape[0] else 0)
    return array.mean(axis=axis, dtype=np.float32)


def _waveform_identity(mono: np.ndarray, rate: int) -> str:
    """Canonical clip identity derived from decoded mono samples and native rate."""
    arr = np.ascontiguousarray(mono, dtype="<f4")
    hasher = hashlib.sha256()
    hasher.update(f"{rate}:{arr.size}:".encode())
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def _validate_encoded_bytes(blob: bytes | bytearray) -> tuple[bytes, str]:
    """Verify encoded audio container bytes decode to non-empty samples; keep original bytes."""
    import soundfile

    raw = bytes(blob)
    try:
        samples, rate = soundfile.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except RuntimeError as exc:
        raise ValueError(f"undecodable audio: {type(exc).__name__}") from exc
    rate_int = _validate_rate(rate)
    # ``soundfile.read`` always returns ``(frames, channels)`` for multi-channel files.
    mono = _to_mono_float32(samples, channel_axis=1)
    return raw, _waveform_identity(mono, rate_int)


def _encode_native_wav(samples, rate) -> tuple[bytes, str]:
    """Wrap float samples as PCM_16 WAV at their native ``rate`` (no resampling)."""
    import soundfile

    rate_int = _validate_rate(rate)
    mono = _to_mono_float32(samples)
    buffer = io.BytesIO()
    soundfile.write(buffer, mono, rate_int, format="WAV", subtype="PCM_16")
    # Derive clip identity from the written WAV so a raw array and the WAV
    # encoded from it always receive the exact same identity after PCM_16
    # quantization.
    return _validate_encoded_bytes(buffer.getvalue())


def extract_clip(value, declared_rate: int | None = None) -> tuple[bytes, str]:
    """Return ``(audio_bytes, clip_identity_sha256)`` from a parquet audio column.

    Encoded containers (``{"bytes": ...}`` or raw ``bytes``) are validated and
    preserved verbatim at their native rate and container format. Raw float
    waveforms (``{"array": [...], "sampling_rate": N}`` or list/ndarray with
    ``declared_rate``) are wrapped as WAV at their declared ``sampling_rate``.
    The returned clip identity hashes decoded mono samples + rate, so two
    containers of the same clip differing only in metadata chunks group together.
    """
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return _validate_encoded_bytes(value["bytes"])
        if value.get("array") is not None:
            rate = value.get("sampling_rate")
            if rate is None:
                rate = declared_rate
            return _encode_native_wav(value["array"], rate)
        raise ValueError(f"unsupported audio column keys: {sorted(value)}")
    if isinstance(value, (bytes, bytearray)):
        return _validate_encoded_bytes(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return _encode_native_wav(value, declared_rate)
    raise ValueError(f"unsupported audio column type: {type(value).__name__}")


def extract_clip_bytes(value, declared_rate: int | None = None) -> bytes:
    """Return validated native-rate audio bytes from a parquet audio column."""
    return extract_clip(value, declared_rate)[0]


def clip_with_identity(record: dict, column: str) -> tuple[bytes, str]:
    """Extract ``(audio_bytes, clip_identity_sha256)`` from ``record[column]``."""
    return extract_clip(record[column], record.get("sampling_rate"))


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


def _iter_parquet_records(path: Path, columns: list[str] | None = None, batch_size: int = BATCH_SIZE):
    """Yield row dicts from ``path`` one bounded Arrow batch at a time."""
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def _flush_batch(writer, buffer: list[dict], schema) -> None:
    import pyarrow as pa

    if buffer:
        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
        buffer.clear()


def _publish_generation(staged_to_final: list[tuple[Path, Path]], output_dir: Path) -> None:
    """Publish staged shards and manifest as one generation with rollback on failure.

    Serializes publication with an exclusive lock on ``output_dir`` and backs up
    each existing target inside a private sibling directory before replacement;
    if any step fails, all previously replaced targets are restored while the
    lock is still held so live shards and ``manifest.json`` never mix generations.
    """
    import fcntl

    for _, final_path in staged_to_final:
        final_path.parent.mkdir(parents=True, exist_ok=True)

    with (output_dir / ".publish.lock").open("a") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        backup_dir = Path(tempfile.mkdtemp(prefix=".backup-", dir=output_dir))
        replaced: list[tuple[Path, Path | None]] = []
        clean_backups = False
        try:
            for index, (staged_path, final_path) in enumerate(staged_to_final):
                backup_path: Path | None = None
                if final_path.exists():
                    backup_path = backup_dir / f"{index}-{final_path.name}"
                    os.replace(final_path, backup_path)
                try:
                    os.replace(staged_path, final_path)
                except BaseException:
                    replaced.append((final_path, backup_path))
                    raise
                replaced.append((final_path, backup_path))
            clean_backups = True
        except BaseException:
            restore_errors: list[tuple[Path, Exception]] = []
            for final_path, backup_path in reversed(replaced):
                try:
                    if backup_path is not None and backup_path.exists():
                        os.replace(backup_path, final_path)
                    elif final_path.exists():
                        final_path.unlink()
                except Exception as exc:
                    restore_errors.append((final_path, exc))
            if restore_errors:
                failed_paths = ", ".join(f"{path} ({exc})" for path, exc in restore_errors)
                print(
                    f"[error] rollback incomplete; backups retained at {backup_dir}: {failed_paths}",
                    file=sys.stderr,
                )
            else:
                clean_backups = True
            raise
        finally:
            if clean_backups:
                shutil.rmtree(backup_dir, ignore_errors=True)
            fcntl.flock(lock_handle, fcntl.LOCK_UN)


# ── CoTA ──────────────────────────────────────────────────────────────────────


def _is_option_reference(letter: str, terminated: bool) -> bool:
    """Upper-case letters or punctuated/end-of-line lower-case letters name an option."""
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
    if not isinstance(user, str):
        raise ValueError(f"invalid user column: expected str, got {type(user).__name__}")
    if not isinstance(assistant, str):
        raise ValueError(f"invalid assistant column: expected str, got {type(assistant).__name__}")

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
            # Treat end-of-text, section-boundary newlines, and punctuation as
            # terminators so lowercase verdicts at the end of a reasoning section
            # follow the permutation while same-line prose ("the answer is a dog")
            # stays untouched.
            if not _is_option_reference(letter, terminated=following in ("", "\n", *VERDICT_TERMINATORS)):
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


def split_of(clip_id: str, seed: int, val_ratio: float) -> str:
    """Assign ``"val"`` or ``"train"`` deterministically from a clip identity."""
    digest = hashlib.sha256(f"{seed}:{clip_id}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 0xFFFFFFFF < val_ratio else "train"


def build_cota(inputs: list[Path], output_dir: Path, *, seed: int = 42, val_ratio: float = 0.2) -> dict:
    """Stream CoTA parquets into ``train`` / ``val`` shards plus ``manifest.json``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not 0.0 < val_ratio < 1.0:
        raise SystemExit(f"--val_ratio must be in (0, 1), got {val_ratio}")

    schema = pa.schema(
        [
            ("conversations", pa.binary()),
            ("audios", pa.list_(pa.binary())),
            ("audio_sha256", pa.string()),
            ("answer_letter", pa.string()),
            ("source_name", pa.string()),
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_dir))
    staged_paths: dict[str, Path] = {}
    final_paths: dict[str, Path] = {}
    writers: dict[str, pq.ParquetWriter] = {}
    buffers: dict[str, list[dict]] = {"train": [], "val": []}
    counts: dict[str, int] = {"train": 0, "val": 0}
    letter_counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    clip_ids_by_split: dict[str, set[str]] = {"train": set(), "val": set()}
    dropped: Counter = Counter()
    seen: set[tuple[str, str, tuple[tuple[str, str], ...]]] = set()

    try:
        for part in ("train", "val"):
            final_paths[part] = output_dir / part / f"{part}-00000.parquet"
            staged_path = staging_dir / part / f"{part}-00000.parquet"
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            staged_paths[part] = staged_path
            writers[part] = pq.ParquetWriter(staged_path, schema)

        for path in inputs:
            for record in _iter_parquet_records(path):
                try:
                    parsed = parse_cota_row(record["user"], record["assistant"])
                    audio, clip_id = clip_with_identity(record, "audio")
                except (KeyError, TypeError, ValueError) as exc:
                    dropped[drop_key(exc)] += 1
                    continue

                sha = hashlib.sha256(audio).hexdigest()
                key = (
                    clip_id,
                    parsed["preamble"],
                    tuple((label, parsed["options"][label]) for label in LETTERS_LOWER),
                )
                if key in seen:
                    dropped["duplicate clip + question"] += 1
                    continue
                seen.add(key)

                remapped = remap_cota_options(parsed, seed, clip_id)
                conversations = [
                    {"from": "human", "value": remapped["question"]},
                    {"from": "gpt", "value": remapped["letter"], "reasoning_content": remapped["reasoning"]},
                ]
                part = split_of(clip_id, seed, val_ratio)
                buffers[part].append(
                    {
                        "conversations": json.dumps(conversations, ensure_ascii=False).encode("utf-8"),
                        "audios": [audio],
                        "audio_sha256": sha,
                        "answer_letter": remapped["letter"],
                        "source_name": "cota_choice",
                    }
                )
                counts[part] += 1
                letter_counts[part][remapped["letter"]] += 1
                clip_ids_by_split[part].add(clip_id)
                if len(buffers[part]) >= BATCH_SIZE:
                    _flush_batch(writers[part], buffers[part], schema)

        for part in ("train", "val"):
            _flush_batch(writers[part], buffers[part], schema)
            writers[part].close()

        for part in ("train", "val"):
            if counts[part] == 0:
                raise SystemExit(f"no rows for split {part!r}; lower --val_ratio or pass more inputs")

        overlap = clip_ids_by_split["train"] & clip_ids_by_split["val"]
        manifest = {
            "corpus": "cota",
            "sources": [str(path) for path in inputs],
            "seed": seed,
            "val_ratio": val_ratio,
            "counts": counts,
            "dropped": dict(dropped),
            "audio_sha256_overlap": len(overlap),
            "files": {
                str(final_paths[part].relative_to(output_dir)): _sha256_file(staged_paths[part])
                for part in ("train", "val")
            },
            "letter_distribution": {part: dict(letter_counts[part].most_common()) for part in ("train", "val")},
        }
        staged_manifest = staging_dir / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

        _publish_generation(
            [
                (staged_paths["train"], final_paths["train"]),
                (staged_paths["val"], final_paths["val"]),
                (staged_manifest, output_dir / "manifest.json"),
            ],
            output_dir,
        )
        return manifest
    finally:
        for writer in writers.values():
            writer.close()
        shutil.rmtree(staging_dir, ignore_errors=True)


# ── ESC-50 ────────────────────────────────────────────────────────────────────


def build_esc50_row(record: dict, categories: list[str], seed: int) -> tuple[dict, str]:
    """Build one ESC-50 four-way MCQ row and return ``(row_dict, clip_identity)``."""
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

    audio, clip_id = clip_with_identity(record, "audio")
    row = {
        "conversations": json.dumps(
            [{"from": "human", "value": question}, {"from": "gpt", "value": letter}], ensure_ascii=False
        ).encode("utf-8"),
        "audios": [audio],
        "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "answer_letter": letter,
        "source_name": "esc50_choice",
        "category": true,
    }
    return row, clip_id


def _parse_esc50_fold(value) -> int:
    """Strictly parse an ESC-50 fold value in 1..5, rejecting bools and fractions."""
    if isinstance(value, bool):
        raise ValueError(f"invalid fold value: {value!r} (boolean)")
    if isinstance(value, (int, np.integer)):
        fold = int(value)
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or not float(value).is_integer():
            raise ValueError(f"invalid fold value: {value!r} (non-integer float)")
        fold = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped.isdigit():
            raise ValueError(f"invalid fold value: {value!r}")
        fold = int(stripped)
    else:
        raise ValueError(f"invalid fold value: {value!r}")
    if fold not in ESC50_TRAIN_FOLDS and fold not in ESC50_VAL_FOLDS:
        raise ValueError(f"fold {fold} out of range; ESC-50 folds run 1-5")
    return fold


def build_esc50(inputs: list[Path], output_dir: Path, *, seed: int = 42) -> dict:
    """Write ESC-50 ``train`` (folds 1-4) and ``val`` (fold 5) shards plus ``manifest.json``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Pass 1: inspect schema and collect categories + folds without loading audio blobs.
    category_set: set[str] = set()
    folds_present: Counter = Counter()
    total_rows = 0
    for path in inputs:
        pf = pq.ParquetFile(path)
        col_names = pf.schema_arrow.names
        missing = [column for column in ("audio", "category", "filename", "fold") if column not in col_names]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {missing}; ESC-50 shards carry audio/category/filename/fold")
        for record in _iter_parquet_records(path, columns=["category", "fold"]):
            total_rows += 1
            category_set.add(str(record["category"]))
            try:
                folds_present[_parse_esc50_fold(record["fold"])] += 1
            except ValueError as exc:
                raise SystemExit(f"the fold column is invalid: {exc}") from exc
    if total_rows == 0:
        raise SystemExit("no rows in the given inputs")

    categories = sorted(category_set)
    if len(categories) < 4:
        raise SystemExit(
            f"ESC-50 needs at least four distinct categories to build a four-way question, got {len(categories)}"
        )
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
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_dir))
    staged_paths: dict[str, Path] = {}
    final_paths: dict[str, Path] = {}
    writers: dict[str, pq.ParquetWriter] = {}
    buffers: dict[str, list[dict]] = {"train": [], "val": []}
    counts: dict[str, int] = {"train": 0, "val": 0}
    dropped_by_split: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    letter_counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    clip_ids_by_split: dict[str, set[str]] = {"train": set(), "val": set()}

    try:
        for split in ("train", "val"):
            final_paths[split] = output_dir / split / f"{split}-00000.parquet"
            staged_path = staging_dir / split / f"{split}-00000.parquet"
            staged_path.parent.mkdir(parents=True, exist_ok=True)
            staged_paths[split] = staged_path
            writers[split] = pq.ParquetWriter(staged_path, schema)

        # Pass 2: stream records and write per-split shards into private staging.
        for path in inputs:
            for record in _iter_parquet_records(path):
                fold = _parse_esc50_fold(record["fold"])
                split = "train" if fold in ESC50_TRAIN_FOLDS else "val"
                try:
                    row, clip_id = build_esc50_row(record, categories, seed)
                except (KeyError, TypeError, ValueError) as exc:
                    dropped_by_split[split][drop_key(exc)] += 1
                    continue
                buffers[split].append(row)
                counts[split] += 1
                letter_counts[split][row["answer_letter"]] += 1
                clip_ids_by_split[split].add(clip_id)
                if len(buffers[split]) >= BATCH_SIZE:
                    _flush_batch(writers[split], buffers[split], schema)

        for split in ("train", "val"):
            _flush_batch(writers[split], buffers[split], schema)
            writers[split].close()

        for split, folds in (("train", ESC50_TRAIN_FOLDS), ("val", ESC50_VAL_FOLDS)):
            if counts[split] == 0:
                raise SystemExit(
                    f"no rows for split {split!r}; does the input carry fold column values {sorted(folds)}?"
                )

        overlap = clip_ids_by_split["train"] & clip_ids_by_split["val"]
        if overlap:
            raise SystemExit(f"audio hash overlap between folds: {len(overlap)} clips appear in both train and val")

        stats = {
            split: {
                "rows": counts[split],
                "dropped": dict(dropped_by_split[split]),
                "answer_distribution": dict(letter_counts[split].most_common()),
                "categories": len(categories),
                "path": str(final_paths[split]),
            }
            for split in ("train", "val")
        }
        manifest = {
            "corpus": "esc50",
            "seed": seed,
            "folds": {"train": sorted(ESC50_TRAIN_FOLDS), "val": sorted(ESC50_VAL_FOLDS)},
            "splits": stats,
            "files": {
                str(final_paths[split].relative_to(output_dir)): _sha256_file(staged_paths[split])
                for split in ("train", "val")
            },
        }
        staged_manifest = staging_dir / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

        _publish_generation(
            [
                (staged_paths["train"], final_paths["train"]),
                (staged_paths["val"], final_paths["val"]),
                (staged_manifest, output_dir / "manifest.json"),
            ],
            output_dir,
        )
        return manifest
    finally:
        for writer in writers.values():
            writer.close()
        shutil.rmtree(staging_dir, ignore_errors=True)


# ── MMAU-mini ─────────────────────────────────────────────────────────────────


def _norm_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def parse_mmau_row(row: dict, seed: int, audio_sha: str) -> dict:
    """Parse one MMAU-mini row (supporting 2..26 labeled choices) and shuffle options."""
    if not isinstance(row.get("instruction"), str):
        raise ValueError(f"invalid instruction column: expected str, got {type(row.get('instruction')).__name__}")
    raw_choices = row.get("choices")
    if not isinstance(raw_choices, (list, tuple)):
        raise ValueError(f"invalid choices column: expected list, got {type(raw_choices).__name__}")

    choices = [str(choice) for choice in raw_choices]
    n_choices = len(choices)
    if n_choices < 2 or n_choices > len(string.ascii_uppercase):
        raise ValueError(f"expected between 2 and 26 choices: got {n_choices}")
    expected_labels = list(string.ascii_uppercase[:n_choices])

    by_letter: dict[str, str] = {}
    full_choice_to_letter: dict[str, str] = {}
    for choice in choices:
        match = MMAU_CHOICE_RE.match(choice)
        if match is None:
            raise ValueError(f"choice is missing its (A)-({expected_labels[-1]}) prefix: {choice!r}")
        label = match.group(1).upper()
        if label in by_letter:
            raise ValueError(f"duplicate choice prefix: {label!r}")
        text = MMAU_CHOICE_RE.sub("", choice).strip()
        by_letter[label] = text
        full_choice_to_letter[_norm_ws(choice)] = label
    if sorted(by_letter) != expected_labels:
        raise ValueError(f"expected (A)-({expected_labels[-1]}) prefixes: got {sorted(by_letter)}")
    texts = [by_letter[label] for label in expected_labels]

    raw_answer = row.get("answer")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise ValueError(f"unparseable answer: {raw_answer!r}")
    answer = raw_answer.strip()

    # 1. Exact match against a full labeled choice such as "(A) Man" (how the
    #    published MMAU-mini parquet stores answers).
    answer_label = full_choice_to_letter.get(_norm_ws(answer))
    if answer_label is None:
        # 2. Labeled choice with minor whitespace/case differences: "(A) man".
        labeled_match = MMAU_CHOICE_RE.match(answer)
        if labeled_match is not None:
            candidate = labeled_match.group(1).upper()
            remainder = MMAU_CHOICE_RE.sub("", answer).strip()
            if candidate in by_letter and _norm_ws(remainder) == _norm_ws(by_letter[candidate]):
                answer_label = candidate
    if answer_label is None:
        # 3. Bare or parenthesised letter: "(A)", "A", "A.", "d)".
        letter_match = MMAU_ANSWER_RE.search(answer)
        if letter_match is not None and letter_match.group(1).upper() in by_letter:
            answer_label = letter_match.group(1).upper()
    if answer_label is None:
        raise ValueError(f"unparseable answer: {answer!r}")

    answer_index = expected_labels.index(answer_label)
    order = random.Random(f"{seed}:{audio_sha}").sample(range(n_choices), n_choices)
    question = (
        row["instruction"].strip()
        + "\n"
        + "\n".join(f"({expected_labels[position]}) {texts[index]}" for position, index in enumerate(order))
    )
    return {"question": question, "letter": expected_labels[order.index(answer_index)]}


def build_mmau(inputs: Path | list[Path], output_dir: Path, *, seed: int = 42) -> dict:
    """Stream MMAU-mini parquet(s) into one ``test`` shard plus ``manifest.json``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    input_paths = [inputs] if isinstance(inputs, Path) else list(inputs)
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
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_dir))
    out_path = output_dir / "test-00000.parquet"
    staged_path = staging_dir / "test-00000.parquet"
    writer: pq.ParquetWriter | None = None

    buffer: list[dict] = []
    row_count = 0
    dropped: Counter = Counter()
    answer_counts: Counter = Counter()
    task_counts: Counter = Counter()
    try:
        writer = pq.ParquetWriter(staged_path, schema)
        for input_path in input_paths:
            for record in _iter_parquet_records(input_path):
                try:
                    audio, clip_id = clip_with_identity(record, "context")
                    sha = hashlib.sha256(audio).hexdigest()
                    parsed = parse_mmau_row(record, seed, clip_id)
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
                task_val = _as_str(attributes.get("task"))
                buffer.append(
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
                        "task": task_val,
                    }
                )
                row_count += 1
                answer_counts[parsed["letter"]] += 1
                task_counts[task_val] += 1
                if len(buffer) >= BATCH_SIZE:
                    _flush_batch(writer, buffer, schema)

        _flush_batch(writer, buffer, schema)
        writer.close()

        if row_count == 0:
            raise SystemExit(f"no usable rows in {input_paths}; dropped: {dict(dropped)}")

        manifest = {
            "corpus": "mmau",
            "sources": [str(path) for path in input_paths],
            "seed": seed,
            "rows": row_count,
            "dropped": dict(dropped),
            "answer_distribution": dict(answer_counts.most_common()),
            "task_distribution": dict(task_counts.most_common()),
            "files": {out_path.name: _sha256_file(staged_path)},
        }
        staged_manifest = staging_dir / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

        _publish_generation([(staged_path, out_path), (staged_manifest, output_dir / "manifest.json")], output_dir)
    finally:
        if writer is not None:
            writer.close()
        shutil.rmtree(staging_dir, ignore_errors=True)

    if dropped:
        reason, count = dropped.most_common(1)[0]
        print(
            f"warning: dropped {sum(dropped.values())} row(s), kept {row_count}; "
            f"most common reason {reason!r} ({count}). Check the input's columns against "
            f"this script's docstring.",
            file=sys.stderr,
        )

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
