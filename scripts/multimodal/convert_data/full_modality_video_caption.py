#!/usr/bin/env python3
"""Download and extract the ``ngqtrung/full-modality-video-caption`` WebDataset shards.

Converts WebDataset ``.tar`` archives (containing ``.mp4`` clips and ``.json``
metadata) into a local directory for audio-video SFT / demo fine-tuning:
- ``videos/<shard_stem>_<sample_id>.mp4``
- ``metadata.jsonl`` (SeedOmni ``minimax_h3_av`` raw dataset format)
- ``metadata.csv`` (``video,prompt`` format compatible with ``tasks/train_dit.py``)
- ``source_manifest.csv`` (per-clip SHA-256 provenance manifest)

Example:
    python3 scripts/multimodal/convert_data/full_modality_video_caption.py \
        --output-dir dataset/full_modality_video_caption \
        --shards train-0000.tar train-0001.tar
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tarfile
from pathlib import Path
from typing import Iterable


DEFAULT_REPO_ID = "ngqtrung/full-modality-video-caption"
DEFAULT_REVISION = "6395267baa1677e340e4f079f2dd17859733967b"
DEFAULT_SHARDS = ("train-0000.tar", "train-0001.tar")
DEFAULT_CAPTION_FIELDS = ("video_caption", "vision_caption", "caption", "prompt", "text")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_caption(meta: dict, caption_fields: tuple[str, ...]) -> str:
    for key in caption_fields:
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _download_shard(repo_id: str, filename: str, revision: str, raw_dir: Path) -> Path:
    dest = raw_dir / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        revision=revision,
        local_dir=str(raw_dir),
    )
    return Path(downloaded)


def _iter_tar_pairs(tar_path: Path, *, allow_truncated: bool = False) -> Iterable[tuple[str, bytes, dict]]:
    """Yield ``(sample_id, mp4_bytes, json_dict)`` pairs from a WebDataset tar archive."""
    pending_mp4: dict[str, bytes] = {}
    pending_json: dict[str, dict] = {}
    with tarfile.open(tar_path, mode="r:*") as tf:
        try:
            for member in tf:
                if not member.isfile():
                    continue
                name = os.path.basename(member.name)
                if "." not in name:
                    continue
                stem, ext = name.rsplit(".", 1)
                ext = ext.lower()
                if ext not in ("mp4", "json"):
                    continue
                handle = tf.extractfile(member)
                if handle is None:
                    continue
                raw = handle.read()
                if len(raw) != member.size:
                    if allow_truncated:
                        break
                    raise EOFError(f"Truncated member {member.name} in {tar_path}")
                if ext == "mp4":
                    pending_mp4[stem] = raw
                else:
                    pending_json[stem] = json.loads(raw.decode("utf-8"))
                if stem in pending_mp4 and stem in pending_json:
                    yield stem, pending_mp4.pop(stem), pending_json.pop(stem)
        except (EOFError, tarfile.ReadError):
            if not allow_truncated:
                raise


def prepare_dataset(
    *,
    output_dir: Path,
    repo_id: str,
    revision: str,
    shards: list[str],
    task_mode: str,
    caption_fields: tuple[str, ...],
    max_samples: int | None,
    skip_download: bool,
    allow_truncated: bool,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "metadata.jsonl"
    csv_path = output_dir / "metadata.csv"
    manifest_path = output_dir / "source_manifest.csv"

    records: list[dict] = []
    manifest_rows: list[dict] = []

    for shard_name in shards:
        tar_path = raw_dir / shard_name
        if not skip_download:
            tar_path = _download_shard(repo_id, shard_name, revision, raw_dir)
        elif not tar_path.is_file():
            raise FileNotFoundError(f"Expected local shard at {tar_path} with --skip-download.")

        shard_stem = Path(shard_name).stem
        for sample_id, mp4_bytes, meta in _iter_tar_pairs(tar_path, allow_truncated=allow_truncated):
            caption = _extract_caption(meta, caption_fields)
            if not caption:
                continue
            rel_video = f"videos/{shard_stem}_{sample_id}.mp4"
            abs_video = output_dir / rel_video
            if not abs_video.is_file() or abs_video.stat().st_size != len(mp4_bytes):
                abs_video.write_bytes(mp4_bytes)
            digest = _sha256_bytes(mp4_bytes)
            records.append(
                {
                    "prompt": caption,
                    "video": rel_video,
                    "input_audio": rel_video,
                    "task_mode": task_mode,
                    "source_shard": shard_name,
                    "sample_id": sample_id,
                    "source_file_name": meta.get("file_name", ""),
                }
            )
            manifest_rows.append(
                {
                    "shard": shard_name,
                    "sample_id": sample_id,
                    "video": rel_video,
                    "sha256": digest,
                    "bytes": len(mp4_bytes),
                    "duration": meta.get("duration", ""),
                    "caption_chars": len(caption),
                }
            )
            if max_samples is not None and len(records) >= max_samples:
                break
        if max_samples is not None and len(records) >= max_samples:
            break

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "input_audio", "prompt"])
        writer.writeheader()
        for row in records:
            writer.writerow({"video": row["video"], "input_audio": row["input_audio"], "prompt": row["prompt"]})

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["shard", "sample_id", "video", "sha256", "bytes", "duration", "caption_chars"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Prepared {len(records)} samples under {output_dir}")
    print(f"  SeedOmni JSONL: {jsonl_path}")
    print(f"  DiTTrainer CSV: {csv_path}")
    print(f"  Manifest:       {manifest_path}")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Target dataset root directory.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HuggingFace dataset repository ID.")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned git revision on HuggingFace.")
    parser.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS), help="WebDataset tar shards to prepare.")
    parser.add_argument("--task-mode", default="fl2va", choices=("t2va", "fl2va", "ref2va"), help="MiniMax-H3 task mode.")
    parser.add_argument(
        "--caption-fields",
        nargs="+",
        default=list(DEFAULT_CAPTION_FIELDS),
        help="Priority-ordered JSON keys used to extract the text prompt.",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on total extracted clips.")
    parser.add_argument("--skip-download", action="store_true", help="Use already-downloaded tar shards under <output-dir>/raw.")
    parser.add_argument(
        "--allow-truncated",
        action="store_true",
        help="Extract all complete .mp4+.json pairs from partially downloaded shards.",
    )
    args = parser.parse_args()
    prepare_dataset(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        shards=args.shards,
        task_mode=args.task_mode,
        caption_fields=tuple(args.caption_fields),
        max_samples=args.max_samples,
        skip_download=args.skip_download,
        allow_truncated=args.allow_truncated,
    )


if __name__ == "__main__":
    main()
