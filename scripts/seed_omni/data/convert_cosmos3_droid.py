#!/usr/bin/env python3
"""Convert a local Cosmos3-DROID tree into SeedOmni parquet shards.

The tree is the Cosmos3-DROID layout, ``success/`` and ``failure/`` beside each
other. A directory named ``DROID_mini`` is only a local partial copy; every
episode whose data parquet is present is written with the full column schema.
Download the files first. This script does not download.

Mp4 paths are relative to ``<local_dir>/seedomni`` even when ``--output_dir``
writes the shards somewhere else, so the rows store
``../success/videos/.../file.mp4``.

::

    python scripts/seed_omni/data/convert_cosmos3_droid.py \\
        --local_dir /path/to/DROID_mini
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


COSMOS3_DROID_SOURCE = "cosmos3_droid"
_SPLITS = ("success", "failure")
_MIN_FRAMES = 17
_DEFAULT_NUM_SHARDS = 16
_EPISODE_COLUMNS = (
    "episode_index",
    "tasks",
    "length",
    "data/chunk_index",
    "data/file_index",
)


@dataclass(frozen=True)
class _VideoRef:
    key: str
    chunk: int
    file: int
    start: float
    end: float


@dataclass(frozen=True)
class _EpisodeRef:
    episode_index: int
    length: int
    task: str
    data_chunk: int
    data_file: int
    videos: tuple[_VideoRef, ...]


def _video_keys(info: Mapping[str, Any]) -> tuple[str, ...]:
    features = info.get("features") or {}
    return tuple(name for name, spec in features.items() if isinstance(spec, Mapping) and spec.get("dtype") == "video")


def _vector_keys(info: Mapping[str, Any], *prefixes: str) -> tuple[str, ...]:
    features = info.get("features") or {}
    chosen = []
    for name, spec in features.items():
        if not isinstance(spec, Mapping) or spec.get("dtype") == "video":
            continue
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            chosen.append(name)
    return tuple(chosen)


def _read_info(root: Path) -> dict[str, Any]:
    return json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))


def _task_text(tasks: Any) -> str:
    if isinstance(tasks, str):
        text = tasks.strip()
    elif isinstance(tasks, Sequence):
        text = " ".join(str(task).strip() for task in tasks if str(task).strip())
    else:
        text = ""
    if not text:
        raise ValueError(f"Episode task is empty: {tasks!r}.")
    return text


def _read_episodes(root: Path, video_keys: Sequence[str]) -> list[_EpisodeRef]:
    """Read every episode table under ``meta/episodes``. One row is one episode."""
    folder = root / "meta" / "episodes"
    paths = sorted(folder.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode parquet under {folder}.")
    columns = list(_EPISODE_COLUMNS)
    columns.extend(f"videos/{key}/chunk_index" for key in video_keys)
    columns.extend(f"videos/{key}/file_index" for key in video_keys)
    columns.extend(f"videos/{key}/from_timestamp" for key in video_keys)
    columns.extend(f"videos/{key}/to_timestamp" for key in video_keys)
    episodes: list[_EpisodeRef] = []
    for path in paths:
        table = pq.read_table(path, columns=columns)
        for row in table.to_pylist():
            videos = tuple(
                _VideoRef(
                    key,
                    int(row[f"videos/{key}/chunk_index"]),
                    int(row[f"videos/{key}/file_index"]),
                    float(row[f"videos/{key}/from_timestamp"]),
                    float(row[f"videos/{key}/to_timestamp"]),
                )
                for key in video_keys
            )
            episodes.append(
                _EpisodeRef(
                    episode_index=int(row["episode_index"]),
                    length=int(row["length"]),
                    task=_task_text(row["tasks"]),
                    data_chunk=int(row["data/chunk_index"]),
                    data_file=int(row["data/file_index"]),
                    videos=videos,
                )
            )
    episodes.sort(key=lambda episode: episode.episode_index)
    return episodes


def _video_path(root: Path, video: _VideoRef) -> Path:
    return root / "videos" / video.key / f"chunk-{video.chunk:03d}" / f"file-{video.file:03d}.mp4"


def _relative_video_path(root: Path, video: _VideoRef) -> str:
    """Path of one mp4 relative to ``<local_dir>/seedomni``.

    ``root`` is one split directory. The shard directory is its parent's
    ``seedomni``, including when the parquet files are written elsewhere.
    """
    relative = os.path.relpath(_video_path(root, video), root.parent / "seedomni")
    return Path(relative).as_posix()


def _scalar_int(value: Any) -> int:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 1:
            raise ValueError(f"Expected one episode id, got {value!r}.")
        value = value[0]
    return int(value)


def _vector(value: Any) -> list[float]:
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        flat: list[Any] = []
        for item in value:
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                flat.extend(item)
            else:
                flat.append(item)
        return [float(item) for item in flat]
    raise TypeError(f"Cannot read an action vector from {type(value).__name__}.")


def _write_shards(rows: Sequence[Mapping[str, Any]], output_dir: Path, num_shards: int) -> list[str]:
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}.")
    if not rows:
        raise ValueError("No eligible DROID episodes to write. Check the input splits and episode lengths.")
    if any(output_dir.rglob("*.parquet")):
        raise FileExistsError(f"{output_dir} already contains parquet files. Choose a fresh output directory.")
    buckets: list[list[Mapping[str, Any]]] = [[] for _ in range(num_shards)]
    for index, row in enumerate(rows):
        buckets[index % num_shards].append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        path = output_dir / f"shard-{index:05d}.parquet"
        conversations = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in bucket]
        videos = [row["videos"] for row in bucket]
        table = pa.table(
            {
                "source_name": pa.array([COSMOS3_DROID_SOURCE] * len(bucket), type=pa.string()),
                "conversations": pa.array(conversations, type=pa.string()),
                "videos": pa.array(videos, type=pa.list_(pa.string())),
            }
        )
        pq.write_table(table, path)
        written.append(str(path))
    return written


def present_episodes(root: Path, episodes: Sequence[_EpisodeRef]) -> list[_EpisodeRef]:
    """Episodes whose data parquet exists and whose named videos are on disk.

    Episodes shorter than one 17-frame window are skipped. A data file that is
    present but points at a missing video is an error.
    """
    grouped: dict[tuple[int, int], list[_EpisodeRef]] = defaultdict(list)
    for episode in episodes:
        grouped[(episode.data_chunk, episode.data_file)].append(episode)
    present = []
    for (chunk, file_index), group in sorted(grouped.items()):
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.parquet"
        if not data_path.is_file():
            continue
        for episode in group:
            missing = [path for video in episode.videos if not (path := _video_path(root, video)).is_file()]
            if missing:
                listed = ", ".join(str(path) for path in missing)
                raise FileNotFoundError(
                    f"Episode {episode.episode_index} is in {data_path.name} but its video is missing: {listed}"
                )
            if episode.length < _MIN_FRAMES:
                continue
            present.append(episode)
    return present


def rows_for_split(root: Path, split_name: str) -> list[dict[str, Any]]:
    info = _read_info(root)
    video_keys = _video_keys(info)
    action_keys = _vector_keys(info, "action")
    state_keys = _vector_keys(info, "observation.state")
    if not video_keys or not action_keys or not state_keys:
        raise ValueError(f"{root} info.json is missing video, action, or observation.state features.")
    episodes = present_episodes(root, _read_episodes(root, video_keys))
    grouped: dict[tuple[int, int], list[_EpisodeRef]] = defaultdict(list)
    for episode in episodes:
        grouped[(episode.data_chunk, episode.data_file)].append(episode)
    rows = []
    for (chunk, file_index), group in sorted(grouped.items()):
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.parquet"
        columns = ["episode_index", *action_keys, *state_keys]
        table = pq.read_table(data_path, columns=columns)
        ids = [_scalar_int(value) for value in table.column("episode_index").to_pylist()]
        indexes: dict[int, list[int]] = defaultdict(list)
        for index, episode_id in enumerate(ids):
            indexes[episode_id].append(index)
        stored = {key: table.column(key).to_pylist() for key in (*action_keys, *state_keys)}
        for episode in group:
            frame_indexes = indexes.get(episode.episode_index, [])
            if len(frame_indexes) != episode.length:
                raise ValueError(
                    f"Episode {episode.episode_index} in {data_path} has {len(frame_indexes)} frames, "
                    f"metadata says {episode.length}."
                )
            rows.append(
                _row(root, split_name, info, episode, video_keys, action_keys, state_keys, stored, frame_indexes)
            )
        del table, stored
    return rows


def _row(
    root: Path,
    split_name: str,
    info: Mapping[str, Any],
    episode: _EpisodeRef,
    video_keys: tuple[str, ...],
    action_keys: tuple[str, ...],
    state_keys: tuple[str, ...],
    stored: dict[str, list[Any]],
    frame_indexes: list[int],
) -> dict[str, Any]:
    return {
        "task": _task_text(episode.task),
        "fps": float(info["fps"]),
        "episode_index": episode.episode_index,
        "split": split_name,
        "video_keys": list(video_keys),
        "videos": [_relative_video_path(root, video) for video in episode.videos],
        "video_from_timestamps": [video.start for video in episode.videos],
        "video_to_timestamps": [video.end for video in episode.videos],
        "action": {key: [_vector(stored[key][index]) for index in frame_indexes] for key in action_keys},
        "state": {key: [_vector(stored[key][index]) for index in frame_indexes] for key in state_keys},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local_dir", required=True, help="DROID root containing success/ and failure/.")
    parser.add_argument("--output_dir", default=None, help="Shard directory. Defaults to <local_dir>/seedomni.")
    parser.add_argument("--num_shards", type=int, default=_DEFAULT_NUM_SHARDS)
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    roots = [local_dir / split for split in _SPLITS if (local_dir / split / "meta" / "info.json").is_file()]
    if not roots:
        raise SystemExit(f"No success/ or failure/ dataset under {local_dir}.")
    rows: list[dict[str, Any]] = []
    for root in roots:
        split_rows = rows_for_split(root, root.name)
        print(f"{root.name}: {len(split_rows)} episodes", flush=True)
        rows.extend(split_rows)
    output_dir = Path(args.output_dir) if args.output_dir else local_dir / "seedomni"
    written = _write_shards(rows, output_dir, args.num_shards)
    print(f"wrote {len(written)} shards under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
