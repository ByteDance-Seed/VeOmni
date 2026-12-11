#!/usr/bin/env python3
"""Convert a local LIBERO LeRobot v3 dataset into SeedOmni parquet shards.

Download the dataset first with ``scripts/download_hf_data.py``. This script
only reads the five suite directories and writes shards. ``--output_dir``
defaults to ``<local_dir>/seedomni``. Each mp4 path is relative to
``<local_dir>/seedomni`` even when ``--output_dir`` writes the shards
somewhere else, so the rows store ``../<suite>/videos/.../file.mp4``.
Reading joins the path to ``data.train_path`` after the shards sit in that
``seedomni`` directory.

::

    python scripts/download_hf_data.py \\
        --repo_id nvidia/LIBERO_LeRobot_v3 \\
        --local_dir /path/to/LIBERO_LeRobot_v3

    python scripts/seed_omni/data/convert_cosmos3_libero_lerobot_v3.py \\
        --local_dir /path/to/LIBERO_LeRobot_v3
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


COSMOS3_LIBERO_LEROBOT_V3_SOURCE = "cosmos3_libero_lerobot_v3"
LIBERO_SUITES = ("libero_10", "libero_90", "libero_goal", "libero_object", "libero_spatial")
DEFAULT_NUM_SHARDS = 16

_EPISODE_COLUMNS = (
    "episode_index",
    "tasks",
    "length",
    "data/chunk_index",
    "data/file_index",
)


@dataclass(frozen=True)
class VideoRef:
    key: str
    chunk: int
    file: int
    start: float
    end: float


@dataclass(frozen=True)
class EpisodeRef:
    episode_index: int
    length: int
    task: str
    data_chunk: int
    data_file: int
    videos: tuple[VideoRef, ...]


def video_keys_from_info(info: Mapping[str, Any]) -> tuple[str, ...]:
    features = info.get("features") or {}
    return tuple(name for name, spec in features.items() if isinstance(spec, Mapping) and spec.get("dtype") == "video")


def vector_keys_from_info(info: Mapping[str, Any], *prefixes: str) -> tuple[str, ...]:
    features = info.get("features") or {}
    chosen = []
    for name, spec in features.items():
        if not isinstance(spec, Mapping) or spec.get("dtype") == "video":
            continue
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            chosen.append(name)
    return tuple(chosen)


def read_info(root: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(root) / "meta" / "info.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_episodes(root: str | os.PathLike[str], video_keys: Sequence[str]) -> list[EpisodeRef]:
    """Read every episode table under ``meta/episodes``. One row is one episode."""
    folder = Path(root) / "meta" / "episodes"
    paths = sorted(folder.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode parquet under {folder}.")
    columns = list(_EPISODE_COLUMNS)
    columns.extend(f"videos/{key}/chunk_index" for key in video_keys)
    columns.extend(f"videos/{key}/file_index" for key in video_keys)
    columns.extend(f"videos/{key}/from_timestamp" for key in video_keys)
    columns.extend(f"videos/{key}/to_timestamp" for key in video_keys)
    episodes: list[EpisodeRef] = []
    for path in paths:
        table = pq.read_table(path, columns=columns)
        rows = table.to_pylist()
        for row in rows:
            videos = tuple(
                VideoRef(
                    key,
                    int(row[f"videos/{key}/chunk_index"]),
                    int(row[f"videos/{key}/file_index"]),
                    float(row[f"videos/{key}/from_timestamp"]),
                    float(row[f"videos/{key}/to_timestamp"]),
                )
                for key in video_keys
            )
            episodes.append(
                EpisodeRef(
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


def episodes_on_disk(root: str | os.PathLike[str], episodes: Sequence[EpisodeRef]) -> list[EpisodeRef]:
    """Episodes whose data parquet is present. Missing videos of those episodes are an error."""
    root_path = Path(root)
    present = []
    for episode in episodes:
        data_path = root_path / "data" / f"chunk-{episode.data_chunk:03d}" / f"file-{episode.data_file:03d}.parquet"
        if not data_path.is_file():
            continue
        missing = [path for video in episode.videos if not (path := _video_path(root_path, video)).is_file()]
        if missing:
            listed = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                f"Episode {episode.episode_index} is in {data_path.name} but its video is missing: {listed}"
            )
        present.append(episode)
    return present


def split_roots(
    roots: Sequence[tuple[str, str]],
    output_dir: str | os.PathLike[str],
    source_name: str,
    num_shards: int,
) -> list[str]:
    """Write one SeedOmni parquet shard per bucket of on-disk episodes.

    ``roots`` is ``(dataset_root, split_name)``. A root contributes only episodes
    whose data parquet exists. Empty buckets are skipped, so a tiny root can write
    fewer than ``num_shards`` files.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}.")
    rows: list[dict[str, Any]] = []
    for root, split_name in roots:
        info = read_info(root)
        keys = video_keys_from_info(info)
        if not keys:
            raise ValueError(f"{root} info.json has no video features.")
        action_keys = vector_keys_from_info(info, "action")
        state_keys = vector_keys_from_info(info, "observation.state")
        if not action_keys or not state_keys:
            raise ValueError(f"{root} info.json has no action or observation.state features.")
        episodes = episodes_on_disk(root, read_episodes(root, keys))
        for episode in episodes:
            rows.append(_episode_row(root, split_name, info, episode, keys, action_keys, state_keys))
    return write_shards(rows, output_dir, source_name, num_shards)


def write_shards(
    rows: Sequence[Mapping[str, Any]],
    output_dir: str | os.PathLike[str],
    source_name: str,
    num_shards: int,
) -> list[str]:
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}.")
    buckets: list[list[Mapping[str, Any]]] = [[] for _ in range(num_shards)]
    for index, row in enumerate(rows):
        buckets[index % num_shards].append(row)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        path = destination / f"shard-{index:05d}.parquet"
        conversations = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in bucket]
        videos = [row["videos"] for row in bucket]
        table = pa.table(
            {
                "source_name": pa.array([source_name] * len(bucket), type=pa.string()),
                "conversations": pa.array(conversations, type=pa.string()),
                "videos": pa.array(videos, type=pa.list_(pa.string())),
            }
        )
        pq.write_table(table, path)
        written.append(str(path))
    return written


def parse_suites(text: str) -> list[str]:
    """Parse a comma-separated suite list. Names must be one of the five LIBERO suites."""
    suites = [item.strip() for item in text.split(",") if item.strip()]
    if not suites:
        raise ValueError("No LIBERO suites were given.")
    unknown = [suite for suite in suites if suite not in LIBERO_SUITES]
    if unknown:
        allowed = ", ".join(LIBERO_SUITES)
        raise ValueError(f"Unknown LIBERO suite {', '.join(unknown)}. Expected one of: {allowed}.")
    return suites


def resolve_output_dir(local_dir: str | os.PathLike[str], output_dir: str | None) -> Path:
    if output_dir:
        return Path(output_dir)
    return Path(local_dir) / "seedomni"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local_dir", required=True, help="LIBERO LeRobot root, with one directory per suite.")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="SeedOmni parquet directory. Defaults to <local_dir>/seedomni.",
    )
    parser.add_argument(
        "--suites",
        default=",".join(LIBERO_SUITES),
        help="Comma-separated suite names. Defaults to all five.",
    )
    parser.add_argument("--num_shards", type=int, default=DEFAULT_NUM_SHARDS)
    args = parser.parse_args()

    try:
        suites = parse_suites(args.suites)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    local_dir = Path(args.local_dir)
    missing = [suite for suite in suites if not (local_dir / suite / "meta" / "info.json").is_file()]
    if missing:
        raise SystemExit(f"Missing LeRobot suite under {local_dir}: {', '.join(missing)}")
    output_dir = resolve_output_dir(local_dir, args.output_dir)
    written = split_roots(
        [(str(local_dir / suite), suite) for suite in suites],
        output_dir,
        COSMOS3_LIBERO_LEROBOT_V3_SOURCE,
        args.num_shards,
    )
    print(f"wrote {len(written)} shards under {output_dir}")


def _video_path(root: Path, video: VideoRef) -> Path:
    return root / "videos" / video.key / f"chunk-{video.chunk:03d}" / f"file-{video.file:03d}.mp4"


def _relative_video_path(root: Path, video: VideoRef) -> str:
    """Path of one mp4 relative to ``<local_dir>/seedomni``.

    ``root`` is one suite directory. The shard directory is its sibling
    ``seedomni``, including when the parquet files are written elsewhere.
    """
    relative = os.path.relpath(_video_path(root, video), root.parent / "seedomni")
    return Path(relative).as_posix()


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


def _episode_row(
    root: str | os.PathLike[str],
    split_name: str,
    info: Mapping[str, Any],
    episode: EpisodeRef,
    video_keys: Sequence[str],
    action_keys: Sequence[str],
    state_keys: Sequence[str],
) -> dict[str, Any]:
    root_path = Path(root)
    data_path = root_path / "data" / f"chunk-{episode.data_chunk:03d}" / f"file-{episode.data_file:03d}.parquet"
    columns = ["episode_index", *action_keys, *state_keys]
    table = pq.read_table(data_path, columns=columns)
    ids = [_scalar_int(value) for value in table.column("episode_index").to_pylist()]
    indexes = [index for index, episode_id in enumerate(ids) if episode_id == episode.episode_index]
    if len(indexes) != episode.length:
        raise ValueError(
            f"Episode {episode.episode_index} in {data_path} has {len(indexes)} frames, metadata says {episode.length}."
        )
    action = {key: [_vector(table.column(key)[index].as_py()) for index in indexes] for key in action_keys}
    state = {key: [_vector(table.column(key)[index].as_py()) for index in indexes] for key in state_keys}
    videos = [_relative_video_path(root_path, video) for video in episode.videos]
    return {
        "task": episode.task,
        "fps": float(info["fps"]),
        "episode_index": episode.episode_index,
        "split": split_name,
        "video_keys": list(video_keys),
        "videos": videos,
        "video_from_timestamps": [video.start for video in episode.videos],
        "video_to_timestamps": [video.end for video in episode.videos],
        "action": action,
        "state": state,
    }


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


if __name__ == "__main__":
    main()
