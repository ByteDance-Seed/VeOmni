#!/usr/bin/env python3
"""Write one SeedOmni mapping row per stride-1 Cosmos3-DROID window.

``wam/`` contains 33-frame success windows. ``dynamics/`` contains 17-frame
windows from both splits for forward and inverse dynamics. Only numeric
slices and metadata repeat. MP4 paths are relative to ``--local_dir``
(``data.mm_configs.data_dir``), independent of the shard destination.

::

    python scripts/seed_omni/data/convert_cosmos3_droid.py \\
        --local_dir /path/to/DROID_mini
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


COSMOS3_DROID_SOURCE = "cosmos3_droid"
_SPLITS = ("success", "failure")
_WAM_STEPS = 32
_DYNAMICS_STEPS = 16
_DEFAULT_NUM_SHARDS = 16
_BATCH_ROWS = 4096
_JOINT_ACTION = "action.joint_position"
_GRIPPER_ACTION = "action.gripper_position"
_JOINT_STATE = "observation.state.joint_positions"
_GRIPPER_STATE = "observation.state.gripper_position"
_CARTESIAN_STATE = "observation.state.cartesian_position"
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


def _window_rows(episode: Mapping[str, Any], steps: int) -> Iterator[dict[str, Any]]:
    """Keep the episode offset for the cameras, but store window-local numeric arrays."""
    vectors = episode["vectors"]
    metadata = {key: value for key, value in episode.items() if key != "vectors"}
    for start in range(len(vectors[_JOINT_ACTION]) - steps):
        end = start + steps
        row = {
            **metadata,
            "window_start": start,
            "joint_action": vectors[_JOINT_ACTION][start:end],
            "gripper_action": vectors[_GRIPPER_ACTION][start:end],
        }
        if steps == _WAM_STEPS:
            row["joint_state"] = vectors[_JOINT_STATE][start : start + 1]
            row["gripper_state"] = vectors[_GRIPPER_STATE][start : start + 1]
        else:
            row["cartesian_state"] = vectors[_CARTESIAN_STATE][start : end + 1]
        yield row


def _window_schema(wam: bool) -> pa.Schema:
    matrix = pa.list_(pa.list_(pa.float32()))
    fields = {
        "source_name": pa.string(),
        "task": pa.string(),
        "fps": pa.float64(),
        "episode_index": pa.int64(),
        "split": pa.string(),
        "video_keys": pa.list_(pa.string()),
        "videos": pa.list_(pa.string()),
        "video_from_timestamps": pa.list_(pa.float64()),
        "video_to_timestamps": pa.list_(pa.float64()),
        "window_start": pa.int32(),
        "joint_action": matrix,
        "gripper_action": matrix,
    }
    if wam:
        fields.update(joint_state=matrix, gripper_state=matrix)
    else:
        fields["cartesian_state"] = matrix
    return pa.schema(fields)


def _write_shards(episodes: Iterable[Mapping[str, Any]], output_dir: Path, num_shards: int) -> None:
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}.")
    if any(output_dir.rglob("*.parquet")):
        raise FileExistsError(f"{output_dir} already contains parquet files. Choose a fresh output directory.")
    # Keep adjacent windows together for compression. Never materialize all windows in RAM.
    counts = {"wam": 0, "dynamics": 0}
    buffers: dict[str, list[dict[str, Any]]] = {name: [] for name in counts}
    writers: dict[Path, pq.ParquetWriter] = {}
    with ExitStack() as stack:

        def flush(name: str) -> None:
            rows = buffers[name]
            if not rows:
                return
            index = (counts[name] // _BATCH_ROWS) % num_shards
            path = output_dir / name / f"shard-{index:05d}.parquet"
            table = pa.Table.from_pylist(rows, schema=_window_schema(name == "wam"))
            if path not in writers:
                path.parent.mkdir(parents=True, exist_ok=True)
                writers[path] = stack.enter_context(pq.ParquetWriter(path, table.schema, compression="zstd"))
            writers[path].write_table(table)
            counts[name] += len(rows)
            rows.clear()

        for episode in episodes:
            for name, steps in (("wam", _WAM_STEPS), ("dynamics", _DYNAMICS_STEPS)):
                if name == "wam" and episode["split"] != "success":
                    continue
                for row in _window_rows(episode, steps):
                    buffers[name].append(row)
                    if len(buffers[name]) == _BATCH_ROWS:
                        flush(name)
        for name in counts:
            flush(name)
    if not writers:
        raise ValueError("No eligible DROID episodes to write. Check the input splits and episode lengths.")
    for name, count in counts.items():
        print(f"{name}: {count} windows under {output_dir / name}", flush=True)


def present_episodes(root: Path, episodes: Sequence[_EpisodeRef]) -> list[_EpisodeRef]:
    """Episodes whose data parquet exists and whose named videos are on disk.

    Episodes shorter than one 17-frame window are skipped. A data file that is
    present but points at a missing video is an error.
    """
    grouped: dict[tuple[int, int], list[_EpisodeRef]] = defaultdict(list)
    for episode in episodes:
        grouped[(episode.data_chunk, episode.data_file)].append(episode)
    present = []
    checked: set[Path] = set()
    for (chunk, file_index), group in sorted(grouped.items()):
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.parquet"
        if not data_path.is_file():
            continue
        for episode in group:
            paths = {_video_path(root, video) for video in episode.videos} - checked
            missing = [path for path in paths if not path.is_file()]
            if missing:
                listed = ", ".join(str(path) for path in missing)
                raise FileNotFoundError(
                    f"Episode {episode.episode_index} is in {data_path.name} but its video is missing: {listed}"
                )
            checked.update(paths)
            if episode.length <= _DYNAMICS_STEPS:
                continue
            present.append(episode)
    return present


def _episodes_for_split(root: Path) -> Iterator[dict[str, Any]]:
    info = _read_info(root)
    video_keys = _video_keys(info)
    if not video_keys:
        raise ValueError(f"{root} info.json is missing video features.")
    keys = [_JOINT_ACTION, _GRIPPER_ACTION, _CARTESIAN_STATE]
    if root.name == "success":
        keys.extend([_JOINT_STATE, _GRIPPER_STATE])
    episodes = present_episodes(root, _read_episodes(root, video_keys))
    print(f"{root.name}: {len(episodes)} episodes", flush=True)
    grouped: dict[tuple[int, int], list[_EpisodeRef]] = defaultdict(list)
    for episode in episodes:
        grouped[(episode.data_chunk, episode.data_file)].append(episode)
    for (chunk, file_index), group in sorted(grouped.items()):
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.parquet"
        columns = ["episode_index", *keys]
        table = pq.read_table(data_path, columns=columns)
        ids = [_scalar_int(value) for value in table.column("episode_index").to_pylist()]
        indexes: dict[int, list[int]] = defaultdict(list)
        for index, episode_id in enumerate(ids):
            indexes[episode_id].append(index)
        stored = {key: table.column(key).to_pylist() for key in keys}
        for episode in group:
            frame_indexes = indexes.get(episode.episode_index, [])
            if len(frame_indexes) != episode.length:
                raise ValueError(
                    f"Episode {episode.episode_index} in {data_path} has {len(frame_indexes)} frames, "
                    f"metadata says {episode.length}."
                )
            yield {
                "source_name": COSMOS3_DROID_SOURCE,
                "task": episode.task,
                "fps": float(info["fps"]),
                "episode_index": episode.episode_index,
                "split": root.name,
                "video_keys": list(video_keys),
                "videos": [_video_path(Path(root.name), video).as_posix() for video in episode.videos],
                "video_from_timestamps": [video.start for video in episode.videos],
                "video_to_timestamps": [video.end for video in episode.videos],
                "vectors": {key: [_vector(stored[key][index]) for index in frame_indexes] for key in keys},
            }
        del table, stored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local_dir", required=True, help="DROID root containing success/ and failure/.")
    parser.add_argument("--output_dir", help="Fresh shard directory. Defaults to <local_dir>/seedomni_windows.")
    parser.add_argument("--num_shards", type=int, default=_DEFAULT_NUM_SHARDS)
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    output_dir = Path(args.output_dir) if args.output_dir else local_dir / "seedomni_windows"
    roots = [local_dir / split for split in _SPLITS if (local_dir / split / "meta" / "info.json").is_file()]
    if not roots:
        raise SystemExit(f"No success/ or failure/ dataset under {local_dir}.")
    episodes = (episode for root in roots for episode in _episodes_for_split(root))
    _write_shards(episodes, output_dir, args.num_shards)


if __name__ == "__main__":
    main()
