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

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


_SPEC = importlib.util.spec_from_file_location(
    "convert_cosmos3_libero_lerobot_v3",
    Path(__file__).with_name("convert_cosmos3_libero_lerobot_v3.py"),
)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Cannot load the LIBERO LeRobot shard writer.")
_LIBERO = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _LIBERO
_SPEC.loader.exec_module(_LIBERO)

COSMOS3_DROID_SOURCE = "cosmos3_droid"
_SPLITS = ("success", "failure")
_MIN_FRAMES = 17


def present_episodes(root: Path, episodes: list[Any]) -> list[Any]:
    """Episodes whose data parquet exists and whose named videos are on disk.

    Episodes shorter than one 17-frame window are skipped. A data file that is
    present but points at a missing video is an error.
    """
    grouped: dict[tuple[int, int], list[Any]] = defaultdict(list)
    for episode in episodes:
        grouped[(episode.data_chunk, episode.data_file)].append(episode)
    present = []
    for (chunk, file_index), group in sorted(grouped.items()):
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.parquet"
        if not data_path.is_file():
            continue
        for episode in group:
            missing = [path for video in episode.videos if not (path := _LIBERO._video_path(root, video)).is_file()]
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
    info = _LIBERO.read_info(root)
    video_keys = _LIBERO.video_keys_from_info(info)
    action_keys = _LIBERO.vector_keys_from_info(info, "action")
    state_keys = _LIBERO.vector_keys_from_info(info, "observation.state")
    if not video_keys or not action_keys or not state_keys:
        raise ValueError(f"{root} info.json is missing video, action, or observation.state features.")
    episodes = present_episodes(root, _LIBERO.read_episodes(root, video_keys))
    grouped: dict[tuple[int, int], list[Any]] = defaultdict(list)
    for episode in episodes:
        grouped[(episode.data_chunk, episode.data_file)].append(episode)
    rows = []
    for (chunk, file_index), group in sorted(grouped.items()):
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.parquet"
        columns = ["episode_index", *action_keys, *state_keys]
        table = pq.read_table(data_path, columns=columns)
        ids = [_LIBERO._scalar_int(value) for value in table.column("episode_index").to_pylist()]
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
    info: dict[str, Any],
    episode: Any,
    video_keys: tuple[str, ...],
    action_keys: tuple[str, ...],
    state_keys: tuple[str, ...],
    stored: dict[str, list[Any]],
    frame_indexes: list[int],
) -> dict[str, Any]:
    return {
        "task": _LIBERO._task_text(episode.task),
        "fps": float(info["fps"]),
        "episode_index": episode.episode_index,
        "split": split_name,
        "video_keys": list(video_keys),
        "videos": [_LIBERO._relative_video_path(root, video) for video in episode.videos],
        "video_from_timestamps": [video.start for video in episode.videos],
        "video_to_timestamps": [video.end for video in episode.videos],
        "action": {key: [_LIBERO._vector(stored[key][index]) for index in frame_indexes] for key in action_keys},
        "state": {key: [_LIBERO._vector(stored[key][index]) for index in frame_indexes] for key in state_keys},
    }


def main() -> None:
    parser = _LIBERO.argparse.ArgumentParser(
        description=__doc__, formatter_class=_LIBERO.argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--local_dir", required=True, help="DROID root containing success/ and failure/.")
    parser.add_argument("--output_dir", default=None, help="Shard directory. Defaults to <local_dir>/seedomni.")
    parser.add_argument("--num_shards", type=int, default=_LIBERO.DEFAULT_NUM_SHARDS)
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    roots = [local_dir / split for split in _SPLITS if (local_dir / split / "meta" / "info.json").is_file()]
    if not roots:
        raise SystemExit(f"No success/ or failure/ LeRobot tree under {local_dir}.")
    rows: list[dict[str, Any]] = []
    for root in roots:
        split_rows = rows_for_split(root, root.name)
        print(f"{root.name}: {len(split_rows)} episodes", flush=True)
        rows.extend(split_rows)
    output_dir = _LIBERO.resolve_output_dir(local_dir, args.output_dir)
    written = _LIBERO.write_shards(rows, output_dir, COSMOS3_DROID_SOURCE, args.num_shards)
    print(f"wrote {len(written)} shards under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
