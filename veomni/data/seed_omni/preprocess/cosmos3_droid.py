"""One Cosmos3-DROID mapping row contains one window's actions and states.

Only the shared camera files use the episode-relative ``window_start``.
Their paths are relative to ``data.mm_configs.data_dir``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

import torch

from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_CAMERAS = {
    "observation.image.wrist_image_left": "wrist",
    "observation.image.exterior_image_1_left": "exterior_1",
    "observation.image.exterior_image_2_left": "exterior_2",
}


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("cosmos3_droid")
def cosmos3_droid_preprocess(
    conversations: Any,
    example: Mapping[str, Any],
    data_dir: str = "",
    mode: str | None = None,
    modes: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[list, dict[str, list]]:
    """Read raw commands and observations. Each command spans two consecutive video frames."""
    del conversations, kwargs
    payload = example
    if "window_start" not in payload:
        raise ValueError("Expected a DROID window row. Reconvert episode shards with convert_cosmos3_droid.py.")
    start = int(payload["window_start"])
    if start < 0:
        raise ValueError(f"DROID window_start must be >= 0, got {start}.")
    joints = torch.as_tensor(payload["joint_action"], dtype=torch.float32)
    raw = {
        "split": payload["split"],
        "fps": float(payload["fps"]),
        "mode": mode,
        "modes": modes,
        "gripper_action": torch.as_tensor(payload["gripper_action"], dtype=torch.float32),
    }
    for key in ("joint_state", "gripper_state", "cartesian_state"):
        if payload.get(key) is not None:
            raw[key] = torch.as_tensor(payload[key], dtype=torch.float32)
    views = _video_refs(payload, data_dir, start, len(joints) + 1)
    turns: list = [["user", ("text", _caption(payload["task"]))]]
    refs = []
    for ref, meta in views:
        turns.append(["user", ("video", None, meta)])
        refs.append(ref)
    turns.append(["user", ("action", joints, {"droid": raw})])
    return turns, {"video": refs}


def _video_refs(
    payload: Mapping[str, Any], data_dir: str, start: int, frames: int
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    videos = payload["videos"]
    keys = payload["video_keys"]
    starts = payload["video_from_timestamps"]
    ends = payload["video_to_timestamps"]
    if not (len(videos) == len(keys) == len(starts) == len(ends)):
        raise ValueError(
            f"Episode {payload['episode_index']} has {len(videos)} videos, {len(keys)} camera keys, "
            f"{len(starts)} start times, and {len(ends)} end times."
        )
    fps = float(payload["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"DROID fps must be positive, got {payload['fps']!r}.")
    by_camera: dict[str, tuple[str, float, float]] = {}
    for key, path, cam_start, cam_end in zip(keys, videos, starts, ends, strict=True):
        if not os.path.isabs(path) and "://" not in path:
            if not data_dir:
                raise ValueError("Relative DROID video paths require data.mm_configs.data_dir.")
            path = os.path.join(data_dir, path)
        if key in by_camera:
            raise ValueError(f"Duplicate DROID camera {key!r}.")
        by_camera[str(key)] = (path, float(cam_start), float(cam_end))
    missing = [name for name in _CAMERAS if name not in by_camera]
    if missing:
        raise ValueError(f"DROID sample is missing camera(s) {missing}.")
    span = frames / fps
    refs = []
    for name, camera in _CAMERAS.items():
        path, cam_start, cam_end = by_camera[name]
        available = int(round((cam_end - cam_start) * fps))
        if start + frames > available:
            raise ValueError(f"{name} window holds {available} frames, the DROID window needs {start + frames}.")
        window_start_s = cam_start + start / fps
        refs.append(
            (
                {"path": path, "start": window_start_s, "end": window_start_s + span},
                {"droid_camera": camera, "window_frames": frames},
            )
        )
    return refs


def _caption(task: Any) -> str:
    """First `` | `` segment that contains a caption.

    The placeholder stored for an unannotated episode is `` |  | ``. Stripping
    its edges leaves ``|  |``, which no longer contains the separator, so a
    segment made only of pipes is empty too. The action and video are still read.
    """
    for part in str(task).split(" | "):
        text = part.strip()
        if any(character.isalnum() for character in text):
            return text
    return ""
