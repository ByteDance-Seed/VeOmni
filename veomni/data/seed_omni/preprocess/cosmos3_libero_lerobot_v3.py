"""LIBERO LeRobot v3: one action window from an episode row."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from ..utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    CAMERA_KEY,
    DEFAULT_ACTION_MODE,
    DOMAIN_ID_KEY,
    RAW_ACTION_DIM_KEY,
    resolve_action_mode,
)
from ..utils.lerobot_compose import LEROBOT_COMPOSE_KEY
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


# One LIBERO action window. The stored episode stays one parquet row.
_POLICY_CHUNK = 16
COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES = _POLICY_CHUNK + 1
COSMOS3_LIBERO_LEROBOT_V3_IMAGE_SIZE = 256
_POLICY_ACTION_DIM = 64
_POLICY_RAW_DIM = 10
_LIBERO_DOMAIN_ID = 5
COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA = "observation.images.image"
COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA = "observation.images.wrist_image"

COSMOS3_LIBERO_LEROBOT_V3_SOURCE = "cosmos3_libero_lerobot_v3"

# global_raw q01 / q99. Dims 3:9 are the raw rot6d columns.
_Q01 = (
    -0.723214,
    -0.808929,
    -0.937500,
    0.934955,
    -0.223431,
    -0.189878,
    -0.334735,
    0.938516,
    -0.107736,
    0.000000,
)
_Q99 = (
    0.937500,
    0.870536,
    0.937500,
    1.000000,
    0.331000,
    0.163153,
    0.226216,
    1.000000,
    0.127158,
    1.000000,
)


def configured_action_mode(source: str, mode: str | None, modes: Mapping[str, Any] | None) -> str | None:
    """Pick ``mode`` for one source. A ``modes`` entry for that source wins."""
    if isinstance(modes, Mapping) and source in modes:
        return modes[source]
    return mode


@SEED_OMNI_PREPROCESSOR_REGISTRY.register(COSMOS3_LIBERO_LEROBOT_V3_SOURCE)
def cosmos3_libero_lerobot_v3_preprocess(
    conversations, example, train_path="", window_start=0, mode=DEFAULT_ACTION_MODE, action_mode_seed=0, **kwargs
):
    """One LIBERO episode, cut to one action window.

    The turns are the task, the third-person clip, the wrist clip, and the
    padded action. The text item carries the camera grid: both views become a
    256 square and sit side by side, third-person on the left. A relative mp4
    path is joined to ``data.train_path``.
    ``window_start`` is a source-frame offset. The default is the first window
    of the episode. ``mode`` is written on the action item; ``joint`` is resolved
    here and is not itself a sample fact.
    """
    del example, kwargs
    payload = _lerobot_v3_payload(conversations)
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
    start = _window_start(window_start)
    action, action_meta = _policy_action(payload["action"], window_start=start)
    action_meta[ACTION_FPS_KEY] = fps
    action_meta[ACTION_MODE_KEY] = resolve_action_mode(
        mode,
        seed=int(action_mode_seed),
        identity=(str(payload["split"]), str(payload["episode_index"]), str(start)),
    )
    views = _policy_video_refs(
        keys=keys,
        videos=[_join_train_path(str(path), train_path) for path in videos],
        starts=starts,
        ends=ends,
        fps=fps,
        window_start=start,
    )
    square = [COSMOS3_LIBERO_LEROBOT_V3_IMAGE_SIZE, COSMOS3_LIBERO_LEROBOT_V3_IMAGE_SIZE]
    turns: list = [
        [
            "user",
            (
                "text",
                payload["task"],
                {
                    LEROBOT_COMPOSE_KEY: {
                        "rows": [
                            [
                                {"camera": COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA, "size": list(square)},
                                {"camera": COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA, "size": list(square)},
                            ]
                        ]
                    }
                },
            ),
        ]
    ]
    refs = []
    for ref, meta in views:
        turns.append(["user", ("video", None, meta)])
        refs.append(ref)
    turns.append(["user", ("action", action, action_meta)])
    return turns, {"video": refs}


def _join_train_path(path: str, train_path: str) -> str:
    """Join a shard-relative mp4 path to the yaml ``data.train_path`` directory."""
    if os.path.isabs(path) or "://" in path:
        return path
    root = _train_path_dir(train_path)
    if not root:
        raise ValueError(
            "cosmos3_libero_lerobot_v3 video path is relative to data.train_path, "
            f"but data.train_path is empty: {path!r}."
        )
    return os.path.normpath(os.path.join(root, path))


def _train_path_dir(train_path: str) -> str:
    text = str(train_path or "").strip()
    if not text or "," in text or text.endswith((".yaml", ".yml")):
        return ""
    if text.endswith((".parquet", ".json", ".jsonl", ".arrow", ".csv")):
        return os.path.dirname(text)
    return text


def _policy_action(raw_action: Any, *, window_start: int = 0) -> tuple[torch.Tensor, dict[str, Any]]:
    """One window of 7-d deltas -> ``[16, 64]`` float32, and the action item's meta."""
    matrix = _action_matrix(raw_action)
    start = _window_start(window_start)
    stop = start + _POLICY_CHUNK
    if stop > int(matrix.shape[0]):
        raise ValueError(f"LIBERO policy window needs {stop} action steps, the episode has {int(matrix.shape[0])}.")
    rot6d = torch.cat(
        [matrix[start:stop, 0:3], _rot6d(matrix[start:stop, 3:6]), matrix[start:stop, 6:7]],
        dim=-1,
    )
    padded = F.pad(_quantile(rot6d), (0, _POLICY_ACTION_DIM - _POLICY_RAW_DIM))
    return padded, {DOMAIN_ID_KEY: _LIBERO_DOMAIN_ID, RAW_ACTION_DIM_KEY: _POLICY_RAW_DIM}


def _policy_video_refs(
    *,
    keys: list[Any],
    videos: list[Any],
    starts: list[Any],
    ends: list[Any],
    fps: float,
    window_start: int = 0,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``(media ref, turn meta)`` for third-person, then wrist, over 17 frames."""
    start = _window_start(window_start)
    by_camera: dict[str, tuple[Any, float, float]] = {}
    for key, path, cam_start, cam_end in zip(keys, videos, starts, ends, strict=True):
        by_camera[str(key)] = (path, float(cam_start), float(cam_end))
    missing = [
        name
        for name in (COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA, COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA)
        if name not in by_camera
    ]
    if missing:
        raise ValueError(f"LIBERO policy sample is missing camera(s) {missing}.")
    span = COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES / float(fps)
    refs = []
    for name in (COSMOS3_LIBERO_LEROBOT_V3_THIRD_PERSON_CAMERA, COSMOS3_LIBERO_LEROBOT_V3_WRIST_CAMERA):
        path, cam_start, cam_end = by_camera[name]
        frames = int(round((cam_end - cam_start) * float(fps)))
        if start + COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES > frames:
            raise ValueError(
                f"{name} window holds {frames} frames, the policy window needs {start + COSMOS3_LIBERO_LEROBOT_V3_VIDEO_FRAMES}."
            )
        window_start_s = cam_start + start / float(fps)
        window_end_s = window_start_s + span
        ref = {"path": path, "start": window_start_s, "end": window_end_s}
        meta = {CAMERA_KEY: name}
        refs.append((ref, meta))
    return refs


def _window_start(window_start: int) -> int:
    start = int(window_start)
    if start < 0:
        raise ValueError(f"LIBERO policy window_start must be >= 0, got {window_start}.")
    return start


def _action_matrix(raw_action: Any) -> torch.Tensor:
    if isinstance(raw_action, dict):
        if list(raw_action) != ["action"]:
            raise ValueError(f"LIBERO action payload keys must be ['action'], got {sorted(raw_action)}.")
        raw_action = raw_action["action"]
    matrix = torch.as_tensor(raw_action, dtype=torch.float32)
    if matrix.ndim != 2 or int(matrix.shape[1]) != 7:
        raise ValueError(f"LIBERO action must be [frames, 7], got {tuple(matrix.shape)}.")
    return matrix


def _rot6d(axis_angle: torch.Tensor) -> torch.Tensor:
    """``(N, 3)`` axis-angle -> ``(N, 6)``, the first two matrix columns."""
    angle = torch.linalg.vector_norm(axis_angle, dim=-1, keepdim=True)
    small = angle.squeeze(-1) < 1e-8
    axis = torch.where(angle > 0, axis_angle / angle.clamp(min=1e-8), torch.zeros_like(axis_angle))
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    skew = torch.stack(
        [
            torch.stack([zeros, -z, y], dim=-1),
            torch.stack([z, zeros, -x], dim=-1),
            torch.stack([-y, x, zeros], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device).expand(axis_angle.shape[0], -1, -1)
    sine = torch.sin(angle).unsqueeze(-1)
    cosine = torch.cos(angle).unsqueeze(-1)
    rotation = eye + sine * skew + (1.0 - cosine) * (skew @ skew)
    rotation = torch.where(small.view(-1, 1, 1), eye, rotation)
    return rotation[:, :, :2].transpose(1, 2).reshape(-1, 6).contiguous()


def _quantile(action: torch.Tensor) -> torch.Tensor:
    q01 = action.new_tensor(_Q01)
    q99 = action.new_tensor(_Q99)
    return 2.0 * (action - q01) / (q99 - q01).clamp(min=1e-8) - 1.0


def _lerobot_v3_payload(conversations: Any) -> dict[str, Any]:
    if isinstance(conversations, (bytes, bytearray)):
        conversations = conversations.decode("utf-8")
    if isinstance(conversations, str):
        conversations = json.loads(conversations)
    if not isinstance(conversations, Mapping):
        raise TypeError(f"LeRobot v3 episode payload must be a JSON object, got {type(conversations).__name__}.")
    required = (
        "task",
        "videos",
        "video_keys",
        "video_from_timestamps",
        "video_to_timestamps",
        "action",
        "state",
        "episode_index",
        "split",
        "fps",
    )
    missing = [key for key in required if key not in conversations]
    if missing:
        raise KeyError(f"LeRobot v3 episode payload is missing {missing}.")
    return dict(conversations)
