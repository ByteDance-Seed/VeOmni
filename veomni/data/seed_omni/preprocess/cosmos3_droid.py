"""Cosmos3-DROID: one action window from a decomposed LeRobot v3 episode.

The stored row is the full episode. ``DROID_mini`` is only the local directory
name; this reader uses the Cosmos3-DROID 640x360 column layout, so a complete
download of the same schema is read by the same code. A relative mp4 path is
joined to ``data.train_path``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from ..utils.action_meta import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    CAMERA_KEY,
    DEFAULT_ACTION_MODE,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    resolve_action_mode,
)
from ..utils.lerobot_compose import LEROBOT_COMPOSE_KEY
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_CHUNK = 16
COSMOS3_DROID_VIDEO_FRAMES = _CHUNK + 1
_ACTION_DIM = 64
_JOINT_RAW_DIM = 8
_EE_RAW_DIM = 10
_DROID_DOMAIN_ID = 8
COSMOS3_DROID_WRIST_CAMERA = "observation.image.wrist_image_left"
COSMOS3_DROID_LEFT_CAMERA = "observation.image.exterior_image_1_left"
COSMOS3_DROID_RIGHT_CAMERA = "observation.image.exterior_image_2_left"
_CAMERAS = (COSMOS3_DROID_WRIST_CAMERA, COSMOS3_DROID_LEFT_CAMERA, COSMOS3_DROID_RIGHT_CAMERA)
_JOINT_ACTION = "action.joint_position"
_GRIPPER_ACTION = "action.gripper_position"
_CARTESIAN_STATE = "observation.state.cartesian_position"

# Right-multiply that takes panda_link8 into the OpenCV camera frame.
_TO_OPENCV = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

COSMOS3_DROID_SOURCE = "cosmos3_droid"


@SEED_OMNI_PREPROCESSOR_REGISTRY.register(COSMOS3_DROID_SOURCE)
def cosmos3_droid_preprocess(
    conversations, example, train_path="", window_start=0, mode=DEFAULT_ACTION_MODE, action_mode_seed=0, **kwargs
):
    """One DROID episode, cut to one 16-step window.

    ``wam`` and ``inverse_dynamics`` use the raw 8-D joint command
    ``[joint_position(7), gripper]``. ``forward_dynamics`` uses the 10-D
    end-effector delta ``[pos_delta(3), rot6d_delta(6), gripper]``. The gripper
    column of this schema is stored closed-high, so it is flipped before either
    action is built. Both are padded to 64. The text item carries the camera grid: the wrist
    stays full size, and the two exterior views sit under it at half scale.
    """
    del example, kwargs
    payload = _payload(conversations)
    start = _window_start(window_start)
    resolved = resolve_action_mode(
        mode,
        seed=int(action_mode_seed),
        identity=(str(payload["split"]), str(payload["episode_index"]), str(start)),
    )
    if resolved == FORWARD_DYNAMICS_ACTION_MODE:
        action, raw_dim = _ee_action(payload, start)
    else:
        action, raw_dim = _joint_action(payload, start)
    action_meta = {
        DOMAIN_ID_KEY: _DROID_DOMAIN_ID,
        RAW_ACTION_DIM_KEY: raw_dim,
        ACTION_FPS_KEY: float(payload["fps"]),
        ACTION_MODE_KEY: resolved,
    }
    views = _video_refs(payload, train_path, start)
    turns: list = [
        [
            "user",
            (
                "text",
                _caption(payload["task"]),
                {
                    LEROBOT_COMPOSE_KEY: {
                        "rows": [
                            [{"camera": COSMOS3_DROID_WRIST_CAMERA}],
                            [
                                {"camera": COSMOS3_DROID_LEFT_CAMERA, "scale": 0.5},
                                {"camera": COSMOS3_DROID_RIGHT_CAMERA, "scale": 0.5},
                            ],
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


def _joint_action(payload: Mapping[str, Any], start: int) -> tuple[torch.Tensor, int]:
    joints = _matrix(payload["action"], _JOINT_ACTION, 7)
    gripper = _matrix(payload["action"], _GRIPPER_ACTION, 1)
    _require_span(joints, start, _CHUNK, _JOINT_ACTION)
    window = torch.cat([joints[start : start + _CHUNK], 1.0 - gripper[start : start + _CHUNK]], dim=-1)
    return _pad(window), _JOINT_RAW_DIM


def _ee_action(payload: Mapping[str, Any], start: int) -> tuple[torch.Tensor, int]:
    """16 relative poses. Frame ``i`` is ``T_i^{-1} T_{i+1}`` after the OpenCV correction."""
    cartesian = _matrix(payload["state"], _CARTESIAN_STATE, 6)
    gripper = _matrix(payload["action"], _GRIPPER_ACTION, 1)
    _require_span(cartesian, start, COSMOS3_DROID_VIDEO_FRAMES, _CARTESIAN_STATE)
    _require_span(gripper, start, _CHUNK, _GRIPPER_ACTION)
    window = cartesian[start : start + COSMOS3_DROID_VIDEO_FRAMES].detach().cpu().numpy()
    rotation = Rotation.from_euler("xyz", window[:, 3:6]).as_matrix().astype(np.float32) @ _TO_OPENCV
    translation = window[:, 0:3].astype(np.float32)
    deltas = np.empty((_CHUNK, 9), dtype=np.float32)
    for index in range(_CHUNK):
        base = rotation[index]
        deltas[index, 0:3] = base.T @ (translation[index + 1] - translation[index])
        relative = base.T @ rotation[index + 1]
        deltas[index, 3:9] = relative[:, :2].T.reshape(6)
    grip = 1.0 - gripper[start : start + _CHUNK].detach().cpu().numpy()
    action = torch.from_numpy(np.concatenate([deltas, grip.astype(np.float32)], axis=-1))
    return _pad(action), _EE_RAW_DIM


def _video_refs(
    payload: Mapping[str, Any], train_path: str, start: int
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
    if fps <= 0:
        raise ValueError(f"DROID fps must be positive, got {payload['fps']!r}.")
    by_camera: dict[str, tuple[str, float, float]] = {}
    for key, path, cam_start, cam_end in zip(keys, videos, starts, ends, strict=True):
        by_camera[str(key)] = (_join_train_path(str(path), train_path), float(cam_start), float(cam_end))
    missing = [name for name in _CAMERAS if name not in by_camera]
    if missing:
        raise ValueError(f"DROID sample is missing camera(s) {missing}.")
    span = COSMOS3_DROID_VIDEO_FRAMES / fps
    refs = []
    for name in _CAMERAS:
        path, cam_start, cam_end = by_camera[name]
        frames = int(round((cam_end - cam_start) * fps))
        if start + COSMOS3_DROID_VIDEO_FRAMES > frames:
            raise ValueError(
                f"{name} window holds {frames} frames, the DROID window needs {start + COSMOS3_DROID_VIDEO_FRAMES}."
            )
        window_start_s = cam_start + start / fps
        refs.append(({"path": path, "start": window_start_s, "end": window_start_s + span}, {CAMERA_KEY: name}))
    return refs


def _pad(action: torch.Tensor) -> torch.Tensor:
    if action.shape != (_CHUNK, action.shape[-1]):
        raise ValueError(f"DROID action window must be [{_CHUNK}, D], got {tuple(action.shape)}.")
    padded = F.pad(action, (0, _ACTION_DIM - int(action.shape[-1])))
    return padded.to(dtype=torch.float32)


def _matrix(group: Any, key: str, width: int) -> torch.Tensor:
    if not isinstance(group, Mapping) or key not in group:
        raise KeyError(f"DROID episode is missing {key}.")
    matrix = torch.as_tensor(group[key], dtype=torch.float32)
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(-1)
    if matrix.ndim != 2 or int(matrix.shape[-1]) != width:
        raise ValueError(f"{key} must be [frames, {width}], got {tuple(matrix.shape)}.")
    return matrix


def _require_span(matrix: torch.Tensor, start: int, count: int, key: str) -> None:
    if start + count > int(matrix.shape[0]):
        raise ValueError(f"{key} needs {start + count} frames, the episode has {int(matrix.shape[0])}.")


def _window_start(window_start: int) -> int:
    start = int(window_start)
    if start < 0:
        raise ValueError(f"DROID window_start must be >= 0, got {window_start}.")
    return start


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


def _join_train_path(path: str, train_path: str) -> str:
    if os.path.isabs(path) or "://" in path:
        return path
    root = _train_path_dir(train_path)
    if not root:
        raise ValueError(
            f"cosmos3_droid video path is relative to data.train_path, but data.train_path is empty: {path!r}."
        )
    return os.path.normpath(os.path.join(root, path))


def _train_path_dir(train_path: str) -> str:
    text = str(train_path or "").strip()
    if not text or "," in text or text.endswith((".yaml", ".yml")):
        return ""
    if text.endswith((".parquet", ".json", ".jsonl", ".arrow", ".csv")):
        return os.path.dirname(text)
    return text


def _payload(conversations: Any) -> dict[str, Any]:
    if isinstance(conversations, (bytes, bytearray)):
        conversations = conversations.decode("utf-8")
    if isinstance(conversations, str):
        conversations = json.loads(conversations)
    if not isinstance(conversations, Mapping):
        raise TypeError(f"DROID episode payload must be a JSON object, got {type(conversations).__name__}.")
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
        raise KeyError(f"DROID episode payload is missing {missing}.")
    return dict(conversations)
