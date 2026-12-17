"""One Cosmos3-DROID mapping row contains one window's actions and states.

Only the shared camera files use the episode-relative ``window_start``.
Their paths are relative to ``data.mm_configs.data_dir``.
"""

from __future__ import annotations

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
    ACTION_WINDOW_FRAMES_KEY,
    CAMERA_KEY,
    DEFAULT_ACTION_MODE,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    STITCH_COL_KEY,
    STITCH_ROW_KEY,
    STITCH_SCALE_KEY,
    WAM_ACTION_MODE,
    configured_action_mode,
)
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


_POLICY_CHUNK = 32
_DYNAMICS_CHUNK = 16
_ACTION_DIM = 64
_JOINT_RAW_DIM = 8
_EE_RAW_DIM = 10
_DROID_DOMAIN_ID = 8
_SUCCESS_SPLIT = "success"
COSMOS3_DROID_POLICY_CHUNK = _POLICY_CHUNK
COSMOS3_DROID_POLICY_VIDEO_FRAMES = _POLICY_CHUNK + 1
COSMOS3_DROID_DYNAMICS_CHUNK = _DYNAMICS_CHUNK
COSMOS3_DROID_DYNAMICS_VIDEO_FRAMES = _DYNAMICS_CHUNK + 1
COSMOS3_DROID_WRIST_CAMERA = "observation.image.wrist_image_left"
COSMOS3_DROID_LEFT_CAMERA = "observation.image.exterior_image_1_left"
COSMOS3_DROID_RIGHT_CAMERA = "observation.image.exterior_image_2_left"
_CAMERAS = (COSMOS3_DROID_WRIST_CAMERA, COSMOS3_DROID_LEFT_CAMERA, COSMOS3_DROID_RIGHT_CAMERA)
_DROID_PLACEMENT = {
    COSMOS3_DROID_WRIST_CAMERA: (0, 0, 1.0),
    COSMOS3_DROID_LEFT_CAMERA: (1, 0, 0.5),
    COSMOS3_DROID_RIGHT_CAMERA: (1, 1, 0.5),
}

# Right-multiply that takes panda_link8 into the OpenCV camera frame.
_TO_OPENCV = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

COSMOS3_DROID_SOURCE = "cosmos3_droid"


@SEED_OMNI_PREPROCESSOR_REGISTRY.register(COSMOS3_DROID_SOURCE)
def cosmos3_droid_preprocess(
    conversations: Any,
    example: Mapping[str, Any],
    data_dir: str = "",
    mode: str | None = DEFAULT_ACTION_MODE,
    modes: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[list, dict[str, list]]:
    """One DROID window.

    ``wam`` uses the raw 8-D joint command ``[joint_position(7), gripper]`` for
    32 steps, with the joint state at the window's first frame prepended, so
    the tensor is ``[33, 64]``. ``forward_dynamics`` uses the 10-D end-effector
    delta ``[pos_delta(3), rot6d_delta(6), gripper]`` for 16 steps.
    ``inverse_dynamics`` uses the same 16-step joint command without the state
    row. The gripper column of this schema is stored closed-high, so it is
    flipped before either action is built. Each camera item records its place:
    the wrist is row 0 column 0 at full scale, and the two exterior views are
    row 1 at half of that size.
    """
    del conversations, kwargs
    payload = example
    if "window_start" not in payload:
        raise ValueError("Expected a DROID window row. Reconvert episode shards with convert_cosmos3_droid.py.")
    start = int(payload["window_start"])
    if start < 0:
        raise ValueError(f"DROID window_start must be >= 0, got {start}.")
    resolved = configured_action_mode(COSMOS3_DROID_SOURCE, mode, modes) or DEFAULT_ACTION_MODE
    if resolved not in (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE):
        raise ValueError(f"Expected a concrete DROID action mode, got {resolved!r}.")
    chunk = _POLICY_CHUNK if resolved == WAM_ACTION_MODE else _DYNAMICS_CHUNK
    if len(payload["joint_action"]) != chunk:
        directory = "wam" if resolved == WAM_ACTION_MODE else "dynamics"
        raise ValueError(f"{resolved} needs {chunk} action steps. Point data.train_path at the {directory}/ shards.")
    if resolved == WAM_ACTION_MODE and str(payload["split"]) != _SUCCESS_SPLIT:
        raise ValueError(f"DROID policy reads success/ only, got split {payload['split']!r}.")
    if resolved == FORWARD_DYNAMICS_ACTION_MODE:
        action, raw_dim = _ee_action(payload)
    else:
        action, raw_dim = _joint_action(payload, include_state=resolved == WAM_ACTION_MODE)
    action_meta = {
        DOMAIN_ID_KEY: _DROID_DOMAIN_ID,
        RAW_ACTION_DIM_KEY: raw_dim,
        ACTION_FPS_KEY: float(payload["fps"]),
        ACTION_MODE_KEY: resolved,
    }
    views = _video_refs(payload, data_dir, start, chunk + 1)
    turns: list = [["user", ("text", _caption(payload["task"]))]]
    refs = []
    for ref, meta in views:
        turns.append(["user", ("video", None, meta)])
        refs.append(ref)
    turns.append(["user", ("action", action, action_meta)])
    return turns, {"video": refs}


def _joint_action(payload: Mapping[str, Any], *, include_state: bool) -> tuple[torch.Tensor, int]:
    steps = _POLICY_CHUNK if include_state else _DYNAMICS_CHUNK
    joints = _matrix(payload, "joint_action", steps, 7)
    gripper = _matrix(payload, "gripper_action", steps, 1)
    window = torch.cat([joints, 1.0 - gripper], dim=-1)
    if include_state:
        state_joints = _matrix(payload, "joint_state", 1, 7)
        state_gripper = _matrix(payload, "gripper_state", 1, 1)
        initial = torch.cat([state_joints, 1.0 - state_gripper], dim=-1)
        window = torch.cat([initial, window], dim=0)
    return _pad(window), _JOINT_RAW_DIM


def _ee_action(payload: Mapping[str, Any]) -> tuple[torch.Tensor, int]:
    """Relative poses. Frame ``i`` is ``T_i^{-1} T_{i+1}`` after the OpenCV correction."""
    chunk = _DYNAMICS_CHUNK
    window = _matrix(payload, "cartesian_state", chunk + 1, 6).numpy()
    gripper = _matrix(payload, "gripper_action", chunk, 1)
    rotation = Rotation.from_euler("xyz", window[:, 3:6]).as_matrix().astype(np.float32) @ _TO_OPENCV
    translation = window[:, 0:3].astype(np.float32)
    deltas = np.empty((chunk, 9), dtype=np.float32)
    for index in range(chunk):
        base = rotation[index]
        deltas[index, 0:3] = base.T @ (translation[index + 1] - translation[index])
        relative = base.T @ rotation[index + 1]
        deltas[index, 3:9] = relative[:, :2].T.reshape(6)
    grip = 1.0 - gripper.numpy()
    action = torch.from_numpy(np.concatenate([deltas, grip.astype(np.float32)], axis=-1))
    return _pad(action), _EE_RAW_DIM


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
    if fps <= 0:
        raise ValueError(f"DROID fps must be positive, got {payload['fps']!r}.")
    by_camera: dict[str, tuple[str, float, float]] = {}
    for key, path, cam_start, cam_end in zip(keys, videos, starts, ends, strict=True):
        if not os.path.isabs(path) and "://" not in path:
            if not data_dir:
                raise ValueError("Relative DROID video paths require data.mm_configs.data_dir.")
            path = os.path.join(data_dir, path)
        by_camera[str(key)] = (path, float(cam_start), float(cam_end))
    missing = [name for name in _CAMERAS if name not in by_camera]
    if missing:
        raise ValueError(f"DROID sample is missing camera(s) {missing}.")
    span = frames / fps
    refs = []
    for name in _CAMERAS:
        path, cam_start, cam_end = by_camera[name]
        available = int(round((cam_end - cam_start) * fps))
        if start + frames > available:
            raise ValueError(f"{name} window holds {available} frames, the DROID window needs {start + frames}.")
        window_start_s = cam_start + start / fps
        row, col, scale = _DROID_PLACEMENT[name]
        refs.append(
            (
                {"path": path, "start": window_start_s, "end": window_start_s + span},
                {
                    CAMERA_KEY: name,
                    STITCH_ROW_KEY: row,
                    STITCH_COL_KEY: col,
                    STITCH_SCALE_KEY: scale,
                    ACTION_WINDOW_FRAMES_KEY: frames,
                },
            )
        )
    return refs


def _pad(action: torch.Tensor) -> torch.Tensor:
    if action.ndim != 2:
        raise ValueError(f"DROID action window must be [steps, D], got {tuple(action.shape)}.")
    padded = F.pad(action, (0, _ACTION_DIM - int(action.shape[-1])))
    return padded.to(dtype=torch.float32)


def _matrix(payload: Mapping[str, Any], key: str, steps: int, width: int) -> torch.Tensor:
    matrix = torch.as_tensor(payload[key], dtype=torch.float32)
    if matrix.shape != (steps, width):
        raise ValueError(f"{key} must be [{steps}, {width}], got {tuple(matrix.shape)}.")
    return matrix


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
