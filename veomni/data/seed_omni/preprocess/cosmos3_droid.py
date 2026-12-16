"""Cosmos3-DROID windows from a decomposed LeRobot v3 episode.

The stored row is the full episode. ``wam`` reads ``success/`` only and emits
every 32-step window, with the joint state at the window's first frame prepended.
``forward_dynamics`` and ``inverse_dynamics`` read both splits and emit every
16-step window. ``DROID_mini`` is only the local directory name; this reader
uses the Cosmos3-DROID 640x360 column layout, so a complete download of the
same schema is read by the same code. A relative mp4 path is joined to
``data.train_path``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from ....utils import logging
from ...dataset import DATASET_REGISTRY, MappingDataset, build_mapping_dataset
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
    resolve_action_mode,
)
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


logger = logging.get_logger(__name__)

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
_JOINT_ACTION = "action.joint_position"
_GRIPPER_ACTION = "action.gripper_position"
_JOINT_STATE = "observation.state.joint_positions"
_GRIPPER_STATE = "observation.state.gripper_position"
_CARTESIAN_STATE = "observation.state.cartesian_position"

# Right-multiply that takes panda_link8 into the OpenCV camera frame.
_TO_OPENCV = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

COSMOS3_DROID_SOURCE = "cosmos3_droid"


class _DroidWindows:
    """One dataset index per ``(episode row, window start)``."""

    def __init__(self, data: Any, windows: list[tuple[int, int]]):
        self._data = data
        self._windows = windows

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row, start = self._windows[index]
        sample = dict(self._data[row])
        sample["window_start"] = start
        return sample


def index_droid_windows(dataset: Any, mode: str | None) -> _DroidWindows:
    """Expand each episode into every stride-1 window the mode can train.

    ``wam`` keeps ``success`` episodes and a 32-step chunk. The dynamics modes
    keep both splits and a 16-step chunk. An episode shorter than one chunk
    contributes nothing.
    """
    chunk, success_only = _window_spec(mode)
    windows: list[tuple[int, int]] = []
    for row in range(len(dataset)):
        payload = _payload(dataset[row]["conversations"])
        if success_only and str(payload["split"]) != _SUCCESS_SPLIT:
            continue
        count = _episode_frames(payload) - chunk
        if count <= 0:
            continue
        windows.extend((row, start) for start in range(count))
    if not windows:
        raise ValueError(f"DROID mode {mode!r} produced no windows of {chunk} steps.")
    return _DroidWindows(dataset, windows)


@DATASET_REGISTRY.register(COSMOS3_DROID_SOURCE)
def build_cosmos3_droid_dataset(
    train_path: str,
    transform: Callable | None = None,
    namespace: Literal["train", "test"] = "train",
    seed: int = 42,
    source_name: str | None = None,
    mm_configs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> MappingDataset:
    """Index raw episodes before the sampler shuffles or shards the windows."""
    if source_name not in (None, COSMOS3_DROID_SOURCE):
        raise ValueError(f"Expected source_name={COSMOS3_DROID_SOURCE!r}, got {source_name!r}.")
    config = mm_configs or {}
    mode = configured_action_mode(COSMOS3_DROID_SOURCE, config.get("mode"), config.get("modes")) or DEFAULT_ACTION_MODE
    episodes = build_mapping_dataset(train_path, namespace=namespace, seed=seed)
    windows = index_droid_windows(episodes, mode)
    logger.info_rank0(f"DROID windows: {len(windows)} from mode {mode!r}")
    if transform is not None:
        # Bind the indexed mode even if the supplied transform already has a modes override.
        transform = partial(transform, source_name=COSMOS3_DROID_SOURCE, train_path=train_path, mode=mode, modes=None)
    return MappingDataset(windows, transform=transform, seed=seed)


@SEED_OMNI_PREPROCESSOR_REGISTRY.register(COSMOS3_DROID_SOURCE)
def cosmos3_droid_preprocess(
    conversations: Any,
    example: Mapping[str, Any],
    train_path: str = "",
    window_start: int | None = None,
    mode: str | None = DEFAULT_ACTION_MODE,
    modes: Mapping[str, Any] | None = None,
    action_mode_seed: int = 0,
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
    del kwargs
    payload = _payload(conversations)
    start = _resolve_window_start(example, window_start)
    resolved = resolve_action_mode(
        configured_action_mode(COSMOS3_DROID_SOURCE, mode, modes),
        seed=int(action_mode_seed),
        identity=(str(payload["split"]), str(payload["episode_index"]), str(start)),
    )
    if resolved == WAM_ACTION_MODE and str(payload["split"]) != _SUCCESS_SPLIT:
        raise ValueError(f"DROID policy reads success/ only, got split {payload['split']!r}.")
    chunk = _chunk_for(resolved)
    if resolved == FORWARD_DYNAMICS_ACTION_MODE:
        action, raw_dim = _ee_action(payload, start, chunk)
    else:
        action, raw_dim = _joint_action(payload, start, chunk, include_state=resolved == WAM_ACTION_MODE)
    action_meta = {
        DOMAIN_ID_KEY: _DROID_DOMAIN_ID,
        RAW_ACTION_DIM_KEY: raw_dim,
        ACTION_FPS_KEY: float(payload["fps"]),
        ACTION_MODE_KEY: resolved,
    }
    views = _video_refs(payload, train_path, start, chunk + 1)
    turns: list = [["user", ("text", _caption(payload["task"]))]]
    refs = []
    for ref, meta in views:
        turns.append(["user", ("video", None, meta)])
        refs.append(ref)
    turns.append(["user", ("action", action, action_meta)])
    return turns, {"video": refs}


def _window_spec(mode: str | None) -> tuple[int, bool]:
    """``(chunk, success_only)`` for a concrete DROID mode."""
    chosen = DEFAULT_ACTION_MODE if mode is None or str(mode).strip() == "" else str(mode).strip()
    if chosen == WAM_ACTION_MODE:
        return _POLICY_CHUNK, True
    if chosen in (FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE):
        return _DYNAMICS_CHUNK, False
    raise ValueError(
        "DROID windows need mode "
        f"{WAM_ACTION_MODE!r}, {FORWARD_DYNAMICS_ACTION_MODE!r}, or {INVERSE_DYNAMICS_ACTION_MODE!r}, "
        f"got {mode!r}."
    )


def _chunk_for(mode: str) -> int:
    chunk, _ = _window_spec(mode)
    return chunk


def _joint_action(
    payload: Mapping[str, Any], start: int, chunk: int, *, include_state: bool
) -> tuple[torch.Tensor, int]:
    joints = _matrix(payload["action"], _JOINT_ACTION, 7)
    gripper = _matrix(payload["action"], _GRIPPER_ACTION, 1)
    _require_span(joints, start, chunk, _JOINT_ACTION)
    window = torch.cat([joints[start : start + chunk], 1.0 - gripper[start : start + chunk]], dim=-1)
    if include_state:
        state_joints = _matrix(payload["state"], _JOINT_STATE, 7)
        state_gripper = _matrix(payload["state"], _GRIPPER_STATE, 1)
        _require_span(state_joints, start, 1, _JOINT_STATE)
        _require_span(state_gripper, start, 1, _GRIPPER_STATE)
        initial = torch.cat([state_joints[start : start + 1], 1.0 - state_gripper[start : start + 1]], dim=-1)
        window = torch.cat([initial, window], dim=0)
    return _pad(window), _JOINT_RAW_DIM


def _ee_action(payload: Mapping[str, Any], start: int, chunk: int) -> tuple[torch.Tensor, int]:
    """Relative poses. Frame ``i`` is ``T_i^{-1} T_{i+1}`` after the OpenCV correction."""
    cartesian = _matrix(payload["state"], _CARTESIAN_STATE, 6)
    gripper = _matrix(payload["action"], _GRIPPER_ACTION, 1)
    _require_span(cartesian, start, chunk + 1, _CARTESIAN_STATE)
    _require_span(gripper, start, chunk, _GRIPPER_ACTION)
    window = cartesian[start : start + chunk + 1].detach().cpu().numpy()
    rotation = Rotation.from_euler("xyz", window[:, 3:6]).as_matrix().astype(np.float32) @ _TO_OPENCV
    translation = window[:, 0:3].astype(np.float32)
    deltas = np.empty((chunk, 9), dtype=np.float32)
    for index in range(chunk):
        base = rotation[index]
        deltas[index, 0:3] = base.T @ (translation[index + 1] - translation[index])
        relative = base.T @ rotation[index + 1]
        deltas[index, 3:9] = relative[:, :2].T.reshape(6)
    grip = 1.0 - gripper[start : start + chunk].detach().cpu().numpy()
    action = torch.from_numpy(np.concatenate([deltas, grip.astype(np.float32)], axis=-1))
    return _pad(action), _EE_RAW_DIM


def _video_refs(
    payload: Mapping[str, Any], train_path: str, start: int, frames: int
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


def _matrix(group: Any, key: str, width: int) -> torch.Tensor:
    if not isinstance(group, Mapping) or key not in group:
        raise KeyError(f"DROID episode is missing {key}.")
    matrix = torch.as_tensor(group[key], dtype=torch.float32)
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(-1)
    if matrix.ndim != 2 or int(matrix.shape[-1]) != width:
        raise ValueError(f"{key} must be [frames, {width}], got {tuple(matrix.shape)}.")
    return matrix


def _episode_frames(payload: Mapping[str, Any]) -> int:
    action = payload["action"]
    if not isinstance(action, Mapping) or _JOINT_ACTION not in action:
        raise KeyError(f"DROID episode is missing {_JOINT_ACTION}.")
    rows = action[_JOINT_ACTION]
    if not isinstance(rows, list):
        raise ValueError(f"{_JOINT_ACTION} must be a list of frames, got {type(rows).__name__}.")
    return len(rows)


def _require_span(matrix: torch.Tensor, start: int, count: int, key: str) -> None:
    if start + count > int(matrix.shape[0]):
        raise ValueError(f"{key} needs {start + count} frames, the episode has {int(matrix.shape[0])}.")


def _resolve_window_start(example: Mapping[str, Any], window_start: int | None) -> int:
    start = example.get("window_start", window_start)
    if start is None:
        if "conversations" in example:
            raise ValueError("DROID episode rows need data.datasets_type=cosmos3_droid to index every window.")
        return 0
    start = int(start)
    if start < 0:
        raise ValueError(f"DROID window_start must be >= 0, got {start}.")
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
