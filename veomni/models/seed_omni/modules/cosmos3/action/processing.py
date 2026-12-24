"""Build Cosmos3 action rows before the worker computes the packed sequence length."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ....utils.conversation import _OMNI_TOKEN_LEN, ConversationItem, iter_desired_items
from ...module_processing_base import ModulePreprocessorBase
from .configuration import (
    ACTION_FPS_KEY,
    ACTION_MODE_KEY,
    DOMAIN_ID_KEY,
    FORWARD_DYNAMICS_ACTION_MODE,
    INVERSE_DYNAMICS_ACTION_MODE,
    RAW_ACTION_DIM_KEY,
    WAM_ACTION_MODE,
    Cosmos3ActionConfig,
)


_DROID_DOMAIN_ID = 8
_TO_OPENCV = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)


def _matrix(raw: dict[str, Any], key: str, rows: int, width: int) -> torch.Tensor:
    value = raw.get(key)
    if not torch.is_tensor(value) or value.shape != (rows, width):
        raise ValueError(f"DROID {key} must be a [{rows}, {width}] tensor.")
    return value


def _pose_deltas(poses: torch.Tensor) -> torch.Tensor:
    """Compute T_i^{-1} T_{i+1} after rotating the panda_link8 axes into the OpenCV frame."""
    from scipy.spatial.transform import Rotation

    window = poses.numpy()
    rotation = Rotation.from_euler("xyz", window[:, 3:]).as_matrix().astype(np.float32) @ _TO_OPENCV
    deltas = np.empty((len(window) - 1, 9), dtype=np.float32)
    for i in range(len(deltas)):
        base = rotation[i].T
        deltas[i, :3] = base @ (window[i + 1, :3] - window[i, :3])
        deltas[i, 3:] = (base @ rotation[i + 1])[:, :2].T.reshape(6)
    return torch.from_numpy(deltas)


class Cosmos3ActionPreprocessor(ModulePreprocessorBase):
    def __init__(self, config: Cosmos3ActionConfig) -> None:
        self.action_dim = config.action_dim

    @classmethod
    def from_pretrained(
        cls, module_path: str, *, config_overrides: dict[str, Any] | None = None, **kwargs: Any
    ) -> Cosmos3ActionPreprocessor:
        return cls(Cosmos3ActionConfig.from_pretrained(module_path, model_config=config_overrides), **kwargs)

    def preprocess_conversations(
        self, conversation_list: list[list[ConversationItem]], inference: bool = False, **kwargs: Any
    ) -> None:
        for item in iter_desired_items(conversation_list, types=["action"]):
            # Inference may supply a ready-to-use tensor instead of a raw DROID window.
            if "droid" in item.meta:
                self._prepare_droid(item, item.meta["droid"])
                del item.meta["droid"]
            # Even a clean history or initial state occupies one MoT token per row.
            item.meta[_OMNI_TOKEN_LEN] = item.value.shape[0]

    def _prepare_droid(self, item: ConversationItem, raw: dict[str, Any]) -> None:
        mode = (raw.get("modes") or {}).get("cosmos3_droid", raw.get("mode")) or WAM_ACTION_MODE
        if mode not in (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE):
            raise ValueError(f"Expected a concrete DROID action mode, got {mode!r}.")
        policy = mode == WAM_ACTION_MODE
        steps = 32 if policy else 16
        if item.value.shape != (steps, 7):
            directory = "wam" if policy else "dynamics"
            raise ValueError(
                f"{mode} needs [{steps}, 7] joint commands. Point data.train_path at the {directory}/ shards."
            )
        if policy and raw["split"] != "success":
            raise ValueError(f"DROID policy reads success/ only, got split {raw['split']!r}.")

        # DROID stores the gripper closed-high, whereas Cosmos3 expects open-high.
        gripper = 1.0 - _matrix(raw, "gripper_action", steps, 1)
        if mode == FORWARD_DYNAMICS_ACTION_MODE:
            commands = _pose_deltas(_matrix(raw, "cartesian_state", steps + 1, 6))
        else:
            commands = item.value
        action = torch.cat([commands, gripper], dim=-1)
        if policy:
            state = torch.cat([_matrix(raw, "joint_state", 1, 7), 1.0 - _matrix(raw, "gripper_state", 1, 1)], dim=-1)
            action = torch.cat([state, action], dim=0)
        width = action.shape[1]
        if width > self.action_dim:
            raise ValueError(f"DROID {mode} needs {width} columns, got action_dim={self.action_dim}.")
        item.value = F.pad(action, (0, self.action_dim - width))
        item.meta.update(
            {
                DOMAIN_ID_KEY: _DROID_DOMAIN_ID,
                RAW_ACTION_DIM_KEY: width,
                ACTION_FPS_KEY: raw["fps"],
                ACTION_MODE_KEY: mode,
            }
        )
