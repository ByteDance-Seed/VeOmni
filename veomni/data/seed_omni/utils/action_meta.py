"""Sample facts an action dataset writes on the action item.

These strings are the dataset's, not a model's. ``value`` is replaced as the
sample moves through a graph, so domain, width, rate and task mode travel on
``meta``. A model that computes its own latent or row layout keeps those keys
in its own package.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


DOMAIN_ID_KEY = "domain_id"
RAW_ACTION_DIM_KEY = "raw_action_dim"
ACTION_FPS_KEY = "action_fps"
ACTION_MODE_KEY = "action_mode"
# Video items paired with a fixed action window must keep these source frames.
ACTION_WINDOW_FRAMES_KEY = "_action_window_frames"

# Pipeline-owned, like ``_img_tag``. Present only while camera clips are still
# separate. The Cosmos3 VAE preprocessor that concatenates them removes them.
# ``_stitch_row`` / ``_stitch_col`` place that one camera. ``_stitch_size`` is the
# absolute ``[height, width]``. ``_stitch_scale`` is a fraction of the camera at
# row 0, column 0. A clip carries one of those two, not both.
CAMERA_KEY = "_camera"
STITCH_ROW_KEY = "_stitch_row"
STITCH_COL_KEY = "_stitch_col"
STITCH_SIZE_KEY = "_stitch_size"
STITCH_SCALE_KEY = "_stitch_scale"

WAM_ACTION_MODE = "wam"
FORWARD_DYNAMICS_ACTION_MODE = "forward_dynamics"
INVERSE_DYNAMICS_ACTION_MODE = "inverse_dynamics"
ACTION_MODES = (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE)
JOINT_ACTION_MODE = "joint"
DEFAULT_ACTION_MODE = WAM_ACTION_MODE


def configured_action_mode(source: str, mode: str | None, modes: Mapping[str, Any] | None) -> str | None:
    """Pick ``mode`` for one source. A ``modes`` entry for that source wins."""
    if isinstance(modes, Mapping) and source in modes:
        return modes[source]
    return mode


def resolve_action_mode(mode: str | None, *, seed: int, identity: tuple[str, ...]) -> str:
    """Return the mode written on one sample.

    ``joint`` draws one of :data:`ACTION_MODES`. The draw is a digest of
    ``seed`` and ``identity``, so a worker restart and a resumed run pick the
    same mode. A concrete mode is returned unchanged. The string ``joint`` is
    never a sample fact.
    """
    chosen = DEFAULT_ACTION_MODE if mode is None or str(mode).strip() == "" else str(mode).strip()
    if chosen in ACTION_MODES:
        return chosen
    if chosen != JOINT_ACTION_MODE:
        allowed = ", ".join((*ACTION_MODES, JOINT_ACTION_MODE))
        raise ValueError(f"action mode must be one of {allowed}, got {mode!r}.")
    digest = hashlib.sha256(json.dumps([int(seed), *identity], ensure_ascii=False).encode("utf-8")).digest()
    draw = int.from_bytes(digest[:8], "big") / 2.0**64
    return ACTION_MODES[int(draw * len(ACTION_MODES))]
