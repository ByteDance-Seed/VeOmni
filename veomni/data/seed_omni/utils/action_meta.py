"""Sample facts an action dataset writes on the action item.

These strings are the dataset's, not a model's. ``value`` is replaced as the
sample moves through a graph, so domain, width, rate and task mode travel on
``meta``. A model that computes its own latent or row layout keeps those keys
in its own package.
"""

from __future__ import annotations

import hashlib
import json


DOMAIN_ID_KEY = "domain_id"
RAW_ACTION_DIM_KEY = "raw_action_dim"
ACTION_FPS_KEY = "action_fps"
ACTION_MODE_KEY = "action_mode"

# Pipeline-owned, like ``_img_tag``. Present only while two camera clips are
# still separate. The transform that concatenates them removes it.
CAMERA_KEY = "_camera"

WAM_ACTION_MODE = "wam"
FORWARD_DYNAMICS_ACTION_MODE = "forward_dynamics"
INVERSE_DYNAMICS_ACTION_MODE = "inverse_dynamics"
ACTION_MODES = (WAM_ACTION_MODE, FORWARD_DYNAMICS_ACTION_MODE, INVERSE_DYNAMICS_ACTION_MODE)
JOINT_ACTION_MODE = "joint"
DEFAULT_ACTION_MODE = WAM_ACTION_MODE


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
