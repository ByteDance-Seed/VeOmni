# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single source of truth for checkpoint paths.

Every writer and every reader derives its path from this module, so a save and
the load that follows it cannot disagree. That was the failure mode this
replaces: the checkpoint manager built its own ``save_dir`` while the
checkpointer appended ``global_step_{N}`` itself, and the SeedOmni V2 manager
built a third set on top, which is how its HF export ended up sharing a
directory with the DCP shards.

The ``module`` argument is what makes one writer serve both a single-model job
and a multi-module (SeedOmni V2) one. It is the empty string for a single model,
which collapses ``model/<module>/`` to ``model/``; nothing else differs between
the two cases.

On-disk contract: ``docs/usage/checkpoint.md``.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
from typing import Any, Sequence
from urllib.parse import urlsplit, urlunsplit

from ..utils.checkpoint_utils import _GLOBAL_STEP_PREFIX


def same_checkpoint_path(left, right) -> bool:
    """Compare logical URIs or existing local directories, including symlinks."""

    def normalize(path):
        raw = os.fspath(path)
        if not isinstance(raw, str):
            raise TypeError("Checkpoint paths must be strings")
        parsed = urlsplit(raw)
        if parsed.scheme and parsed.netloc:
            return urlunsplit(
                (parsed.scheme.lower(), parsed.netloc, posixpath.normpath(parsed.path), parsed.query, parsed.fragment)
            )
        # Resolve symlinks before collapsing `..`: abspath alone can map two
        # different existing checkpoints to the same textual path.
        return os.path.realpath(raw)

    left_normalized, right_normalized = normalize(left), normalize(right)
    if left_normalized == right_normalized:
        return True
    left_uri, right_uri = urlsplit(os.fspath(left)), urlsplit(os.fspath(right))
    if (left_uri.scheme and left_uri.netloc) or (right_uri.scheme and right_uri.netloc):
        return False
    if os.path.exists(left_normalized) and os.path.exists(right_normalized):
        return os.path.samefile(left_normalized, right_normalized)
    return False


# Resume tree. Everything needed to continue training, and nothing else.
MODEL_DIRNAME = "model"
WEIGHTS_DIRNAME = "ckpt"
OPTIMIZER_DIRNAME = "optimizer"
LOADER_DIRNAME = "loader"
EXTRA_STATE_DIRNAME = "extra_state"
RANK_FILE_FORMAT = "rank_{}.pt"

# Export tree. Inference artifacts; resume never reads these.
HF_EXPORT_DIRNAME = "hf_ckpt"
LORA_EXPORT_DIRNAME = "lora_ckpt"
# An HF export whose oversized row-sharded tables are still split by rank: the
# per-rank shards stay under ``sharded/`` and this marker lists the files they
# merge into. Loaders refuse the directory until ``scripts/merge_hf_export.py``
# has run.
HF_SHARDED_DIRNAME = "sharded"
HF_PENDING_MERGE_FILENAME = "pending_merge.json"

# Run-root sidecars. Written once at train start, beside ``checkpoints/``.
ASSETS_DIRNAME = "model_assets"

# Step-level completion marker.
MANIFEST_FILENAME = "checkpoint_manifest.json"
MANIFEST_FORMAT_VERSION = 1

# DCP's own marker, written last in each directory it owns. In this layout that
# is one per DCP directory, nested inside ``model/``; the step root never has
# one. Under an async save it is what separates "handed over" from "on disk".
DCP_MARKER_FILENAME = ".metadata"


def step_dir(save_path: str, global_step: int) -> str:
    """``<save_path>/global_step_{N}`` — the root of one step's checkpoint."""
    return os.path.join(save_path, f"{_GLOBAL_STEP_PREFIX}{global_step}")


def model_dir(step_root: str, module: str = "") -> str:
    """Root of one model's resume state: weights, optimizer and scheduler."""
    root = os.path.join(step_root, MODEL_DIRNAME)
    return os.path.join(root, module) if module else root


def weights_dir(step_root: str, module: str = "") -> str:
    """DCP directory holding the weights alone."""
    return os.path.join(model_dir(step_root, module), WEIGHTS_DIRNAME)


def optimizer_dir(step_root: str, module: str = "") -> str:
    """DCP directory holding the optimizer state alone.

    Separate from the weights so a checkpoint can be shipped, archived or
    converted without dragging along state that is roughly twice the size of the
    model and useless outside this run.
    """
    return os.path.join(model_dir(step_root, module), OPTIMIZER_DIRNAME)


def loader_path(step_root: str, rank: int) -> str:
    """Rank-local dataloader cursor. Not nested per module: one job, one cursor."""
    return os.path.join(step_root, LOADER_DIRNAME, RANK_FILE_FORMAT.format(rank))


def extra_state_path(step_root: str, rank: int) -> str:
    """Rank-local job state: step counter, RNG, meters."""
    return os.path.join(step_root, EXTRA_STATE_DIRNAME, RANK_FILE_FORMAT.format(rank))


def hf_export_dir(step_root: str, module: str = "") -> str:
    """Full-model safetensors export."""
    root = os.path.join(step_root, HF_EXPORT_DIRNAME)
    return os.path.join(root, module) if module else root


def lora_export_dir(step_root: str, module: str = "") -> str:
    """PEFT-format adapter export.

    Separate from :func:`hf_export_dir` rather than sharing it: the two are
    mutually exclusive today, but a LoRA merge writes both for the same step and
    a reader has to tell them apart by path.
    """
    root = os.path.join(step_root, LORA_EXPORT_DIRNAME)
    return os.path.join(root, module) if module else root


def assets_dir(assets_root: str, module: str = "") -> str:
    """Run-root sidecars: config, tokenizer, processor.

    ``assets_root`` is already ``<output_dir>/model_assets``. Empty ``module``
    is that directory; a named module nests one level, the same rule as
    :func:`hf_export_dir`. Two modules cannot share the root: each writes
    ``config.json`` via ``save_pretrained``.
    """
    return os.path.join(assets_root, module) if module else assets_root


def manifest_path(step_root: str) -> str:
    """Path of the step's completion marker, at the step root."""
    return os.path.join(step_root, MANIFEST_FILENAME)


def write_manifest(
    step_root: str,
    global_step: int,
    world_size: int,
    model_state: bool = True,
    *,
    trainer_generation: str | None = None,
) -> str:
    """Record that the step's trainer-level state is down. Rank 0 only, and last.

    This covers the per-rank cursor files and nothing else. The model state is
    covered by DCP's own ``.metadata``, one per directory it owns, and the two
    are deliberately separate: an async save is still streaming its shards long
    after the cursor files land, and making this file wait for them would mean
    nothing ever overlaps the write.

    The manifest does not list modules. Resume discovery finds them under
    ``model/``; see :func:`discover_modules`. ``model_state=False`` records a
    step that carries no model state at all (e.g. ``offline_embedding``, whose
    modules are all frozen): only the cursor files make it complete.
    """
    payload = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "global_step": global_step,
        "world_size": world_size,
        "model_state": model_state,
    }
    if trainer_generation is not None:
        trainer_generation_root(step_root, trainer_generation)
        payload["trainer_generation"] = trainer_generation
    path = manifest_path(step_root)
    os.makedirs(step_root, exist_ok=True)
    # Write-then-rename: a reader must never see a half-written marker, since the
    # whole point of the file is that its presence means "complete".
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)
    return path


def remove_manifest(step_root: str) -> None:
    """Delete the manifest, so that a step being rewritten cannot look complete.

    A step is written twice when a run is restarted and trains up to the same
    step again. Between the first byte of the rewrite and its last, what is on
    disk is neither the old checkpoint nor the new one, and the manifest the
    first attempt left behind would still say the step's trainer state is down
    -- ``load_path: auto`` would then pick a step whose cursor files are half
    overwritten.

    Only the manifest, and only ``GlobalStateCallback`` calls it -- the same code
    that writes it. The ``.metadata`` files are DCP's, and
    ``DistributedCheckpointer`` drops those when it rewrites a module.
    """
    path = manifest_path(step_root)
    if os.path.exists(path):
        os.remove(path)


def read_manifest(step_root: str) -> dict[str, Any] | None:
    """Manifest contents, or ``None`` when the step has none."""
    path = manifest_path(step_root)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def trainer_generation_root(step_root: str, generation: str) -> str:
    if not isinstance(generation, str) or re.fullmatch(r"[0-9a-f]{32}", generation) is None:
        raise ValueError("Invalid trainer checkpoint generation")
    return os.path.join(step_root, "trainer_generations", generation)


def trainer_state_root(step_root: str) -> str:
    """Find the committed pair of loader and extra-state sidecars."""
    manifest = read_manifest(step_root)
    if manifest is None or "trainer_generation" not in manifest:
        return step_root
    return trainer_generation_root(step_root, manifest["trainer_generation"])


def discover_modules(step_root: str) -> list[str]:
    """Module names present under ``model/``, from the filesystem.

    The empty string is a single-model job: weights live at ``model/ckpt/``.
    Named children are a multi-module job: each has its own ``model/<name>/ckpt/``.
    The trainer half does not list these; resume discovery reads the tree.
    """
    root = os.path.join(step_root, MODEL_DIRNAME)
    if os.path.isdir(os.path.join(root, WEIGHTS_DIRNAME)):
        return [""]
    if not os.path.isdir(root):
        return [""]
    names = [entry for entry in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, entry, WEIGHTS_DIRNAME))]
    return names or [""]


def dcp_markers(step_root: str, modules: Sequence[str]) -> list[str]:
    """Every ``.metadata`` a complete step carries, module by module.

    The weights directory always has one. The optimizer directory is checked
    only when it exists: a step saved with no optimizer -- the export at train
    end drops it -- is complete without one, and demanding a marker there would
    make such a step permanently unresumable.
    """
    paths: list[str] = []
    for module in modules or [""]:
        paths.append(os.path.join(weights_dir(step_root, module), DCP_MARKER_FILENAME))
        optimizer = optimizer_dir(step_root, module)
        if os.path.isdir(optimizer):
            paths.append(os.path.join(optimizer, DCP_MARKER_FILENAME))
    return paths


def checkpoint_is_complete(step_root: str) -> bool:
    """Whether every part of this step reached disk.

    Two halves, neither implying the other. The manifest says the trainer-level
    state is down. Each module under ``model/`` then has to carry DCP's markers.
    A manifest alone would accept a step whose shards are still streaming, and
    markers alone would accept one that has no cursor to resume from.

    Modules are whatever ``model/`` contains, not a field on the manifest: the
    job cursor does not know the model graph. A manifest written with
    ``model_state=False`` has no model half to wait for. One without the field
    predates it and carries model state.

    Local filesystem calls: the writers are POSIX-only, so a step in this layout
    cannot be anywhere this cannot read.
    """
    manifest = read_manifest(step_root)
    if manifest is None:
        return False
    if not manifest.get("model_state", True):
        return True
    return all(os.path.exists(path) for path in dcp_markers(step_root, discover_modules(step_root)))


__all__ = [
    "ASSETS_DIRNAME",
    "DCP_MARKER_FILENAME",
    "EXTRA_STATE_DIRNAME",
    "HF_EXPORT_DIRNAME",
    "LORA_EXPORT_DIRNAME",
    "LOADER_DIRNAME",
    "MANIFEST_FILENAME",
    "MANIFEST_FORMAT_VERSION",
    "MODEL_DIRNAME",
    "OPTIMIZER_DIRNAME",
    "RANK_FILE_FORMAT",
    "WEIGHTS_DIRNAME",
    "assets_dir",
    "checkpoint_is_complete",
    "dcp_markers",
    "discover_modules",
    "extra_state_path",
    "hf_export_dir",
    "loader_path",
    "lora_export_dir",
    "manifest_path",
    "model_dir",
    "optimizer_dir",
    "read_manifest",
    "remove_manifest",
    "step_dir",
    "weights_dir",
    "write_manifest",
]
