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

"""MoE Router Replay hook.

Provides a registration + helper API that downstream RL training frameworks
(e.g. verl) use to deterministically **record** or **replay** MoE routing
decisions across the log-prob forward and policy-update forward/backward
passes of a single training step. This makes gradients computed across the
two passes consistent with each other (the so-called R2 / R3 routing replay;
see the verl docs for the motivation).

Typical usage, from the RL framework side::

    from veomni.utils.moe_router_replay import set_active_replay
    set_active_replay(my_manager)     # switch router hooks ON
    ...                                # run forward / backward
    set_active_replay(None)            # switch OFF, restoring vanilla behavior

Hook scope
----------
Each supported MoE family's patched ``SparseMoeBlock.forward`` calls
:func:`maybe_replay_indices` immediately after the native router produces
its top-k. The hook is **indices-only**: the manager either stores them
(RECORD), substitutes previously-recorded target indices (REPLAY), or
returns the input unchanged (no manager active). All model-specific
post-topk weight math — ``softmax`` recompute if the native router does
not surface its scoring matrix, ``gather``, ``renorm``, ``scaling``,
dtype cast, etc. — lives in the per-family ``SparseMoeBlock.forward``
patch, not here. That keeps the cross-framework controller
model-agnostic: adding a new MoE family (DeepSeek-V3, GLM-MoE-DSA,
Seed-OSS, ...) touches only the new family's gen_config, never this
module or the downstream manager implementation.

API contract
------------
``maybe_replay_indices(module, routing_scores, top_indices) -> indices``
is the only interaction point. Semantics:

* ``module`` is the router ``nn.Module`` instance (stable ``id()`` keys
  per-layer state in the manager).
* ``routing_scores`` is the post-activation scoring matrix on which
  ``torch.topk`` was drawn, shape ``[num_tokens, num_experts]``. It is
  passed through so managers can do shape/device sanity checks, but
  managers MUST NOT use it to derive replay weights — weight math is
  the caller's responsibility.
* ``top_indices`` is the router's native top-k choice, shape
  ``[num_tokens, top_k]``, dtype int.
* Return value: a ``[num_tokens, top_k]`` int tensor of indices the
  caller should use downstream. In RECORD mode and when no manager is
  active, this equals ``top_indices``; in REPLAY mode it is the target
  recorded on a previous forward (or falls back to ``top_indices`` if
  the manager has no target yet, e.g. during a shape-probe pass).

Numerical guarantee (per-family, enforced by the patched forward)
-----------------------------------------------------------------
When a manager is active, the caller recomputes the expert weights from
the returned indices using the **exact** arithmetic the native router
would apply — same activation, same ``gather``, same ``renorm``, same
cast — so the REPLAY forward is bit-identical to what the native forward
would have produced had ``torch.topk`` picked the target indices. The
RECORD path additionally re-derives the weights from the (unchanged)
native indices, paying one extra ``gather + renorm + cast`` per MoE
layer; the result is bit-equal to the native ``routing_weights`` the
gate returned. On the default training path (no manager installed) the
guarded block is skipped and forward is bit-identical to upstream.

A new family must verify this guarantee when wiring its patch:

1. Read the native ``TopKRouter.forward`` end-to-end.
2. Identify the scoring matrix fed to ``topk`` (post-softmax /
   post-sigmoid / post-bias / whatever the router produces). Pass it as
   ``routing_scores``.
3. Replicate *every* post-topk operation (renorm, scaling factor, dtype
   cast, etc.) in the guarded block after ``maybe_replay_indices``
   returns.

Concurrency
-----------
The active-manager slot is a module-level singleton (mirroring the
``set_active_monitor`` pattern in :mod:`veomni.utils.moe_monitor`). It is
**not thread-safe** and assumes the caller's training loop is
single-threaded per process — which holds for verl's Ray-worker driven
forward/backward loop. Gradient-checkpointing recompute re-enters
``on_router_forward`` in the same thread with the same active-manager
state (RECORD or REPLAY stays set for the whole step), which is the
intended behavior. Do not install a new manager while a forward pass is
in flight.
"""

from __future__ import annotations

import enum
from typing import Any, Sequence

import torch
import torch.nn as nn


__all__ = [
    "MoERouterReplay",
    "RouterReplayAction",
    "SUPPORTED_MOE_MODEL_TYPES",
    "get_active_replay",
    "maybe_replay_indices",
    "register_supported_moe_model_type",
    "set_active_replay",
    "validate_model_for_replay",
]


# Registry of HuggingFace `model_type` strings whose VeOmni MoE top-k
# selection has been wired to call `maybe_replay_indices` — the
# SparseMoeBlock/MoE forward for most families, or the router forward itself
# where upstream folded routing into it. Extend via `register_supported_moe_model_type`.
_SUPPORTED_MOE_MODEL_TYPES: set[str] = {
    "qwen3_moe",
    "qwen3_5_moe",
    "deepseek_v4",
    "deepseek_v41",
    "deepseek_v41_llm",
    "minimax_m3_vl",
    "qwen4_exp",
    "qwen4_moe",
}
SUPPORTED_MOE_MODEL_TYPES: frozenset[str] = frozenset(_SUPPORTED_MOE_MODEL_TYPES)


def register_supported_moe_model_type(model_type: str) -> None:
    """Register an additional ``model_type`` that calls :func:`maybe_replay_indices`."""
    global SUPPORTED_MOE_MODEL_TYPES
    _SUPPORTED_MOE_MODEL_TYPES.add(model_type)
    SUPPORTED_MOE_MODEL_TYPES = frozenset(_SUPPORTED_MOE_MODEL_TYPES)


class RouterReplayAction(str, enum.Enum):
    """Execution mode for :class:`MoERouterReplay`."""

    DISABLED = "disabled"
    RECORD = "record"
    REPLAY = "replay"


class MoERouterReplay:
    """Built-in MoE router replay manager supporting R2/R3, AC recompute,
    ``-1`` sentinel fallback, and per-layer ``expert_mismatch`` monitoring.

    Activation-checkpointing recompute safety: each router module ``id(module)``
    is mapped to its deterministic layer slot on first encounter inside a
    micro-batch. When gradient checkpointing re-runs the same module during
    backward, it resolves the same slot instead of advancing the layer cursor
    or appending duplicate records.
    """

    def __init__(self, *, monitor_mismatch: bool = False) -> None:
        self.action: RouterReplayAction = RouterReplayAction.DISABLED
        self.monitor_mismatch: bool = monitor_mismatch
        self._targets: list[torch.Tensor] = []
        self._recorded: list[torch.Tensor] = []
        self._module_to_slot: dict[int, int] = {}
        self._mismatch_counts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._num_fired: int = 0
        self._prev_manager: Any | None = None

    @property
    def num_targets(self) -> int:
        return len(self._targets)

    @property
    def num_fired(self) -> int:
        return self._num_fired

    def install(self, model: nn.Module | None = None, *, validate: bool = True) -> MoERouterReplay:
        """Validate ``model`` (optional) and activate this manager as the global hook."""
        if model is not None and validate:
            validate_model_for_replay(model)
        self._prev_manager = get_active_replay()
        set_active_replay(self)
        return self

    def uninstall(self) -> None:
        """Restore the previously installed router-replay manager (or ``None``)."""
        self.clear()
        if get_active_replay() is self:
            set_active_replay(self._prev_manager)
        self._prev_manager = None

    def begin_record(self) -> None:
        self.action = RouterReplayAction.RECORD
        self.begin_microbatch()

    def begin_replay(self, *, monitor_mismatch: bool | None = None) -> None:
        self.action = RouterReplayAction.REPLAY
        if monitor_mismatch is not None:
            self.monitor_mismatch = monitor_mismatch
        self.begin_microbatch()

    def begin_microbatch(self, targets: Sequence[torch.Tensor] | None = None) -> None:
        """Reset per-micro-batch cursors and optionally load per-layer REPLAY targets.

        Each target tensor has shape ``[num_tokens, top_k]`` (int). Negative
        entries (e.g. ``-1`` sentinels from rollout padding) are handled safely
        by keeping the router's native index at those positions.
        """
        self._recorded = []
        self._module_to_slot = {}
        self._mismatch_counts = {}
        self._num_fired = 0
        self._targets = list(targets) if targets is not None else []

    def clear(self) -> None:
        """Disable replay and release all pinned tensors."""
        self.action = RouterReplayAction.DISABLED
        self._targets = []
        self._recorded = []
        self._module_to_slot = {}
        self._mismatch_counts = {}
        self._num_fired = 0

    def on_router_forward(
        self,
        module: nn.Module,
        routing_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        del routing_scores
        if self.action is RouterReplayAction.DISABLED:
            return top_indices

        mod_id = id(module)
        is_recompute = mod_id in self._module_to_slot

        if self.action is RouterReplayAction.RECORD:
            if not is_recompute:
                slot = len(self._recorded)
                self._module_to_slot[mod_id] = slot
                self._recorded.append(top_indices.detach().to(torch.int16))
                self._num_fired += 1
            return top_indices

        # REPLAY mode
        if is_recompute:
            slot = self._module_to_slot[mod_id]
        else:
            slot = self._num_fired
            self._module_to_slot[mod_id] = slot
            self._num_fired += 1

        if slot >= len(self._targets):
            if not self._targets:
                # Shape-probe pass with no targets installed yet: fall back cleanly.
                return top_indices
            raise RuntimeError(
                f"MoERouterReplay REPLAY: router slot {slot} exceeds provided targets count ({len(self._targets)})."
            )

        target = self._targets[slot]
        if target.device != top_indices.device or target.dtype != top_indices.dtype:
            target = target.to(device=top_indices.device, dtype=top_indices.dtype)

        if target.shape != top_indices.shape:
            raise RuntimeError(
                f"MoERouterReplay REPLAY: target shape {tuple(target.shape)} != "
                f"router top_indices shape {tuple(top_indices.shape)} at layer slot {slot}."
            )

        # Handle -1 (or any negative) sentinel slots by keeping native indices.
        valid_mask = target >= 0
        replayed = torch.where(valid_mask, target, top_indices)

        if self.monitor_mismatch and not is_recompute:
            with torch.no_grad():
                valid_tokens = valid_mask.all(dim=-1)
                native_sorted = torch.sort(top_indices, dim=-1).values
                target_sorted = torch.sort(replayed, dim=-1).values
                mismatched = (native_sorted != target_sorted).any(dim=-1) & valid_tokens
                self._mismatch_counts[slot] = (mismatched.sum(), valid_tokens.sum())

        return replayed

    def take_recorded(self) -> torch.Tensor:
        """Stack recorded per-layer indices into ``[num_tokens, num_layers, top_k]`` (int16)."""
        if not self._recorded:
            raise RuntimeError("MoERouterReplay.take_recorded() called before any router fired.")
        stacked = torch.stack(self._recorded, dim=1)
        self._recorded = []
        return stacked

    def take_expert_mismatch(self) -> dict[str, float]:
        """Return per-layer and mean mismatch rates collected during REPLAY."""
        if not self._mismatch_counts:
            return {"expert_mismatch_mean": 0.0}
        metrics: dict[str, float] = {}
        values: list[float] = []
        for slot, (mm_count, valid_count) in sorted(self._mismatch_counts.items()):
            valid_n = int(valid_count.item())
            rate = float(mm_count.item()) / valid_n if valid_n > 0 else 0.0
            metrics[f"expert_mismatch_layer_{slot}"] = rate
            values.append(rate)
        metrics["expert_mismatch_mean"] = float(sum(values) / len(values))
        return metrics


_active_manager: Any | None = None


def get_active_replay() -> Any | None:
    """Return the currently active router-replay manager, or None if inactive."""
    return _active_manager


def set_active_replay(manager: Any | None) -> None:
    """Install (or clear) a router-replay manager.

    Passing ``None`` disables replay and reverts every router to its native
    top-k selection on the next forward.
    """
    global _active_manager
    _active_manager = manager


def maybe_replay_indices(
    module: nn.Module,
    routing_scores: torch.Tensor,
    top_indices: torch.Tensor,
) -> torch.Tensor:
    """Forward-time hook called by MoE ``SparseMoeBlock`` implementations.

    When no manager is active this returns ``top_indices`` unchanged.
    Otherwise it hands control to the manager, which either stores
    ``top_indices`` (RECORD mode) and returns them, or substitutes a
    previously recorded target tensor (REPLAY mode).

    The manager is duck-typed; it MUST implement::

        on_router_forward(module, routing_scores, top_indices) -> indices

    The caller is responsible for computing replay weights from the
    returned indices using the model-specific post-topk math — see the
    module docstring for the full contract.
    """
    manager = _active_manager
    if manager is None:
        return top_indices
    return manager.on_router_forward(module, routing_scores, top_indices)


def validate_model_for_replay(model: nn.Module) -> None:
    """Raise if ``model`` is not wired for router replay.

    Router replay relies on the model's MoE ``SparseMoeBlock.forward`` (or
    equivalent) calling :func:`maybe_replay_indices`. If a caller enables
    replay on a model whose family has not yet been patched, no router
    ever fires the hook and downstream controller state stays empty —
    later surfacing as a confusing ``"collect called before any router
    fired"`` error far from the root cause.

    This function fails fast at controller install time with a message
    pointing the user at the concrete fix: extend
    :data:`SUPPORTED_MOE_MODEL_TYPES` and patch whichever method produces the
    top-k expert indices for that family.

    Args:
        model: The top-level model (usually the HF ``*ForCausalLM``) whose
            ``config.model_type`` identifies the family. If ``model`` is a
            distributed-training wrapper (DDP/FSDP1-style) that hides the
            real model under ``.module``, that fallback is checked too.

    Raises:
        RuntimeError: If ``model.config.model_type`` is missing, or is not
            in :data:`SUPPORTED_MOE_MODEL_TYPES`.
    """
    # Look on the wrapper first, then peel one ``.module`` layer if needed —
    # covers `DistributedDataParallel`, `PeftModel`, and similar wrappers.
    # FSDP2 wraps in-place so the first lookup already succeeds for it.
    config = getattr(model, "config", None)
    if config is None and hasattr(model, "module"):
        config = getattr(model.module, "config", None)
    model_type = getattr(config, "model_type", None) if config is not None else None
    if model_type is None:
        raise RuntimeError(
            "router replay: cannot determine model.config.model_type. "
            "Router replay requires a model with a recognized HuggingFace config."
        )
    if model_type not in SUPPORTED_MOE_MODEL_TYPES:
        supported = sorted(SUPPORTED_MOE_MODEL_TYPES)
        raise RuntimeError(
            f"router replay is not wired for model_type={model_type!r}. "
            f"Supported model types: {supported}. "
            "To add support, patch whichever method produces the top-k expert "
            "indices for that family — the SparseMoeBlock/MoE forward, or the "
            "router forward itself (transformers 5.16 folded DeepSeek-V3's "
            "`route_tokens_to_experts` into `DeepseekV3TopkRouter.forward`) — to call "
            "`veomni.utils.moe_router_replay.maybe_replay_indices`, then extend "
            "`SUPPORTED_MOE_MODEL_TYPES` in this file."
        )
