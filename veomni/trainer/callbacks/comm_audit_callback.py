# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Opt-in, half-open training-step window for collective route diagnostics."""

import json
import os
from pathlib import Path

import torch.distributed as dist

from ...utils.comm_audit import CommAuditor
from .base import Callback, TrainerState


def _window(train):
    cfg = getattr(train, "comm_audit", None)
    if isinstance(cfg, dict):
        enabled, start, end = cfg.get("enable", False), cfg.get("start_step", 2), cfg.get("end_step", 5)
    else:
        enabled = getattr(cfg, "enable", False)
        start, end = getattr(cfg, "start_step", 2), getattr(cfg, "end_step", 5)
    if not enabled:
        env = os.getenv("VEOMNI_COMM_AUDIT_STEPS")
        if not env:
            return None
        start, end = map(int, env.split(","))
    if not 0 <= start < end:
        raise ValueError("Comm audit requires 0 <= start_step < end_step")
    return start, end


class CommAuditCallback(Callback):
    """Gather one summary after removing all diagnostic hooks, including on early train end."""

    def __init__(self, trainer):
        super().__init__(trainer)
        self.window = _window(trainer.args.train)
        self.auditor = None
        self.steps = 0
        self._pending_metrics = None
        self._last_completed_step: int | None = None

    def on_step_begin(self, state: TrainerState, **kwargs):
        if self.window is None:
            return
        start, end = self.window
        if start <= state.global_step < end:
            if self.auditor is None:
                self.auditor = CommAuditor()
            self.auditor.install()
            self.steps += 1
        elif state.global_step >= end:
            self._finish(state)

    def _finish(self, state):
        if self.auditor is None:
            return
        audit, self.auditor = self.auditor, None
        try:
            local = audit.summary()
        finally:
            audit.uninstall()

        if dist.is_initialized():
            ranks = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
            dist.gather_object(local, object_gather_list=ranks, dst=0)
            if ranks is None:
                return
        else:
            ranks = [local]

        # Normalize by observed rank-steps, not the configured duration: the
        # window can be shortened by a resumed run or by early termination.
        rank_steps = self.steps * len(ranks)
        metrics = {
            "comm_audit/calls_per_step": sum(r["calls"] for r in ranks) / rank_steps,
            "comm_audit/bytes_per_step_mb": sum(r["bytes"] for r in ranks) / rank_steps / 1e6,
            "comm_audit/small_lt4kb_calls_per_step": sum(r["small_lt4kb_calls"] for r in ranks) / rank_steps,
            "comm_audit/a2a_variable_max_over_mean": max(r["a2a_variable_max_over_mean"] for r in ranks),
        }
        summary = {
            "start_step": self.window[0],
            "end_step": self.window[1],
            "observed_steps": self.steps,
            "calls_match": len({r["calls"] for r in ranks}) == 1,
            "a2a_bytes_min": min(r["a2a_bytes"] for r in ranks),
            "a2a_bytes_max": max(r["a2a_bytes"] for r in ranks),
            "metrics": metrics,
            "ranks": ranks,
        }
        state.comm_audit_summary = summary
        self._pending_metrics = metrics
        train = self.trainer.args.train
        ckpt = getattr(train, "checkpoint", None)
        raw_output = (
            getattr(train, "output_dir", None) or getattr(ckpt, "output_dir", None) or getattr(ckpt, "save_path", None)
        )
        if raw_output:
            output = Path(raw_output)
            output.mkdir(parents=True, exist_ok=True)
            (output / "comm_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def suspend(self) -> None:
        """Temporarily remove hooks across non-step callbacks while keeping accumulated counts."""
        if self.auditor is not None:
            self.auditor.uninstall()

    def finalize(self, state: TrainerState) -> None:
        """Finalize an active audit window before train-end checkpoint/export callbacks run."""
        self._finish(state)

    def cleanup(self) -> None:
        """Idempotently remove process-global hooks without cross-rank collectives."""
        if self.auditor is not None:
            audit, self.auditor = self.auditor, None
            audit.uninstall()

    def _final_planned_step(self) -> int | None:
        args = getattr(self.trainer, "args", None)
        train = getattr(args, "train", None)
        epochs = getattr(train, "num_train_epochs", None)
        steps = getattr(self.trainer, "train_steps", None)
        if not steps and args is not None and getattr(args, "_train_steps", 0) != -1:
            steps = getattr(args, "train_steps", None)
        if isinstance(steps, int) and isinstance(epochs, int) and steps > 0 and epochs > 0:
            return steps * epochs
        return None

    def _flush_step_metrics(self):
        if self._pending_metrics is None:
            return None
        metrics, self._pending_metrics = self._pending_metrics, None
        if getattr(self.trainer, "step_env_metrics", None) is None:
            self.trainer.step_env_metrics = {}
        self.trainer.step_env_metrics.update(metrics)
        return metrics

    def _publish_train_end_metrics(self, state: TrainerState, metrics: dict) -> None:
        """Publish metrics finalized after the final on_step_end (e.g. early StopIteration)."""
        train = getattr(getattr(self.trainer, "args", None), "train", None)
        if train is None or getattr(train, "global_rank", 0) != 0:
            return
        step = self._last_completed_step if self._last_completed_step is not None else state.global_step
        wandb_cfg = getattr(train, "wandb", None)
        if getattr(wandb_cfg, "enable", False):
            import wandb

            wandb.log(metrics, step=step)
        tb_cb = getattr(self.trainer, "tensorboard_callback", None) or getattr(
            getattr(self.trainer, "base", None), "tensorboard_callback", None
        )
        writer = getattr(tb_cb, "writer", None)
        if writer is not None:
            for key, value in metrics.items():
                writer.add_scalar(key, float(value), step)

    def on_step_end(self, state: TrainerState, **kwargs):
        self._last_completed_step = state.global_step
        if self.window is not None:
            final_step = self._final_planned_step()
            if state.global_step == self.window[1] - 1 or (final_step is not None and state.global_step >= final_step):
                self._finish(state)
        # The environment meter replaces step_env_metrics every step.
        self._flush_step_metrics()

    def on_train_end(self, state: TrainerState, **kwargs):
        self._finish(state)
        metrics = self._flush_step_metrics()
        if metrics:
            self._publish_train_end_metrics(state, metrics)
