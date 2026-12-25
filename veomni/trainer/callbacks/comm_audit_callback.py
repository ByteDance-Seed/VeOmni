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

    def on_step_end(self, state: TrainerState, **kwargs):
        if self.window is not None and state.global_step == self.window[1] - 1:
            self._finish(state)
        # The environment meter replaces step_env_metrics every step.
        if self._pending_metrics is not None:
            if getattr(self.trainer, "step_env_metrics", None) is None:
                self.trainer.step_env_metrics = {}
            self.trainer.step_env_metrics.update(self._pending_metrics)
            self._pending_metrics = None

    def on_train_end(self, state: TrainerState, **kwargs):
        self._finish(state)
        self.on_step_end(state)
