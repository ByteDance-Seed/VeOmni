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

"""Trainer-layer callback that schedules model checkpoint I/O.

This owns the every-N-steps / epochs cadence and the one-shot sidecar export.
*What* is written is :meth:`BaseTrainer.save_dcp` /
:meth:`~BaseTrainer.save_hf_or_lora` / :meth:`~BaseTrainer.load` /
:meth:`~BaseTrainer.save_model_assets`, which fan out to the model handles.
*How* belongs to each model's
:class:`~veomni.models.checkpoint.ModelCheckpointManager`.

DCP and HF/LoRA share this callback because they share a manager; each format
still has its own cadence knobs and its own last-saved step so a DCP write
does not suppress an HF export or the reverse.

Job-level global_state — where the dataloader is, the rng, the meters — is not written
here. It has its own schedule and its own files, in
:mod:`~veomni.trainer.callbacks.global_state_callback`.
"""

import time
from contextlib import nullcontext
from typing import TYPE_CHECKING

from ...utils import helper
from .base import Callback, TrainerState


if TYPE_CHECKING:
    from ..base import BaseTrainer, VeOmniArguments


logger = helper.create_logger(__name__)


class CheckpointCallback(Callback):
    """Schedule DCP / HF / LoRA I/O and the one-shot tokenizer/config export."""

    def __init__(self, trainer: "BaseTrainer"):
        super().__init__(trainer)
        args: "VeOmniArguments" = self.trainer.args
        ckpt = args.train.checkpoint
        self.dcp_every_n_steps = ckpt.save_steps
        self.dcp_every_n_epochs = ckpt.save_epochs
        self.save_hf_weights = ckpt.save_hf_weights
        self.hf_every_n_steps = ckpt.hf_save_steps
        self.hf_every_n_epochs = ckpt.hf_save_epochs
        self._last_dcp_step: int = -1
        self._last_hf_step: int = -1
        self._epoch_start_global_step: int = 0

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        self.trainer.save_model_assets()
        ckpt_cfg = getattr(getattr(getattr(self.trainer, "args", None), "train", None), "checkpoint", None)
        load_path = getattr(ckpt_cfg, "load_path", None)
        startup_timing = getattr(state, "startup_timing", None)
        ctx = startup_timing.track_ckpt_load() if (startup_timing is not None and load_path) else nullcontext()
        with ctx:
            self.trainer.load()
        helper.empty_cache()

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        prev_phase = getattr(state, "phase", "init")
        state.phase = "checkpoint"
        if self.save_hf_weights:
            if state.global_step != self._last_hf_step:
                self._save_hf(state, stage="train_end")
            else:
                logger.info_rank0(
                    f"Skipping duplicate HF checkpoint save at train_end (global_step {state.global_step} "
                    f"already saved)."
                )
                self.trainer.wait_for_pending_save()
        else:
            self.trainer.wait_for_pending_save()
        state.phase = prev_phase

    def on_step_end(self, state: TrainerState, **kwargs):
        step_timing = getattr(state, "step_timing", None)
        if step_timing is None:
            step_timing = {}
            state.step_timing = step_timing

        dcp_due = bool(self.dcp_every_n_steps and state.global_step % self.dcp_every_n_steps == 0)
        hf_due = bool(
            self.save_hf_weights and self.hf_every_n_steps and state.global_step % self.hf_every_n_steps == 0
        )
        if not (dcp_due or hf_due):
            step_timing["ckpt_s"] = 0.0
            return

        prev_phase = getattr(state, "phase", "init")
        state.phase = "checkpoint"
        t0 = time.perf_counter()
        try:
            if dcp_due:
                self._save_dcp(state)
            if hf_due:
                self._save_hf(state)
        finally:
            step_timing["ckpt_s"] = time.perf_counter() - t0
        state.phase = prev_phase

    def on_epoch_begin(self, state: TrainerState, **kwargs) -> None:
        self._epoch_start_global_step = state.global_step

    def on_epoch_end(self, state: TrainerState, **kwargs):
        if state.global_step <= self._epoch_start_global_step:
            logger.info_rank0(
                f"Skipping checkpoint save at epoch_end (epoch {state.epoch}: no training "
                f"step ran, global_step still {state.global_step})."
            )
            return
        prev_phase = getattr(state, "phase", "init")
        state.phase = "checkpoint"
        if self.dcp_every_n_epochs and (state.epoch + 1) % self.dcp_every_n_epochs == 0:
            if state.global_step != self._last_dcp_step:
                self._save_dcp(state)
            else:
                logger.info_rank0(
                    f"Skipping duplicate checkpoint save at epoch_end (global_step {state.global_step} "
                    f"already saved at step_end)."
                )
        if self.save_hf_weights and self.hf_every_n_epochs and (state.epoch + 1) % self.hf_every_n_epochs == 0:
            if state.global_step != self._last_hf_step:
                self._save_hf(state)
            else:
                logger.info_rank0(
                    f"Skipping duplicate HF checkpoint save at epoch_end (global_step {state.global_step} "
                    f"already saved at step_end)."
                )
        state.phase = prev_phase

    def _save_dcp(self, state: TrainerState):
        self.trainer.save_dcp(state)
        self._last_dcp_step = state.global_step

    def _save_hf(self, state: TrainerState, stage: str = "step_end"):
        self.trainer.save_hf_or_lora(state, stage=stage)
        self._last_hf_step = state.global_step


__all__ = ["CheckpointCallback"]
