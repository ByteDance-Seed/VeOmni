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

import atexit
import hashlib
import numbers
import os
import time
from typing import TYPE_CHECKING, Any, Dict, List, Union

import torch
import torch.distributed as dist
from tqdm import trange

from ...utils import helper
from ...utils.dist_utils import all_reduce
from ...utils.logging import get_logger
from .base import Callback, TrainerState


logger = get_logger(__name__)


if TYPE_CHECKING:
    from ..base import BaseTrainer, VeOmniArguments


class MoERouterMonitorCallback(Callback):
    """Monitors MoE expert load distribution and logs heatmaps to wandb.

    Activation is gated only by ``moe_load_balance_monitor_interval > 0``; the
    monitor itself does not require wandb. Logging to wandb is gated by
    ``wandb.enable`` and ``global_rank == 0``.
    """

    def __init__(self, trainer: "BaseTrainer") -> None:
        super().__init__(trainer)
        self.monitor = None

        args: "VeOmniArguments" = self.trainer.args
        if args.train.moe_load_balance_monitor_interval <= 0:
            logger.info_rank0("MoE router monitor disabled (moe_load_balance_monitor_interval=0).")
            return

        config = self.trainer.model.model_config
        num_experts = getattr(config, "num_experts", None)
        if not isinstance(num_experts, int) or isinstance(num_experts, bool) or num_experts <= 0:
            text_config = getattr(config, "text_config", None)
            num_experts = getattr(text_config, "num_experts", None)
        if not isinstance(num_experts, int) or isinstance(num_experts, bool) or num_experts <= 0:
            logger.warning_rank0(
                "moe_load_balance_monitor_interval > 0 but model config has no positive "
                "'num_experts' or 'text_config.num_experts'. "
                "MoE router monitor not activated."
            )
            return

        from ...utils.moe_monitor import MoERouterMonitor, set_active_monitor

        # Process groups are read lazily in on_train_begin once the device
        # mesh is guaranteed to be initialized.
        self.monitor = MoERouterMonitor(
            num_experts=num_experts, collect_ep_balance=args.train.moe_ep_load_balance.enabled
        )
        set_active_monitor(self.monitor)
        ps = self.parallel_state
        logger.info_rank0(
            f"MoE router monitor created: num_experts={num_experts}, "
            f"interval={args.train.moe_load_balance_monitor_interval}, "
            f"ep_size={ps.ep_size if ps.ep_enabled else 1}"
        )

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        if self.monitor is None:
            return
        from ...utils.moe_monitor import attach_moe_router_monitor

        # Sum all distinct token slices, including EP siblings in the
        # supported ep_outside=False topology. Already EP-global physical
        # plans contribute once per EP group at the dispatch boundary.
        self.monitor.dp_group = self.parallel_state.fsdp_group

        attached = attach_moe_router_monitor(self.trainer.model, self.monitor)
        if attached == 0:
            logger.warning_rank0(
                "MoE router monitor: no recognized router modules found in the model. "
                "Disabling monitor. To add support for a new router class, register an "
                "extractor in veomni/utils/moe_monitor.py (see ROUTER_EXTRACTORS)."
            )
            from ...utils.moe_monitor import set_active_monitor

            set_active_monitor(None)
            self.monitor = None
        else:
            logger.info_rank0(f"MoE router monitor: attached to {attached} router module(s).")

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if self.monitor is None or state.global_step % args.train.moe_load_balance_monitor_interval != 0:
            return

        # Every rank participates in the cached DP+SP/FSDP collective and
        # resets its interval. Only global rank 0 formats scalars and images.
        metrics = self.monitor.compute_metrics(
            current_step=state.global_step,
            format_only_on=args.train.global_rank == 0,
            # This callback only sends images to WandB. Scalar-only logging
            # must not render images that would immediately be discarded.
            render_heatmaps=args.train.wandb.enable,
        )
        if not metrics:
            return

        scalar_metrics = {key: value for key, value in metrics.items() if not key.endswith("_heatmap")}
        if not hasattr(self.trainer, "step_env_metrics") or self.trainer.step_env_metrics is None:
            self.trainer.step_env_metrics = {}
        self.trainer.step_env_metrics.update(scalar_metrics)

        if args.train.wandb.enable:
            import wandb

            wandb_metrics = {}
            for k, v in metrics.items():
                if not k.endswith("_heatmap"):
                    continue
                start, end = self.monitor._last_step_range
                wandb_metrics[k] = wandb.Image(v, caption=f"Steps {start}-{end}")
            if wandb_metrics:
                # Keep the image in the open step row that WandbTraceCallback
                # also writes its scalars to.
                wandb.log(wandb_metrics, step=state.global_step, commit=False)

        start, end = self.monitor._last_step_range
        logger.info_rank0(f"Step {state.global_step}: collected MoE load metrics (steps {start}-{end}).")

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        if self.monitor is not None:
            from ...utils.moe_monitor import set_active_monitor

            set_active_monitor(None)
            self.monitor = None
            logger.info_rank0("MoE router monitor disabled.")


def _trim_wandb_config_keys(obj: Any, max_len: int = 64) -> Any:
    """Flatten nested config dicts and hash-trim any key exceeding ``max_len`` (W&B limit)."""
    if not isinstance(obj, dict):
        return obj

    flat: Dict[str, Any] = {}

    def _flatten(node: Dict[str, Any], prefix: str) -> None:
        for k, v in node.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                _flatten(v, full)
            else:
                flat[full] = v

    _flatten(obj, "")
    out: Dict[str, Any] = {k: v for k, v in flat.items() if len(k) <= max_len}
    for k, v in flat.items():
        if len(k) <= max_len:
            continue
        digest = hashlib.sha1(k.encode("utf-8")).hexdigest()[:6]
        head = k[: max(max_len - len(digest) - 1, 0)]
        trimmed = f"{head}_{digest}" if head else digest[:max_len]
        suffix = 1
        while trimmed in out:
            tag = f"_{digest[:4]}{suffix}"
            trimmed = f"{k[: max(max_len - len(tag), 0)]}{tag}"[-max_len:]
            suffix += 1
        out[trimmed] = v
    return out


class WandbTraceCallback(Callback):
    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if args.train.global_rank == 0 and args.train.wandb.enable:
            from dataclasses import asdict

            import wandb

            raw_config = {**asdict(args.model), **asdict(args.data), **asdict(args.train)}
            wandb.init(
                project=args.train.wandb.project,
                name=args.train.wandb.name,
                id=args.train.wandb.id,
                resume="allow" if args.train.wandb.id else None,
                config=_trim_wandb_config_keys(raw_config),
            )

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args

        if args.train.global_rank == 0 and args.train.wandb.enable:
            import wandb

            wandb.log(self.trainer.step_env_metrics, step=state.global_step)


class TensorBoardTraceCallback(Callback):
    """Logs scalar metrics from ``step_env_metrics`` to TensorBoard on global rank 0.

    ``torch.utils.tensorboard`` is imported lazily in ``on_train_begin`` only when
    ``train.tensorboard.enable`` is True, so environments without ``tensorboard``
    installed are unaffected when disabled.
    """

    def __init__(self, trainer: "BaseTrainer") -> None:
        super().__init__(trainer)
        self.writer = None

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if args.train.global_rank == 0 and args.train.tensorboard.enable:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise ImportError(
                    "TensorBoard logging is enabled (`train.tensorboard.enable=True`), "
                    "but `tensorboard` is not installed. Install it via `pip install tensorboard`."
                ) from exc

            log_dir = args.train.tensorboard.dir or os.path.join(args.train.checkpoint.output_dir, "tensorboard")
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=log_dir)
            atexit.register(self._close_writer)
            logger.info_rank0(f"TensorBoard logging initialized at {log_dir}")

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        if self.writer is None:
            return
        metrics = getattr(self.trainer, "step_env_metrics", None) or {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, numbers.Real):
                self.writer.add_scalar(key, float(value), state.global_step)
            elif hasattr(value, "numel") and hasattr(value, "item") and value.numel() == 1:
                scalar = value.item()
                if not isinstance(scalar, bool) and isinstance(scalar, numbers.Real):
                    self.writer.add_scalar(key, float(scalar), state.global_step)

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        self._close_writer()

    def _close_writer(self) -> None:
        writer = self.writer
        if writer is not None:
            self.writer = None
            atexit.unregister(self._close_writer)
            try:
                writer.flush()
            finally:
                writer.close()


class ProfileTraceCallback(Callback):
    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        self.profiler = None
        self._profile_active = False
        self._profiler_stopped = False
        self._profiler_failed = False
        self._profile_cleanup_barrier_required = False
        self._step_started_at = None
        self._profile_timing_start_step = None
        # Trainer global_step can advance on an exhausted fetch. The profiler
        # only advances on successful step-end callbacks, so keep its schedule
        # on the same event count, anchored to the restored step at startup.
        self._profile_next_step = state.global_step + 1
        if not args.train.profile.enable:
            return

        # ProfileConfig uses absolute global steps, while torch profiler's
        # schedule starts at zero for each process. Rebase the remaining window
        # when resuming from a checkpoint or hot-updating a running job.
        first_profile_step = max(args.train.profile.start_step, state.global_step + 1)
        if first_profile_step >= args.train.profile.end_step:
            logger.warning_rank0(
                f"Profiling window [{args.train.profile.start_step}, {args.train.profile.end_step}) "
                f"has no remaining steps after global step {state.global_step}; profiling is skipped."
            )
            return

        # This must run on every rank before rank-local profiler creation so an
        # invalid distributed configuration cannot fail only on rank 0.
        helper.validate_npu_profile_config(
            args.train.profile.trace_dir,
            args.train.profile.npu_analysis_mode,
        )

        self._profile_active = True
        # Keep teardown synchronization rank-shared even if only the profiled
        # rank later observes a profiler failure.
        self._profile_cleanup_barrier_required = True
        # Include the one warmup transition immediately before the requested
        # active window, but do not add timing/logging overhead to unrelated
        # training steps.
        self._profile_timing_start_step = first_profile_step - 1
        if args.train.profile.this_rank:
            try:
                self.profiler = helper.create_profiler(
                    start_step=first_profile_step - state.global_step,
                    end_step=args.train.profile.end_step - state.global_step,
                    trace_dir=args.train.profile.trace_dir,
                    record_shapes=args.train.profile.record_shapes,
                    profile_memory=args.train.profile.profile_memory,
                    with_stack=args.train.profile.with_stack,
                    with_modules=args.train.profile.with_modules,
                    global_rank=args.train.global_rank,
                    npu_analysis_mode=args.train.profile.npu_analysis_mode,
                    npu_postprocess=getattr(args.train.profile, "npu_postprocess", True),
                    npu_upload=getattr(args.train.profile, "npu_upload", True),
                )
                self.profiler.start()
            except Exception as exc:
                if not helper.IS_NPU_AVAILABLE:
                    raise
                self.profiler = None
                self._profiler_failed = True
                self._profiler_stopped = True
                logger.warning(
                    "NPU profiler initialization failed; profiling is disabled for this rank and training will "
                    f"continue. Error: {exc}"
                )

    def on_step_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        timing_start_step = getattr(self, "_profile_timing_start_step", None)
        profile_step = getattr(self, "_profile_next_step", state.global_step)
        if (
            self._profile_active
            and helper.IS_NPU_AVAILABLE
            and timing_start_step is not None
            and timing_start_step <= profile_step <= args.train.profile.end_step
        ):
            self._step_started_at = time.perf_counter()

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        profile_step = getattr(self, "_profile_next_step", state.global_step)
        # on_trace_ready runs synchronously when the schedule exits its active
        # window, in profiler.step() at global step end_step - 1. Keep
        # non-profiled ranks out of the next collective until NPU finalization
        # (raw dump and optional online analyse) completes on the profiled rank(s).
        # This applies to both online and offline Ascend analysis.
        synchronize_finalize = (
            self._profile_active
            and helper.IS_NPU_AVAILABLE
            and profile_step == args.train.profile.end_step - 1
            and dist.is_available()
            and dist.is_initialized()
        )

        pre_barrier_seconds = 0.0
        profiler_step_seconds = 0.0
        post_barrier_seconds = 0.0

        if synchronize_finalize:
            started = time.perf_counter()
            dist.barrier()
            pre_barrier_seconds = time.perf_counter() - started

        profile_error = None
        try:
            if (
                self.profiler is not None
                and not getattr(self, "_profiler_failed", False)
                and not getattr(self, "_profiler_stopped", False)
            ):
                try:
                    if profile_step <= args.train.profile.end_step:
                        started = time.perf_counter()
                        self.profiler.step()
                        profiler_step_seconds = time.perf_counter() - started

                    if profile_step == args.train.profile.end_step:
                        self.profiler.stop()
                        self._profiler_stopped = True
                except Exception as exc:
                    if not helper.IS_NPU_AVAILABLE:
                        raise
                    profile_error = exc
                    self._profiler_failed = True
        finally:
            if synchronize_finalize:
                started = time.perf_counter()
                dist.barrier()
                post_barrier_seconds = time.perf_counter() - started

        if profile_error is not None:
            logger.warning(
                "NPU profiler finalization failed; profiling is disabled for this rank and training will continue "
                f"after all ranks leave the finalization barrier. Error: {profile_error}"
            )

        if profile_step == args.train.profile.end_step:
            self._profile_active = False

        step_started_at = getattr(self, "_step_started_at", None)
        if step_started_at is not None:
            effective_mode = getattr(
                self.profiler,
                "_veomni_npu_analysis_mode",
                args.train.profile.npu_analysis_mode,
            )
            timing_message = (
                "NPU_PROFILE_STEP "
                f"mode={effective_mode} rank={getattr(args.train, 'global_rank', 0)} "
                f"step={state.global_step} profile_step={profile_step} finalize={str(synchronize_finalize).lower()} "
                f"total_seconds={time.perf_counter() - step_started_at:.6f} "
                f"pre_barrier_seconds={pre_barrier_seconds:.6f} "
                f"profiler_step_seconds={profiler_step_seconds:.6f} "
                f"post_barrier_seconds={post_barrier_seconds:.6f}"
            )
            if synchronize_finalize:
                logger.info(timing_message)
            else:
                logger.info_rank0(timing_message)
            self._step_started_at = None

        self._profile_next_step = profile_step + 1

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        if not (args.train.profile.enable and helper.IS_NPU_AVAILABLE):
            return

        synchronize_cleanup = (
            getattr(self, "_profile_cleanup_barrier_required", self._profile_active)
            and dist.is_available()
            and dist.is_initialized()
        )
        if synchronize_cleanup:
            dist.barrier()
        try:
            if self.profiler is not None and not getattr(self, "_profiler_stopped", False):
                try:
                    self.profiler.stop()
                except Exception as exc:
                    self._profiler_failed = True
                    logger.warning(
                        "NPU profiler cleanup failed; training completion will continue after all ranks leave the "
                        f"cleanup barrier. Error: {exc}"
                    )
                finally:
                    self._profiler_stopped = True
        finally:
            if synchronize_cleanup:
                dist.barrier()
        effective_mode = getattr(
            self.profiler,
            "_veomni_npu_analysis_mode",
            args.train.profile.npu_analysis_mode,
        )
        self._profile_active = False
        logger.info_rank0(
            f"NPU_PROFILE_TRAIN_END mode={effective_mode} step={state.global_step} wall_time_seconds={time.time():.6f}"
        )
        try:
            if self.profiler is not None:
                try:
                    helper.wait_npu_profile_sidecars(
                        self.profiler,
                        timeout_seconds=getattr(args.train.profile, "npu_sidecar_wait_timeout", 300.0),
                    )
                except Exception as exc:
                    self._profiler_failed = True
                    logger.warning(
                        "NPU profile sidecar cleanup failed; training completion will continue after all ranks "
                        f"leave the cleanup barrier. Error: {exc}"
                    )
        finally:
            # Sidecar waits are rank-local, so synchronize again before returning
            # to trainer teardown. Otherwise unprofiled ranks can reach a later
            # collective while the profiled rank is still waiting.
            if synchronize_cleanup:
                dist.barrier()
            self._profile_cleanup_barrier_required = False
        logger.info_rank0(
            f"NPU_PROFILE_TEARDOWN_DONE mode={effective_mode} step={state.global_step} "
            f"wall_time_seconds={time.time():.6f}"
        )


# Names ``on_step_end`` below publishes into the ``training/`` namespace itself,
# rather than taking from ``loss_dict``. A model's ``aux_metrics`` key that matches
# one of these collides in that namespace even though it does not collide with any
# loss, so ``BaseTrainer.postforward`` rejects them; keeping the set here means it
# is updated next to the code that decides the names.
#
# Both collision directions are silent, which is why they are worth a guard:
# ``total_loss`` is assigned *before* the metrics are merged, so an auxiliary
# metric replaces it and ``training/total_loss`` then reports the metric. So do
# ``avg_effective_len`` and ``avg_sample_seq_len``, which ``EnvironMeter.step``
# emits already prefixed and which the merge at the end of ``on_step_end`` lets
# ``training/`` values win over. ``grad_norm`` and ``lr`` are assigned *after* the
# merge, so they win instead and the auxiliary metric is dropped without a trace.
RESERVED_TRAINING_METRIC_NAMES = frozenset(
    {
        "total_loss",
        "grad_norm",
        "lr",
        "avg_effective_len",
        "avg_sample_seq_len",
    }
)


class EnvironMeterCallback(Callback):
    def __init__(self, trainer: "BaseTrainer") -> None:
        super().__init__(trainer)

        args: "VeOmniArguments" = self.trainer.args
        # LoRA config lives on VeOmniLoraModel, which DDP does not forward.
        module = getattr(trainer.model, "unwrapped_module", None)
        self.lora_config = module.get_lora_config() if hasattr(module, "get_lora_config") else None
        self.freeze_vit = getattr(args.train, "freeze_vit", None) if self.lora_config is None else None
        self.trainer.environ_meter = helper.EnvironMeter(
            config=trainer.model.model_config,
            global_batch_size=args.train.global_batch_size,
            empty_cache_steps=args.train.empty_cache_steps,
            enable_multisource=args.data.enable_multisource,
            dataloader=trainer.train_dataloader,
            data_path=args.data.train_path,
            gc_steps=args.train.gc_steps,
            parallel_state=self.parallel_state,
        )

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        for micro_batch in micro_batches:
            self.trainer.environ_meter.add(micro_batch)
        self.start_time = time.time()

    def on_step_end(
        self,
        state: TrainerState,
        loss: float,
        loss_dict: Dict[str, float],
        grad_norm: Union[float, "torch.Tensor"],
        aux_metrics: Dict[str, float] = None,
        **kwargs,
    ) -> None:
        delta_time = time.time() - self.start_time
        step_env_metrics = self.trainer.environ_meter.step(
            delta_time,
            global_step=state.global_step,
            lora_config=self.lora_config,
            freeze_vit=self.freeze_vit,
        )

        step_train_metrics = {
            "total_loss": loss,
        }
        step_train_metrics.update(loss_dict)
        # Auxiliary metrics arrive in their own dict -- they are diagnostics, not
        # part of the objective -- but are published beside the losses, and merged
        # before the reduction below so they are averaged over the FSDP group too.
        # ``BaseTrainer.postforward`` has already rejected any name that would
        # collide here.
        step_train_metrics.update(aux_metrics or {})
        step_train_metrics["grad_norm"] = grad_norm

        # gather training_step_info from all ranks in a single collective
        keys = list(step_train_metrics)
        values = [v.item() if isinstance(v, torch.Tensor) else v for v in step_train_metrics.values()]
        reduced = all_reduce(values, group=self.parallel_state.fsdp_group)
        if not isinstance(reduced, list):
            reduced = [reduced]
        step_train_metrics = {f"training/{k}": v for k, v in zip(keys, reduced)}

        if self.trainer.model.lr_scheduler is not None:
            lr = max(self.trainer.model.lr_scheduler.get_last_lr())
            step_train_metrics["training/lr"] = lr

        step_env_metrics.update(step_train_metrics)

        self.trainer.step_train_metrics = step_train_metrics
        self.trainer.step_env_metrics = step_env_metrics


class TqdmCallback(Callback):
    def on_epoch_begin(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        self.data_loader_tqdm = trange(
            args.train_steps,
            desc=f"Epoch {state.epoch + 1}/{args.train.num_train_epochs}",
            total=args.train_steps,
            initial=self.trainer.start_step,
            disable=args.train.local_rank != 0,
        )

    def on_epoch_end(self, state: TrainerState, **kwargs) -> None:
        self.data_loader_tqdm.close()

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        display_metrics = dict(self.trainer.step_train_metrics)
        env_metrics = getattr(self.trainer, "step_env_metrics", None) or {}
        for key in ("mfu(%)", "tflops_per_gpu", "flops_achieved(T)", "step_time(s)"):
            prefixed_key = f"training/{key}"
            if key in display_metrics or prefixed_key in display_metrics:
                continue
            if prefixed_key in env_metrics:
                display_metrics[key] = env_metrics[prefixed_key]
            elif key in env_metrics:
                display_metrics[key] = env_metrics[key]
            elif key == "mfu(%)" and "mfu" in env_metrics and "mfu" not in display_metrics:
                display_metrics["mfu"] = env_metrics["mfu"]
        postfix = ", ".join(f"{k.split('/', 1)[-1]}: {v:.2f}" for k, v in display_metrics.items())
        self.data_loader_tqdm.set_postfix_str(postfix, refresh=False)
        self.data_loader_tqdm.update()
