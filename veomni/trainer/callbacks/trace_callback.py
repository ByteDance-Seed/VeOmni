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
from ...utils.device import get_device_type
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
        if args.train.profile.this_rank:
            self.profiler = helper.create_profiler(
                start_step=args.train.profile.start_step,
                end_step=args.train.profile.end_step,
                trace_dir=args.train.profile.trace_dir,
                record_shapes=args.train.profile.record_shapes,
                profile_memory=args.train.profile.profile_memory,
                with_stack=args.train.profile.with_stack,
                with_modules=args.train.profile.with_modules,
                global_rank=args.train.global_rank,
            )
            self.profiler.start()

    def on_step_end(self, state: TrainerState, **kwargs) -> None:
        args: "VeOmniArguments" = self.trainer.args
        step_timing = getattr(state, "step_timing", None)
        if step_timing is None:
            step_timing = {}
            state.step_timing = step_timing

        profiler_active = bool(
            args.train.profile.enable
            and args.train.profile.start_step <= state.global_step <= args.train.profile.end_step
        )
        step_timing["profiler_active"] = float(profiler_active)

        if args.train.profile.enable and state.global_step <= args.train.profile.end_step:
            t0 = time.perf_counter()
            if args.train.profile.this_rank:
                self.profiler.step()
                if state.global_step == args.train.profile.end_step:
                    self.profiler.stop()
            # When rank0_only=True, rank 0 exports the trace/snapshot at (end_step - 1) or end_step;
            # align peer ranks here so trace-export I/O is attributed to profile_s instead of skewing
            # the next step's fwd_bwd_s and MFU.
            if (
                getattr(args.train.profile, "rank0_only", False)
                and dist.is_initialized()
                and state.global_step in (args.train.profile.end_step - 1, args.train.profile.end_step)
            ):
                dist.barrier()
            step_timing["profile_s"] = time.perf_counter() - t0
        else:
            step_timing.setdefault("profile_s", 0.0)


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
        "mfu",
        "mfu(%)",
        "flops_achieved(T)",
        "tflops_per_gpu",
        "step_time(s)",
    }
)


def _pack_step_metrics(values):
    """Keep device scalars on device and upload any host values in one batch."""
    if not any(isinstance(v, torch.Tensor) for v in values):
        return values  # dist_utils.all_reduce already batches Python numbers.
    tensors = [
        v.detach().reshape(()) if isinstance(v, torch.Tensor) else torch.tensor(v, device="cpu") for v in values
    ]
    device = next((t.device for t in tensors if t.device.type != "cpu"), None)
    if device is None:
        return torch.stack(tensors).to(device=get_device_type(), dtype=torch.float32, non_blocking=True)
    host = [t for t in tensors if t.device.type == "cpu"]
    if host:
        uploaded = iter(torch.stack(host).to(device, non_blocking=True).unbind())
        tensors = [next(uploaded) if t.device.type == "cpu" else t for t in tensors]
    return torch.stack(tensors).float()


class EnvironMeterCallback(Callback):
    def __init__(self, trainer: "BaseTrainer") -> None:
        super().__init__(trainer)

        args: "VeOmniArguments" = self.trainer.args
        self.start_time: float = 0.0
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
        if micro_batches is not None:
            for micro_batch in micro_batches:
                self.trainer.environ_meter.add(micro_batch)
        self.start_time = time.perf_counter()

    def on_step_end(
        self,
        state: TrainerState,
        loss: Union[float, torch.Tensor],
        loss_dict: Dict[str, Union[float, torch.Tensor]],
        grad_norm: Union[float, torch.Tensor],
        aux_metrics: Dict[str, Union[float, torch.Tensor]] = None,
        **kwargs,
    ) -> None:
        step_timing = getattr(state, "step_timing", None) or {}
        step_compute_s = step_timing.get("step_compute_s", 0.0)
        if step_compute_s and step_compute_s > 0:
            delta_time = float(step_compute_s)
        else:
            start_t = getattr(self, "start_time", 0.0)
            delta_time = max(0.0, time.perf_counter() - start_t) if start_t > 0 else 0.0

        step_kwargs: Dict[str, Any] = {
            "global_step": state.global_step,
            "lora_config": self.lora_config,
            "freeze_vit": self.freeze_vit,
        }
        if getattr(self.trainer.environ_meter, "supports_step_timing", False) is True:
            step_kwargs["step_compute_s"] = delta_time
            step_kwargs["data_wait_s"] = float(step_timing.get("data_wait_s", 0.0))

        step_env_metrics = dict(self.trainer.environ_meter.step(delta_time, **step_kwargs))

        raw_train_metrics: Dict[str, Any] = {
            "total_loss": loss,
        }
        raw_train_metrics.update(loss_dict)
        # Auxiliary metrics arrive in their own dict -- they are diagnostics, not
        # part of the objective -- but are published beside the losses, and merged
        # before the reduction below so they are averaged over the FSDP group too.
        # ``BaseTrainer.postforward`` has already rejected any name that would
        # collide here.
        raw_train_metrics.update(aux_metrics or {})
        raw_train_metrics["grad_norm"] = grad_norm

        # gather training_step_info from all ranks in a single collective
        values = _pack_step_metrics(list(raw_train_metrics.values()))
        reduced = all_reduce(values, group=self.parallel_state.fsdp_group)
        if not isinstance(reduced, list):
            reduced = [reduced]
        step_train_metrics = {f"training/{k}": float(v) for k, v in zip(raw_train_metrics, reduced, strict=True)}

        if self.trainer.model.lr_scheduler is not None:
            lrs = [float(lr_val) for lr_val in self.trainer.model.lr_scheduler.get_last_lr()]
            if lrs:
                step_train_metrics["training/lr"] = max(lrs)
                if len(lrs) > 1 and len(set(lrs)) > 1:
                    for idx, lr_val in enumerate(lrs):
                        step_env_metrics[f"environ/lr_group_{idx}"] = lr_val

        raw_mfu = float(step_env_metrics.get("mfu", 0.0))
        flops_achieved = float(step_env_metrics.get("flops_achieved(T)", 0.0))
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        step_env_metrics["training/step_time(s)"] = float(delta_time)
        step_env_metrics["training/mfu"] = raw_mfu
        step_env_metrics["training/mfu(%)"] = raw_mfu * 100.0
        step_env_metrics["training/flops_achieved(T)"] = flops_achieved
        step_env_metrics["training/tflops_per_gpu"] = flops_achieved / max(world_size, 1)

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
