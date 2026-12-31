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

"""
Base Trainer class for distributed training.

This module provides the BaseTrainer class which serves as the foundation
for all trainer implementations. Subclasses can override specific methods
to customize training behavior.

Features:
    - Callback system for extensible training hooks
    - Distributed training support
    - Gradient accumulation
    - Checkpointing
"""

import json
import os
import queue
import sys
import threading
import time
from abc import ABC
from contextlib import nullcontext
from dataclasses import asdict
from typing import Any, Callable, Dict, List

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.checkpoint import set_checkpoint_debug_enabled
from torch.utils.data import Dataset
from transformers.modeling_outputs import ModelOutput

from ..arguments import OffloadConfig, VeOmniArguments, save_args
from ..data import (
    DistributedDataloader,
    build_dataloader,
    build_dataset,
)
from ..data.data_collator import DataCollator, MainCollator
from ..data.data_transform import build_data_transform
from ..distributed.async_offload import reset_async_activation_offload
from ..distributed.offloading import build_activation_offloading_context
from ..distributed.parallel_state import (
    clear_parallel_state,
    init_parallel_state_from_config,
    use_parallel_state,
)
from ..distributed.torch_compile import mark_compile_step_begin
from ..models.model_runtime import VeOmniModelRuntime
from ..ops.batch_invariant import set_batch_invariant_mode
from ..utils import helper, logging
from ..utils.device import (
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
    is_nccl_backend,
    synchronize,
)
from ..utils.loss_utils import count_loss_token, mean_global_loss, reduce_global_loss_token
from ..utils.startup_timer import (
    begin_startup_timer,
    get_active_startup_timer,
    track_active_dataloader_init,
)
from .callbacks import (
    RESERVED_TRAINING_METRIC_NAMES,
    ChannelLossCallback,
    CheckpointCallback,
    EnvironMeterCallback,
    EvaluateCallback,
    GlobalStateCallback,
    MoERouterMonitorCallback,
    ProfileTraceCallback,
    TensorBoardTraceCallback,
    TqdmCallback,
    TrainerState,
    WandbTraceCallback,
)


logger = logging.get_logger(__name__)


class BackgroundPrefetcher:
    """
    Prefetches batches from a dataloader in a background thread to overlap data loading
    with GPU computation. Synchronizes dataloader state for correct checkpointing.
    """

    def __init__(self, dataloader, maxsize=1):
        self.dataloader = dataloader
        self.iterator = iter(dataloader)
        self.queue = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.original_state_dict = getattr(dataloader, "state_dict", None)
        self.current_state = None
        self.thread = threading.Thread(target=self._worker)
        self.thread.daemon = True
        self.thread.start()

    def _worker(self):
        try:
            while not self.stop_event.is_set():
                try:
                    item = next(self.iterator)
                except StopIteration:
                    self.queue.put((StopIteration, None))
                    break

                # Ensure we capture the state so that subsequent dataloader advances
                # don't mutate the captured state in-place. The underlying dataloader's
                # state_dict() should handle deepcopying if necessary.
                state = self.original_state_dict() if self.original_state_dict else None
                self.queue.put((item, state))
        except Exception as e:
            self.queue.put((e, None))

    def __iter__(self):
        return self

    def __next__(self):
        res = self.queue.get()
        if isinstance(res, tuple) and len(res) == 2:
            item, state = res
            if item is StopIteration:
                raise StopIteration
            if isinstance(item, Exception):
                raise item
            self.current_state = state
            return item
        else:
            if res is StopIteration:
                raise StopIteration
            if isinstance(res, Exception):
                raise res
            return res

    def state_dict(self):
        if self.current_state is not None:
            return self.current_state
        if self.original_state_dict:
            return self.original_state_dict()
        return {}

    def stop(self, timeout: float = 5.0):
        self.stop_event.set()
        try:
            while not self.queue.empty():
                self.queue.get_nowait()
        except queue.Empty:
            pass
        if self.thread.is_alive():
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                logger.warning("BackgroundPrefetcher worker thread did not terminate within timeout.")


class VeOmniIter:
    """
    A unified iterator wrapper that handles both standard iteration and background prefetching.
    """

    def __init__(self, dataloader, use_background_prefetcher: bool = False, maxsize: int = 1):
        self.dataloader = dataloader
        self.use_background_prefetcher = use_background_prefetcher
        if use_background_prefetcher:
            self.iterator = BackgroundPrefetcher(dataloader, maxsize=maxsize)
        else:
            self.iterator = iter(dataloader)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iterator)

    def stop(self, timeout: float = 5.0):
        if self.use_background_prefetcher and hasattr(self.iterator, "stop"):
            self.iterator.stop(timeout=timeout)

    def state_dict(self):
        if self.use_background_prefetcher and hasattr(self.iterator, "state_dict"):
            return self.iterator.state_dict()
        if hasattr(self.dataloader, "state_dict"):
            return self.dataloader.state_dict()
        return {}


def _resolve_model_offload_config(model) -> OffloadConfig:
    """Offload knobs live on this model's accelerator, not the job args.

    ``model.args.accelerator`` must exist — a missing handle is a build bug,
    not a reason to silently disable activation offload.
    """
    accelerator = model.args.accelerator
    config = getattr(accelerator, "offload_config", None)
    return config if config is not None else OffloadConfig()


def _accumulate_step_scalar(acc: Any, value: Any) -> Any:
    """Accumulate detached scalar tensors on device without per-micro-step host sync."""
    if isinstance(value, torch.Tensor):
        detached = value.detach().float()
        if acc is None:
            # Clone the first contribution so FP32 values do not alias a producer buffer.
            return detached.clone()
        return acc + detached
    val = float(value)
    return val if acc is None else acc + val


class _StepStageTimer:
    """Measure ``fwd_bwd_s`` and ``optim_s`` using device timing events on accelerators.

    Host ``perf_counter`` stops immediately after kernel dispatch, so pending backward
    work would be charged to ``optim_s`` when end-of-step scalar materialization syncs.
    Recording device events at stage boundaries and resolving them at the existing
    end-of-step sync point attributes async accelerator work to the stage that launched it.
    """

    def __init__(self) -> None:
        self._use_events = get_device_type() != "cpu"
        self._has_optim = False
        if self._use_events:
            device_api = get_torch_device()
            self._fwd_start = device_api.Event(enable_timing=True)
            self._fwd_end = device_api.Event(enable_timing=True)
            self._optim_start: Any = None
            self._optim_end = device_api.Event(enable_timing=True)
            self._fwd_start.record()
        else:
            self._fwd_start_t = time.perf_counter()
            self._fwd_end_t = self._fwd_start_t
            self._optim_start_t: float | None = None
            self._optim_end_t = self._fwd_start_t

    def mark_fwd_bwd_end(self) -> None:
        if self._use_events:
            self._fwd_end.record()
        else:
            self._fwd_end_t = time.perf_counter()

    def mark_optim_start(self) -> None:
        if self._use_events:
            self._optim_start = get_torch_device().Event(enable_timing=True)
            self._optim_start.record()
        else:
            self._optim_start_t = time.perf_counter()

    def mark_optim_end(self) -> None:
        self._has_optim = True
        if self._use_events:
            self._optim_end.record()
        else:
            self._optim_end_t = time.perf_counter()

    def resolve(self) -> tuple[float, float]:
        if self._use_events:
            end_event = self._optim_end if self._has_optim else self._fwd_end
            end_event.synchronize()
            fwd_bwd_s = max(0.0, float(self._fwd_start.elapsed_time(self._fwd_end)) / 1000.0)
            optim_start = self._optim_start if self._optim_start is not None else self._fwd_end
            optim_s = max(0.0, float(optim_start.elapsed_time(self._optim_end)) / 1000.0) if self._has_optim else 0.0
            return fwd_bwd_s, optim_s
        fwd_bwd_s = max(0.0, self._fwd_end_t - self._fwd_start_t)
        optim_start_t = self._optim_start_t if self._optim_start_t is not None else self._fwd_end_t
        optim_s = max(0.0, self._optim_end_t - optim_start_t) if self._has_optim else 0.0
        return fwd_bwd_s, optim_s


def _materialize_step_scalar(acc: Any) -> float:
    """Convert an accumulated scalar tensor (or float) to Python float once after micro-steps."""
    if acc is None:
        return 0.0
    return float(acc.item()) if isinstance(acc, torch.Tensor) else float(acc)


def _materialize_step_dict(acc_dict: Dict[str, Any]) -> Dict[str, float]:
    """Convert accumulated scalar dict values to Python floats in a single transfer after micro-steps."""
    if not acc_dict:
        return {}
    tensor_keys: List[str] = []
    tensors: List[torch.Tensor] = []
    out: Dict[str, float] = {}
    for k, v in acc_dict.items():
        if isinstance(v, torch.Tensor):
            tensor_keys.append(k)
            tensors.append(v.detach().float().reshape(()))
        else:
            out[k] = float(v)
    if tensors:
        if len(tensors) == 1:
            out[tensor_keys[0]] = float(tensors[0].item())
        else:
            vals = torch.stack(tensors).cpu().tolist()
            for k, fv in zip(tensor_keys, vals):
                out[k] = float(fv)
    return out


def _materialize_step_metrics(
    total_loss_acc: Any,
    total_loss_dict_acc: Dict[str, Any],
    total_aux_acc: Dict[str, Any] | None = None,
    zero_token_error_flags: Dict[str, Any] | None = None,
) -> tuple[float, Dict[str, float], Dict[str, float]]:
    """Materialize accumulated step scalars in a single batched transfer after optimizer dispatch."""
    aux_acc = total_aux_acc or {}
    total_loss = 0.0
    loss_dict: Dict[str, float] = {}
    aux_dict: Dict[str, float] = {}
    zero_token_errors: Dict[str, float] = {}

    by_device: Dict[torch.device, List[tuple[str, str, torch.Tensor]]] = {}
    if isinstance(total_loss_acc, torch.Tensor):
        t = total_loss_acc.detach().float().reshape(())
        by_device.setdefault(t.device, []).append(("total", "", t))
    elif total_loss_acc is not None:
        total_loss = float(total_loss_acc)

    for k, v in total_loss_dict_acc.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().float().reshape(())
            by_device.setdefault(t.device, []).append(("loss", k, t))
        else:
            loss_dict[k] = float(v)

    for k, v in aux_acc.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().float().reshape(())
            by_device.setdefault(t.device, []).append(("aux", k, t))
        else:
            aux_dict[k] = float(v)

    if zero_token_error_flags:
        err_keys = sorted(zero_token_error_flags)
        tensor_err_keys: List[str] = []
        tensor_err_vals: List[torch.Tensor] = []
        for k in err_keys:
            v = zero_token_error_flags[k]
            if isinstance(v, torch.Tensor):
                tensor_err_keys.append(k)
                tensor_err_vals.append(v.detach().float().reshape(()))
            else:
                zero_token_errors[k] = float(v)
        if tensor_err_vals:
            packed_err = torch.stack(tensor_err_vals)
            if dist.is_initialized():
                dist.all_reduce(packed_err, op=dist.ReduceOp.MAX)
            for idx, k in enumerate(tensor_err_keys):
                t = packed_err[idx]
                by_device.setdefault(t.device, []).append(("zero_err", k, t))

    for entries in by_device.values():
        if len(entries) == 1:
            vals = [float(entries[0][2].item())]
        else:
            vals = [float(fv) for fv in torch.stack([item[2] for item in entries]).cpu().tolist()]
        for (kind, key, _), fv in zip(entries, vals):
            if kind == "total":
                total_loss = fv
            elif kind == "loss":
                loss_dict[key] = fv
            elif kind == "zero_err":
                zero_token_errors[key] = fv
            else:
                aux_dict[key] = fv

    for loss_name, flag in zero_token_errors.items():
        if flag > 0.0:
            raise ValueError(f"The all_reduced_len for {loss_name}_tokens is 0, but the cur_loss is not 0.")

    return total_loss, loss_dict, aux_dict


def mean_aux_metrics(total_aux_metrics: Dict[str, float], num_micro_steps: int) -> Dict[str, float]:
    """Reduce accumulated ``aux_metrics`` to the mean over a step's micro batches.

    Losses may be summed across micro batches because ``mean_global_loss`` has
    already weighted each by its share of the step's tokens. An auxiliary metric
    carries no such weight, so it is averaged instead: for a per-token metric that
    is the step's per-token mean when the micro batches hold equal token counts,
    and unlike a token-share weighting it assumes nothing about which denominator
    the metric used. Shared by the trainers that keep their own accumulation loop
    so none of them can reduce it differently.
    """
    if not total_aux_metrics:
        return {}
    return {key: value / num_micro_steps for key, value in total_aux_metrics.items()}


class BaseTrainer(Stateful, ABC):
    """
    Base trainer class for distributed model training.

    Holds the model-bound half of a training job as :attr:`model`, a
    :class:`~veomni.models.model_runtime.VeOmniModelRuntime` (build, freeze /
    LoRA, parallelize, optimizer, lr-scheduler, gradient clipping, device mesh,
    checkpoint I/O), and owns the job-bound half itself: distributed init, the
    data pipeline, the train loop, callbacks and checkpoint scheduling. The
    handle forwards the wrapped model's own API, so ``trainer.model.config``
    and ``trainer.model(**batch)`` read as before.

    This class provides the core training infrastructure including:
    - Distributed initialization and parallelism setup
    - Model, optimizer, and scheduler initialization
    - Training step execution with gradient accumulation
    - Checkpointing and fault tolerance
    - Metrics logging

    Subclasses can override the following methods to customize behavior:
    - `post_init()`: Add custom initialization after setup
    - `forward_backward_step()`: Customize forward/backward logic
    - `train_step()`: Customize training step execution
    - `train()`: Train the model

    Callback Hooks:
        The trainer calls callback methods at various stages:
        - evaluate_callback: evaluation callback
        - trace_callback: tracing callback (meter, wandb, tqdm, profile)
        - checkpoint_callback: checkpointing callback
    """

    # Core configs
    args: VeOmniArguments
    device: torch.device

    # Data
    data_transform: Callable
    train_dataset: Dataset
    collate_fn: DataCollator
    train_dataloader: DistributedDataloader

    # Training context
    model_fwd_context: Any
    model_bwd_context: Any

    # Runtime metrics, controlled by trace_callback
    environ_meter: helper.EnvironMeter  # see in trace_callback.EnvironMeterCallback
    step_env_metrics: Dict[str, Any]  # mfu, flops, tokens, etc
    step_train_metrics: Dict[str, Any]  # loss, grad_norm, lr, etc

    # Checkpointer — built on the runtime, which owns every model/torch boundary.

    # Callback system
    state: TrainerState

    # Training states
    train_steps: int = 0  # total training steps
    start_epoch: int = 0  # start epoch
    start_step: int = 0  # start step

    @property
    def model(self) -> VeOmniModelRuntime:
        """The runtime this job trains.

        Raises if unset so a composed trainer (DPO) cannot silently read the
        class default ``None`` from a base method that still takes no explicit
        runtime. Single-model trainers assign this during build; multi-model
        trainers pass the runtime into those methods instead of binding it here.
        """
        try:
            return self._model
        except AttributeError:
            raise AttributeError(
                f"{type(self).__name__}.model is unset. Single-model trainers assign it "
                "during build; a multi-model trainer must pass the runtime into "
                "base methods explicitly."
            ) from None

    @model.setter
    def model(self, value: VeOmniModelRuntime) -> None:
        self._model = value

    def __init__(self, args: VeOmniArguments):
        """
        Initialize the trainer.

        Args:
            args: Global Arguments
                Should have attributes: model, data, train
                model: ModelArguments
                data: DataArguments
                train: TrainingArguments
        """

        self.args: VeOmniArguments = args
        self.device = self._setup(args)
        # Builds the model: meta-init, freeze, parallelize and optimizer all run
        # under the mesh the runtime registered, so nothing below needs a scope.
        self.model = self._build_model_runtime()
        # Collators capture SP from ambient ``get_parallel_state()``. The
        # runtime's build scope has already exited, so re-enter this model's
        # mesh rather than relying on it still being current.
        with use_parallel_state(self.model.parallel_state):
            self._build_data_transform()
            self._build_dataset()
            self._build_collate_fn()
            self._build_dataloader()
        # The dataset fixes train_steps, which the schedule needs.
        self._build_lr_scheduler()
        self._build_training_context(self.model)
        self._init_callbacks()

    @staticmethod
    def _setup(args: VeOmniArguments) -> torch.device:
        """Init process group, device, seed, and register the job's ParallelState.

        Everything here is job-level and runs before any model exists, so it
        takes the config rather than a built trainer.
        """
        # log args
        logger.info_rank0(json.dumps(asdict(args), indent=2))
        startup_timer = begin_startup_timer()

        # init distributed environment
        device_str = f"{get_device_type()}:{args.train.local_rank}"
        get_torch_device().set_device(device_str)
        device = torch.device(device_str)

        # Initialize distributed process group
        if not dist.is_initialized():
            dist.init_process_group(backend=get_dist_comm_backend())

        logger.info(f"Process rank: {args.train.global_rank}, world size: {args.train.world_size}")

        # Register ParallelState before seed/determinism env vars. Mesh creation
        # must not run under NCCL_DETERMINISTIC=1 on some GPU platforms (L20).
        init_parallel_state_from_config(args.model.accelerator, name="base")

        # Set random seed
        helper.set_seed(args.train.seed, args.train.enable_full_determinism)

        # Enable high precision for bf16
        helper.enable_high_precision_for_bf16()

        # Enable third party logging
        if args.train.local_rank == 0:
            helper.enable_third_party_logging()

        # Save arguments
        if args.train.global_rank == 0:
            save_args(args, args.train.checkpoint.output_dir)

        # Gradient checkpointing debug
        set_checkpoint_debug_enabled(args.model.accelerator.gradient_checkpointing.debug)
        startup_timer.dist_setup_s = max(0.0, time.perf_counter() - startup_timer.setup_start_perf)
        return device

    def destroy_distributed(self):
        adapter = sys.modules.get("hyper_parallel.integration.veomni")
        if adapter is not None and (
            self.args.model.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2"
            or self.args.model.optimizer.type == "hyper_muon"
        ):
            from ..checkpoint.dcp_checkpointer import DistributedCheckpointer

            # Checkpoint conversion still needs the bindings until all saves finish.
            try:
                DistributedCheckpointer.wait_for_pending_save()
            finally:
                adapter.remove_hyper_parallel_patch()

        if not dist.is_available() or not dist.is_initialized():
            return

        backend = dist.get_backend()
        helper.empty_cache()
        dist.barrier()

        if is_nccl_backend(backend) and os.getenv("VEOMNI_DESTROY_NCCL_ON_EXIT", "0") != "1":
            logger.info_rank0(
                "Skipping explicit NCCL process-group destroy on normal trainer exit. "
                "Set VEOMNI_DESTROY_NCCL_ON_EXIT=1 to restore the previous teardown behavior."
            )
            return

        synchronize()
        dist.destroy_process_group()
        clear_parallel_state()

    def _build_model_runtime(self, model_name: str = "base") -> VeOmniModelRuntime:
        """Build this job's model under ``model_name``'s ParallelState.

        Defaults to ``"base"`` — the single-model name. A trainer that holds
        more than one model (DPO's policy) passes a distinct name so each
        runtime registers its own mesh.

        Returns it already built — meta-init, freeze, parallelize and optimizer
        included. A model whose build differs (see :class:`VLMModelRuntime`)
        overrides that step on a runtime subclass returned from here, rather
        than resequencing the build from the trainer.
        """
        return VeOmniModelRuntime(
            self.args.model,
            model_name=model_name,
            train=self.args.train,
        )

    def _build_lr_scheduler(self):
        """Size the run, then let the model schedule over it.

        The step count is job-bound — it needs the dataset length and the epoch
        count — so the model takes the number rather than deriving it.
        """
        self.model._build_lr_scheduler(self.args.train_steps * self.args.train.num_train_epochs)

    def _build_data_transform(self):
        self.data_transform = build_data_transform(
            self.args.data.data_type,
            tokenizer=self.model.tokenizer,
            chat_template=self.model.chat_template,
            max_seq_len=self.args.data.max_seq_len,
            text_keys=self.args.data.text_keys,
        )

    def _build_dataset(self):
        with track_active_dataloader_init():
            args: VeOmniArguments = self.args
            # Build dataset
            self.train_dataset = build_dataset(
                dataset_name=args.data.dataset_name,
                transform=self.data_transform,
                seed=args.train.seed,
                shuffle=args.data.dataloader.shuffle,
                **asdict(args.data),
            )
            dataset_length = None if not hasattr(self.train_dataset, "__len__") else len(self.train_dataset)
            if args.data.datasets_type == "mapping":
                dataset_length = dataset_length / args.model.accelerator.dp_size
            args.compute_train_steps(dataset_length)
            self.train_steps = args.train_steps

    def _build_collate_fn(self):
        seq_classification = self.args.data.data_type == "classification"
        pad_to_length = self.args.train.pad_to_length
        self.collate_fn = MainCollator(
            pad_to_length=pad_to_length,
            seq_classification=seq_classification,
        )

    def _build_dataloader(self):
        with track_active_dataloader_init():
            args: VeOmniArguments = self.args
            dataloader_kwargs = asdict(args.data.dataloader)
            dataloader_type = dataloader_kwargs.pop("type")
            dataloader_kwargs.pop("use_background_prefetcher", None)
            self.train_dataloader = build_dataloader(
                dataloader_type=dataloader_type,
                dataset=self.train_dataset,
                micro_batch_size=args.train.micro_batch_size,
                global_batch_size=args.train.global_batch_size,
                dataloader_batch_size=args.train.dataloader_batch_size,
                max_seq_len=args.data.max_seq_len,
                train_steps=args.train_steps,
                bsz_warmup_ratio=args.train.bsz_warmup_ratio,
                bsz_warmup_init_mbtoken=args.train.bsz_warmup_init_mbtoken,
                dyn_bsz=args.train.dyn_bsz,
                dyn_bsz_runtime=args.train.dyn_bsz_runtime,
                dyn_bsz_count_mode=args.train.dyn_bsz_count_mode,
                dyn_bsz_physical_overflow_ratio=args.train.dyn_bsz_physical_overflow_ratio,
                dyn_bsz_buffer_size=args.data.dyn_bsz_buffer_size,
                seed=args.train.seed,
                collate_fn=self.collate_fn,
                save_steps=args.train.checkpoint.save_steps,
                hf_save_steps=args.train.checkpoint.hf_save_steps,
                save_hf_weights=args.train.checkpoint.save_hf_weights,
                save_epochs=args.train.checkpoint.save_epochs,
                **dataloader_kwargs,
            )

    def _build_training_context(self, model) -> None:
        """Build fwd/bwd contexts from this model's offload config.

        Async activation offload uses per-module ``saved_tensors_hooks`` (applied
        before FSDP sharding), so the trainer-level contexts are ``nullcontext``.
        Sync offload still wraps the step in ``saved_tensors_hooks``; its knobs
        live on the runtime, not the job args.
        """
        accelerator = model.args.accelerator
        offload_config = _resolve_model_offload_config(model)

        if offload_config.enable_async_activation:
            from contextlib import nullcontext

            self.model_fwd_context, self.model_bwd_context = nullcontext(), nullcontext()
            return
        enable_gc = bool(accelerator.gradient_checkpointing.enable)
        self.model_fwd_context, self.model_bwd_context = build_activation_offloading_context(
            offload_config.enable_activation,
            enable_gc,
            offload_config.activation_gpu_limit,
        )

    def _init_callbacks(self, trainer=None):
        """Initialize callbacks. ``trainer`` is who they bind to; defaults to ``self``."""
        trainer = self if trainer is None else trainer
        self.environ_meter_callback = EnvironMeterCallback(trainer)
        self.tqdm_callback = TqdmCallback(trainer)
        self.wandb_callback = WandbTraceCallback(trainer)
        self.tensorboard_callback = TensorBoardTraceCallback(trainer)
        self.profile_callback = ProfileTraceCallback(trainer)
        self.checkpoint_callback = CheckpointCallback(trainer)
        self.global_state_callback = GlobalStateCallback(trainer)
        self.evaluate_callback = EvaluateCallback(trainer)
        self.moe_monitor_callback = MoERouterMonitorCallback(trainer)
        self.channel_loss_callback = ChannelLossCallback(trainer)
        # Ordered dispatch list. Callbacks own their ParallelState explicitly:
        # each captured it at construction (``Callback.parallel_state``), and
        # ChannelLossComputer receives that same cached state. Shared objects
        # (EnvironMeter, DCP checkpointer) are handed the state directly, so
        # no ambient ``use_parallel_state`` scope is needed around hook dispatch.
        #
        # Compute channel-loss and MoE metrics after the meter resets the step
        # metrics and before Wandb reads them.
        self._callbacks = [
            self.environ_meter_callback,
            self.tqdm_callback,
            self.channel_loss_callback,
            self.profile_callback,
            # Save before rank-local MoE image generation and logging.
            # Weights first, then the cursor: at resume the DCP load frees its
            # materialization buffers before the dataloader prefetches, and at
            # save a crash between the two leaves weights whose trainer state is
            # merely absent, which resumes with a warning. Assets + DCP + HF
            # share CheckpointCallback so the sidecar export runs before load.
            self.checkpoint_callback,
            self.global_state_callback,
            self.moe_monitor_callback,
            self.wandb_callback,
            self.tensorboard_callback,
            self.evaluate_callback,
        ]
        self.state = TrainerState()
        self.state.startup_timing = get_active_startup_timer()

    def load(self) -> None:
        """Resume this job's model.

        The fan-out is the point: a trainer holding a second model (a DPO
        reference, a distillation teacher) extends this to load both, and the
        callback that triggers it keeps knowing only *when*. Extra state is
        restored inside the checkpoint manager; job cursor lives on
        ``GlobalStateCallback``.
        """
        self.model.load()

    def save_dcp(self, state: TrainerState) -> None:
        """Write this job's resumable checkpoint for ``state.global_step``."""
        self.model.save_dcp(state)

    def save_hf_or_lora(self, state: TrainerState, stage: str = "step_end") -> None:
        """Export this job's weights in whichever format the model was trained in."""
        self.model.save_hf_or_lora(state, stage=stage)

    def wait_for_pending_save(self) -> None:
        """Drain this job's in-flight async checkpoint writes, if any."""
        self.model.wait_for_pending_save()

    def save_model_assets(self) -> None:
        """Write this job's tokenizer/config sidecars.

        The fan-out is the point: a trainer holding a second model extends this
        to export both, and the callback that triggers it keeps knowing only *when*.
        """
        self.model.save_model_assets()

    def on_train_begin(self):
        self._train_start_perf = time.perf_counter()
        for callback in self._callbacks:
            callback.on_train_begin(self.state)

    def on_train_end(self):
        for callback in self._callbacks:
            callback.on_train_end(self.state)

    def on_epoch_begin(self):
        for callback in self._callbacks:
            callback.on_epoch_begin(self.state)

    def on_epoch_end(self):
        for callback in self._callbacks:
            callback.on_epoch_end(self.state)

    def on_step_begin(self, micro_batches=None, **kwargs):
        for callback in self._callbacks:
            callback.on_step_begin(self.state, micro_batches=micro_batches, **kwargs)

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None, aux_metrics=None):
        startup = getattr(self.state, "startup_timing", None)
        if startup is not None and getattr(startup, "first_step_warmup_s", None) is None:
            start_perf = getattr(self, "_train_start_perf", None)
            if start_perf is not None and hasattr(startup, "record_first_step_done"):
                startup.record_first_step_done(start_perf)
        for callback in self._callbacks:
            callback.on_step_end(
                self.state, loss=loss, loss_dict=loss_dict, grad_norm=grad_norm, aux_metrics=aux_metrics
            )

    def preforward(self, micro_batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Preprocess micro batches before forward pass.

        Tensors are moved to ``self.device`` non-blockingly. Nested dicts
        (e.g. ``multimodal_metadata`` emitted by ``PackingCollator``) are
        recursed so inner tensor values land on the device too; Python ints
        / lists / etc. pass through unchanged.
        """

        def _to_device(v: Any) -> Any:
            if isinstance(v, torch.Tensor):
                return v.to(self.device, non_blocking=True)
            if isinstance(v, dict):
                return {k: _to_device(vv) for k, vv in v.items()}
            return v

        micro_batch = {k: _to_device(v) for k, v in micro_batch.items()}
        if getattr(self, "LOG_SAMPLE", True):
            helper.print_example(example=micro_batch, rank=self.args.train.local_rank)
            self.LOG_SAMPLE = False
        return micro_batch

    def postforward(
        self, outputs: ModelOutput, micro_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Postprocess model outputs after forward pass.

        Returns the backward scalar, the losses behind it, and any diagnostics the
        forward asked to have logged. The diagnostics travel in their own dict
        because ``loss_dict`` carries a reduction contract they do not share:
        ``mean_global_loss`` has already scaled each loss by its share of the
        step's tokens, so summing that dict is the last step of a global token
        mean. A metric folded in would inherit that summation, and anything later
        taking ``sum(loss_dict.values())`` would train on it.
        """
        zero_token_flags = getattr(self, "_zero_token_nonzero_loss", None)
        loss_kwargs: Dict[str, Any] = {}
        if zero_token_flags is not None:
            loss_kwargs["zero_token_error_flags"] = zero_token_flags
        loss_dict: Dict[str, torch.Tensor] = mean_global_loss(
            outputs.loss,
            self.micro_batch_token_len,
            self.micro_batches_token_len,
            getattr(self, "global_micro_batches_token_len", None),
            **loss_kwargs,
        )
        loss = torch.stack(list(loss_dict.values())).sum()
        aux_metrics: Dict[str, torch.Tensor] = {}
        # ``getattr`` rather than attribute access: most model outputs in the repo
        # have no such field.
        reported = getattr(outputs, "aux_metrics", None)
        if reported:
            # Separate dicts keep a metric out of the objective, but not out of the
            # ``training/`` namespace that ``EnvironMeterCallback`` publishes both
            # of them into, where every consumer keys on the name alone. A clash
            # there is silent in either direction: it overwrites the loss or
            # callback-owned metric it shadows, or is itself overwritten and never
            # reported -- see ``RESERVED_TRAINING_METRIC_NAMES``.
            collisions = sorted(reported.keys() & (loss_dict.keys() | RESERVED_TRAINING_METRIC_NAMES))
            if collisions:
                raise ValueError(
                    f"aux_metrics keys {collisions} are already reported under "
                    f"training/. Loss keys {sorted(loss_dict.keys())} and the names "
                    f"callbacks own {sorted(RESERVED_TRAINING_METRIC_NAMES)} are "
                    "reserved: rename the auxiliary metric."
                )
            # Detach here so a metric that still carries a graph cannot keep it
            # alive for the step; ``train_step`` reduces the values across micro
            # batches.
            aux_metrics = {key: value.detach() for key, value in reported.items()}
        return loss, loss_dict, aux_metrics

    def forward_backward_step(
        self, micro_batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        channel_loss_callback = getattr(self, "channel_loss_callback", None)
        micro_step_context = (
            channel_loss_callback.micro_step_context(self.state, micro_batch)
            if channel_loss_callback is not None
            else nullcontext()
        )
        with micro_step_context:
            micro_batch = self.preforward(micro_batch)
            if channel_loss_callback is not None:
                channel_loss_callback.strip_model_inputs(micro_batch)

            channel_forward_context = (
                channel_loss_callback.model_forward_context() if channel_loss_callback is not None else nullcontext()
            )
            with torch.profiler.record_function("veomni/forward_mb"):
                with (
                    use_parallel_state(self.model.parallel_state),
                    self.model_fwd_context,
                    set_batch_invariant_mode(self.args.train.enable_batch_invariant_mode),
                    channel_forward_context,
                ):
                    outputs: ModelOutput = self.model(**micro_batch, use_cache=False)

                with use_parallel_state(self.model.parallel_state):
                    loss, loss_dict, aux_metrics = self.postforward(outputs, micro_batch)

            with (
                torch.profiler.record_function("veomni/backward_mb"),
                use_parallel_state(self.model.parallel_state),
                self.model_bwd_context,
                set_batch_invariant_mode(self.args.train.enable_batch_invariant_mode),
            ):
                loss.backward()

            del micro_batch
            return loss, loss_dict, aux_metrics

    def model_reshard(self, micro_step: int, num_micro_steps: int, model=None):
        """Reshard model after backward pass."""
        args: VeOmniArguments = self.args
        model = self.model if model is None else model
        # `fsdp_mode == "fsdp2"` does not imply this model was actually wrapped:
        # `fsdp_config.extra_parallel_only` returns through
        # `_finish_without_fsdp_wrap`, and the method below lives on the wrap. Ask
        # the model, not the config, or generic text/VLM training raises
        # `AttributeError` before the first forward.
        if (
            args.model.accelerator.fsdp_config.fsdp_mode in ("fsdp2", "hyper_fsdp2")
            and not args.model.accelerator.fsdp_config.reshard_after_backward
            and num_micro_steps > 1
            and hasattr(model, "set_reshard_after_backward")
        ):
            if micro_step == 0:
                model.set_reshard_after_backward(False)
            elif micro_step == num_micro_steps - 1:
                model.set_reshard_after_backward(True)

    def _configure_hsdp_allreduce(self, micro_step: int, num_micro_steps: int, model=None):
        args: VeOmniArguments = self.args
        model = self.model if model is None else model
        if (
            args.model.accelerator.fsdp_config.fsdp_mode in ("fsdp2", "hyper_fsdp2")
            and args.model.accelerator.dp_replicate_size > 1
            and num_micro_steps > 1
            and hasattr(model, "set_requires_all_reduce")
        ):
            if micro_step == 0:
                model.set_requires_all_reduce(False)
            elif micro_step == num_micro_steps - 1:
                model.set_requires_all_reduce(True)

    def _reset_async_activation_offload_if_enabled(self, model) -> None:
        if _resolve_model_offload_config(model).enable_async_activation:
            reset_async_activation_offload(model)

    def sync_before_train_step(self):
        if self.args.train.sync_each_train_step:
            synchronize()

    def train_step(
        self,
        data_iterator: Any,
    ) -> Dict[str, float]:
        # Fetch first: an iterator that runs dry before ``train_steps`` raises
        # here, and must not leave a step counted that never ran.
        self.state.phase = "dataloader"
        data_start = time.perf_counter()
        with torch.profiler.record_function("veomni/data_wait"):
            micro_batches: List[Dict[str, Any]] = next(data_iterator)
        data_wait_s = time.perf_counter() - data_start
        self.state.global_step += 1
        step_timing: Dict[str, float] = {"data_wait_s": data_wait_s}
        self.state.step_timing = step_timing

        self._reset_async_activation_offload_if_enabled(self.model)
        self.on_step_begin(micro_batches=micro_batches)

        # Forward and backward for each micro batch
        self.state.phase = "fwd_bwd"
        stage_timer = _StepStageTimer()
        self.sync_before_train_step()

        total_loss_acc: Any = None
        total_loss_dict_acc: Dict[str, Any] = {}
        total_aux_acc: Dict[str, Any] = {}
        self._zero_token_nonzero_loss: Dict[str, torch.Tensor] = {}

        # token num for fixed_ce_loss in postforward
        self.micro_batches_token_len = count_loss_token(micro_batches)
        self.global_micro_batches_token_len = reduce_global_loss_token(self.micro_batches_token_len)
        num_micro_steps = len(micro_batches)
        # forward and backward pass with gradient_accumulationsteps
        with torch.profiler.record_function("veomni/forward_backward"):
            for micro_step, micro_batch in enumerate(micro_batches):
                mark_compile_step_begin(getattr(self.model, "_veomni_compile_uses_cuda_graphs", False))
                self.model_reshard(micro_step, num_micro_steps)
                self._configure_hsdp_allreduce(micro_step, num_micro_steps)
                loss: torch.Tensor
                loss_dict: Dict[str, torch.Tensor]
                aux_metrics: Dict[str, torch.Tensor]
                # token num for fixed_ce_loss in postforward
                self.micro_batch_token_len = count_loss_token(micro_batch)
                loss, loss_dict, aux_metrics = self.forward_backward_step(micro_batch)

                total_loss_acc = _accumulate_step_scalar(total_loss_acc, loss)
                for k, v in loss_dict.items():
                    total_loss_dict_acc[k] = _accumulate_step_scalar(total_loss_dict_acc.get(k), v)
                for k, v in aux_metrics.items():
                    total_aux_acc[k] = _accumulate_step_scalar(total_aux_acc.get(k), v)

        stage_timer.mark_fwd_bwd_end()
        total_loss, total_loss_dict, total_aux_metrics = _materialize_step_metrics(
            total_loss_acc,
            total_loss_dict_acc,
            total_aux_acc,
            zero_token_error_flags=self._zero_token_nonzero_loss,
        )

        # Gradient clipping and optimizer/scheduler step
        self.state.phase = "optimizer"
        stage_timer.mark_optim_start()
        with torch.profiler.record_function("veomni/clip_grad_norm"):
            grad_norm = self.model.clip_grad_norm()

        with torch.profiler.record_function("veomni/optimizer_step"):
            self.model.optimizer.step()
            self.model.lr_scheduler.step()
            self.model.optimizer.zero_grad()

        stage_timer.mark_optim_end()
        fwd_bwd_s, optim_s = stage_timer.resolve()

        step_timing["fwd_bwd_s"] = fwd_bwd_s
        step_timing["optim_s"] = optim_s
        step_timing["step_compute_s"] = data_wait_s + fwd_bwd_s + optim_s

        self.state.phase = "step_end"
        self.on_step_end(
            loss=total_loss,
            loss_dict=total_loss_dict,
            grad_norm=grad_norm,
            aux_metrics=mean_aux_metrics(total_aux_metrics, num_micro_steps),
        )

    def train(self):
        args: VeOmniArguments = self.args
        if getattr(self, "state", None) is None:
            self.state = TrainerState()
        self.state.phase = "train_begin"
        self.on_train_begin()
        logger.info(
            f"Rank{args.train.local_rank} Start training. "
            f"Start step: {self.start_step}. "
            f"Train steps: {args.train_steps}. "
            f"Start epoch: {self.start_epoch}. "
            f"Train epochs: {args.train.num_train_epochs}."
        )

        for epoch in range(self.start_epoch, args.train.num_train_epochs):
            if hasattr(self.train_dataloader, "set_epoch"):
                self.train_dataloader.set_epoch(epoch)
            self.state.epoch = epoch

            self.on_epoch_begin()

            # Create a batch generator
            self.data_iterator = VeOmniIter(
                self.train_dataloader, use_background_prefetcher=args.data.dataloader.use_background_prefetcher
            )

            for _ in range(self.start_step, args.train_steps):
                try:
                    self.train_step(self.data_iterator)
                except StopIteration:
                    logger.info(f"epoch:{epoch} Dataloader finished with drop_last {args.data.dataloader.drop_last}")
                    break

            self.state.phase = "epoch_end"
            self.on_epoch_end()

            self.start_step = 0

            helper.print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")

            if args.data.dataloader.use_background_prefetcher:
                self.data_iterator.stop()

        self.state.phase = "train_end"
        self.on_train_end()

        if "data_iterator" in locals() and args.data.dataloader.use_background_prefetcher:
            self.data_iterator.stop()

        synchronize()

        self.destroy_distributed()
