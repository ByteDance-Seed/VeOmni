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

import sys
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

import torch

from ..arguments import DataArguments, ModelArguments, TrainingArguments, VeOmniArguments
from ..data import MainCollator, build_data_transform
from ..distributed.parallel_state import get_parallel_state, use_parallel_state
from ..distributed.torch_compile import (
    CompileConfig,
    mark_compile_step_begin,
    validate_compile_runtime,
)
from ..models import build_foundation_model
from ..models.model_runtime import VeOmniModelRuntime
from ..utils import helper
from ..utils.device import get_device_type, synchronize
from ..utils.loss_utils import count_loss_token, reduce_global_loss_token
from ..utils.model_utils import pretty_print_trainable_parameters
from .base import (
    BaseTrainer,
    VeOmniIter,
    _accumulate_step_scalar,
    _materialize_step_metrics,
    mean_aux_metrics,
)
from .callbacks import TrainerState, write_crash_snapshot


logger = helper.create_logger(__name__)


def _get_vlm_visual_module(model):
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        base_model = get_base_model()
        if base_model is not model:
            return _get_vlm_visual_module(base_model)

    # VLM wrappers are not consistent across model families and transformers
    # versions. Qwen uses `visual`, while Gemma 3 uses `vision_tower`.
    for module_name in ("visual", "vision_tower"):
        visual = getattr(model, module_name, None)
        if visual is not None:
            return visual

    inner_model = getattr(model, "model", None)
    if inner_model is not None and inner_model is not model:
        return _get_vlm_visual_module(inner_model)

    return None


@dataclass
class VLMTrainingArguments(TrainingArguments):
    freeze_vit: bool = field(
        default=False,
        metadata={"help": "Whether to freeze ViT parameters during full tuning; ignored when LoRA is enabled."},
    )
    freeze_audio_tower: bool = field(
        default=False,
        metadata={"help": "Whether to freeze audio tower parameters during full tuning; ignored with LoRA."},
    )
    vit_lr: float = field(
        default=1e-6,
        metadata={"help": "Maximum learning rate for vit parameters."},
    )

    freeze_ple_embeddings: bool = field(
        default=False,
        metadata={
            "help": (
                "Freeze Qwen4-Exp PLE n-gram embedding tables. The forward lookup still "
                "reads them, but they are excluded from the optimizer and Adam states."
            )
        },
    )
    frozen_ple_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Training-time dtype for frozen PLE tables: float32 or bfloat16. Requires freeze_ple_embeddings=true."
            )
        },
    )

    def __post_init__(self):
        """Validate VLM freeze settings and initialize inherited training options."""
        from ..models.frozen_ple import validate_frozen_ple_config

        validate_frozen_ple_config(self.freeze_ple_embeddings, self.frozen_ple_dtype)
        super().__post_init__()


@dataclass
class VLMMDataArguments(DataArguments):
    supports_torch_compile = True
    mm_configs: Optional[Dict] = field(
        default_factory=dict,
        metadata={"help": "Config for multimodal input."},
    )


@dataclass
class VLMMModelArguments(ModelArguments):
    encoder_data_balance: Optional[bool] = field(
        default=False, metadata={"help": "Whether to balance encoder data for qwen3-vl model"}
    )
    encoder_data_balance_sorting_algo: Optional[str] = field(
        default="post_mbs_balancing_greedy_without_pad",
        metadata={
            "help": "The sorting algorithm of encoder data balance. All viable algorithms are defined in "
            "veomni/utils/data_balance/balance_sorting_algo.py, SORTING_ALGO_FUNC"
        },
    )


@dataclass
class VeOmniVLMArguments(VeOmniArguments):
    model: "VLMMModelArguments" = field(default_factory=VLMMModelArguments)
    data: "VLMMDataArguments" = field(default_factory=VLMMDataArguments)
    train: "VLMTrainingArguments" = field(default_factory=VLMTrainingArguments)


class VLMModelRuntime(VeOmniModelRuntime):
    """A VLM: encoder-aware build, tower freezing, and a separate ViT learning rate."""

    def _build_model(self):
        args: VLMMModelArguments = self.args
        logger.info_rank0("Build model")
        self.model = build_foundation_model(
            config_path=args.config_path,
            weights_path=args.model_path,
            torch_dtype="float32" if args.accelerator.fsdp_config.mixed_precision.enable else "bfloat16",
            init_device=args.accelerator.init_device,
            encoder_data_balance=args.encoder_data_balance,
            encoder_data_balance_sorting_algo=args.encoder_data_balance_sorting_algo,
            ops_implementation=args.ops_implementation,
            config_kwargs=args.model_config,
        )
        self.model_config = self.model.config
        self._validate_torch_compile()

    def _validate_torch_compile(self):
        accelerator = self.args.accelerator
        if not accelerator.torch_compile.enable:
            return

        compile_config = CompileConfig(
            **{field.name: getattr(accelerator.torch_compile, field.name) for field in fields(CompileConfig)}
        )
        parallel_state = get_parallel_state()
        validate_compile_runtime(
            compile_config,
            device_type=get_device_type(),
            fsdp_enabled=parallel_state.fsdp_enabled,
            fsdp_mode=parallel_state.dp_mode,
            any_extra_parallel_enabled=parallel_state.any_extra_parallel_enabled,
            enable_reshard_after_forward=accelerator.fsdp_config.reshard_after_forward,
            sequence_parallel_enabled=parallel_state.sp_enabled,
            async_parallel_enabled=bool(accelerator.enable_async),
        )

    def _freeze_model_module(self):
        train_args: VLMTrainingArguments = self.train_args
        model_config = self.model_config
        lora_enabled = bool(self.args.lora_config)
        is_omni = model_config.model_type in ("qwen2_5_omni", "qwen3_omni_moe")
        if is_omni:
            self.model.disable_talker()

        if lora_enabled:
            self._setup_lora()

        # transformers 5.23.0 inserted `*ThinkerModel` between the thinker and its
        # towers, so the visual/audio modules now hang off `thinker.model.`, not
        # `thinker.` directly. Resolve once and reuse.
        omni_visual = self.model.thinker.model.visual if is_omni else None
        omni_audio_tower = self.model.thinker.model.audio_tower if is_omni else None
        visual = omni_visual if is_omni else _get_vlm_visual_module(self.model)

        # LoRA setup is authoritative for trainability. It already freezes every
        # untargeted parameter, so the legacy tower flags apply only to full tuning.
        if not lora_enabled:
            if train_args.freeze_vit:
                if is_omni:
                    omni_visual.requires_grad_(False)
                    # Preserve the existing full-tuning policy: freeze the
                    # visual backbone while continuing to train the merger.
                    omni_visual.merger.requires_grad_(True)
                else:
                    # Resolve both flat and nested visual-module layouts to cover
                    # both the plain `model.visual` shape and Qwen3.5-VL's nested
                    # layout.
                    if visual is None:
                        raise AttributeError(f"Cannot find visual module for model_type={model_config.model_type}.")
                    visual.requires_grad_(False)

            if train_args.freeze_audio_tower and is_omni:
                omni_audio_tower.requires_grad_(False)
                # Qwen2.5-Omni uses audio_tower.proj; Qwen3-Omni-MoE uses audio_tower.proj1.
                audio_proj = getattr(omni_audio_tower, "proj1", None) or omni_audio_tower.proj
                audio_proj.requires_grad_(True)

        if getattr(train_args, "freeze_ple_embeddings", False):
            from ..models.frozen_ple import freeze_ple_embeddings, validate_frozen_ple_config

            validate_frozen_ple_config(
                train_args.freeze_ple_embeddings,
                train_args.frozen_ple_dtype,
                enable_fsdp_offload=self.args.accelerator.fsdp_config.offload,
            )

            count = freeze_ple_embeddings(self.model)
            logger.info_rank0("Frozen PLE: %d tables", count)

        pretty_print_trainable_parameters(self.model)
        helper.print_device_mem_info("VRAM usage after building model")

    def _build_optimizer(self, param_groups=None):
        if getattr(self.train_args, "freeze_ple_embeddings", False):
            from ..models.frozen_ple import prepare_ple_storage
            from ..utils.device import get_device_type

            # Parallelization can upcast frozen parameters. Apply the requested
            # table dtype after wrapping/loading and before optimizer construction.
            prepare_ple_storage(self.model, self.train_args.frozen_ple_dtype, expected_device=get_device_type())

        if param_groups is not None:
            return super()._build_optimizer(param_groups=param_groups)

        model_config = self.model_config
        is_omni = model_config.model_type in ("qwen2_5_omni", "qwen3_omni_moe")
        visual = self.model.thinker.model.visual if is_omni else _get_vlm_visual_module(self.model)
        visual_param_ids = {id(param) for param in visual.parameters()} if visual is not None else set()

        vit_params, other_params = [], []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if id(param) in visual_param_ids or (visual is None and "visual" in name):
                    vit_params.append(param)
                else:
                    other_params.append(param)

        # Only create groups that have trainable params. An empty visual group
        # has no optimizer state under DCP and would raise
        # KeyError: 'betas' on the first step after resume.
        param_groups = []
        if vit_params:
            param_groups.append({"params": vit_params, "lr": self.train_args.vit_lr})
        if other_params:
            param_groups.append({"params": other_params, "lr": self.args.optimizer.lr})

        return super()._build_optimizer(param_groups=param_groups)


class VLMTrainer:
    def __init__(self, args: VeOmniVLMArguments):
        if (
            args.model.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2"
            or args.model.optimizer.type == "hyper_muon"
            or sys.modules.get("hyper_parallel.integration.veomni") is not None
        ):
            try:
                from hyper_parallel.integration.veomni import apply_hyper_parallel_patch
            except ModuleNotFoundError as exc:
                if exc.name != "hyper_parallel":
                    raise
                raise ImportError(
                    "HyperParallel is required for the selected backend. Add `--extra hyper` to your uv sync command."
                ) from exc
            apply_hyper_parallel_patch(args.model)
        # BaseTrainer.__init__ is NOT called here; we call its private
        # helpers one-by-one so the sequence is explicit.
        self.base = BaseTrainer.__new__(BaseTrainer)
        self.base.args = args

        self.base.device = self.base._setup(args)  # registers ParallelState("base") before seed
        self.base.model = self._build_model_runtime()

        with use_parallel_state(self.base.model.parallel_state):
            # rewrite build_data_transform to support multimodal transform
            self._build_data_transform()
            self.base._build_dataset()
            # rewrite build_collate_fn to support multimodal collate_fn
            self._build_collate_fn()
            self.base._build_dataloader()
        self.base._build_lr_scheduler()
        self.base._build_training_context(self.base.model)
        self.base._owner_trainer_class = type(self).__name__
        self.base._init_callbacks()

    def _build_model_runtime(self) -> VLMModelRuntime:
        """Build (and own) this job's VLM. Override to swap in another runtime."""
        return VLMModelRuntime(
            self.base.args.model,
            "base",
            train=self.base.args.train,
        )

    def _build_data_transform(self):
        args: VeOmniVLMArguments = self.base.args
        model_type = self.base.model.model_config.model_type

        self.base.data_transform = build_data_transform(
            model_type,
            processor=self.base.model.processor,
            chat_template=self.base.model.chat_template,
            position_id_func=self.base.model.unwrapped_module.get_position_id_func(),
            max_seq_len=args.data.max_seq_len,
            **args.data.mm_configs,
        )

    def _build_collate_fn(self):
        model = self.base.model.unwrapped_module
        # The model owns its modality-specific collate topology — mirrors
        # get_position_id_func. Both hooks are optional capabilities: text
        # models / pipelines that don't wire them simply fall back (the ViT
        # forward keeps its in-forward derivation; see multimodal_metadata.md).
        #   * get_extra_collate_infos() — extra collate rules (e.g. omni audio
        #     feature tensors); replaces the former model_type hardcode here.
        #   * get_metadata_collate_func() — picklable CPU-side hook the collator
        #     runs after SP padding to derive multimodal_metadata.
        get_extra_infos = getattr(model, "get_extra_collate_infos", None)
        data_collate_info = get_extra_infos() if get_extra_infos is not None else {}
        get_metadata_func = getattr(model, "get_metadata_collate_func", None)
        metadata_collate_func = get_metadata_func() if get_metadata_func is not None else None

        seq_classification = self.base.args.data.data_type == "classification"
        pad_to_length = self.base.args.train.pad_to_length
        self.base.collate_fn = MainCollator(
            pad_to_length=pad_to_length,
            seq_classification=seq_classification,
            data_collate_info=data_collate_info,
            metadata_collate_func=metadata_collate_func,
        )

    def on_train_begin(self):
        self.base.on_train_begin()

    def on_train_end(self):
        self.base.on_train_end()

    def on_epoch_begin(self):
        self.base.on_epoch_begin()

    def on_epoch_end(self):
        self.base.on_epoch_end()

    def on_step_begin(self, micro_batches=None):
        self.base.on_step_begin(micro_batches=micro_batches)

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None, aux_metrics=None):
        self.base.on_step_end(loss=loss, loss_dict=loss_dict, grad_norm=grad_norm, aux_metrics=aux_metrics)

    def train_step(
        self,
        data_iterator: Any,
    ) -> Dict[str, float]:
        self.base.state.global_step += 1
        self.base.state.phase = "dataloader"
        data_start = time.perf_counter()
        with torch.profiler.record_function("veomni/data_wait"):
            micro_batches: List[Dict[str, Any]] = next(data_iterator)
        data_wait_s = time.perf_counter() - data_start
        step_timing: Dict[str, float] = {"data_wait_s": data_wait_s}
        self.base.state.step_timing = step_timing

        self.base._reset_async_activation_offload_if_enabled(self.base.model)
        self.on_step_begin(micro_batches=micro_batches)

        # Forward and backward for each micro batch
        self.base.state.phase = "fwd_bwd"
        fwd_bwd_start = time.perf_counter()
        self.base.sync_before_train_step()

        total_loss_acc: Any = None
        total_loss_dict_acc: Dict[str, Any] = {}
        total_aux_acc: Dict[str, Any] = {}

        # token num for fixed_ce_loss in postforward
        self.base.micro_batches_token_len = count_loss_token(micro_batches)
        self.base.global_micro_batches_token_len = reduce_global_loss_token(self.base.micro_batches_token_len)
        num_micro_steps = len(micro_batches)
        # forward and backward pass with gradient_accumulationsteps
        with torch.profiler.record_function("veomni/forward_backward"):
            for micro_step, micro_batch in enumerate(micro_batches):
                self._active_micro_batch = micro_batch
                self.base._active_micro_batch = micro_batch
                mark_compile_step_begin(getattr(self.base.model, "_veomni_compile_uses_cuda_graphs", False))
                self.base.model_reshard(micro_step, num_micro_steps)
                self.base._configure_hsdp_allreduce(micro_step, num_micro_steps)
                loss: torch.Tensor
                loss_dict: Dict[str, torch.Tensor]
                aux_metrics: Dict[str, torch.Tensor]
                # token num for fixed_ce_loss in postforward
                self.base.micro_batch_token_len = count_loss_token(micro_batch)
                loss, loss_dict, aux_metrics = self.base.forward_backward_step(micro_batch)

                total_loss_acc = _accumulate_step_scalar(total_loss_acc, loss)
                for k, v in loss_dict.items():
                    total_loss_dict_acc[k] = _accumulate_step_scalar(total_loss_dict_acc.get(k), v)
                for k, v in aux_metrics.items():
                    total_aux_acc[k] = _accumulate_step_scalar(total_aux_acc.get(k), v)

        self._active_micro_batch = None
        self.base._active_micro_batch = None
        fwd_bwd_s = time.perf_counter() - fwd_bwd_start

        # Gradient clipping and optimizer/scheduler step
        self.base.state.phase = "optimizer"
        optim_start = time.perf_counter()
        with torch.profiler.record_function("veomni/clip_grad_norm"):
            grad_norm = self.base.model.clip_grad_norm()

        with torch.profiler.record_function("veomni/optimizer_step"):
            self.base.model.optimizer.step()
            self.base.model.lr_scheduler.step()
            self.base.model.optimizer.zero_grad()

        total_loss, total_loss_dict, total_aux_metrics = _materialize_step_metrics(
            total_loss_acc, total_loss_dict_acc, total_aux_acc
        )
        optim_s = time.perf_counter() - optim_start

        step_timing["fwd_bwd_s"] = fwd_bwd_s
        step_timing["optim_s"] = optim_s
        step_timing["step_compute_s"] = data_wait_s + fwd_bwd_s + optim_s

        self.base.state.phase = "step_end"
        self.on_step_end(
            loss=total_loss,
            loss_dict=total_loss_dict,
            grad_norm=grad_norm,
            aux_metrics=mean_aux_metrics(total_aux_metrics, num_micro_steps),
        )

    def train(self):
        args: VeOmniVLMArguments = self.base.args
        if getattr(self.base, "state", None) is None:
            self.base.state = TrainerState()
        try:
            self.base.state.phase = "train_begin"
            self.on_train_begin()
            logger.info(
                f"Rank{args.train.local_rank} Start training. "
                f"Start step: {self.base.start_step}. "
                f"Train steps: {args.train_steps}. "
                f"Start epoch: {self.base.start_epoch}. "
                f"Train epochs: {args.train.num_train_epochs}."
            )

            for epoch in range(self.base.start_epoch, args.train.num_train_epochs):
                if hasattr(self.base.train_dataloader, "set_epoch"):
                    self.base.train_dataloader.set_epoch(epoch)
                self.base.state.epoch = epoch

                self.on_epoch_begin()

                # Create a batch generator
                self.base.data_iterator = VeOmniIter(
                    self.base.train_dataloader,
                    use_background_prefetcher=args.data.dataloader.use_background_prefetcher,
                )

                for step in range(self.base.start_step, args.train_steps):
                    self.base.state.curr_step = step
                    try:
                        self.train_step(self.base.data_iterator)
                    except StopIteration:
                        logger.info(
                            f"epoch:{epoch} Dataloader finished with drop_last {args.data.dataloader.drop_last}"
                        )
                        break

                self.base.state.phase = "epoch_end"
                self.on_epoch_end()

                self.base.start_step = 0
                helper.print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")
                if args.data.dataloader.use_background_prefetcher:
                    self.base.data_iterator.stop()

            self.base.state.phase = "train_end"
            self.on_train_end()
        except BaseException as exc:
            write_crash_snapshot(self, exc)
            raise

        if args.data.dataloader.use_background_prefetcher:
            self.base.data_iterator.stop()

        synchronize()

        self.base.destroy_distributed()
