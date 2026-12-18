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

"""The model-bound half of a training job.

:class:`VeOmniModelRuntime` owns everything that belongs to *one* model —
build, freeze/LoRA, parallelize + weight load, optimizer, lr-scheduler,
gradient clipping and the device mesh they all read. It deliberately owns
nothing job-bound: no process-group init, no dataloader, no train loop, no
callbacks. A job has exactly one of those; it may have many models.

This split is what lets a single-model trainer and a multi-module omni model
share one build sequence instead of maintaining divergent copies of it.
"""

import os
import sys
from dataclasses import fields
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor
from transformers import PretrainedConfig

from ..distributed.clip_grad_norm import veomni_clip_grad_norm
from ..distributed.parallel_state import (
    get_parallel_state_by_name,
    use_parallel_state,
)
from ..utils import helper, logging, recompute_utils
from ..utils.startup_timer import track_active_model_build


if TYPE_CHECKING:
    from torch.optim.lr_scheduler import LRScheduler
    from torch.optim.optimizer import Optimizer

    from ..arguments import ModelArguments, TrainingArguments
    from ..arguments.arguments_types import AcceleratorConfig
    from ..data.chat_template import ChatTemplate
    from ..trainer.callbacks import TrainerState
    from .checkpoint import ModelCheckpointManager

logger = logging.get_logger(__name__)


def _has_trainable_lora_parameters(module: Optional[torch.nn.Module]) -> bool:
    if module is None:
        return False
    return any(
        param.requires_grad and ({"lora_A", "lora_B"} & set(name.split(".")))
        for name, param in module.named_parameters()
    )


_CONNECTOR_TOKENS = (
    ".merger.",
    ".deepstack_merger_list.",
    ".multi_modal_projector.",
    ".audio_tower.proj",
    ".aligner.",
    ".connector.",
    ".projector.",
)
_VISION_TOKENS = (".visual.", ".vision_tower.", ".vision.")
_AUDIO_TOKENS = (".audio_tower.", ".talker.", ".token2wav.", ".audio.")


def _classify_param_modality(fqn: str) -> str:
    """Classify a parameter FQN into ``connector``, ``vision``, ``audio``, or ``language``."""
    padded = f".{fqn.lower()}."
    if any(tok in padded for tok in _CONNECTOR_TOKENS):
        return "connector"
    if any(tok in padded for tok in _VISION_TOKENS):
        return "vision"
    if any(tok in padded for tok in _AUDIO_TOKENS):
        return "audio"
    return "language"


def _get_ep_size_and_rank(ps: Any) -> tuple[int, int]:
    """Read ``(ep_size, ep_rank)`` without raising ``KeyError`` when ``ep`` is not in ``extra_parallel_names``."""
    if ps is None:
        return 1, 0
    extra_sizes = getattr(ps, "extra_parallel_sizes", None)
    if isinstance(extra_sizes, dict):
        ep_size = int(extra_sizes.get("ep", 1))
        if ep_size > 1:
            return ep_size, int(ps.extra_parallel_rank("ep"))
        return 1, 0
    ep_size = int(getattr(ps, "ep_size", 1) or 1)
    if ep_size > 1 or getattr(ps, "ep_enabled", False):
        return max(ep_size, 2 if getattr(ps, "ep_enabled", False) else 1), int(getattr(ps, "ep_rank", 0))
    return 1, 0


def _rank_owns_unique_shard(param: torch.nn.Parameter, model: Optional[torch.nn.Module], ps: Any) -> bool:
    """Return ``True`` iff this rank owns a unique (non-replicated) shard of ``param``."""
    if model is not None and id(param) in getattr(model, "_ep_replicated_lora_param_ids", ()):
        ep_size, ep_rank = _get_ep_size_and_rank(ps)
        if ep_size > 1 and ep_rank != 0:
            return False
    if isinstance(param, DTensor):
        mesh = param.device_mesh
        for dim_idx, placement in enumerate(param.placements):
            if placement.is_replicate() and mesh.get_local_rank(dim_idx) != 0:
                return False
        return True
    spec = getattr(param, "spec_info", None)
    if spec is not None and getattr(spec, "placement", None) is not None and spec.placement.is_shard():
        para_fsdp_mesh = getattr(spec, "para_fsdp_mesh", None)
        if para_fsdp_mesh is not None:
            return all(para_fsdp_mesh.get_local_rank(i) == 0 for i in range(para_fsdp_mesh.ndim - 1))
        return (not getattr(ps, "dp_replicate_enabled", False)) or int(getattr(ps, "dp_replicate_rank", 0)) == 0
    return dist.get_rank() == 0 if dist.is_initialized() else True


class VeOmniModelRuntime:
    """One model's training unit: build → freeze/LoRA → parallelize → optimizer → clip.

    This is a *model handle*, not a trainer base class. A trainer holds one
    (``trainer.model``) the way :class:`~veomni.trainer.omni.omni_trainer.OmniTrainer`
    holds an ``OmniModelRuntime``, and drives it as ``self.model._build_model()``,
    ``self.model.save_dcp(...)``. The wrapped :class:`torch.nn.Module`
    lives at :attr:`model`; every other module API is forwarded by
    :meth:`__getattr__`, so ``trainer.model.parameters()`` and
    ``trainer.model.config`` keep working while the handle itself owns the
    training lifecycle.

    Handing the *handle* to code that demands a real ``nn.Module`` would fail an
    ``isinstance`` check, so the runtime owns every such boundary itself. Reading
    and writing checkpoints is one: :meth:`load`, :meth:`save_dcp` and
    :meth:`save_hf_or_lora` say *what* this model persists, the
    :class:`~veomni.models.checkpoint.ModelCheckpointManager` at
    :attr:`checkpoint` says *how*, and *when* stays in the trainer callbacks.

    Constructing one *builds* it — ``VeOmniModelRuntime(args)`` comes back with a
    parallelized model and its optimizer, because everything that build touches
    (meta-init, FSDP2/TP/EP wrap, weight load, EP-aware optimizer) reads the
    ambient :class:`ParallelState`, and the only place that can be scoped once,
    for every caller, is inside the runtime that owns the mesh. A trainer is then
    free of it: ``self.model = self._build_model_runtime()`` and the job-level
    steps that follow need no scope of their own.

    Construction takes this model's *own* arguments — not the job's — plus the
    :attr:`model_name` its :class:`ParallelState` registers under, so a job
    composing several models hands each one its own slice and its own mesh
    without any of them having to know how to find itself inside a larger
    config. ``train_args`` comes alongside because a handful of decisions are
    genuinely job-wide: where checkpoints are written, and whether a resume path
    makes the initial HF weight load redundant (see :attr:`skip_hf_weight_load`).
    The constructor still takes ``train=``; storing it as ``train_args`` leaves
    :meth:`train` free to forward ``nn.Module.train()``.

    Which chat template to build is on this model's arguments
    (``model.chat_template``); only the runtime holds the preprocessor to
    build it from.

    A model whose build differs (a VLM freezing its tower, a DiT carrying a
    condition model) subclasses this and overrides the step that differs, rather
    than the trainer resequencing the build from outside.

    The lr scheduler is the one piece deliberately left out: it needs
    ``total_steps``, which is only known once the dataset has been built, so the
    trainer calls :meth:`_build_lr_scheduler` later.
    """

    args: "ModelArguments"
    model_name: str
    model: Optional[torch.nn.Module] = None
    model_config: PretrainedConfig = PretrainedConfig()
    train_args: "TrainingArguments"
    optimizer: Optional["Optimizer"] = None
    lr_scheduler: Optional["LRScheduler"] = None
    # Class-level so __getattr__ never fires for them before the build runs.
    # ``checkpoint`` is only ``None`` during that build: __init__ installs one
    # unconditionally, so everything downstream may reach through it.
    checkpoint: Optional["ModelCheckpointManager"] = None
    tokenizer: Optional[Any] = None
    processor: Optional[Any] = None
    chat_template: Optional["ChatTemplate"] = None
    model_assets: Optional[List[Any]] = None
    _capture_modality_grads_next: bool = False
    last_modality_grad_sq: Optional[Dict[str, torch.Tensor]] = None

    def __init__(
        self,
        args: "ModelArguments",
        model_name: str = "base",
        *,
        train: "TrainingArguments",
    ):
        is_hyper_fsdp = args.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2"
        is_hyper_muon = args.optimizer.type == "hyper_muon"
        hyper_adapter = getattr(sys.modules.get("hyper_parallel.integration.veomni.adapter"), "_ADAPTER", None)
        if hyper_adapter is None or not hyper_adapter.is_patched:
            if is_hyper_fsdp or is_hyper_muon:
                raise ValueError("HyperParallel must be activated by TextTrainer or VLMTrainer.")
        else:
            if (is_hyper_fsdp, is_hyper_muon) != (hyper_adapter.fsdp, hyper_adapter.muon):
                raise RuntimeError("Remove the existing Hyper patch before changing backend selection.")
            if is_hyper_fsdp and args.accelerator.fsdp_config != hyper_adapter.fsdp_config:
                raise RuntimeError("Remove the existing Hyper patch before changing FSDP options.")

        self.args = args
        self.model_name = model_name
        self.train_args = train
        prepare_model_setup = getattr(train, "_prepare_model_setup", None)
        model_setup = prepare_model_setup(args) if callable(prepare_model_setup) else None
        self.model_assets = []
        self._capture_modality_grads_next = False
        self.last_modality_grad_sq = None
        with track_active_model_build():
            self.setup()
            with use_parallel_state(self.parallel_state_name):
                self._build_model()
                self._freeze_model_module()
                self._build_parallelized_model()
                if model_setup is not None:
                    model_setup(self.model)
                self._build_optimizer()
            self._build_model_assets()
            self.build_checkpoint()

    def __getattr__(self, name: str) -> Any:
        """Forward unshadowed :class:`torch.nn.Module` APIs to the wrapped model."""
        model = object.__getattribute__(self, "model")
        if model is None:
            raise AttributeError(f"{type(self).__name__} has no attribute {name!r}, and its model is not built yet.")
        return getattr(model, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the wrapped model's forward.

        Python looks dunders up on the type, so :meth:`__getattr__` never sees
        ``trainer.model(**batch)`` — it has to be spelled out.
        """
        return self.model(*args, **kwargs)

    @property
    def mesh_accelerator(self) -> "AcceleratorConfig":
        """The accelerator config that decides mesh, init device and wrap.

        Its own by default. A composed runtime whose wrap happens one level up
        overrides this so mesh and init follow the owner of the wrap rather than
        the model's local overlay (see
        :class:`~veomni.models.seed_omni.omni_module_runtime.OmniModuleRuntime`).
        """
        return self.args.accelerator

    def train(self, mode: bool = True):
        """Forward ``nn.Module.train()``. Job-wide knobs live on :attr:`train_args`."""
        model = self.model
        if model is None:
            raise AttributeError(f"{type(self).__name__}.model is not built yet.")
        return model.train(mode)

    @property
    def parallel_state_name(self) -> str:
        """Registry key for this runtime's :class:`ParallelState`."""
        return self.model_name

    def setup(self) -> None:
        """Build this model's device mesh and register it under :attr:`parallel_state_name`.

        The process group itself is job-bound and must already be initialised by
        :meth:`BaseTrainer._setup`; this only derives the model's own
        mesh from :attr:`mesh_accelerator`, which is why sibling models in one job
        can hold different ones.
        """
        from ..distributed.parallel_state import init_parallel_state_from_config

        init_parallel_state_from_config(self.mesh_accelerator, self.parallel_state_name)

    @property
    def parallel_state(self):
        """This model's :class:`ParallelState`, looked up by name on every access.

        A read-only lookup rather than a stored handle: the registry stays the
        single source of truth, so a state re-registered mid-job is picked up
        instead of silently serving a stale mesh.
        """
        return get_parallel_state_by_name(self.parallel_state_name)

    @property
    def unwrapped_module(self) -> torch.nn.Module:
        """The :class:`~torch.nn.Module`, peeling ``DistributedDataParallel`` if present.

        FSDP2 shards in place, so this is :attr:`model` itself. DDP wraps, and
        capability hooks (``get_position_id_func``, collate metadata, fused
        ``loss_function``) live on the inner module — :meth:`__getattr__` does
        not find them on the wrapper, and a write through the handle would land
        on the handle, not the module.
        """
        model = self.model
        if model is None:
            raise AttributeError(f"{type(self).__name__}.model is not built yet.")
        inner = getattr(model, "module", None)
        if isinstance(inner, torch.nn.Module):
            return inner
        return model

    @property
    def skip_hf_weight_load(self) -> bool:
        """Whether the initial HF weight materialization can be skipped.

        A full non-LoRA resume already carries model weights, so materializing
        the HF checkpoint only to overwrite it costs a second memory peak that
        can OOM large MoE jobs. LoRA resumes still need the HF base.
        """
        from ..utils.checkpoint_utils import should_skip_hf_weight_load

        return should_skip_hf_weight_load(self.train_args.checkpoint.load_path, self.args.lora_config)

    @property
    def weights_path(self) -> Optional[str]:
        """Checkpoint the initial weights are read from."""
        return self.args.model_path

    def _build_model(self) -> None:
        """Meta-init the model from its config via the registry-aware loader."""
        from .auto import build_foundation_model

        args = self.args
        logger.info_rank0("Build model")
        self.model = build_foundation_model(
            config_path=args.config_path,
            weights_path=args.model_path,
            torch_dtype="float32" if args.accelerator.fsdp_config.mixed_precision.enable else "bfloat16",
            init_device=args.accelerator.init_device,
            ops_implementation=args.ops_implementation,
            config_kwargs=args.model_config,
        )
        self.model_config = self.model.config

    def _build_model_assets(self) -> None:
        """Load the preprocessor this model reads its inputs through.

        Also assembles :attr:`model_assets`, the sidecars an export writes beside
        this model's weights, and :attr:`chat_template` when this model named one.
        The config is always among the sidecars; the preprocessor joins it if
        there was one to load. The chat template is not in that list and is not
        written onto the tokenizer: it is a data-layout choice, so an export
        keeps the checkpoint's jinja.

        ``processor_config`` is forwarded as kwargs to ``build_processor``, the
        way ``model_config`` overrides the architecture.

        Which preprocessor it is follows from what the checkpoint actually
        holds, not from a declaration the model makes about itself.
        ``AutoProcessor`` falls back to ``AutoTokenizer`` when a repository has
        no processor to offer, so one load answers both cases — and the answer
        is trustworthy in a way a declaration is not, since a multimodal
        repository missing its ``preprocessor_config.json`` would return a bare
        tokenizer either way.

        :attr:`processor` therefore stays ``None`` unless a real processor came
        back, which is what the rest of the job reads as "this model sees more
        than text". Its tokenizer is taken from inside it rather than loaded a
        second time, so the object the data pipeline reads through is the same
        object that gets exported. A model that reads no text at all (a DiT over
        latents) overrides this to load nothing.

        A path with no preprocessor to load is not fatal here — a toy config
        exercising the training loop on synthetic batches has none, and never
        asks for one. The warning names the path, and a job that does read text
        fails where it reads it.

        The template is the third thing a model needs before it can read text:
        the tokenizer says how a string becomes ids, the processor how pixels
        do, and the template how a *conversation* becomes a training sample —
        including the assistant-only label mask that no jinja can express. A
        trainer therefore never assembles one; it reads :attr:`chat_template`
        the way it reads :attr:`tokenizer`. Stays ``None`` when this model names
        none (plaintext, diffusion, a Qwen-Omni model that formats through its
        processor) and, with a warning, when a name *was* given but nothing
        loaded to build it from. A job that needs a template and named none
        fails where it uses one, in the data transform.
        """
        from transformers.processing_utils import ProcessorMixin

        from .auto import build_processor

        self.model_assets = [self.model_config]

        path = self.args.tokenizer_path
        try:
            loaded = build_processor(path, **(self.args.processor_config or {}))
        except OSError as e:
            # A local snapshot that simply has no preprocessor is fine (toy
            # configs, diffusion). A typo'd path or a hub/network failure is
            # not — those must not leave tokenizer/processor silently None.
            if not (isinstance(path, str) and os.path.exists(path)):
                raise
            logger.warning(f"{type(self).__name__}: no preprocessor loaded from {path}: {e}.")
            loaded = None

        if loaded is not None:
            if isinstance(loaded, ProcessorMixin):
                self.processor = loaded
                self.tokenizer = loaded.tokenizer
            else:
                self.tokenizer = loaded
            self.model_assets.append(loaded)

        if not self.args.chat_template:
            return

        preprocessor = self.processor or self.tokenizer
        if preprocessor is None:
            logger.warning_once(
                f"{type(self).__name__}: chat template {self.args.chat_template!r} was requested but no "
                "preprocessor loaded to build it from; leaving it unset."
            )
            return

        from ..data.chat_template import build_chat_template

        self.chat_template = build_chat_template(self.args.chat_template, preprocessor)

    def _apply_async_activation_offload(self) -> None:
        """Patch this model's offload targets for async activation offload, if enabled.

        Must run BEFORE FSDP2 sharding. Uses per-instance __call__ patching so
        that async_save_on_cpu is OUTER to the checkpoint boundary pushed by
        GradientCheckpointingLayer, matching MindSpeed-MM's GC+async offload
        behavior: hidden_states inputs are offloaded to CPU (via
        _NoopSaveInputs), while intermediate activations are handled by GC
        recomputation (via _checkpoint_hook).
        """
        offload_config = self.args.accelerator.offload_config
        if offload_config.enable_async_activation:
            from ..distributed.async_offload import apply_async_activation_offload

            apply_async_activation_offload(
                self.model,
                offload_config.activation_offload_modules,
                host_cache_limit_bytes=int(offload_config.activation_offload_host_cache_limit_gb * 1024**3),
            )

    def _recompute_context(self):
        """The context every recomputation runs in; subclasses may override.

        SeedOmni brings its module's ``ParallelState`` back for the recompute half
        of a checkpointed block. Handing it to the policy (rather than arming
        gradient checkpointing a second time) is what keeps the per-block
        decisions applied by :func:`recompute_utils.apply_recompute_policy`.
        """
        return None

    def _build_recompute_policy(self) -> "recompute_utils.RecomputePolicy":
        """This run's recompute policy, from the accelerator config.

        A runtime that requires a recompute context cannot run reentrant
        checkpointing — torch takes no ``context_fn`` there — so the run would
        recompute with the wrong parallel state current instead of failing. It is
        rejected here rather than left to the first checkpointed block. With
        checkpointing off there is no such call and ``enable_reentrant`` says
        nothing, so the combination is only rejected while it can take effect.
        """
        gc_cfg = self.args.accelerator.gradient_checkpointing
        if gc_cfg.enable and self._recompute_context() is not None and gc_cfg.enable_reentrant:
            raise ValueError(
                f"{type(self).__name__} recomputes inside its own context, which "
                "model.accelerator.gradient_checkpointing.enable_reentrant=True cannot express: "
                "reentrant checkpointing takes no context_fn. Set enable_reentrant=False."
            )
        return recompute_utils.build_policy(
            enabled=gc_cfg.enable,
            enable_reentrant=gc_cfg.enable_reentrant,
            early_stop=gc_cfg.early_stop,
            recompute_layers=gc_cfg.recompute_layers,
            selective_recompute_layers=gc_cfg.selective_recompute_layers,
            save_ops=gc_cfg.save_ops,
            recompute_context=self._recompute_context(),
            offload_active=self.args.accelerator.offload_config.enable_activation
            or self.args.accelerator.offload_config.enable_async_activation,
            # The resolved config, not the raw switch: a SeedOmni module under DDP
            # has ``torch_compile.enable`` set on the launcher but resolves to a
            # disabled config, and its policy has to follow what actually compiles.
            compile_enabled=self._compile_config().enable,
        )

    def _compile_config(self):
        """``CompileConfig`` for this model's wrap, taken from its ``accelerator``.

        SeedOmni's :class:`OmniModuleRuntime` overrides this to read its own module's
        ``accelerator`` and to honour the composed-wrap split.
        """
        from ..distributed.torch_compile import CompileConfig

        return CompileConfig(
            **{field.name: getattr(self.args.accelerator.torch_compile, field.name) for field in fields(CompileConfig)}
        )

    def _build_parallelized_model(self) -> None:
        """FSDP2/DDP-wrap the model and load its weights.

        The wrap preserves ``requires_grad`` (the shard inherits it) and the
        loader writes weights in place, so a freeze applied in
        :meth:`_freeze_model_module` survives and is not re-asserted here.
        """
        args = self.args
        if args.accelerator.fsdp_config.fsdp_mode == "eager":
            # ``build_parallelize_model`` has no unwrapped branch, so an eager
            # mode reaching it would be handed to DDP instead.
            raise ValueError(
                "model.accelerator.fsdp_config.fsdp_mode='eager' is only supported by SeedOmni "
                "module inference (OmniModuleRuntime._init_eager_inference)."
            )

        self._apply_async_activation_offload()

        # Customized parallelize model.
        customized_parallelize_model_function = getattr(self.model, "build_parallelize_model", None)
        if callable(customized_parallelize_model_function):
            parallelized_model = customized_parallelize_model_function(weights_path=self.weights_path, args=self.args)
            if parallelized_model is not None:
                self.model = parallelized_model
                self.model.train()
                logger.info_rank0("Built customized parallelized model.")
                return

        # Default parallelize model.
        kwargs: Dict[str, Any] = {}
        cpu_load_param_name = None
        if hasattr(self.model, "get_parallel_plan"):
            cpu_load_param_name = getattr(self.model.get_parallel_plan(), "cpu_load_param_name", None)
        kwargs["cpu_load_param_name"] = cpu_load_param_name
        if bool(args.lora_config):
            kwargs["adapter_path"] = args.lora_config.get("lora_adapter", None)
            kwargs["is_peft_model"] = True

        muon_expert_zero_comm = args.optimizer.type in ("muon", "hyper_muon") and args.optimizer.muon_expert_zero_comm

        if args.fqn_to_index_mapping is not None:
            kwargs["fqn_to_index_mapping"] = args.fqn_to_index_mapping

        skip_hf_weight_load = self.skip_hf_weight_load
        if skip_hf_weight_load:
            logger.info_rank0(
                f"Checkpoint resume enabled (load_path={self.train_args.checkpoint.load_path}); "
                "skipping HF weight materialization before checkpoint restore."
            )

        # Recomputation strategy for this run: which blocks at the end of the stack
        # recompute, and how many of those run SAC.
        gc_cfg = args.accelerator.gradient_checkpointing
        recompute_policy = self._build_recompute_policy()

        from ..distributed import torch_parallelize

        compile_config = self._compile_config()
        self.model = torch_parallelize.build_parallelize_model(
            self.model,
            init_device=args.accelerator.init_device,
            # The plan can be the module's only parallelism: with
            # ``extra_parallel_only`` nothing wraps it, so the builder has to be
            # told or it applies the FSDP2 wrap the module asked to skip (and a
            # mixed-dtype quantized layer then refuses to load).
            extra_parallel_only=args.accelerator.fsdp_config.extra_parallel_only,
            weights_path=self.weights_path,
            should_skip_hf_weight_load=skip_hf_weight_load,
            enable_reshard_after_forward=args.accelerator.fsdp_config.reshard_after_forward,
            mixed_precision=args.accelerator.fsdp_config.mixed_precision,
            enable_gradient_checkpointing=gc_cfg.enable,
            # Configured classes only, in configuration order: parallelize reads
            # the model's own ``_no_split_modules`` itself, and recompute needs
            # this list unmerged and ordered so it can rank the block stacks.
            basic_modules=list(args.basic_modules or []),
            recompute_policy=recompute_policy,
            enable_reentrant=gc_cfg.enable_reentrant,
            early_stop=gc_cfg.early_stop,
            enable_forward_prefetch=args.accelerator.fsdp_config.forward_prefetch,
            enable_fsdp_offload=args.accelerator.fsdp_config.offload,
            fsdp_offload_pin_memory=args.accelerator.fsdp_config.offload_pin_memory,
            broadcast_model_weights_from_rank0=args.broadcast_model_weights_from_rank0,
            extra_parallel_stream_load=args.extra_parallel_stream_load,
            max_load_broadcast_size=args.accelerator.fsdp_config.max_load_broadcast_size,
            muon_expert_zero_comm=muon_expert_zero_comm,
            low_precision_all_gather=args.accelerator.fsdp_config.low_precision_all_gather,
            expert_fsdp_shard_dim=args.accelerator.fsdp_config.expert_fsdp_shard_dim,
            singleton_grad_scaling_groups=getattr(self.train_args, "_singleton_grad_scaling_groups", ()),
            low_precision_reduce_scatter_comm=args.accelerator.fsdp_config.low_precision_reduce_scatter_comm,
            low_precision_reduce_scatter_min_bytes=args.accelerator.fsdp_config.low_precision_reduce_scatter_min_bytes,
            compile_config=compile_config,
            **kwargs,
        )
        self.model.train()

    def _setup_lora(self) -> None:
        """Wrap :attr:`model` with the PEFT-free :class:`veomni.lora.VeOmniLoraModel`.

        A single native path handles both dense ``nn.Linear`` LoRA
        (``lora_modules`` / ``target_modules``) and MoE expert LoRA
        (``target_parameters``, wrapper flavour selected by
        ``share_expert_lora``). On resume (``lora_config['lora_adapter']`` set)
        the wrappers are rebuilt from the on-disk ``adapter_config.json`` (MoE
        mode lives in its ``veomni_lora`` block); otherwise a fresh adapter is
        initialised from the yaml config. Either way the actual adapter
        *weights* are streamed in later during parallelization
        (``build_parallelize_model`` with ``adapter_path``).

        Recognised ``lora_config`` keys (in addition to ``rank`` / ``alpha`` /
        ``lora_adapter`` / ``is_trainable``): ``lora_modules`` (aka
        ``target_modules``), ``target_parameters``, ``share_expert_lora``,
        ``use_rslora``, ``lora_dropout``, ``bias``, ``exclude_modules``,
        ``rank_pattern``, ``alpha_pattern``, ``modules_to_save`` — see
        :class:`veomni.lora.VeOmniLoraConfig`.

        Fused-MoE models (Qwen3-MoE family) may list the semantic expert module
        names ``gate_proj`` / ``up_proj`` / ``down_proj`` in ``lora_modules``;
        these are auto-mapped to the model's fused expert ``target_parameters``
        (see :func:`veomni.lora.resolve_fused_moe_lora_targets`). Dense models
        keep those names as ordinary ``nn.Linear`` LoRA targets.
        """
        lora_config = self.args.lora_config
        if not bool(lora_config):
            return

        # Customized LoRA model setup.
        customized_setup_lora_function = getattr(self.model, "setup_lora", None)
        if callable(customized_setup_lora_function):
            customized_lora_model = customized_setup_lora_function(lora_config)
            if customized_lora_model is not None:
                self.model = customized_lora_model
                logger.info_rank0("Setup customized LoRA model.")
                return

        # Default LoRA model setup.
        from ..lora import VeOmniLoraConfig, VeOmniLoraModel, resolve_fused_moe_lora_targets

        lora_adapter_path = lora_config.get("lora_adapter", None)
        if lora_adapter_path is not None:
            logger.info_rank0(f"Wrapping model with VeOmniLoraModel from {lora_adapter_path}.")
            self.model = VeOmniLoraModel.from_pretrained(
                self.model,
                lora_adapter_path,
                is_trainable=lora_config.get("is_trainable", True),
            )
        else:
            # Rewrite semantic MoE module names onto fused expert parameters
            # before building the config (no-op for dense models / plain configs).
            resolved_config = resolve_fused_moe_lora_targets(self.model, lora_config)
            cfg = VeOmniLoraConfig.from_yaml(resolved_config)
            logger.info_rank0(f"Initialising VeOmni LoRA adapter from scratch: {cfg}.")
            self.model = VeOmniLoraModel(self.model, cfg)

        if not _has_trainable_lora_parameters(self.model):
            self.on_lora_matched_nothing()

    def on_lora_matched_nothing(self) -> None:
        """React to a LoRA config that selected none of this model's parameters.

        For a single-model job that is always a misconfiguration — the run would
        train nothing — so it fails here rather than after the first
        zero-gradient step. A runtime that is one model *among several* overrides
        this, because there "no targets in this one" is how a config says which
        model to adapt.
        """
        raise ValueError(
            "LoRA configuration produced no trainable adapters. Select at least one Linear or MoE target."
        )

    def _freeze_model_module(self) -> None:
        """Let the model freeze itself, apply LoRA, and report what is left trainable.

        Order matters: LoRA runs second because it is authoritative — it freezes
        every parameter it did not target, so a model-level policy applied
        afterwards would be fighting it.
        """
        # Customized freeze model.
        freeze_model_function = getattr(self.model, "freeze_model", None)
        if callable(freeze_model_function):
            freeze_model_function()

        self._setup_lora()

        from ..utils.model_utils import pretty_print_trainable_parameters

        pretty_print_trainable_parameters(self.model)
        helper.print_device_mem_info("VRAM usage after building model")

    def _build_optimizer(self, param_groups: Optional[List[Dict[str, Any]]] = None) -> None:
        """Build the optimizer over this model's still-trainable params.

        A distributed optimizer (Muon) reads ``get_parallel_state()`` at build
        time, so it must resolve to *this* model's mesh.

        Args:
            param_groups: Split the parameters across groups with their own
                hyperparameters — a VLM giving its vision tower a separate lr,
                say. Which parameters belong together is knowledge the model's
                trainer has, so it is passed in rather than derived here.
        """
        opt = self.args.optimizer
        from ..optim import build_optimizer

        self.optimizer = build_optimizer(
            self.model,
            lr=opt.lr,
            betas=opt.betas,
            weight_decay=opt.weight_decay,
            fused=True,
            optimizer_type=opt.type,
            param_groups=param_groups,
            no_decay_modules=opt.no_decay_modules,
            no_decay_params=opt.no_decay_params,
            optimizer_config=opt,
        )

    def _build_lr_scheduler(self, total_steps: int) -> None:
        """Build the lr-scheduler over ``total_steps``.

        Takes the step count rather than reading it off a training config: it
        is only known once the dataset has been sized, which is job-bound.
        """
        opt = self.args.optimizer
        from ..optim import build_lr_scheduler

        self.lr_scheduler = build_lr_scheduler(
            self.optimizer,
            train_steps=total_steps,
            lr=opt.lr,
            lr_min=opt.lr_min,
            lr_decay_style=opt.lr_decay_style,
            lr_decay_ratio=opt.lr_decay_ratio,
            lr_warmup_ratio=opt.lr_warmup_ratio,
            lr_start=opt.lr_start,
        )

    @torch.no_grad()
    def capture_modality_grad_norms_sq(self) -> Dict[str, torch.Tensor]:
        """Record pre-clip local squared L2 grad norms per modality on unique shards.

        Uses ``torch._foreach_norm`` grouped by ``(modality, device, dtype)`` with zero
        host syncs. Results are stored in :attr:`last_modality_grad_sq` as 0-D ``float64``
        tensors ready for downstream reduction in diagnostic callbacks.
        """
        if self.model is None:
            self.last_modality_grad_sq = {}
            return self.last_modality_grad_sq
        try:
            ps = self.parallel_state
        except Exception:
            ps = None
        buckets: Dict[tuple[str, torch.device, torch.dtype], List[torch.Tensor]] = {}
        reduce_device: Optional[torch.device] = None
        for name, param in self.model.named_parameters():
            grad = param.grad
            if grad is None or not _rank_owns_unique_shard(param, self.model, ps):
                continue
            local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
            local_grad = local_grad.detach()
            if local_grad.numel() == 0:
                continue
            if reduce_device is None:
                reduce_device = local_grad.device
            modality = _classify_param_modality(name)
            buckets.setdefault((modality, local_grad.device, local_grad.dtype), []).append(local_grad)

        if reduce_device is None:
            reduce_device = torch.device("cpu")

        result: Dict[str, torch.Tensor] = {}
        for (modality, _dev, dtype), grads in buckets.items():
            if dtype in (torch.float16, torch.bfloat16, torch.float32):
                norms = torch._foreach_norm(grads, ord=2.0, dtype=torch.float32)
                sq_sum = torch.stack(norms).to(device=reduce_device, dtype=torch.float64).square().sum()
            else:
                sq_sum = torch.zeros((), device=reduce_device, dtype=torch.float64)
                for g in grads:
                    sq_sum = sq_sum + torch.linalg.vector_norm(g.to(torch.float64), ord=2.0).square().to(reduce_device)
            result[modality] = result[modality] + sq_sum if modality in result else sq_sum

        self.last_modality_grad_sq = result
        return result

    def clip_grad_norm(self, max_norm: Optional[float] = None):
        """Clip this model's gradients under its own parallelism and return the norm."""
        if max_norm is None:
            max_norm = self.args.optimizer.max_grad_norm
        with use_parallel_state(self.parallel_state_name):
            capture = bool(getattr(self, "_capture_modality_grads_next", False))
            if capture:
                self._capture_modality_grads_next = False
            return veomni_clip_grad_norm(
                self.model,
                max_norm,
                pre_clip_hook=self.capture_modality_grad_norms_sq if capture else None,
            )

    def build_checkpoint(self) -> None:
        """Attach the component that checkpoints this model.

        Part of the build like every other step: a model that came back from
        construction unable to save itself would be half-built.
        """
        from .checkpoint import ModelCheckpointManager

        self.checkpoint = ModelCheckpointManager(self)

    def load(self) -> None:
        """Restore this model and its optimizer from the configured load path.

        A composed model overrides this to fan out over its modules; the caller
        above only ever asks the model to load itself.
        """
        self.checkpoint.load()

    def save_dcp(self, state: "TrainerState") -> None:
        """Write this model's resumable checkpoint for ``state.global_step``."""
        self.checkpoint.save_dcp(state)

    def extra_state(self) -> Dict[str, Any]:
        """Model-bound state to persist beside the weights.

        Models with extra state (e.g. the DiT condition model's noise/timestep
        generator) contribute it here. The checkpoint manager merges the result
        into the model's extra_state blob. Default: nothing.
        """
        return {}

    def load_extra_state(self, extra_state: Dict[str, Any]) -> None:
        """Restore what :meth:`extra_state` produced. Default: nothing."""
        return

    def save_hf_or_lora(self, state: "TrainerState", stage: str = "step_end") -> None:
        """Export this model in whichever format it was trained in.

        An in-flight async DCP must be on disk before conversion reads it, so
        this drains first. ``prepare_export`` waits again if it has to write
        a DCP of its own.
        """
        self.checkpoint.wait_for_pending_save()
        self.checkpoint.save_hf_or_lora(state, stage=stage)

    def wait_for_pending_save(self) -> None:
        """Block until this model's in-flight async save is on disk, if any."""
        self.checkpoint.wait_for_pending_save()

    def save_model_assets(self) -> None:
        """Write the tokenizer/processor/config sidecars that an export needs."""
        import torch.distributed as dist

        from .checkpoint.weights import save_model_assets as write_model_assets

        if self.train_args.global_rank == 0:
            write_model_assets(self.checkpoint.assets_dir(), self.model_assets)
        dist.barrier()
