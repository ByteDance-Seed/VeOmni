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

"""OmniModuleRuntime — one OmniModule's training unit (model + opt + ckpt + FSDP2).

A single OmniModule sub-model's training unit (model + optimizer + lr_scheduler +
FSDP2) and the per-module checkpoint manager it owns.  The orchestrator
(:class:`~veomni.trainer.omni.omni_trainer.OmniTrainer`) builds one of these per
declared module, composes their models into one ``OmniModel`` and cascades the
``on_*`` lifecycle into each so every module checkpoints itself.
"""

import os
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.utils.checkpoint import noop_context_fn

from ...distributed.clip_grad_norm import veomni_omni_module_clip_grad_norm
from ...distributed.parallel_state import use_parallel_state
from ...utils import logging, recompute_utils
from ...utils.checkpoint_utils import should_skip_hf_weight_load
from ...utils.device import get_device_type
from ..model_runtime import VeOmniModelRuntime, _configure_extra_parallel_checkpoint_layout
from .mixins.offline_encoding_mixin import OfflineEncodingMixin
from .utils.checkpoint import OmniModuleCheckpointManager
from .utils.dispatch import unwrap_module_chain
from .utils.modules import load_omni_module


if TYPE_CHECKING:
    from ...arguments.arguments_types import AcceleratorConfig
    from ...arguments.omni_arguments_types import OmniModuleRuntimeArguments, OmniTrainingArguments
    from ...trainer.callbacks import TrainerState
    from .modules.module_configuration_base import OmniModuleConfig
    from .utils.hf_layout import HFSource


logger = logging.get_logger(__name__)


def composed_model_owns_wrap(accelerator: "AcceleratorConfig") -> bool:
    """Whether the top-level ``accelerator`` wraps the composed :class:`OmniModel` once.

    The one rule both sides read: :class:`OmniModelRuntime` wraps the parent
    exactly when this holds, and every :class:`OmniModuleRuntime` skips its own
    wrap exactly when this holds. A module's own ``fsdp_scope`` overlay is not
    consulted — letting it differ would wrap that module twice, or leave it on
    meta with nothing left to wrap it.
    """
    fsdp_config = accelerator.fsdp_config
    return fsdp_config.fsdp_scope == "model" and fsdp_config.fsdp_mode != "eager"


def module_compile_config(accelerator: "AcceleratorConfig", *, global_accelerator=None):
    """This module's compile settings, or everything off unless the run asked for it.

    ``enable`` needs the module's resolved ``torch_compile.enable`` and an
    ``fsdp2`` wrap — and, when ``global_accelerator`` is given (i.e. under
    ``fsdp_scope='model'``), an ``fsdp2`` launcher too, because that wrap is the
    top-level one. Which blocks compile, and whether ``dynamic`` is used, come
    from the config alone; there is no per-model capability flag.

    ``fsdp_scope='model'`` is already refused for ``torch_compile`` at parse time
    (:func:`veomni.arguments.omni_arguments_types._validate_composed_wrap`), so
    the launcher leg below is a guard for runtimes built directly rather than
    through the launcher.
    """
    from ...distributed.torch_compile import CompileConfig

    run_config = accelerator.torch_compile
    fsdp2 = accelerator.fsdp_config.fsdp_mode == "fsdp2"
    wrap_fsdp2 = global_accelerator is None or global_accelerator.fsdp_config.fsdp_mode == "fsdp2"
    enabled = bool(run_config.enable) and fsdp2 and wrap_fsdp2
    return CompileConfig(
        enable=enabled,
        backend=run_config.backend,
        mode=run_config.mode,
        fullgraph=run_config.fullgraph,
        # Only a module that compiles gets a shape policy; a disabled module's is
        # irrelevant, and pinning it to False keeps an eager module's config from
        # reading as if it had asked for symbolic shapes.
        dynamic=run_config.dynamic if enabled else False,
    )


class OmniModuleRuntime(VeOmniModelRuntime):
    """One OmniModule's training unit (model + optimizer + lr_scheduler + FSDP2).

    A :class:`~veomni.models.model_runtime.VeOmniModelRuntime` whose "one model"
    happens to be one module of a composed Omni model. The base already owns the
    whole build sequence — meta-init, freeze/LoRA, FSDP2/DDP wrap + weight load,
    optimizer, lr-scheduler, gradient clip, and the per-model ``ParallelState``
    every one of those reads — so what is written here is only what a *module*
    does differently from a standalone model:

    * its config is not read here: the composed :class:`OmniConfig` loads it
      (``_module_configs[name]``) and hands it in as ``module_config``, so a
      module is never loaded on its own (:meth:`_build_model`);
    * its preprocessor is bound onto the model itself rather than held by the
      runtime, because the graph calls the module and the module needs it
      (:meth:`_build_model_assets`);
    * it may be **fully frozen**, in which case it has no optimizer, no
      lr-scheduler and no checkpoint at all (:attr:`has_trainable_parameters`);
    * it can be built **for inference**, including a single-process eager path
      that skips the distributed build entirely;
    * it clips and checkpoints per-module (:class:`OmniModuleCheckpointManager`,
      ``<save_path>/global_step_N/<module>/``), and the orchestrator only sums
      the norms it returns.

    ``args`` is a per-module :class:`OmniModuleRuntimeArguments` — the module's
    slice of the launcher YAML merged over the model-level defaults, with
    ``model_path`` pointing at this module's split-checkpoint subfolder and its
    own ``accelerator`` / ``optimizer``. That is what lets sibling modules hold
    genuinely different topologies ("freeze the ViT, EP-shard the LLM, DDP the
    VAE") while sharing one build sequence.

    ``train_args`` is the job-wide ``train:`` section (:class:`OmniTrainingArguments`),
    shared by every module and ``None`` for inference builds. It is config, not a
    train/infer switch (``for_inference`` is): the runtime reads ``training_task``
    and the checkpoint paths from it.

    Job-wide concerns (process-group init, data pipeline, trace metering, the
    train loop) are **never** run here — :class:`OmniTrainer` owns them once, and
    cascades its ``on_{train,epoch,step}_*`` hooks into each module so every
    module checkpoints itself.

    Inherited from the base: an attribute this class does not define resolves on
    the wrapped module (``runtime.config``, ``runtime.parameters()``), so a
    mistyped runtime attribute silently reads the model rather than raising.
    """

    args: "OmniModuleRuntimeArguments"
    train_args: Optional["OmniTrainingArguments"] = None
    hf_source: Optional["HFSource"] = None
    _has_trainable_parameters: Optional[bool] = None
    _parallel_state_prefix: str = ""

    def __init__(
        self,
        args: "OmniModuleRuntimeArguments",
        module_name: str,
        *,
        module_config: "OmniModuleConfig",
        global_accelerator: "AcceleratorConfig",
        train_args: Optional["OmniTrainingArguments"] = None,
        for_inference: bool = False,
        hf_source: Optional["HFSource"] = None,
        parallel_state_prefix: str = "",
    ):
        """Bind the arguments, config and accelerator settings for one module."""
        self.args = args
        if ":" in parallel_state_prefix or ":" in module_name:
            raise ValueError(
                f"parallel_state_prefix ({parallel_state_prefix!r}) and module_name ({module_name!r}) "
                "must not contain ':'."
            )
        self.model_name = module_name
        self._parallel_state_prefix = parallel_state_prefix
        self.module_config = module_config
        self.hf_source = hf_source
        self.train_args = train_args
        self.optimizer = None
        self.lr_scheduler = None
        self._global_accelerator = global_accelerator

        if getattr(args.accelerator.fsdp_config.mixed_precision, "npu_expert_fp32_wgrad", False):
            raise ValueError("NPU expert FP32 wgrad is unsupported by SeedOmni module runtime")

        if for_inference:
            if self.is_eager:
                self._init_eager_inference()
            else:
                # The module loads BF16 weights directly. Keep its inference overrides
                # local when the caller reuses the training or composed-wrap config.
                self.args = deepcopy(args)
                fsdp_config = self.args.accelerator.fsdp_config
                fsdp_config.mixed_precision.enable = False
                fsdp_config.low_precision_all_gather = []
                if self.wrap_omni_model:
                    # The composed parent owns this module's wrap, so it reads the
                    # top-level mixed precision; the per-module copy above cannot
                    # affect it. Only the parent wrap is touched here.
                    global_accelerator.fsdp_config.mixed_precision.enable = False
                self.setup()
                with self._scoped():
                    self._build_model()
                    self._build_model_assets()
                    # The weight load maps keys onto the PEFT layout whenever
                    # ``lora_config`` is set, so the model must already be wrapped.
                    self._setup_lora()
                    self._build_parallelized_model()
                self.model.eval()
        else:
            self.setup()
            with self._scoped():
                self._build_model()
                self._build_model_assets()
                if self.reads_offline_cache:
                    # Stay on meta. ``OmniModelRuntime._parallelize_composed_model``
                    # detaches this module before the composed wrap so it is not
                    # materialised with the rest under ``fsdp_scope='model'``.
                    logger.info_rank0(
                        f"OmniModuleRuntime '{self.module_name}': mixes in OfflineEncodingMixin, so "
                        "offline_training reads it from the cache; left on meta, frozen and unwrapped."
                    )
                    self.model.requires_grad_(False)
                    return
                self._freeze_model_module()
                if self.train_args is not None and self.train_args.training_task == "offline_embedding":
                    # Trains nothing, so no module gets an optimizer or a checkpoint manager.
                    self.model.requires_grad_(False)
                self._build_parallelized_model()
                if not self.wrap_omni_model:
                    checkpoint = getattr(self.train_args, "checkpoint", None)
                    if getattr(checkpoint, "extra_parallel_canonical_layout", False):
                        from ...distributed.torch_parallelize import _has_extra_parallel_plan
                        from ...utils.dist_utils import raise_if_any_rank_failed

                        error = None
                        try:
                            _configure_extra_parallel_checkpoint_layout(
                                self.model,
                                checkpoint,
                                extra_parallel_only=getattr(self.parallel_state, "extra_parallel_only", False),
                                require_plan=(
                                    bool(getattr(self.parallel_state, "any_extra_parallel_enabled", False))
                                    and _has_extra_parallel_plan(self.model)
                                ),
                            )
                        except BaseException as exc:
                            error = exc
                        raise_if_any_rank_failed(error, "configuring Omni module checkpoint layout")
                    # Parallel-state scoping for recompute rides in the policy; the
                    # apply step inside ``_build_parallelized_model`` is the last writer.
                    self._build_optimizer_checked(
                        self._checkpoint_ownership_path(),
                        module=getattr(self, "module_name", getattr(self, "model_name", "")),
                    )
                    self.build_checkpoint()

    def _checkpoint_ownership_path(self) -> Optional[str]:
        """Return the resume path when frozen optimizer owners must be recovered for this module."""
        checkpoint_path = getattr(getattr(self.train_args, "checkpoint", None), "load_path", None)
        if not checkpoint_path or not any(p.requires_grad for p in self.model.parameters()):
            return None
        args = getattr(self, "args", None)
        optimizer_type = getattr(getattr(args, "optimizer", None), "type", None)
        fsdp_mode = getattr(getattr(getattr(args, "accelerator", None), "fsdp_config", None), "fsdp_mode", None)
        if fsdp_mode == "hyper_fsdp2" or optimizer_type == "hyper_muon":
            return None
        if getattr(self.model, "_fqn2spec_info", None) is not None or optimizer_type in (
            "cpu_offload_adamw",
            "full_fp32_adamw",
            "master_fp32_adamw",
            "muon",
            "qwen38_muon",
        ):
            return checkpoint_path
        return None

    @property
    def is_eager(self) -> bool:
        """Whether this module is loaded unwrapped in one process (``fsdp_mode='eager'``).

        Inference only: it skips :meth:`setup`, so it has no mesh, no
        :class:`ParallelState` and no wrap. The generic parallelize step rejects
        ``eager`` for training.
        """
        return self.args.accelerator.fsdp_config.fsdp_mode == "eager"

    @property
    def wrap_omni_model(self) -> bool:
        """Whether the composed :class:`OmniModel` owns this module's FSDP wrap.

        True under a top-level ``fsdp_scope='model'``: the module is built on
        meta and left unwrapped, and :class:`OmniModelRuntime` wraps the parent
        once. ``_validate_composed_wrap`` rejects an eager module under that
        scope when the launcher args are resolved.
        """
        return composed_model_owns_wrap(self._global_accelerator)

    @property
    def mesh_accelerator(self) -> "AcceleratorConfig":
        """The top-level accelerator once the composed model owns the wrap.

        Under ``fsdp_scope='model'`` the mesh, init device and wrap all belong to
        :class:`OmniModelRuntime`, so this module's YAML overlay (its own DDP /
        emb-parallel block) must not decide them — a module meta-initialized on
        a different mesh than the one it is later sharded over would not load.
        """
        if self.wrap_omni_model:
            return self._global_accelerator
        return self.args.accelerator

    @property
    def reads_offline_cache(self) -> bool:
        """Whether this module runs on cached data, built on meta.

        True under ``train.training_task='offline_training'`` for a module whose
        class mixes in :class:`OfflineEncodingMixin`: that task reads every
        cacheable module from the cache, so the module loads no weights and has
        nothing to train or save. The class is resolved from the config because
        this decides the init device before the module exists.
        """
        if self.train_args is None or self.train_args.training_task != "offline_training":
            return False
        from ..loader import get_model_class

        model_cls = get_model_class(self.module_config)
        return isinstance(model_cls, type) and issubclass(model_cls, OfflineEncodingMixin)

    @property
    def weights_path(self) -> Optional[str]:
        """The upstream HF checkpoint under an HF ``model_path``, else this module's split subfolder.

        ``args.model_path`` stays the module's subfolder either way: under an HF
        ``model_path`` it is the weight-free view's, where the config and assets
        are read from.
        """
        return self.hf_source.weights_path if self.hf_source is not None else self.args.model_path

    @property
    def module_name(self) -> str:
        """This module's name — the same identity the base calls ``model_name``.

        It is the ``<module>/`` checkpoint subdir and how the graph addresses it,
        so the omni-side name is kept rather than making every call site say
        ``model_name`` about a module.
        """
        return self.model_name

    @property
    def parallel_state_name(self) -> str:
        """Registry key for this module's :class:`ParallelState`."""
        return f"{self._parallel_state_prefix}:{self.module_name}" if self._parallel_state_prefix else self.module_name

    @property
    def omni_module(self) -> nn.Module:
        """The bare module this runtime built, for :class:`OmniModel` to hold.

        ``self.model`` may be a DDP / LoRA wrapper around it; that wrapper stays
        on the runtime side and is what :class:`OmniModelRuntime` calls.
        """
        return unwrap_module_chain(self.model)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run this module's forward inside its own ``ParallelState``.

        The graph normally reaches the module through
        :meth:`OmniModelRuntime.module_context`, which scopes it. Calling the
        runtime directly has to scope it too: attention resolves its all-to-all
        group from the *current* state, so an unscoped forward under Ulysses SP
        would communicate over the orchestrator's ranks instead of this module's.
        """
        with self._scoped():
            return super().__call__(*args, **kwargs)

    def _init_eager_inference(self) -> None:
        """Single-process eager load via ``from_pretrained`` + ``device_map``."""
        assert self.is_eager
        from . import OMNI_MODEL_REGISTRY

        model_path = self.args.model_path
        model_type = self.module_config.model_type
        cls = OMNI_MODEL_REGISTRY[model_type]()
        module_dtype = getattr(self.module_config, "dtype", None) or torch.bfloat16
        if isinstance(module_dtype, str):
            module_dtype = getattr(torch, module_dtype)
        if dist.is_initialized():
            device_map: Any = {"": f"{get_device_type()}:{int(os.getenv('LOCAL_RANK', 0))}"}
        else:
            device_map = "auto"

        source_desc = self.hf_source.path if self.hf_source is not None else model_path
        logger.info_rank0(
            f"OmniModuleRuntime '{self.module_name}': eager inference load "
            f"(model_type={model_type}, cls={cls.__name__}, device_map={device_map}) from {source_desc}"
        )
        self.model = load_omni_module(
            cls,
            self.module_name,
            self.module_config,
            model_path,
            hf_source=self.hf_source,
            bind_assets=False,
            torch_dtype=module_dtype,
            device_map=device_map,
        ).eval()
        self.model_config = self.model.config
        self._build_model_assets()

    def _build_model(self) -> None:
        """Meta-init this module's sub-model from ``module_config``.

        The config comes from the composed :class:`OmniConfig`, which already
        applied this module's ``model_config`` and ``ops_implementation``
        overwrites; :attr:`weights_path` is read only for the weights.

        Under an HF ``model_path`` the module is built on meta first so the
        :class:`~veomni.models.seed_omni.utils.hf_layout.HFSourceKeyConverter`
        is in place before any weight is read — here for a non-meta
        ``init_device``, otherwise by the parallelize step.
        """
        args = self.args
        logger.info_rank0(f"OmniModuleRuntime '{self.module_name}': build module model")
        from .. import build_foundation_model

        acc = self.mesh_accelerator
        init_device = "meta" if self.reads_offline_cache else acc.init_device
        self.model = build_foundation_model(
            config_path=self.module_config,
            weights_path=args.model_path if self.hf_source is None else None,
            torch_dtype="float32" if acc.fsdp_config.mixed_precision.enable else "bfloat16",
            init_device=init_device if self.hf_source is None else "meta",
            ops_implementation=self.module_config.ops_config,
        )
        if self.hf_source is not None:
            from ..checkpoint.weights import load_model_weights
            from .utils.hf_layout import attach_hf_source_converter

            attach_hf_source_converter(self.model, self.hf_source, self.module_name)
            # Mirrors the loaders' ``empty_init``: off rank 0 a CPU init stays on meta.
            off_rank0 = dist.is_initialized() and dist.get_rank() != 0
            if init_device != "meta" and not (init_device == "cpu" and off_rank0):
                load_model_weights(self.model, self.hf_source.weights_path, init_device)
        self.model_config = self.model.config

    def _build_model_assets(self) -> None:
        """Bind this module's preprocessor onto the model itself.

        A standalone runtime keeps the tokenizer/processor beside the model
        because the trainer's data pipeline reads through it. A module's caller
        is the graph, which addresses the *module* — so the assets are attached
        to the model (``bind_module_assets``) and travel with it, and
        :attr:`model_assets` reads them back off the live model rather than
        from a cached list.

        Meta-init skips ``from_pretrained``, so vision modules and text encoders
        that need a processor or tokenizer at train time get one here from this
        module's weights path. A no-op when the module declares no
        ``preprocessor_class``, or when an earlier eager ``from_pretrained``
        already bound one.
        """
        model = self.model
        label = type(model).__name__
        if getattr(type(model), "preprocessor_class", None) is None:
            return
        # No "already bound?" test here: `bind_module_assets` is idempotent and
        # decides per asset. Reading "some asset is set" as "this module is
        # bound" is what used to cost a text encoder its image and video
        # processors once anything had set its tokenizer -- the public
        # `tokenizer` setter does exactly that.
        try:
            from .modules.module_processing_base import bind_module_assets

            bind_module_assets(
                model,
                checkpoint_path=self.args.model_path,
                config_overrides=self.args.model_config,
            )
        except Exception as e:  # noqa: BLE001 — surfaced lazily by the module if the modality is used
            logger.warning_once(
                f"OmniModuleRuntime '{label}': could not bind module assets from {self.args.model_path}: {e}."
            )
            return
        logger.info_rank0(f"OmniModuleRuntime '{label}': bound module assets.")

    def _freeze_model_module(self) -> None:
        """Freeze + LoRA this module, heading the base's report with its name.

        Which parameters freeze is the *module's* decision (``JanusVqvae`` freezes
        only its codec, most modules train in full), so the base's
        model-declares-its-own-policy hook is what runs. Only the logging differs:
        N modules build in sequence, so the parameter table and VRAM reading the
        base prints would otherwise say nothing about which module moved the
        number. A header rather than a second reading, so the log carries one
        VRAM line per module instead of two.
        """
        logger.info_rank0(f"OmniModuleRuntime '{self.module_name}': freeze + LoRA")
        super()._freeze_model_module()

    def on_lora_matched_nothing(self) -> None:
        """A module the LoRA config did not target simply stays frozen.

        The composed model's ``lora_config`` reaches **every** module (it is a
        ``BaseModelArguments`` field, fanned out by ``_to_module_global_args``),
        so "no targets here" is the normal way to say *adapt the LLM, leave the
        ViT and the VAE alone* — not the misconfiguration it would be for a
        single-model job. The module then has no trainable parameters, which the
        rest of this class already handles: no optimizer, no lr-scheduler, no
        checkpoint manager, and an HF weight load rather than a DCP restore.

        A config that targets *nothing anywhere* **and** leaves the composed
        model with no trainable parameters is still an error; only the composer
        can see that. It is raised in :func:`build_omni_model_runtime`.
        """
        logger.info_rank0(
            f"OmniModuleRuntime '{self.module_name}': the LoRA config matched no parameters here; "
            "training this module frozen."
        )

    def _build_parallelized_model(self) -> None:
        """Let the base build compile and wrap — except when the composed model owns the wrap.

        Under ``fsdp_scope='model'`` the composed ``OmniModel`` wraps once, so this
        module applies what must precede that wrap and returns instead of calling
        the base build. Compilation is not part of that: the launcher rejects
        ``torch_compile`` under this scope in ``_validate_composed_wrap``, so there
        is nothing here to compile and no per-module compile log to emit.
        """
        if self.wrap_omni_model:
            self._apply_async_activation_offload()
            logger.info_rank0(
                f"OmniModuleRuntime '{self.module_name}': leaving the FSDP wrap to the composed "
                "OmniModel (accelerator.fsdp_config.fsdp_scope='model')."
            )
            return
        super()._build_parallelized_model()

    def _compile_config(self):
        """This module's compile settings, or everything off if it did not opt in.

        Under ``fsdp_scope='model'`` the composed ``OmniModel`` does the wrapping,
        so the launcher's ``fsdp_mode`` has to be consulted as well: that wrap
        refuses DDP, and a module overlay saying ``fsdp2`` cannot change it.
        Under ``fsdp_scope='module'`` the module's own overlay *is* its wrap, so
        the launcher is not consulted — otherwise a ``fsdp2`` child would be
        disabled by a ``ddp`` launcher default it never uses.
        """
        return module_compile_config(
            self.args.accelerator,
            global_accelerator=self._global_accelerator if self.wrap_omni_model else None,
        )

    def build_after_omni_model_wrap(self) -> None:
        """Training steps that need the wrapped parameters, once the composed OmniModel is wrapped.

        Under ``fsdp_scope='model'`` :meth:`__init__` stops after building this
        module on meta; the recompute apply step, the optimizer and the checkpoint
        manager all need the DTensor parameters ``fully_shard`` creates, so
        :class:`OmniModelRuntime` calls this after its wrap. Inference needs
        none of them.
        """
        with self._scoped():
            self._apply_recompute_policy()
            self._build_optimizer_checked(
                self._checkpoint_ownership_path(),
                module=getattr(self, "module_name", getattr(self, "model_name", "")),
            )
            self.build_checkpoint()

    def _apply_recompute_policy(self) -> None:
        """Arm checkpointing and apply this module's recompute policy.

        The composed wrap runs ``build_parallelize_model`` with
        ``enable_gradient_checkpointing=False`` (each module arms its own), so this
        is where ``fsdp_scope='model'`` gets both: HF's entry point first, then the
        per-block decisions, never the other way round — a later
        ``gradient_checkpointing_enable`` writes over every block's function.

        The enable carries this module's recompute context, so the entry points the
        policy does not bind (an inactive policy, or a model whose blocks were not
        found) still recompute inside the module's ``ParallelState``; the policy
        composes the same context onto the blocks it does bind.
        """
        gc = self.args.accelerator.gradient_checkpointing
        if not gc.enable:
            return
        model = unwrap_module_chain(self.model)
        policy = self._build_recompute_policy()

        gradient_checkpointing_kwargs = {
            "use_reentrant": gc.enable_reentrant,
            "context_fn": recompute_utils.recompute_context_fn(policy.recompute_context) or noop_context_fn,
            "early_stop": gc.early_stop,
        }

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        # ``basic_modules`` is what ranks the block stacks, the same list the
        # ``fsdp_scope='module'`` path hands to the wrap; without it the two scopes
        # could bind different stacks for one configuration.
        recompute_utils.apply_recompute_policy(model, policy, basic_modules=list(self.args.basic_modules or []))

    def _recompute_context(self):
        """Run the recompute half of every checkpointed block under this module's ParallelState.

        The forward is already wrapped in :meth:`OmniModelRuntime.module_context`, but
        the recompute (in backward) escapes it: reads of the free
        ``get_parallel_state()`` (EP groups, vocab-parallel ``emb`` group, …) must
        resolve to this module's mesh there too. Both the enable and every block the
        policy binds carry this, so SAC and the module's scoping survive together.
        """
        return partial(use_parallel_state, self.parallel_state_name)

    def _scoped(self):
        """Context manager making this module's ParallelState current.

        The module owns its parallelism: every method that reads
        ``get_parallel_state()`` (optimizer / lr-scheduler build, gradient clip)
        enters this itself, so the orchestrator can call them plainly without
        knowing (or wrapping) the module's private state.

        An eager-inference module never runs :meth:`setup` (a mesh needs a
        process group it may not have), so its scope is a no-op.
        """
        if self.is_eager:
            return nullcontext()
        return use_parallel_state(self.parallel_state_name)

    @property
    def has_trainable_parameters(self) -> bool:
        """Whether any parameter of this module requires grad (cached after first use)."""
        if self._has_trainable_parameters is None:
            self._has_trainable_parameters = any(param.requires_grad for param in self.model.parameters())
        return self._has_trainable_parameters

    @property
    def skip_hf_weight_load(self) -> bool:
        """Whether this module's initial HF weight materialization can be skipped.

        A full non-LoRA resume already carries model weights, so materializing the
        HF checkpoint first only to overwrite it costs a second memory peak that
        can OOM large MoE modules. Skipping is safe **only** if a DCP checkpoint
        will actually restore this module — and for a fully-frozen module
        :meth:`build_checkpoint` installs no checkpoint manager at all, so nothing
        would ever write its weights and it must load the released HF ones.
        """
        load_path = self.train_args.checkpoint.load_path if self.train_args is not None else None
        if not should_skip_hf_weight_load(load_path, self.args.lora_config):
            return False

        # A parameterless module has no persistent state for HF or DCP to restore,
        # so there is nothing to materialize.
        if not self.model.state_dict():
            return True

        if not self.has_trainable_parameters:
            logger.info_rank0(
                f"OmniModuleRuntime[{self.module_name}]: fully frozen module has persistent model state; "
                "loading HF weights because no module DCP checkpoint will restore it."
            )
            return False

        return True

    def _build_optimizer(self, param_groups: Optional[List[dict]] = None) -> None:
        """Build this module's optimizer, scoped to its own ParallelState.

        A distributed optimizer (Muon) reads ``get_parallel_state()`` at build
        time, so it must resolve to this module's mesh, not the orchestrator's.
        A no-op for a fully-frozen module: there is nothing to step.

        A module that defines ``configure_optimizer(optimizer)`` gets the built
        optimizer before the lr-scheduler is built and a checkpoint is loaded into
        it, so it can adjust its param groups or register step hooks.
        """
        if not self.has_trainable_parameters:
            return
        with self._scoped():
            super()._build_optimizer(param_groups)
            configure_optimizer = getattr(self.omni_module, "configure_optimizer", None)
            if callable(configure_optimizer):
                configure_optimizer(self.optimizer)

    def _build_lr_scheduler(self, total_steps: int) -> None:
        """Build this module's lr-scheduler over ``total_steps``.

        :meth:`~veomni.models.seed_omni.omni_model_runtime.OmniModelRuntime._build_lr_scheduler`
        calls this with the ``total_steps`` the trainer computes once the
        dataset-derived ``train_steps`` (already clamped by the global
        ``train.max_steps`` debug cap) is known. A no-op for a fully-frozen
        module: there is no optimizer to schedule.
        """
        if not self.has_trainable_parameters:
            return
        with self._scoped():
            super()._build_lr_scheduler(total_steps)

    def clip_grad_norm(self, max_norm: Optional[float] = None, norm_type: float = 2.0) -> float:
        """Clip this module's grads under its own parallelism; return the module norm.

        Uses the omni-module clipper rather than the base's whole-model one: the
        orchestrator combines the per-module norms itself (see
        :meth:`OmniModelRuntime.clip_grad_norm`), so this must return *this*
        module's norm without reducing across modules.
        """
        if max_norm is None:
            max_norm = self.args.optimizer.max_grad_norm
        with self._scoped():
            return veomni_omni_module_clip_grad_norm(self.model, max_norm, norm_type)

    def _model_reshard(self, reshard: bool) -> None:
        """Set ``set_reshard_after_backward`` on this module's FSDP2 units.

        A gradient-accumulation optimization owned per-module: the orchestrator
        decides *when* (``reshard=False`` on the first micro-step to keep params
        gathered across the window and skip the reshard → re-all-gather churn;
        ``reshard=True`` on the last so the final backward frees the full
        params). This method only *applies* that intent to this module — trading
        param memory for communication.

        Read the wrap-time ``fsdp_config`` (not the orchestrator's): under
        ``fsdp_scope='model'`` that is the top-level accelerator so a module
        YAML ``ddp`` overlay does not skip reshard on an FSDP-wrapped child;
        otherwise it is the module's own merged ``accelerator``. A DDP module
        has no FSDP2 units to toggle (skipped by the ``isinstance`` check), and
        a module that keeps ``reshard_after_backward=True`` opts out here. No
        ``ParallelState`` is read (unlike :meth:`clip_grad_norm`), so this needs no
        scoping — ``set_reshard_after_backward`` just flips a flag on the unit.
        """
        fsdp_cfg = self.mesh_accelerator.fsdp_config
        if fsdp_cfg.fsdp_mode != "fsdp2" or fsdp_cfg.reshard_after_backward:
            return
        # ``set_reshard_after_backward`` recurses into every nested FSDP unit by
        # default, so one call on the root-sharded model covers them all (the
        # generic ``parallelize_model_fsdp2`` ``fully_shard``s the root). A model
        # that declares its own ``build_parallelize_model`` may leave the root
        # un-sharded — it then owns its reshard policy, so skip rather than
        # assume a root FSDP unit.
        model = self.model
        if isinstance(model, FSDPModule):
            model.set_reshard_after_backward(reshard)

    def build_checkpoint(self) -> None:
        """Build this module's DCP / HF / LoRA checkpoint manager.

        Fully-frozen modules (no ``requires_grad`` params) get **no** manager:
        there is nothing to train, no optimizer to snapshot, and weights stay at
        the released checkpoint (e.g. a frozen encoder). That is why
        every save/load below tolerates a missing manager, where the base can
        assume one.
        """
        if not any(p.requires_grad for p in self.model.parameters()):
            logger.info_rank0(f"OmniModuleRuntime[{self.module_name}]: fully frozen — skipping DCP/HF checkpoint.")
            if any(
                getattr(self.omni_module, hook, None) is not None for hook in ("extra_state_dict", "rng_state_dict")
            ):
                logger.warning_rank0(
                    f"OmniModuleRuntime[{self.module_name}]: the fully frozen module contributes extra checkpoint state, "
                    "but has no checkpoint manager, so that state is not saved. Keep it on a trainable module."
                )
            self._has_trainable_parameters = False
            self.checkpoint = None
            return
        self.checkpoint = OmniModuleCheckpointManager(self)

    def load(self) -> None:
        """Resume this module's DCP checkpoint, if one is configured."""
        if self.checkpoint is not None:
            self.checkpoint.load()

    def extra_state(self) -> dict[str, Any]:
        """Return optional module-owned checkpoint state under a private namespace.

        ``extra_state_dict`` / ``load_extra_state_dict`` are the generic hooks.
        The RNG pair remains a compatibility path for existing modules.
        """
        save = getattr(self.omni_module, "extra_state_dict", None)
        if save is not None:
            if getattr(self.omni_module, "load_extra_state_dict", None) is None:
                logger.warning_rank0(
                    f"OmniModuleRuntime[{self.module_name}]: extra_state_dict is defined without "
                    "load_extra_state_dict; saved state cannot be restored."
                )
            return {"module_extra_state": save()}
        rng_state_dict = getattr(self.omni_module, "rng_state_dict", None)
        return {} if rng_state_dict is None else {"module_rng_state": rng_state_dict()}

    def load_extra_state(self, extra_state: dict[str, Any]) -> None:
        state = extra_state.get("module_extra_state")
        load = getattr(self.omni_module, "load_extra_state_dict", None)
        if state is not None and load is not None:
            with self._scoped():
                load(state)
            return
        rng_state = extra_state.get("module_rng_state")
        if rng_state is None:
            return
        load_rng = getattr(self.omni_module, "load_rng_state_dict", None)
        if load_rng is None:
            logger.warning_rank0(
                f"OmniModuleRuntime[{self.module_name}]: checkpoint carries module RNG state, "
                "but the module has no load_rng_state_dict hook; state was not restored."
            )
            return
        with self._scoped():
            load_rng(rng_state)

    def save_dcp(self, state: "TrainerState") -> None:
        """Write this module's distributed checkpoint (train resume)."""
        if self.checkpoint is not None:
            self.checkpoint.save_dcp(state)

    def save_hf_or_lora(self, state: "TrainerState", stage: str = "step_end") -> None:
        """Export this module's HF weights, or its LoRA adapter when LoRA is enabled."""
        if self.checkpoint is not None:
            self.checkpoint.save_hf_or_lora(state, stage=stage)

    def wait_for_pending_save(self) -> None:
        """Block until this module's in-flight async save is on disk, if any."""
        if self.checkpoint is not None:
            self.checkpoint.wait_for_pending_save()

    def save_model_assets(self) -> None:
        """Not a module's job — the composed model writes the shared sidecars.

        The base writes ``model_assets`` into ``model_assets_dir``. For a composed
        model that directory is the omni root's, which
        :meth:`OmniModelRuntime.save_model_assets` writes, putting each module's
        :attr:`model_assets` under ``<root>/<module>/`` beside the root config.
        """
        raise NotImplementedError(
            f"OmniModuleRuntime '{self.module_name}' does not write model assets; "
            "the composed checkpoint root's assets go through OmniModelRuntime.save_model_assets()."
        )

    @property
    def model_assets(self) -> List[Any]:
        """This module's config + processor/tokenizer sidecars, read off the live model.

        :meth:`_build_model_assets` binds them onto the model rather than caching
        a list. ``self.model`` may still be DDP-wrapped here (FSDP2 composes in
        place and exposes the raw model's attributes, but
        ``DistributedDataParallel`` does not forward unknown attribute lookups to
        ``.module``) — unwrap first so they resolve regardless of ``dp_mode``.
        """
        model = unwrap_module_chain(self.model)
        assets: List[Any] = []
        cfg = getattr(model, "config", None)
        if cfg is not None:
            assets.append(cfg)
        for attr in ("_processor", "_image_processor", "_video_processor", "_tokenizer"):
            asset = getattr(model, attr, None)
            if asset is not None:
                assets.append(asset)
        return assets


def build_omni_module_runtime(
    args: "OmniModuleRuntimeArguments",
    module_name: str,
    *,
    module_config: "OmniModuleConfig",
    global_accelerator: "AcceleratorConfig",
    train_args: Optional["OmniTrainingArguments"] = None,
    for_inference: bool = False,
    hf_source: Optional["HFSource"] = None,
    parallel_state_prefix: str = "",
) -> OmniModuleRuntime:
    """Build the :class:`OmniModuleRuntime` for one module of a composed model."""
    return OmniModuleRuntime(
        args,
        module_name=module_name,
        module_config=module_config,
        global_accelerator=global_accelerator,
        train_args=train_args,
        for_inference=for_inference,
        hf_source=hf_source,
        parallel_state_prefix=parallel_state_prefix,
    )


__all__ = [
    "OmniModuleRuntime",
    "build_omni_module_runtime",
    "composed_model_owns_wrap",
    "module_compile_config",
]
