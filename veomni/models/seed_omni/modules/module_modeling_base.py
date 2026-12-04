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

"""Base class for every SeedOmni sub-module ``modeling.py``.

:class:`PretrainedOmniModule` is both:

* an HF ``PreTrainedModel`` (weights, ``forward``, FSM ``generate``, bare
  ``from_pretrained`` / ``save_pretrained``), and
* its own VeOmni per-module runtime via :class:`~veomni.models.model_runtime.VeOmniRuntimeMixin`
  (meta-init, freeze/LoRA, FSDP2/DDP wrap, per-module ``ParallelState``,
  optimizer, lr-scheduler, gradient clip, and per-module checkpoint manager).

Bare HF construction (``Cls(config)`` / ``Cls.from_pretrained(...)``) binds no
distributed state; :meth:`PretrainedOmniModule.build` runs the VeOmni build
sequence and attaches the runtime fields onto the constructed module. Any
outer wrapper that replaces the module object (``DistributedDataParallel`` or
:class:`~veomni.lora.VeOmniLoraModel`) is stored in a private ``_engine`` slot
via ``object.__setattr__`` so ``nn.Module._modules`` and ``state_dict()`` stay
clean.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.utils.checkpoint import noop_context_fn

from veomni.distributed.clip_grad_norm import veomni_omni_module_clip_grad_norm
from veomni.distributed.parallel_state import use_parallel_state
from veomni.models.model_runtime import VeOmniRuntimeMixin
from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel
from veomni.models.seed_omni.mixins.offline_encoding_mixin import OfflineEncodingMixin
from veomni.models.seed_omni.utils.checkpoint import OmniModuleCheckpointManager
from veomni.utils import logging, recompute_utils
from veomni.utils.checkpoint_utils import should_skip_hf_weight_load
from veomni.utils.device import get_device_type


if TYPE_CHECKING:
    from veomni.arguments.arguments_types import AcceleratorConfig
    from veomni.arguments.omni_arguments_types import OmniModuleRuntimeArguments, OmniTrainingArguments
    from veomni.models.seed_omni.modules.module_configuration_base import OmniModuleConfig
    from veomni.models.seed_omni.utils.hf_layout import HFSource
    from veomni.trainer.callbacks import TrainerState


logger = logging.get_logger(__name__)


def composed_model_owns_wrap(accelerator: AcceleratorConfig) -> bool:
    """Whether the top-level ``accelerator`` wraps the composed :class:`OmniModel` once.

    The one rule both sides read: :class:`OmniModel` wraps the parent exactly
    when this holds, and every :class:`PretrainedOmniModule` skips its own wrap
    exactly when this holds. A module's own ``fsdp_scope`` overlay is not
    consulted — letting it differ would wrap that module twice, or leave it on
    meta with nothing left to wrap it.
    """
    fsdp_config = accelerator.fsdp_config
    return fsdp_config.fsdp_scope == "model" and fsdp_config.fsdp_mode != "eager"


def module_compile_config(accelerator: AcceleratorConfig, *, global_accelerator: Any = None):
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
    from veomni.distributed.torch_compile import CompileConfig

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


def _module_reads_offline_cache(module_config: Any, train_args: Any) -> bool:
    """Whether ``module_config`` runs on cached data under ``offline_training``."""
    if train_args is None or train_args.training_task != "offline_training":
        return False
    from veomni.models.loader import get_model_class

    model_cls = get_model_class(module_config)
    return isinstance(model_cls, type) and issubclass(model_cls, OfflineEncodingMixin)


class PretrainedOmniModule(PreTrainedModel, VeOmniRuntimeMixin):
    """Base for every ``modules/<family>/<sub>/modeling.py`` class.

    Combines the HF ``PreTrainedModel`` contract (weights, ``forward``, FSM
    ``generate`` endpoints) with the VeOmni per-module training/inference
    runtime lifecycle (:class:`VeOmniRuntimeMixin`).

    Note: class-level annotations deliberately avoid ``TYPE_CHECKING``-only
    names because transformers v5's ``PreTrainedModel.__init_subclass__`` calls
    ``typing.get_type_hints(cls)`` over every base class at subclass creation.
    """

    #: Whether this module can hand its sequence-parallel shard straight to the
    #: next module in the graph instead of all-gathering it back to the full
    #: sequence (``ParallelState.skip_sp_gather_between_modules``).
    #:
    #: ``False`` by default. A module that implements the handoff sets
    #: ``supports_sp_sharded_handoff = True`` on its own class, beside its other
    #: class attributes; a family whose reason is not obvious says why in a
    #: comment next to it.
    #:
    #: What ``True`` claims: once ``pre_forward`` has sliced this rank's
    #: ``1 / sp_size`` chunk and ``forward`` has run, ``post_forward`` writes, item
    #: by item and in carrier order, exactly this rank's slice of the packed
    #: backbone sequence onto ``item.value`` -- no gather, no reordering, and no
    #: padding left on the last item beyond the SP pad tail, which the consumer
    #: recomputes from the same lengths. A module that gathers unconditionally, or
    #: whose outputs are not a plain concatenation of the carrier items (a packed
    #: MoT scattering through a dense two-stream mask, an image-batch-dim VAE),
    #: leaves this ``False``. A module that never moves sequence activations
    #: through the carrier (an n-gram table lookup) satisfies it trivially and may
    #: say ``True``.
    #:
    #: :meth:`~veomni.models.seed_omni.modeling_omni.OmniModel.build` rejects a
    #: run that turns the switch on while any participating module leaves this
    #: ``False``, so the two sides of a handoff can never disagree.
    supports_sp_sharded_handoff: bool = False

    # Runtime slots — defaults for bare HF instances (no distributed build run).
    # ``_engine`` is ONLY ever assigned via ``object.__setattr__`` so a DDP /
    # LoRA wrapper never enters ``nn.Module._modules``.
    _engine: Any = None
    args: Any = None
    model_name: Any = None
    module_config: Any = None
    train_args: Any = None
    hf_source: Any = None
    optimizer: Any = None
    lr_scheduler: Any = None
    checkpoint: Any = None
    _global_accelerator: Any = None
    _has_trainable_parameters: Any = None

    # ------------------------------------------------------------------
    # HF modeling surface (bare + runtime)
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any):
        """Load weights, then bind module-owned processor / tokenizer sidecars."""
        from .module_processing_base import bind_module_assets

        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        # ``kwargs`` may carry an HF ``config=<PretrainedConfig>`` (the loaded
        # module config, forwarded by ``OmniModel._load_modules``) — that's a
        # different "config" than the launcher/runtime overrides dict
        # ``config_overrides`` represents. Strip the HF ``config`` key before
        # binding so it cannot collide with a preprocessor helper that also
        # takes a positional ``config``.
        config_overrides = {k: v for k, v in kwargs.items() if k != "config"}
        bind_module_assets(
            model,
            checkpoint_path=str(pretrained_model_name_or_path),
            config_overrides=config_overrides,
        )
        return model

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        *args: Any,
        save_module_weights: bool = True,
        **kwargs: Any,
    ) -> None:
        """Write this module's config and its processor / tokenizer sidecars.

        ``save_module_weights=False`` skips the weight files. The sidecars are
        written either way, so a weights-free export can still preprocess.
        Weights go last so this module's ``config.json`` is the one that remains.
        """
        save_directory = str(save_directory)
        os.makedirs(save_directory, exist_ok=True)
        for attr in ("_processor", "_image_processor", "_video_processor", "_tokenizer"):
            asset = getattr(self, attr, None)
            if asset is not None and hasattr(asset, "save_pretrained"):
                asset.save_pretrained(save_directory)
        if not save_module_weights:
            self.config.save_pretrained(save_directory)
            return
        super().save_pretrained(save_directory, *args, **kwargs)

    def get_assets(self) -> list[Any]:
        """Module-owned auxiliary artefacts to save alongside the weights."""
        return []

    def generate(self, generation_kwargs: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Default FSM endpoint: same as training ``forward``. Override when inference differs.

        :class:`~veomni.models.seed_omni.modeling_omni.OmniModel` calls
        ``generate(**ctx, generation_kwargs=...)`` for every generation-graph
        node. Bare endpoints resolve to this method.
        """
        del generation_kwargs
        return self.forward(**kwargs)

    def reset_local_inference_state(self) -> None:
        """Reset per-turn state inside an ongoing generation request."""
        return None

    def reset_global_inference_state(self) -> None:
        """Reset the full request-level inference state."""
        self.reset_local_inference_state()

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        """Abort-only flush of leftover buffers into a one-shot ``generated`` payload.

        Invoked when generation hits ``max_new_tokens`` before ``done``, not
        after a normal FSM completion.
        """
        del ctx
        return {}

    # ------------------------------------------------------------------
    # VeOmni runtime surface (per-module build / wrap / opt / ckpt)
    # ------------------------------------------------------------------

    @property
    def runtime_model(self) -> nn.Module:
        """The live execution module: DDP/LoRA wrapper in ``_engine`` if present, else ``self``."""
        engine = self._engine
        return engine if engine is not None else self

    def set_runtime_model(self, value: nn.Module | None) -> None:
        """Store a DDP / LoRA wrapper in ``_engine`` outside ``nn.Module._modules``."""
        object.__setattr__(self, "_engine", None if (value is None or value is self) else value)

    def train(self, mode: bool = True):
        super().train(mode)
        engine = self._engine
        if engine is not None and engine.training != mode:
            engine.training = mode
        return self

    @property
    def omni_module(self) -> PretrainedOmniModule:
        """The bare :class:`PretrainedOmniModule` (``self``)."""
        return self

    @property
    def model_config(self) -> Any:
        """Alias for :attr:`config` matching :class:`VeOmniModelRuntime.model_config`."""
        return self.config

    @property
    def module_name(self) -> Any:
        """This module's name — the same identity the base calls ``model_name``."""
        return self.model_name

    @property
    def is_eager(self) -> bool:
        """Whether this module is loaded unwrapped in one process (``fsdp_mode='eager'``).

        Inference only: it skips :meth:`setup`, so it has no mesh, no
        :class:`ParallelState` and no wrap. The generic parallelize step rejects
        ``eager`` for training.
        """
        if self.args is None:
            return True
        return self.args.accelerator.fsdp_config.fsdp_mode == "eager"

    @property
    def wrap_omni_model(self) -> bool:
        """Whether the composed :class:`OmniModel` owns this module's FSDP wrap.

        True under a top-level ``fsdp_scope='model'``: the module is built on
        meta and left unwrapped, and :class:`OmniModel` wraps the parent once.
        ``_validate_composed_wrap`` rejects an eager module under that scope
        when the launcher args are resolved.
        """
        return self._global_accelerator is not None and composed_model_owns_wrap(self._global_accelerator)

    @property
    def mesh_accelerator(self) -> AcceleratorConfig:
        """The top-level accelerator once the composed model owns the wrap.

        Under ``fsdp_scope='model'`` the mesh, init device and wrap all belong to
        :class:`OmniModel`, so this module's YAML overlay (its own DDP /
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
        nothing to train or save.
        """
        cfg = self.module_config if self.module_config is not None else getattr(self, "config", None)
        if cfg is not None:
            return _module_reads_offline_cache(cfg, self.train_args)
        if self.train_args is None or self.train_args.training_task != "offline_training":
            return False
        return isinstance(self, OfflineEncodingMixin)

    @property
    def weights_path(self) -> str | None:
        """The upstream HF checkpoint under an HF ``model_path``, else this module's split subfolder.

        ``args.model_path`` stays the module's subfolder either way: under an HF
        ``model_path`` it is the weight-free view's, where the config and assets
        are read from.
        """
        return self.hf_source.weights_path if self.hf_source is not None else self.args.model_path

    def _bind_runtime(
        self,
        args: OmniModuleRuntimeArguments,
        module_name: str,
        *,
        module_config: OmniModuleConfig,
        global_accelerator: AcceleratorConfig,
        train_args: OmniTrainingArguments | None = None,
        hf_source: HFSource | None = None,
    ) -> PretrainedOmniModule:
        """Attach runtime metadata onto a constructed :class:`PretrainedOmniModule`."""
        self.args = args
        self.model_name = module_name
        self.module_config = module_config
        self.hf_source = hf_source
        self.train_args = train_args
        self.optimizer = None
        self.lr_scheduler = None
        self.checkpoint = None
        self._global_accelerator = global_accelerator
        self._has_trainable_parameters = None
        object.__setattr__(self, "_engine", None)
        return self

    @classmethod
    def _build_eager_inference(
        cls,
        args: OmniModuleRuntimeArguments,
        module_name: str,
        *,
        module_config: OmniModuleConfig,
        global_accelerator: AcceleratorConfig,
        train_args: OmniTrainingArguments | None = None,
        hf_source: HFSource | None = None,
    ) -> PretrainedOmniModule:
        """Single-process eager load via ``from_pretrained`` + ``device_map``."""
        from veomni.models.seed_omni import OMNI_MODEL_REGISTRY

        model_path = args.model_path
        model_type = module_config.model_type
        model_cls = OMNI_MODEL_REGISTRY[model_type]()
        module_dtype = getattr(module_config, "dtype", None) or torch.bfloat16
        if isinstance(module_dtype, str):
            module_dtype = getattr(torch, module_dtype)
        if dist.is_initialized():
            device_map: Any = {"": f"{get_device_type()}:{int(os.getenv('LOCAL_RANK', 0))}"}
        else:
            device_map = "auto"

        if hf_source is not None:
            from veomni.models.seed_omni.utils.hf_layout import load_module_from_hf_source

            logger.info_rank0(
                f"PretrainedOmniModule '{module_name}': eager inference load "
                f"(model_type={model_type}, cls={model_cls.__name__}, device_map={device_map}) from {hf_source.path}"
            )
            module = load_module_from_hf_source(
                model_cls,
                module_config,
                hf_source,
                module_name,
                device_map=device_map,
                torch_dtype=module_dtype,
            ).eval()
        else:
            logger.info_rank0(
                f"PretrainedOmniModule '{module_name}': eager inference load "
                f"(model_type={model_type}, cls={model_cls.__name__}, device_map={device_map}) from {model_path}"
            )
            module = model_cls.from_pretrained(
                model_path,
                config=module_config,
                torch_dtype=module_dtype,
                device_map=device_map,
            ).eval()

        module._bind_runtime(
            args,
            module_name=module_name,
            module_config=module_config,
            global_accelerator=global_accelerator,
            train_args=train_args,
            hf_source=hf_source,
        )
        module._build_model_assets()
        return module

    @classmethod
    def _build_foundation_module(
        cls,
        args: OmniModuleRuntimeArguments,
        module_name: str,
        *,
        module_config: OmniModuleConfig,
        mesh_accelerator: AcceleratorConfig,
        reads_offline_cache: bool,
        hf_source: HFSource | None = None,
    ) -> PretrainedOmniModule:
        """Meta-init this module's sub-model from ``module_config``.

        The config comes from the composed :class:`OmniConfig`, which already
        applied this module's ``model_config`` and ``ops_implementation``
        overwrites; ``hf_source`` / ``args.model_path`` is read only for the weights.

        Under an HF ``model_path`` the module is built on meta first so the
        :class:`~veomni.models.seed_omni.utils.hf_layout.HFSourceKeyConverter`
        is in place before any weight is read — here for a non-meta
        ``init_device``, otherwise by the parallelize step.
        """
        from veomni.models import build_foundation_model

        logger.info_rank0(f"PretrainedOmniModule '{module_name}': build module model")
        init_device = "meta" if reads_offline_cache else mesh_accelerator.init_device
        module = build_foundation_model(
            config_path=module_config,
            weights_path=args.model_path if hf_source is None else None,
            torch_dtype="float32" if mesh_accelerator.fsdp_config.mixed_precision.enable else "bfloat16",
            init_device=init_device if hf_source is None else "meta",
            ops_implementation=module_config.ops_config,
        )
        if hf_source is not None:
            from veomni.models.checkpoint.weights import load_model_weights
            from veomni.models.seed_omni.utils.hf_layout import attach_hf_source_converter

            attach_hf_source_converter(module, hf_source, module_name)
            # Mirrors the loaders' ``empty_init``: off rank 0 a CPU init stays on meta.
            off_rank0 = dist.is_initialized() and dist.get_rank() != 0
            if init_device != "meta" and not (init_device == "cpu" and off_rank0):
                load_model_weights(module, hf_source.weights_path, init_device)
        return module

    @classmethod
    def build(
        cls,
        args: OmniModuleRuntimeArguments,
        module_name: str,
        *,
        module_config: OmniModuleConfig,
        global_accelerator: AcceleratorConfig,
        train_args: OmniTrainingArguments | None = None,
        for_inference: bool = False,
        hf_source: HFSource | None = None,
    ) -> PretrainedOmniModule:
        """Build one VeOmni-managed :class:`PretrainedOmniModule` (mesh + weights + wrap + opt + ckpt)."""
        is_eager = args.accelerator.fsdp_config.fsdp_mode == "eager"
        if for_inference and is_eager:
            return cls._build_eager_inference(
                args,
                module_name=module_name,
                module_config=module_config,
                global_accelerator=global_accelerator,
                train_args=train_args,
                hf_source=hf_source,
            )

        wrap_omni = composed_model_owns_wrap(global_accelerator)
        if for_inference:
            args.accelerator.fsdp_config.mixed_precision.enable = False
            if wrap_omni:
                global_accelerator.fsdp_config.mixed_precision.enable = False

        mesh_acc = global_accelerator if wrap_omni else args.accelerator

        from veomni.distributed.parallel_state import init_parallel_state_from_config

        init_parallel_state_from_config(mesh_acc, module_name)
        reads_cache = False if for_inference else _module_reads_offline_cache(module_config, train_args)

        with use_parallel_state(module_name):
            module = cls._build_foundation_module(
                args,
                module_name=module_name,
                module_config=module_config,
                mesh_accelerator=mesh_acc,
                reads_offline_cache=reads_cache,
                hf_source=hf_source,
            )
            module._bind_runtime(
                args,
                module_name=module_name,
                module_config=module_config,
                global_accelerator=global_accelerator,
                train_args=train_args,
                hf_source=hf_source,
            )
            module._build_model_assets()

            if for_inference:
                # The weight load maps keys onto the PEFT layout whenever
                # ``lora_config`` is set, so the model must already be wrapped.
                module._setup_lora()
                module._build_parallelized_model()
                module.runtime_model.eval()
                return module

            if module.reads_offline_cache:
                # Stay on meta. ``OmniModel._parallelize_composed_model``
                # detaches this module before the composed wrap so it is not
                # materialised with the rest under ``fsdp_scope='model'``.
                logger.info_rank0(
                    f"PretrainedOmniModule '{module.module_name}': mixes in OfflineEncodingMixin, so "
                    "offline_training reads it from the cache; left on meta, frozen and unwrapped."
                )
                module.requires_grad_(False)
                return module

            module._freeze_model_module()
            if module.train_args is not None and module.train_args.training_task == "offline_embedding":
                # Trains nothing, so no module gets an optimizer or a checkpoint manager.
                module.runtime_model.requires_grad_(False)
            module._build_parallelized_model()
            if not module.wrap_omni_model:
                # Parallel-state scoping for recompute rides in the policy; the
                # apply step inside ``_build_parallelized_model`` is the last writer.
                module._build_optimizer()
                module.build_checkpoint()
        return module

    def _build_model_assets(self) -> None:
        """Bind this module's preprocessor onto ``self``.

        Meta-init skips ``from_pretrained``, so vision modules and text encoders
        that need a processor or tokenizer at train time get one here from this
        module's weights path. A no-op when the module declares no
        ``preprocessor_class``, or when an earlier eager ``from_pretrained``
        already bound one.
        """
        label = type(self).__name__
        if getattr(type(self), "preprocessor_class", None) is None:
            return
        try:
            from .module_processing_base import bind_module_assets

            bind_module_assets(
                self,
                checkpoint_path=self.args.model_path,
                config_overrides=self.args.model_config,
            )
        except Exception as e:  # noqa: BLE001 — surfaced lazily by the module if the modality is used
            logger.warning_once(
                f"PretrainedOmniModule '{label}': could not bind module assets from {self.args.model_path}: {e}."
            )
            return
        logger.info_rank0(f"PretrainedOmniModule '{label}': bound module assets.")

    def _freeze_model_module(self) -> None:
        """Freeze + LoRA this module, heading the base's report with its name."""
        logger.info_rank0(f"PretrainedOmniModule '{self.module_name}': freeze + LoRA")
        super()._freeze_model_module()

    def on_lora_matched_nothing(self) -> None:
        """A module the LoRA config did not target simply stays frozen.

        The composed model's ``lora_config`` reaches **every** module (it is a
        ``BaseModelArguments`` field, fanned out by ``_to_module_global_args``),
        so "no targets here" is the normal way to say *adapt the LLM, leave the
        ViT and the VAE alone*. A config that targets *nothing anywhere* **and**
        leaves the composed model with no trainable parameters is still raised
        in :meth:`~veomni.models.seed_omni.modeling_omni.OmniModel.build`.
        """
        logger.info_rank0(
            f"PretrainedOmniModule '{self.module_name}': the LoRA config matched no parameters here; "
            "training this module frozen."
        )

    def _build_parallelized_model(self) -> None:
        """Let the base build compile and wrap — except when the composed model owns the wrap."""
        if self.wrap_omni_model:
            self._apply_async_activation_offload()
            logger.info_rank0(
                f"PretrainedOmniModule '{self.module_name}': leaving the FSDP wrap to the composed "
                "OmniModel (accelerator.fsdp_config.fsdp_scope='model')."
            )
            return
        super()._build_parallelized_model()

    def _compile_config(self):
        """This module's compile settings, or everything off if it did not opt in."""
        return module_compile_config(
            self.args.accelerator,
            global_accelerator=self._global_accelerator if self.wrap_omni_model else None,
        )

    def build_after_omni_model_wrap(self) -> None:
        """Training steps that need the wrapped parameters, once the composed OmniModel is wrapped."""
        with self._scoped():
            self._apply_recompute_policy()
            self._build_optimizer()
            self.build_checkpoint()

    def _apply_recompute_policy(self) -> None:
        """Arm checkpointing and apply this module's recompute policy."""
        gc = self.args.accelerator.gradient_checkpointing
        if not gc.enable:
            return
        policy = self._build_recompute_policy()

        gradient_checkpointing_kwargs = {
            "use_reentrant": gc.enable_reentrant,
            "context_fn": recompute_utils.recompute_context_fn(policy.recompute_context) or noop_context_fn,
            "early_stop": gc.early_stop,
        }

        self.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        recompute_utils.apply_recompute_policy(self, policy, basic_modules=list(self.args.basic_modules or []))

    def _recompute_context(self):
        """Run the recompute half of every checkpointed block under this module's ParallelState."""
        return partial(use_parallel_state, self.module_name)

    def _scoped(self):
        """Context manager making this module's ParallelState current."""
        if self.is_eager:
            return nullcontext()
        return use_parallel_state(self.module_name)

    @property
    def has_trainable_parameters(self) -> bool:
        """Whether any parameter of this module requires grad (cached after first use)."""
        if self._has_trainable_parameters is None:
            self._has_trainable_parameters = any(param.requires_grad for param in self.runtime_model.parameters())
        return self._has_trainable_parameters

    @property
    def skip_hf_weight_load(self) -> bool:
        """Whether this module's initial HF weight materialization can be skipped."""
        load_path = self.train_args.checkpoint.load_path if self.train_args is not None else None
        if not should_skip_hf_weight_load(load_path, self.args.lora_config):
            return False

        # A parameterless module has no persistent state for HF or DCP to restore,
        # so there is nothing to materialize.
        if not self.runtime_model.state_dict():
            return True

        if not self.has_trainable_parameters:
            logger.info_rank0(
                f"PretrainedOmniModule[{self.module_name}]: fully frozen module has persistent model state; "
                "loading HF weights because no module DCP checkpoint will restore it."
            )
            return False

        return True

    def _build_optimizer(self, param_groups: list[dict] | None = None) -> None:
        """Build this module's optimizer, scoped to its own ParallelState."""
        if not self.has_trainable_parameters:
            return
        with self._scoped():
            super()._build_optimizer(param_groups)
            configure_optimizer = getattr(self, "configure_optimizer", None)
            if callable(configure_optimizer):
                configure_optimizer(self.optimizer)

    def _build_lr_scheduler(self, total_steps: int) -> None:
        """Build this module's lr-scheduler over ``total_steps``."""
        if not self.has_trainable_parameters:
            return
        with self._scoped():
            super()._build_lr_scheduler(total_steps)

    def clip_grad_norm(self, max_norm: float | None = None, norm_type: float = 2.0) -> float:
        """Clip this module's grads under its own parallelism; return the module norm."""
        if max_norm is None:
            max_norm = self.args.optimizer.max_grad_norm
        with self._scoped():
            return veomni_omni_module_clip_grad_norm(self.runtime_model, max_norm, norm_type)

    def _model_reshard(self, reshard: bool) -> None:
        """Set ``set_reshard_after_backward`` on this module's FSDP2 units."""
        fsdp_cfg = self.mesh_accelerator.fsdp_config
        if fsdp_cfg.fsdp_mode != "fsdp2" or fsdp_cfg.reshard_after_backward:
            return
        model = self.runtime_model
        if isinstance(model, FSDPModule):
            model.set_reshard_after_backward(reshard)

    def build_checkpoint(self) -> None:
        """Build this module's DCP / HF / LoRA checkpoint manager.

        Fully-frozen modules (no ``requires_grad`` params) get **no** manager.
        """
        if not any(p.requires_grad for p in self.runtime_model.parameters()):
            logger.info_rank0(f"PretrainedOmniModule[{self.module_name}]: fully frozen — skipping DCP/HF checkpoint.")
            if any(getattr(self, hook, None) is not None for hook in ("extra_state_dict", "rng_state_dict")):
                logger.warning_rank0(
                    f"PretrainedOmniModule[{self.module_name}]: the fully frozen module contributes extra checkpoint "
                    "state, but has no checkpoint manager, so that state is not saved. Keep it on a trainable module."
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
        """Return optional module-owned checkpoint state under a private namespace."""
        save = getattr(self, "extra_state_dict", None)
        if save is not None:
            if getattr(self, "load_extra_state_dict", None) is None:
                logger.warning_rank0(
                    f"PretrainedOmniModule[{self.module_name}]: extra_state_dict is defined without "
                    "load_extra_state_dict; saved state cannot be restored."
                )
            return {"module_extra_state": save()}
        rng_state_dict = getattr(self, "rng_state_dict", None)
        return {} if rng_state_dict is None else {"module_rng_state": rng_state_dict()}

    def load_extra_state(self, extra_state: dict[str, Any]) -> None:
        state = extra_state.get("module_extra_state")
        load = getattr(self, "load_extra_state_dict", None)
        if state is not None and load is not None:
            with self._scoped():
                load(state)
            return
        rng_state = extra_state.get("module_rng_state")
        if rng_state is None:
            return
        load_rng = getattr(self, "load_rng_state_dict", None)
        if load_rng is None:
            logger.warning_rank0(
                f"PretrainedOmniModule[{self.module_name}]: checkpoint carries module RNG state, "
                "but the module has no load_rng_state_dict hook; state was not restored."
            )
            return
        with self._scoped():
            load_rng(rng_state)

    def save_dcp(self, state: TrainerState) -> None:
        """Write this module's distributed checkpoint (train resume)."""
        if self.checkpoint is not None:
            self.checkpoint.save_dcp(state)

    def save_hf_or_lora(self, state: TrainerState, stage: str = "step_end") -> None:
        """Export this module's HF weights, or its LoRA adapter when LoRA is enabled."""
        if self.checkpoint is not None:
            self.checkpoint.save_hf_or_lora(state, stage=stage)

    def wait_for_pending_save(self) -> None:
        """Block until this module's in-flight async save is on disk, if any."""
        if self.checkpoint is not None:
            self.checkpoint.wait_for_pending_save()

    def save_model_assets(self) -> None:
        """Not a module's job — the composed :class:`OmniModel` writes the shared sidecars."""
        raise NotImplementedError(
            f"PretrainedOmniModule '{self.module_name}' does not write model assets; "
            "the composed checkpoint root's assets go through OmniModel.save_model_assets()."
        )

    @property
    def model_assets(self) -> list[Any]:
        """This module's config + processor/tokenizer sidecars, read off ``self``."""
        assets: list[Any] = []
        cfg = getattr(self, "config", None)
        if cfg is not None:
            assets.append(cfg)
        for attr in ("_processor", "_image_processor", "_video_processor", "_tokenizer"):
            asset = getattr(self, attr, None)
            if asset is not None:
                assets.append(asset)
        return assets


__all__ = [
    "PretrainedOmniModule",
    "composed_model_owns_wrap",
    "module_compile_config",
]
