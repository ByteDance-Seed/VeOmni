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

"""OmniModel — composable multi-modal model driven by config-specified graphs.

There is one composed model class (:class:`OmniModel`) supporting both:

* **Bare HF** — :meth:`OmniModel.from_config` / :meth:`OmniModel.from_pretrained`
  over a checkpoint root holding ``config.json``. Every sub-module is a
  :class:`PretrainedOmniModule` with no distributed state (eager single-process
  inference or standalone unit tests).
* **VeOmni** — :meth:`OmniModel.build` from a resolved
  :class:`~veomni.arguments.omni_model_arguments.OmniModelRuntimeArguments`.
  Every sub-module is built via :meth:`PretrainedOmniModule.build` (FSDP2/DDP
  wrap, weight load, optimizer, checkpoint manager) and composed directly into
  this :class:`OmniModel`. ``OmniTrainer.model`` and ``OmniInferencer.model``
  hold this object directly.

Architecture
------------
``OmniModel`` carries:

* sub-modules — each graph participant is a direct ``PretrainedOmniModule``
  attribute registered via ``self.add_module(name, module)``.
* ``training_graph`` — :class:`TrainingGraph` (DAG), or ``None`` until one is loaded.
* ``generation_graph`` — :class:`GenerationGraph` (FSM), or ``None`` until one is loaded.
* runtime lifecycle — ``optimizer`` (:class:`MultiOptimizer`), ``lr_scheduler``
  (:class:`MultiLRScheduler`), ``clip_grad_norm``, ``load`` / ``save_dcp`` /
  ``save_hf_or_lora`` / ``wait_for_pending_save``, ``save_model_assets``,
  ``metric_meter_collect``, graph profiling, and ``fsdp_scope='model'`` wrap.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import PreTrainedModel

from ...checkpoint import layout
from ...distributed.clip_grad_norm import veomni_omni_model_clip_grad_norm
from ...distributed.parallel_state import use_parallel_state
from ...utils import helper
from .configuration_omni import (
    DEFAULT_GENERATION_GRAPH_FILE,
    DEFAULT_TRAINING_GRAPH_FILE,
    OmniConfig,
    pop_omni_kwargs,
)
from .graphs.base import NodeDef
from .graphs.generation_graph import GenerationGraph
from .graphs.training_graph import TrainingGraph
from .mixins import MetricMeterMixin, MetricMeterResult
from .modules import OMNI_MODEL_REGISTRY, PretrainedOmniModule
from .modules.module_configuration_base import OmniModuleConfig
from .modules.module_modeling_base import composed_model_owns_wrap
from .utils.graph_profiler import GraphProfiler
from .utils.hf_layout import copy_source_non_weight_files, save_hf_source_checkpoint
from .utils.modules import save_module_subdirectory


if TYPE_CHECKING:
    from ...arguments.omni_arguments_types import (
        OmniGraphProfileArguments,
        OmniModelRuntimeArguments,
        OmniTrainingArguments,
    )
    from ...trainer.callbacks import TrainerState
    from .utils.hf_layout import HFSource


logger = helper.create_logger(__name__)

# Must match the ``_loss`` / ``_loss_tokens`` keys OmniModules' ``post_forward`` emits.
# Each value is either a bare scalar (logged as ``{module}.{method}``) or a
# ``{loss_name: scalar}`` dict (logged as ``{module}.{method}.{loss_name}``).
# The training loss is the sum of all active entries.
LOSS_KEY = "_loss"
LOSS_TOKENS_KEY = "_loss_tokens"

# HF hub kwargs forwarded to :meth:`OmniConfig.from_pretrained`.
_CONFIG_LOAD_KWARG_NAMES = frozenset(
    {
        "cache_dir",
        "force_download",
        "local_files_only",
        "proxies",
        "resume_download",
        "revision",
        "subfolder",
        "token",
        "trust_remote_code",
        "mirror",
        "_from_pipeline",
    }
)

# Top-level :class:`OmniConfig` fields overridable at ``OmniModel.from_pretrained`` time.
_OMNI_CONFIG_OVERRIDE_KEYS = frozenset(
    {
        "train_type",
        "infer_type",
        "generation_kwargs",
        "training_graphs",
        "generation_graphs",
        "_module_entries",
    }
)

# What ``PreTrainedModel._from_config`` pops for itself; anything else it is
# handed reaches the model's ``__init__``.
_FROM_CONFIG_KWARG_NAMES = frozenset(
    {
        "dtype",
        "torch_dtype",
        "attn_implementation",
        "experts_implementation",
    }
)


class MultiOptimizer:
    """Thin proxy over ``{module_name: torch.optim.Optimizer}``.

    Exposes the minimal :class:`torch.optim.Optimizer` surface the logging
    callbacks read (``param_groups``) and the train loop drives
    (``step`` / ``zero_grad``). Optimizer state is checkpointed per module by
    each :class:`PretrainedOmniModule`'s own DCP manager, so no ``state_dict``
    is needed here.
    """

    def __init__(self, optimizers: dict[str, torch.optim.Optimizer]):
        self.optimizers = optimizers

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for opt in self.optimizers.values():
            groups.extend(opt.param_groups)
        return groups

    def step(self) -> None:
        for opt in self.optimizers.values():
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        # veomni.optim.MultiOptimizer (FSDP2 + ExtraParallel) has ``zero_grad()`` with no args;
        # plain torch optimizers default to ``set_to_none=True``.
        for opt in self.optimizers.values():
            opt.zero_grad()


class MultiLRScheduler:
    """Thin proxy over ``{module_name: LRScheduler}`` (step-all / lr-read)."""

    def __init__(self, schedulers: dict[str, Any]):
        self.schedulers = schedulers

    def step(self) -> None:
        for sched in self.schedulers.values():
            sched.step()

    def get_last_lr(self) -> list[float]:
        lrs: list[float] = []
        for sched in self.schedulers.values():
            lrs.extend(sched.get_last_lr())
        return lrs or [0.0]

    def state_dict(self) -> dict[str, Any]:
        return {name: sched.state_dict() for name, sched in self.schedulers.items()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, sched in self.schedulers.items():
            if name in state:
                sched.load_state_dict(state[name])


def _scoped_no_split_modules(modules: Mapping[str, PretrainedOmniModule]) -> list[str]:
    """Prefix each child's ``_no_split_modules`` with that child's name.

    A bare class name is ambiguous once the children share one FSDP tree:
    ``Embedding`` is a valid unit under a child that reads the weight only
    through the embedding's own forward, but not under the VQVAE, whose
    ``JanusVQVAEVectorQuantizer.forward`` reads ``self.embedding.weight``
    directly and so never fires the embedding's own unshard hook.
    ``{child}.{ClassName}`` keeps each child's list applying to that child only
    (see ``_is_fsdp_wrap_target``). Child ``basic_modules`` overlays are scoped
    the same way.

    OmniModule class names are deliberately not added: leftover params unshard
    on :meth:`OmniModel.forward`, the FSDP root entry.
    """
    scoped: list[str] = []
    for name, module in modules.items():
        for cls_name in getattr(module.runtime_model, "_no_split_modules", None) or []:
            scoped.append(f"{name}.{cls_name}")
        for cls_name in (module.args.basic_modules if module.args is not None else None) or []:
            scoped.append(f"{name}.{cls_name}")
    return list(dict.fromkeys(scoped))


def _reject_lora_that_matched_nothing(
    modules: Mapping[str, PretrainedOmniModule], train_args: OmniTrainingArguments | None = None
) -> None:
    """Fail a LoRA run that left the composed model with nothing to train.

    A single module whose targets missed is normal — ``PretrainedOmniModule``
    already logs and stays frozen. A sibling doing full-parameter SFT still
    trains. Raise only when LoRA was requested and **every** module is frozen,
    which would look like a healthy run whose loss never moves.

    A ``train.training_task='offline_embedding'`` run is exempt: it trains
    nothing by design.
    """
    if train_args is not None and train_args.training_task == "offline_embedding":
        return

    requested = [name for name, module in modules.items() if module.args is not None and bool(module.args.lora_config)]
    if not requested:
        return
    if any(module.has_trainable_parameters for module in modules.values()):
        return
    raise ValueError(
        f"LoRA was configured for module(s) {requested} but produced no trainable "
        "adapters, and no other module has trainable parameters. "
        "Select at least one Linear or MoE target that a module actually declares."
    )


def _reject_sp_handoff_unsupported_modules(modules: Mapping[str, PretrainedOmniModule]) -> None:
    """Fail a ``skip_sp_gather_between_modules`` run that includes a module which cannot take part.

    The switch is run-wide: it says *every* module's ``post_forward`` hands its
    sequence-parallel shard to the next module instead of all-gathering. A module
    that keeps gathering (``PretrainedOmniModule.supports_sp_sharded_handoff`` is
    ``False``) would then feed a full-sequence tensor to a consumer that expects a
    shard, or itself receive a shard it cannot parse. Refuse at build time rather
    than let one boundary silently disagree with the switch.
    """
    unsupported = sorted(
        name for name, module in modules.items() if not module.omni_module.supports_sp_sharded_handoff
    )
    if not unsupported:
        return
    raise ValueError(
        "`model.accelerator.skip_sp_gather_between_modules=True` hands every module's sequence-parallel "
        f"shard straight to the next module, but these modules do not implement that handoff: {unsupported}. "
        "They gather unconditionally (or scatter through a packed layout instead of the carrier), so a "
        "boundary involving one of them would pass a full-sequence tensor where a shard is expected. "
        "Disable `skip_sp_gather_between_modules`, or set "
        "`supports_sp_sharded_handoff = True` on those modules once their "
        "post_forward hands its shard on."
    )


class OmniModel(PreTrainedModel):
    """Composable SeedOmni model and VeOmni runtime over sub-modules.

    Parameters
    ----------
    config:
        :class:`OmniConfig` with ``_module_entries`` populated. Graphs are optional:
        a convert that only split modules leaves them empty, and
        :meth:`forward` / :meth:`generate` error until a DAG / FSM is supplied
        (checkpoint sidecar or ``training_graphs`` / ``generation_graphs``
        override). The FSM bound here is the one ``config.infer_type``
        selects, so switching scenario means rebuilding.
    modules:
        ``{module_name: PretrainedOmniModule}`` — the graph participants. Every
        participant must be a :class:`PretrainedOmniModule`: the save path needs
        its ``config`` / ``save_pretrained``, and a graph endpoint is resolved
        against the class's own methods.
    """

    config_class = OmniConfig
    base_model_prefix = "omni"
    supports_gradient_checkpointing = False
    _no_split_modules = []

    # Runtime slots — defaults for bare HF instances (no ``TYPE_CHECKING``-only
    # annotations because transformers v5 calls ``typing.get_type_hints(cls)``).
    _engine: Any = None
    _is_runtime: bool = False
    omni_model_runtime_args: Any = None
    train_args: Any = None
    hf_source: Any = None
    optimizer: Any = None
    lr_scheduler: Any = None
    _step_profiler: Any = None

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # The graph runtime delegates attention to its independently configured modules.
        return attn_implementation

    def __init__(self, config: OmniConfig, modules: Mapping[str, PretrainedOmniModule]):
        # Root ops are inheritance defaults; each built module validates its final selection.
        super().__init__(config)
        self.config = config

        self._module_names: list[str] = list(config.module_names)
        # The single enforcement point for the participant contract: everything
        # downstream (graph walk, ``get_module``, save) may then assume it.
        for name in self._module_names:
            module = modules[name]
            if not isinstance(module, PretrainedOmniModule):
                raise TypeError(
                    f"OmniModel: sub-module '{name}' is a {type(module).__name__}; "
                    "every graph participant must be a PretrainedOmniModule."
                )
            self.add_module(name, module)
            # ``from_pretrained`` already stored the loaded config. A model built
            # from live modules still has to save those configs.
            module_config = module.config
            if not isinstance(module_config, OmniModuleConfig):
                raise TypeError(
                    f"OmniModel: sub-module '{name}' config is a {type(module_config).__name__}, "
                    "expected a OmniModuleConfig."
                )
            self.config._module_configs.setdefault(name, module_config)

        # ``PreTrainedModel.post_init`` unions children's ``_no_split_modules``
        # (FSDP unit class names) and parallel plans onto the composite model.
        # ``super().__init__`` ran it before the children existed.
        #
        # It also runs ``init_weights()``, whose ``smart_apply`` dispatches each
        # child PreTrainedModel's *own* ``_init_weights`` — real random init for
        # any module not flagged ``_is_hf_initialized``. A child handed to us has
        # already been built and possibly loaded (VeOmni materializes a module
        # before composing, and its loader does not set that flag the way HF's
        # ``from_pretrained`` does), so let the children keep what they hold.
        for name in self._module_names:
            for module in getattr(self, name).modules():
                module._is_hf_initialized = True
        self.post_init()

        # Convert may split modules before any DAG/FSM exists. Build each graph
        # only when the config has one; :meth:`forward` / :meth:`generate` report
        # the absence at train / infer time. The training graph checks its
        # endpoints against these modules here; the generation graph only before
        # a request (:meth:`GenerationGraph.validate_modules`).
        self.training_graph = TrainingGraph(config.training_graph, modules=modules) if config.training_graph else None
        self.generation_graph = GenerationGraph(config.generation_graph) if config.generation_graphs else None

        self._last_printed_state: str | None = None
        self._generated: list[dict[str, Any]] = []
        self._losses: dict[str, Any] = {}
        self._loss_tokens: dict[str, Any] = {}

        # Runtime defaults (populated by ``OmniModel.build`` / ``_bind_runtime``).
        object.__setattr__(self, "_engine", None)
        self._is_runtime = False
        self.omni_model_runtime_args = None
        self.train_args = None
        self.hf_source = None
        self.optimizer = None
        self.lr_scheduler = None
        self._step_profiler = None

        self.reset()

    def _init_weights(self, module: nn.Module) -> None:
        """Sub-modules own weight init; the composed model has no standalone params."""
        return

    def _bind_runtime(
        self,
        *,
        omni_model_runtime_args: OmniModelRuntimeArguments | None = None,
        train_args: OmniTrainingArguments | None = None,
        hf_source: HFSource | None = None,
    ) -> OmniModel:
        """Attach VeOmni runtime metadata onto this :class:`OmniModel`."""
        self._is_runtime = True
        self.omni_model_runtime_args = omni_model_runtime_args
        self.train_args = train_args
        self.hf_source = hf_source
        self.optimizer = None
        self.lr_scheduler = None
        self._step_profiler = None
        return self

    @classmethod
    def build(
        cls,
        omni_model_runtime_args: OmniModelRuntimeArguments,
        *,
        train_args: OmniTrainingArguments | None = None,
        for_inference: bool = False,
    ) -> OmniModel:
        """Compose a VeOmni-managed :class:`OmniModel` from a resolved :class:`OmniModelRuntimeArguments`.

        Args:
            omni_model_runtime_args: The resolved model section (modules, graphs, global accelerator).
            train_args: The job's ``train:`` config section (``OmniArguments.train``), not a
                train/infer switch — ``for_inference`` is that. ``None`` for inference builds.
                Forwarded unchanged to every :class:`PretrainedOmniModule`, which reads
                ``training_task`` and the shared checkpoint ``save_path``/``output_dir``/``load_path``.
            for_inference: Build for generation, which skips the optimizer and the training-only checks.
        """
        omni_config = omni_model_runtime_args.to_hf_config()
        omni_config.load_checkpoint_sidecars(omni_model_runtime_args.resolved_model_path)
        module_runtime_args = omni_model_runtime_args.modules
        modules: dict[str, PretrainedOmniModule] = {}
        for name in omni_config.module_names:
            module_args = module_runtime_args[name]
            module = PretrainedOmniModule.build(
                module_args,
                module_name=name,
                module_config=omni_config._module_configs[name],
                train_args=train_args,
                for_inference=for_inference,
                global_accelerator=omni_model_runtime_args.accelerator,
                hf_source=omni_config._hf_source,
            )
            modules[name] = module
            logger.info_rank0(f"OmniModel: built module '{name}' from {module.weights_path}")

        logger.info_rank0(f"OmniModel: composed OmniModel with {len(modules)} module(s) ({list(modules)}).")
        if not for_inference:
            _reject_lora_that_matched_nothing(modules, train_args)
            if bool(omni_model_runtime_args.accelerator.skip_sp_gather_between_modules):
                _reject_sp_handoff_unsupported_modules(modules)
        model = cls(omni_config, modules)
        model._bind_runtime(
            omni_model_runtime_args=omni_model_runtime_args,
            train_args=train_args,
            hf_source=omni_config._hf_source,
        )
        model._parallelize_composed_model(for_inference=for_inference)
        if not for_inference:
            model._build_optimizer()
        return model

    @classmethod
    def from_config(cls, config: OmniConfig | dict[str, Any], **kwargs: Any) -> OmniModel:
        """Build an :class:`OmniModel` from config only (sub-modules without weights)."""
        if not isinstance(config, OmniConfig):
            config = OmniConfig.from_dict(config)
        checkpoint_root = kwargs.pop("checkpoint_root", None) or getattr(config, "_name_or_path", None)
        kwargs = config.apply_omni_kwargs(kwargs)
        modules = cls._load_modules(
            config,
            checkpoint_root=checkpoint_root,
            load_weights=False,
            **kwargs,
        )
        return cls(config, modules)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        *model_args: Any,
        **kwargs: Any,
    ) -> OmniModel:
        """Load an :class:`OmniModel` and every declared sub-module from a split checkpoint.

        ``pretrained_model_name_or_path`` is the omni root (``config.json`` +
        graph YAML sidecars + one subfolder per module).

        Remaining kwargs are forwarded to **every** sub-module's
        ``from_pretrained`` as global load options (e.g. ``torch_dtype``,
        ``device_map``). Per-module ``model_config`` and ``attn_implementation``
        are already on the module config loaded by :class:`OmniConfig`.

        Pass ``config=`` to load the weights under an already-resolved
        :class:`OmniConfig`. That object is used as given.

        When no ``config`` is passed, caller overwrites go into
        :meth:`OmniConfig.from_pretrained` and are merged before each module
        config loads: root ``ops_implementation`` / ``xxx_implementation``, a
        module entry's ``model_path`` / ``ops_implementation`` /
        ``model_config`` / ``processor_config``, and the top-level fields
        ``infer_type``, ``generation_kwargs``, ``training_graphs``,
        ``generation_graphs``, ``_module_entries``.

        An upstream HF checkpoint whose ``model_type`` has a registered
        :class:`~veomni.models.seed_omni.utils.hf_layout.OmniHFLayout` loads
        directly: configs and assets from a weight-free split view of it,
        weights from the checkpoint itself.
        """
        from .utils.hf_layout import resolve_omni_checkpoint_root

        pretrained_model_name_or_path = resolve_omni_checkpoint_root(pretrained_model_name_or_path)
        config = kwargs.pop("config", None)
        config_kwargs = {key: kwargs.pop(key) for key in list(kwargs) if key in _CONFIG_LOAD_KWARG_NAMES}
        config_overrides = {key: kwargs.pop(key) for key in list(kwargs) if key in _OMNI_CONFIG_OVERRIDE_KEYS}
        omni_kwargs = pop_omni_kwargs(kwargs)
        if config is None:
            config = OmniConfig.from_pretrained(
                pretrained_model_name_or_path,
                **config_kwargs,
                **config_overrides,
                **omni_kwargs,
            )
        else:
            overlay = sorted({**config_overrides, **omni_kwargs})
            if not isinstance(config, OmniConfig) or overlay:
                raise ValueError(
                    "Pass config as an OmniConfig with its fields already resolved, "
                    f"got {type(config).__name__} and overlay kwargs {overlay}."
                )

        # Same root :meth:`OmniConfig.from_pretrained` used to load each module
        # config: the directory the config remembers, else the path passed here.
        checkpoint_root = config.checkpoint_root or (
            str(pretrained_model_name_or_path) if pretrained_model_name_or_path else None
        )

        modules = cls._load_modules(
            config,
            checkpoint_root=checkpoint_root,
            load_weights=True,
            **kwargs,
        )
        return cls(config, modules)

    @staticmethod
    def _init_only_load_kwargs(load_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Narrow module load options to what ``_from_config`` consumes.

        ``from_pretrained`` turns an unrecognized kwarg into a config override,
        but ``_from_config`` hands everything it does not pop straight to the
        model's ``__init__``. Forwarding a global weight-loading option such as
        ``device_map`` — which :meth:`build_foundation_model` documents and
        ``tasks/omni`` passes — would raise a ``TypeError`` there, and placement
        means nothing on a path that loads no weights.
        """
        return {key: value for key, value in load_kwargs.items() if key in _FROM_CONFIG_KWARG_NAMES}

    @classmethod
    def _load_modules(
        cls,
        config: OmniConfig,
        *,
        checkpoint_root: str | os.PathLike | None,
        load_weights: bool,
        **kwargs: Any,
    ) -> dict[str, PretrainedOmniModule]:
        """Load each declared module.

        ``load_weights=True`` calls ``from_pretrained`` (checkpoint weights).
        ``load_weights=False`` calls ``_from_config`` (architecture only).

        ``kwargs`` are HF load options here (``torch_dtype``, ``device_map``,
        …). A caller's kernel selections were absorbed into ``config`` by
        :meth:`OmniConfig.apply_omni_kwargs` before this runs, so kernels are
        read from each module's own :class:`OmniModuleConfig` during
        construction without relying on the process-global ops config.
        """
        modules: dict[str, PretrainedOmniModule] = {}
        for name in config.module_names:
            entry = config._module_entries[name]
            module_path = OmniModuleConfig.resolve_path(checkpoint_root, name, entry.get("model_path"))
            module_config = config._module_configs[name]
            mod_cls = OMNI_MODEL_REGISTRY[module_config.model_type]()
            # Copy per module: HF pops keys such as ``torch_dtype`` out of the dict it is given.
            # TODO: make it per module kwargs
            module_kwargs = dict(kwargs)

            if load_weights and config._hf_source is not None:
                if os.path.normpath(module_path) != os.path.normpath(os.path.join(str(checkpoint_root), name)):
                    raise ValueError(
                        f"Module {name!r} reads from {module_path!r}, but {checkpoint_root} is a view of the "
                        f"HuggingFace `{config._hf_source.model_type}` checkpoint every module loads from."
                    )
                modules[name] = cls._load_module_from_hf_source(
                    mod_cls, name, module_config, module_path, config._hf_source, module_kwargs
                )
            elif load_weights:
                modules[name] = mod_cls.from_pretrained(module_path, config=module_config, **module_kwargs)
            else:
                modules[name] = mod_cls._from_config(module_config, **cls._init_only_load_kwargs(module_kwargs))
        return modules

    @staticmethod
    def _load_module_from_hf_source(
        mod_cls: type,
        name: str,
        module_config: OmniModuleConfig,
        module_path: str,
        source: HFSource,
        load_kwargs: dict[str, Any],
    ) -> PretrainedOmniModule:
        """``from_pretrained`` for a module whose weights live in the upstream HF checkpoint.

        Takes the same ``torch_dtype`` (or ``dtype``) / ``device_map`` /
        ``max_memory`` / ``attn_implementation`` options; ``torch_dtype="auto"``
        is the checkpoint's dtype, and ``device_map="auto"`` spreads the module
        over the visible devices as HF does. Assets bind from the weight-free
        view's subfolder.
        """
        from .modules.module_processing_base import bind_module_assets
        from .utils.hf_layout import load_module_from_hf_source

        load_kwargs = dict(load_kwargs)
        device_map = load_kwargs.pop("device_map", None)
        max_memory = load_kwargs.pop("max_memory", None)
        torch_dtype = load_kwargs.pop("torch_dtype", None)
        dtype = load_kwargs.pop("dtype", None)
        torch_dtype = torch_dtype if torch_dtype is not None else dtype
        attn_implementation = load_kwargs.pop("attn_implementation", None)
        if load_kwargs:
            raise ValueError(f"Loading from a HuggingFace checkpoint does not take {sorted(load_kwargs)}.")
        if torch_dtype == "auto":
            torch_dtype = getattr(module_config, "dtype", None)
            if torch_dtype is None:
                hf_config = source.layout.read_hf_config(source.path)
                torch_dtype = getattr(hf_config, "dtype", None) or getattr(hf_config, "torch_dtype", None)
        if isinstance(torch_dtype, str):
            torch_dtype = getattr(torch, torch_dtype)
        module = load_module_from_hf_source(
            mod_cls,
            module_config,
            source,
            name,
            device_map=device_map,
            max_memory=max_memory,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        )
        bind_module_assets(module, checkpoint_path=module_path)
        return module

    # ------------------------------------------------------------------
    # VeOmni composed lifecycle (wrap / opt / lr / clip / ckpt / trace)
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> None:
        """Wrap the trainable modules' optimizers in one :class:`MultiOptimizer`.

        Stays ``None`` when every module is frozen, like a frozen module's own.
        """
        optimizers = {
            name: module.optimizer for name, module in self.named_omni_modules() if module.optimizer is not None
        }
        self.optimizer = MultiOptimizer(optimizers) if optimizers else None
        logger.info_rank0(f"OmniModel: wired {len(optimizers)} optimizer(s): {list(optimizers)}.")

    def _build_lr_scheduler(self, total_steps: int) -> None:
        """Build every module's lr-scheduler over ``total_steps`` and wrap them.

        A fully-frozen module builds none, so it contributes no entry; with no
        entry at all the wrapper stays ``None``.
        """
        for _, module in self.named_omni_modules():
            module._build_lr_scheduler(total_steps)
        lr_schedulers = {
            name: module.lr_scheduler for name, module in self.named_omni_modules() if module.lr_scheduler is not None
        }
        self.lr_scheduler = MultiLRScheduler(lr_schedulers) if lr_schedulers else None

    def _parallelize_composed_model(self, *, for_inference: bool = False) -> None:
        """``fully_shard`` this composed :class:`OmniModel` when ``fsdp_scope='model'``.

        Each :class:`PretrainedOmniModule` has already meta-initialized, frozen,
        and bound assets, but skipped its own wrap. One FSDP2 tree over the
        parent: wrap each child's ``_no_split_modules`` **scoped to that child**
        (``janus_llama.LlamaDecoderLayer``, ``janus_text_encoder.Embedding``, …),
        then ``fully_shard`` this OmniModel root.

        HF ``post_init``'s union is replaced rather than reused: it is a flat
        class-name set, so the text encoder's ``Embedding`` would also match the
        VQ codebook (see :func:`_scoped_no_split_modules`). Leftover params
        (aligner, final norm, anything not in a nested unit) unshard on
        :meth:`OmniModel.forward`.
        """
        args = self.omni_model_runtime_args
        if args is None:
            return
        acc = args.accelerator
        if not composed_model_owns_wrap(acc):
            return
        if for_inference:
            acc.fsdp_config.mixed_precision.enable = False

        from ...lora import VeOmniLoraModel

        modules = self.modules_dict
        # Cache readers stay on meta and must not go through the composed
        # materialisation path: ``skip_hf_weight_load`` still calls ``to_empty``.
        cache_readers = {name: self._modules.pop(name) for name, mod in modules.items() if mod.reads_offline_cache}
        modules_to_wrap = {name: mod for name, mod in modules.items() if name not in cache_readers}
        wrap_units = _scoped_no_split_modules(modules_to_wrap)
        self._no_split_modules = wrap_units

        is_peft_by_module = {
            name: isinstance(mod.runtime_model, VeOmniLoraModel) for name, mod in modules_to_wrap.items()
        }
        kwargs: dict[str, Any] = {
            "cpu_load_param_name": None,
            "module_skip_hf_weight_load": {name: mod.skip_hf_weight_load for name, mod in modules_to_wrap.items()},
            "module_is_peft_model": is_peft_by_module,
            "module_adapter_path": {
                name: (mod.args.lora_config or {}).get("lora_adapter") if is_peft_by_module[name] else None
                for name, mod in modules_to_wrap.items()
            },
        }
        if any(is_peft_by_module.values()):
            kwargs["is_peft_model"] = True

        from ...distributed.torch_compile import CompileConfig
        from ...distributed.torch_parallelize import build_parallelize_model

        # Compilation is refused for this scope at parse time
        # (``_validate_composed_wrap``), so nothing here compiles: this wrap only
        # wraps and loads, and it is handed a disabled config to say so.
        compile_config = CompileConfig(enable=False)
        opt = args.optimizer
        muon_expert_zero_comm = bool(opt) and opt.type == "muon" and opt.muon_expert_zero_comm
        weights_path = {name: mod.weights_path for name, mod in modules_to_wrap.items()}

        logger.info_rank0(
            f"OmniModel: wrapping composed OmniModel (fsdp_scope='model') over "
            f"{list(modules_to_wrap)}"
            + (f"; leaving cache reader(s) on meta: {list(cache_readers)}" if cache_readers else "")
            + "."
        )
        # Temporarily expose any child wrapper (e.g. ``VeOmniLoraModel``) on
        # ``self._modules`` so ``_materialize_and_load_weights`` sees its
        # ``base_model.model.*`` key layout and ``fully_shard`` traverses it.
        swapped_children = {name: mod for name, mod in modules_to_wrap.items() if mod._engine is not None}
        for name, mod in swapped_children.items():
            self._modules[name] = mod._engine
        try:
            # ``OmniTrainer._setup`` registered ``base`` from the same top-level accelerator.
            with use_parallel_state("base"):
                wrapped = build_parallelize_model(
                    self,
                    init_device=acc.init_device,
                    # A composed wrap always applies FSDP2 to the parent; the
                    # per-module plan is inside it, so `extra_parallel_only` cannot be
                    # used here (`_validate_composed_wrap` refuses that pairing).
                    extra_parallel_only=False,
                    weights_path=weights_path,
                    should_skip_hf_weight_load=False,
                    enable_reshard_after_forward=acc.fsdp_config.reshard_after_forward,
                    mixed_precision=acc.fsdp_config.mixed_precision,
                    enable_gradient_checkpointing=False,
                    basic_modules=wrap_units,
                    enable_reentrant=acc.gradient_checkpointing.enable_reentrant,
                    early_stop=acc.gradient_checkpointing.early_stop,
                    enable_forward_prefetch=acc.fsdp_config.forward_prefetch,
                    enable_fsdp_offload=acc.fsdp_config.offload,
                    fsdp_offload_pin_memory=acc.fsdp_config.offload_pin_memory,
                    broadcast_model_weights_from_rank0=args.broadcast_model_weights_from_rank0,
                    extra_parallel_stream_load=args.extra_parallel_stream_load,
                    max_load_broadcast_size=acc.fsdp_config.max_load_broadcast_size,
                    muon_expert_zero_comm=muon_expert_zero_comm,
                    expert_weight_fp8_all_gather=acc.fsdp_config.expert_weight_fp8_all_gather,
                    expert_fsdp_shard_dim=acc.fsdp_config.expert_fsdp_shard_dim,
                    compile_config=compile_config,
                    **kwargs,
                )
                if wrapped is not self:
                    object.__setattr__(self, "_engine", wrapped)
        finally:
            for name, mod in swapped_children.items():
                self._modules[name] = mod
            for name, module in cache_readers.items():
                self.add_module(name, module)

        if not for_inference:
            for name, module in modules.items():
                if name in cache_readers:
                    continue
                module.build_after_omni_model_wrap()

    @property
    def runtime_model(self) -> nn.Module:
        """Active execution target: the composed wrapper (e.g. DDP) if present, else ``self``."""
        return self._engine if self._engine is not None else self

    def train(self, mode: bool = True):
        super().train(mode)
        if self._engine is not None and self._engine.training != mode:
            self._engine.training = mode
        return self

    @property
    def step_profiler(self) -> GraphProfiler | None:
        """Active graph profiler, or ``None`` outside a profile window.

        Consumed implicitly by :meth:`forward` / :meth:`generate` when the caller
        passes no explicit ``profiler``.
        """
        return self._step_profiler

    def begin_request_trace(self, profile: OmniGraphProfileArguments) -> GraphProfiler | None:
        """Start a graph profiler for one inference request."""
        self._step_profiler = GraphProfiler.from_config(profile)
        return self._step_profiler

    def begin_step_trace(self, profile: OmniGraphProfileArguments) -> None:
        """Open this model's graph profiler for one training step."""
        self._step_profiler = GraphProfiler.from_config(profile)

    def flush_step_trace(
        self,
        global_step: int,
        *,
        output_dir: str,
        rank: int,
        tag: str = "model",
    ) -> None:
        """Write this model's step graph profiler to disk and clear it."""
        profiler = self._step_profiler
        if profiler is None:
            return
        trace_dir = os.path.join(output_dir, "graph_trace")
        os.makedirs(trace_dir, exist_ok=True)
        suffix = "" if tag == "model" else f"_{tag}"
        trace_path = os.path.join(trace_dir, f"step_{global_step:06d}_rank_{rank}{suffix}.txt")
        with open(trace_path, "w", encoding="utf-8") as f:
            f.write("\n".join(profiler.save_records()) + "\n")
        logger.info_rank0(f"OmniModel[{tag}]: graph profile trace → {trace_path}")
        self._step_profiler = None

    def module_context(self, module_name: str):
        """Scope ``module_name``'s :class:`ParallelState` as current."""
        module = self._modules.get(module_name)
        return module._scoped() if module is not None else nullcontext()

    def clip_grad_norm(self) -> float:
        """Clip every module's grads and return the whole-model norm.

        Each :class:`PretrainedOmniModule` clips its own params against **its own**
        ``optimizer.max_grad_norm``; the returned norm is the L2 combination of
        the pre-clip module norms. With no modules the norm is 0.0.
        """
        modules = self.modules_dict
        if not modules:
            return 0.0
        optimizer = self.omni_model_runtime_args.optimizer
        return veomni_omni_model_clip_grad_norm(
            modules,
            optimizer.max_grad_norm,
            grad_clip_scope=optimizer.grad_clip_scope,
        )

    def metric_meter_collect(self) -> dict[str, MetricMeterResult]:
        """Drain each metered module's ``(theoretical_flops, seqlens)`` for this step."""
        return {
            name: module.metric_meter_collect()
            for name, module in self.named_omni_modules()
            if isinstance(module, MetricMeterMixin)
        }

    def load(self) -> None:
        """Resume every module's DCP checkpoint (no-op for frozen / unconfigured modules)."""
        for _, module in self.named_omni_modules():
            module.load()

    def save_dcp(self, state: TrainerState) -> None:
        """Write every module's distributed checkpoint (train resume)."""
        for _, module in self.named_omni_modules():
            module.save_dcp(state)

    def save_hf_or_lora(self, state: TrainerState, stage: str = "step_end") -> None:
        """Export every module's HF weights / LoRA adapter.

        Under an HF ``model_path`` the full-parameter modules export together as
        one checkpoint in the source's own layout (``hf_ckpt/``), which loads
        wherever the source does; LoRA adapters still export per module.
        """
        if self.hf_source is None:
            for _, module in self.named_omni_modules():
                module.save_hf_or_lora(state, stage=stage)
            return
        self._save_hf_source_layout(state, stage)

    def _save_hf_source_layout(self, state: TrainerState, stage: str) -> None:
        """One merged export in the source layout.

        A frozen module (no checkpoint manager) and a LoRA module's base still
        hold the source weights, so :func:`save_hf_source_checkpoint` copies
        their tensors from the source rather than gathering them.
        """
        trained: dict[str, PretrainedOmniModule] = {}
        for name, module in self.named_omni_modules():
            checkpoint = module.checkpoint
            if checkpoint is None:
                continue
            if checkpoint.trainable_only:
                checkpoint.save_lora(state, stage=stage)
            else:
                trained[name] = module
        if not trained:
            return
        for module in trained.values():
            module.checkpoint.prepare_export(state, stage)
        save_path = layout.hf_export_dir(next(iter(trained.values())).checkpoint.step_dir(state))
        save_hf_source_checkpoint(
            self.hf_source,
            {name: (mod.runtime_model, mod.checkpoint.parallel_state) for name, mod in trained.items()},
            save_path,
        )

    def wait_for_pending_save(self) -> None:
        """Drain every module's in-flight async checkpoint writes."""
        for _, module in self.named_omni_modules():
            module.wait_for_pending_save()

    def save_model_assets(self) -> None:
        """Write the omni-root HF layout (config + graphs + module sidecars, no weights).

        Under an HF ``model_path`` the export is the source's own layout instead,
        so the assets are the source's non-weight files.
        """
        if self.train_args is None:
            raise ValueError("OmniModel.save_model_assets needs a training runtime (built with train_args=...).")
        if self.train_args.global_rank == 0:
            save_directory = self.train_args.checkpoint.model_assets_dir
            if self.hf_source is not None:
                copy_source_non_weight_files(self.hf_source.path, save_directory)
            else:
                self.save_pretrained(save_directory, save_module_weights=False)
            logger.info_rank0(f"OmniModel: saved OmniModel assets to {save_directory}.")
        if dist.is_initialized():
            dist.barrier()

    # ------------------------------------------------------------------
    # Save / sub-module accessors
    # ------------------------------------------------------------------

    def _save_module_subdirectory(
        self,
        name: str,
        module: PretrainedOmniModule,
        save_directory: str,
        *,
        save_module_weights: bool,
        **kwargs: Any,
    ) -> None:
        if self._is_runtime or module._engine is not None:
            save_module_subdirectory(
                name,
                module.runtime_model,
                save_directory,
                assets=module.model_assets,
                save_module_weights=save_module_weights,
                **kwargs,
            )
            return
        module_dir = os.path.join(save_directory, name)
        module.save_pretrained(module_dir, save_module_weights=save_module_weights, **kwargs)

    def save_pretrained(
        self,
        save_directory: str | os.PathLike,
        is_main_process: bool | None = None,
        state_dict: dict[str, Any] | None = None,
        push_to_hub: bool = False,
        max_shard_size: int | str = "5GB",
        variant: str | None = None,
        token: str | bool | None = None,
        save_peft_format: bool = True,
        save_original_format: bool = True,
        distributed_checkpoint: bool = False,
        *,
        save_module_weights: bool = True,
        **kwargs: Any,
    ) -> None:
        """Write an HF-style omni checkpoint (root config/graphs + module subfolders).

        The positional parameters mirror
        :meth:`transformers.PreTrainedModel.save_pretrained` so an ``OmniModel``
        stays substitutable for a plain HF model. A composite holds no weights
        of its own, so each per-model option is handed to every sub-module's
        own ``save_pretrained`` rather than acted on here; the three that cannot
        be expressed against a directory of sub-checkpoints are rejected.

        Rank-0 writes and returns; the other ranks return immediately and this
        does **not** barrier. The caller owns the barrier —
        :meth:`OmniModel.save_model_assets` barriers right after.

        For a VeOmni runtime model, ``save_module_weights=True`` suits unsharded
        modules only (eager, DDP); it strips DDP while keeping a LoRA wrapper so
        the adapter saves properly. Training exports sharded weights via
        :meth:`save_hf_or_lora` and calls this with ``save_module_weights=False``.
        """
        unsupported = [
            name
            for name, given in (
                ("state_dict", state_dict is not None),
                ("push_to_hub", push_to_hub),
                ("distributed_checkpoint", distributed_checkpoint),
            )
            if given
        ]
        if unsupported:
            raise NotImplementedError(
                f"OmniModel.save_pretrained does not support {unsupported}: an omni checkpoint is a "
                "directory of per-module checkpoints, not a single model."
            )

        if is_main_process is None:
            is_main_process = not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0
        if not is_main_process:
            return

        save_directory = str(save_directory)
        os.makedirs(save_directory, exist_ok=True)

        if self._is_runtime:
            module_save_kwargs: dict[str, Any] = dict(kwargs)
            if max_shard_size != "5GB":
                module_save_kwargs["max_shard_size"] = max_shard_size
            if variant is not None:
                module_save_kwargs["variant"] = variant
            if token is not None:
                module_save_kwargs["token"] = token
            if not save_peft_format:
                module_save_kwargs["save_peft_format"] = save_peft_format
            if not save_original_format:
                module_save_kwargs["save_original_format"] = save_original_format
        else:
            module_save_kwargs = {
                **kwargs,
                "max_shard_size": max_shard_size,
                "variant": variant,
                "token": token,
                "save_peft_format": save_peft_format,
                "save_original_format": save_original_format,
            }
        for name, module in self.named_omni_modules():
            self._save_module_subdirectory(
                name,
                module,
                save_directory,
                save_module_weights=save_module_weights,
                **module_save_kwargs,
            )

        self.config.save_pretrained(save_directory)

    @property
    def modules_dict(self) -> dict[str, PretrainedOmniModule]:
        """Dict view of the sub-modules in declaration order."""
        return {name: getattr(self, name) for name in self._module_names}

    # ------------------------------------------------------------------
    # Graph execution: training DAG & generation FSM
    # ------------------------------------------------------------------

    def _run_train_node(
        self,
        module: PretrainedOmniModule,
        node: NodeDef,
        batch: dict[str, Any],
    ) -> None:
        """Run one training node — optional ``pre_forward`` → endpoint → optional ``post_forward``."""
        method = node.method
        fn = getattr(module, method, None)
        if fn is None:
            raise AttributeError(f"Node method {type(module).__name__}.{method}() is not implemented.")
        inputs: dict[str, Any] = batch
        pre_forward = getattr(module, "pre_forward", None)
        if pre_forward is not None:
            inputs = pre_forward(method=method, **inputs)
        outputs = fn(**inputs)
        post_forward = getattr(module, "post_forward", None)
        if post_forward is not None:
            outputs = post_forward(method=method, **outputs)
        batch.update(outputs)

    def forward(
        self,
        batch: dict[str, Any],
        *args: Any,
        node_runner: Callable[[Any, NodeDef, dict[str, Any]], None] | None = None,
        profiler: GraphProfiler | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the training DAG; this is the FSDP2 root ``forward``.

        Callers driving a potentially FSDP2-wrapped model must enter via
        ``model(batch)`` (``nn.Module.__call__``) so FSDP2 root pre-forward
        hooks unshard leftover params before the graph calls each child.

        When built via :meth:`OmniModel.build` (or when ``profiler`` /
        :attr:`step_profiler` is active), each node runs through
        :class:`~veomni.models.seed_omni.utils.executor.TrainNodeRunner` on the
        module's :attr:`~PretrainedOmniModule.runtime_model` (unwrap,
        ``ParallelState`` scoping, metering, graph profiling). Bare HF models
        run :meth:`_run_train_node` directly unless ``node_runner`` is supplied.

        Returns the summed ``loss``, the per-node ``losses``, ``loss_tokens``,
        and the batch's ``conversation_list`` as the nodes left it.
        """
        del args, kwargs
        active_profiler = profiler if profiler is not None else self._step_profiler
        use_runtime_runner = node_runner is None and (self._is_runtime or active_profiler is not None)
        if use_runtime_runner:
            from .utils.executor import TrainNodeRunner

            runner = TrainNodeRunner(profiler=active_profiler, scope_fn=self.module_context)

            def run_node(module: PretrainedOmniModule, node: NodeDef, b: dict[str, Any]) -> None:
                runner(module.runtime_model, node, b)
        else:
            run_node = node_runner if node_runner is not None else self._run_train_node

        if self.training_graph is None:
            raise ValueError(
                "OmniModel.forward: this model has no training graph. Pass `training_graphs` "
                f"(or place `{DEFAULT_TRAINING_GRAPH_FILE}` next to the checkpoint) to train it."
            )

        self.training_graph.reset()
        self._losses.clear()
        self._loss_tokens.clear()

        for node in self.training_graph.iter_nodes():
            run_node(self.get_module(node.module), node, batch)
            loss = batch.pop(LOSS_KEY, None)
            loss_tokens = batch.pop(LOSS_TOKENS_KEY, None)
            if loss is None:
                continue
            if isinstance(loss, Mapping):
                tokens_map = loss_tokens if isinstance(loss_tokens, Mapping) else {}
                for loss_name, value in loss.items():
                    if value is not None:
                        flat_key = f"{node.name}.{loss_name}"
                        self._losses[flat_key] = value
                        tok = tokens_map.get(loss_name)
                        if tok is not None:
                            self._loss_tokens[flat_key] = tok
            else:
                self._losses[node.name] = loss
                if loss_tokens is not None:
                    self._loss_tokens[node.name] = loss_tokens
        return {
            "loss": _sum_losses(self._losses),
            "losses": dict(self._losses),
            "loss_tokens": dict(self._loss_tokens),
            "conversation_list": batch.get("conversation_list"),
        }

    def count_loss_tokens(
        self,
        micro_batches: Sequence[Mapping[str, Any]],
        *,
        scope_fn: Callable[[str], Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Optional window-level loss-token pre-count across every training node.

        Used by :class:`OmniTrainer` under ``train.loss_reduction="token_mean"``
        when a multi-loss graph accumulates across ``num_micro_steps > 1``: each
        loss term has its own token denominator, so knowing each key's window
        total before backward lets a single backward pass weight every loss ``k``
        by ``micro_tokens[k] / window_tokens[k]`` without cross-loss distortion.
        """
        if self.training_graph is None:
            return {}
        effective_scope = scope_fn if scope_fn is not None else (self.module_context if self._is_runtime else None)
        counts: dict[str, torch.Tensor] = {}
        self.training_graph.reset()
        for node in self.training_graph.iter_nodes():
            module = self.get_module(node.module)
            counter = getattr(module, "count_loss_tokens", None)
            if counter is None:
                continue
            ctx = effective_scope(node.module) if effective_scope is not None else nullcontext()
            with ctx:
                node_counts = counter(method=node.method, micro_batches=micro_batches)
            if node_counts is None:
                continue
            if isinstance(node_counts, Mapping):
                for loss_name, value in node_counts.items():
                    if value is not None:
                        counts[f"{node.name}.{loss_name}"] = value
            else:
                counts[node.name] = node_counts
        return counts

    def reset(self) -> None:
        """Clear per-request inference runtime state."""
        if self.generation_graph is not None:
            self.generation_graph.reset()
        self._generated.clear()
        for _, module in self.named_omni_modules():
            module.reset_global_inference_state()

    @staticmethod
    def _normalize_generated(item: Any) -> dict[str, Any] | None:
        if item is None:
            return None
        if isinstance(item, dict) and "type" in item and "value" in item:
            normalized: dict[str, Any] = {"type": item["type"], "value": item["value"]}
            if item.get("meta") is not None:
                normalized["meta"] = item["meta"]
            return normalized
        return None

    def _collect_generated(
        self,
        payload: dict[str, Any],
        profiler: GraphProfiler | None = None,
        *,
        label: str = "generated",
    ) -> None:
        """Drain ``payload["generated"]`` into :attr:`_generated` (one-shot), optionally tracing it."""
        normalized = self._normalize_generated(payload.pop("generated", None))
        if normalized is not None:
            self._generated.append(normalized)
            if profiler is not None:
                profiler.record(f"{label}:{normalized['type']}")

    def _run_generation_node(
        self,
        module: PretrainedOmniModule,
        node: NodeDef,
        ctx: dict[str, Any],
        generation_kwargs: dict[str, Any] | None,
    ) -> None:
        """Run one generation node — optional ``pre_generate`` → endpoint → optional ``post_generate``."""
        method = node.method
        fn = getattr(module, method, None)
        if fn is None:
            raise AttributeError(f"Node method {type(module).__name__}.{method}() is not implemented.")
        inputs = ctx
        pre_generate = getattr(module, "pre_generate", None)
        if pre_generate is not None:
            inputs = pre_generate(method=method, **inputs)
        out = fn(**inputs, generation_kwargs=generation_kwargs)
        if not isinstance(out, dict):
            raise TypeError(f"FSM node '{node.name}'.{method} must return a dict; got {type(out).__name__}.")
        post_generate = getattr(module, "post_generate", None)
        if post_generate is not None:
            out = post_generate(method=method, **out)
        ctx.update(out)

    def _run_module_finalize(self, module: PretrainedOmniModule, ctx: dict[str, Any]) -> None:
        """Run one module's abort-only flush — ``finalize`` → merge into ``ctx``."""
        out = module.finalize(ctx=ctx)
        if not isinstance(out, dict):
            raise TypeError(f"{type(module).__name__}.finalize must return a dict, got {type(out).__name__}.")
        ctx.update(out)

    def _emit_progress(self, total_steps: int) -> None:
        graph = self.generation_graph
        if graph is None:
            return
        if total_steps == 0:
            self._last_printed_state = None
        current = graph.current_state_name
        if current != self._last_printed_state:
            logger.info_rank0(f"[FSM] step {total_steps:>4}: {current}")
            self._last_printed_state = current

    def generate(
        self,
        request: dict[str, Any],
        generation_kwargs: dict[str, Any] | None = None,
        *,
        profiler: GraphProfiler | None = None,
    ) -> list[dict[str, Any]]:
        """Run inference using the FSM (unified bare-HF and VeOmni runtime path).

        Parameters
        ----------
        request:
            Generation request dict — used directly as the initial ``ctx`` and
            mutated in place as the FSM runs. Call :meth:`reset` before each
            request to clear graph / module / artefact state.
        generation_kwargs:
            Per-request knobs merged on top of :attr:`~OmniConfig.generation_kwargs`
            defaults (request keys win). Forwarded to every module's FSM step.
            The framework only reads ``max_new_tokens`` (default 2048).
        profiler:
            Optional :class:`GraphProfiler`; defaults to :attr:`step_profiler`.

        Returns
        -------
        list[dict]
            Generated artefacts — ``{"type": ..., "value": ..., "meta": ...}``
            entries collected from the FSM (text replies, images, …).
        """
        if self.generation_graph is None:
            raise ValueError(
                "OmniModel.generate: this model has no generation graph. Pass `generation_graphs` "
                f"(or place `{DEFAULT_GENERATION_GRAPH_FILE}` next to the checkpoint) to run inference."
            )
        self.generation_graph.validate_modules({name: self.get_module(name) for name in self._module_names})
        ctx: dict[str, Any] = request
        generation_kwargs = self.resolve_generation_kwargs(generation_kwargs)
        active_profiler = profiler if profiler is not None else self._step_profiler
        use_runtime_exec = self._is_runtime or active_profiler is not None

        exec_modules: dict[str, Any] | None = None
        if use_runtime_exec:
            from .utils.executor import execute_generation_node

            exec_modules = {name: self.get_module(name).runtime_model for name in self._module_names}

        max_new_tokens = generation_kwargs.get("max_new_tokens", 2048)
        max_steps = max_new_tokens
        total_steps = 0
        while not self.generation_graph.is_done() and total_steps < max_steps:
            self._emit_progress(total_steps)
            state_name = self.generation_graph.current_state_name
            emitted_before = len(self._generated)
            for node in self.generation_graph.iter_nodes(ctx):
                if use_runtime_exec:
                    execute_generation_node(
                        exec_modules,
                        node,
                        ctx,
                        state_name=state_name,
                        generation_kwargs=generation_kwargs,
                        profiler=active_profiler,
                        scope_fn=self.module_context,
                    )
                else:
                    module = getattr(self, node.module)
                    self._run_generation_node(module, node, ctx, generation_kwargs)
                # Per node, not per body pass: ``ctx`` is one shared dict, so a
                # second node emitting ``generated`` overwrites the first's
                # artefact before a pass-level drain could see it.
                self._collect_generated(ctx, active_profiler, label="generated")
            total_steps += 1
            fired = self.generation_graph.maybe_transition(ctx)
            if fired is not None and active_profiler is not None:
                active_profiler.record(f"transition: {fired.from_state} -> {fired.to_state} [{fired.condition}]")
            if total_steps == 1 and len(self._generated) == emitted_before:
                # Pass 1 emitted nothing: it was prompt prefill, so it must not
                # consume the token budget.
                max_steps += 1

        self._emit_progress(total_steps)

        # ``done``: the last state already finished and its artefacts are in;
        # do not finalize again. Still running means the safety cap aborted a
        # span mid-flight (often mid-image tokens, which cannot be finalized),
        # so this is a best-effort salvage, typically text-only.
        if not self.generation_graph.is_done():
            for name, module in self.named_omni_modules():
                self._run_module_finalize(module, ctx)
                # Drained per module for the same reason as the node loop above.
                self._collect_generated(ctx, active_profiler, label=f"finalize:{name} | generated")

        return list(self._generated)

    def named_omni_modules(self) -> Iterator[tuple[str, PretrainedOmniModule]]:
        """Yield ``(name, module)`` for every graph participant."""
        for name in self._module_names:
            yield name, getattr(self, name)

    def get_module(self, name: str) -> PretrainedOmniModule:
        if name not in self._module_names:
            raise KeyError(f"Module '{name}' not found in OmniModel")
        return getattr(self, name)

    def resolve_generation_kwargs(
        self,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge :attr:`~OmniConfig.generation_kwargs` defaults with per-request overrides."""
        resolved = dict(self.config.generation_kwargs or {})
        resolved.update(generation_kwargs or {})
        return resolved

    def collect_assets(self) -> list[Any]:
        """Collect per-module assets (vision/audio processors, codebooks)."""
        assets: list[Any] = []
        for _, module in self.named_omni_modules():
            assets.extend(module.get_assets())
        return assets


def _sum_losses(losses: dict[str, Any]) -> Any | None:
    if not losses:
        return None
    it = iter(losses.values())
    total = next(it)
    for v in it:
        total = total + v
    return total


__all__ = [
    "LOSS_KEY",
    "LOSS_TOKENS_KEY",
    "MultiLRScheduler",
    "MultiOptimizer",
    "OmniModel",
]
