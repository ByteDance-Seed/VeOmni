"""
OmniModel — composable multi-modal model driven by config-specified graphs.

This file holds the **clean modeling definition** — training graph via
:meth:`OmniModel.forward`, FSM inference via :meth:`OmniModel.generate`, and
checkpoint compose/load/save.  It must import nothing from VeOmni's runtime
(``accelerator`` / ``distributed`` / trainer), at module scope or inside a
function, so this modeling can be lifted into another framework as-is and so
HF ``from_pretrained`` / ``from_config`` keeps working for eager
single-process inference. ``tests/seed_omni/model/test_graph.py`` asserts this.

``forward`` is the FSDP2 root entry: leftover params unshard on ``__call__``,
then the training graph runs each child eagerly, which is correct for an
unwrapped single-process model.

Architecture
------------
``OmniModel`` carries:

* sub-modules — each graph participant is a direct attribute from the registry.
* ``training_graph`` — :class:`TrainingGraph` (DAG), or ``None`` until one is loaded.
* ``generation_graph`` — :class:`GenerationGraph` (FSM), or ``None`` until one is loaded.

Inference
---------
``generate(request, generation_kwargs)`` loops the FSM.  Each node is optional
``pre_generate`` → endpoint → optional ``post_generate``, mirroring the training
walk.  Stop when ``is_done()`` or ``max_new_tokens`` is reached.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import PreTrainedModel

from ...utils import helper  # VeOmni shared logger (rank-0 helpers); not seed_omni-local.
from .configuration_omni import (
    DEFAULT_GENERATION_GRAPH_FILE,
    DEFAULT_TRAINING_GRAPH_FILE,
    OmniConfig,
    pop_omni_kwargs,
)
from .graphs.base import NodeDef
from .graphs.generation_graph import GenerationGraph
from .graphs.training_graph import TrainingGraph
from .modules import OMNI_MODEL_REGISTRY, PretrainedOmniModule
from .modules.module_configuration_base import OmniModuleConfig


if TYPE_CHECKING:
    from .utils.graph_profiler import GraphProfiler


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


class OmniModel(PreTrainedModel):
    """Pure SeedOmni modeling runtime over already-built sub-modules.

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

        self.reset()

    def _init_weights(self, module: nn.Module) -> None:
        """Sub-modules own weight init; the composed model has no standalone params."""
        return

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
        from .utils.modules import load_omni_module

        modules: dict[str, PretrainedOmniModule] = {}
        for name in config.module_names:
            entry = config._module_entries[name]
            module_path = OmniModuleConfig.resolve_path(checkpoint_root, name, entry.get("model_path"))
            module_config = config._module_configs[name]
            mod_cls = OMNI_MODEL_REGISTRY[module_config.model_type]()
            # Copy per module: HF pops keys such as ``torch_dtype`` out of the dict it is given.
            # TODO: make it per module kwargs
            module_kwargs = dict(kwargs)

            if load_weights:
                if config._hf_source is not None and os.path.normpath(module_path) != os.path.normpath(
                    os.path.join(str(checkpoint_root), name)
                ):
                    raise ValueError(
                        f"Module {name!r} reads from {module_path!r}, but {checkpoint_root} is a view of the "
                        f"HuggingFace `{config._hf_source.model_type}` checkpoint every module loads from."
                    )
                modules[name] = load_omni_module(
                    mod_cls,
                    name,
                    module_config,
                    module_path,
                    hf_source=config._hf_source,
                    **module_kwargs,
                )
            else:
                modules[name] = mod_cls._from_config(module_config, **cls._init_only_load_kwargs(module_kwargs))
        return modules

    def _save_module_subdirectory(
        self,
        name: str,
        module: PretrainedOmniModule,
        save_directory: str,
        *,
        save_module_weights: bool,
        **kwargs: Any,
    ) -> None:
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

        Parameters
        ----------
        save_directory:
            Omni checkpoint root. Each module is written under ``<root>/<name>/``.
        is_main_process:
            ``None`` (the default) resolves to "this is rank 0".
        state_dict / push_to_hub / distributed_checkpoint:
            Unsupported — there is no single composite state dict, no hub
            export, and sharded export belongs to the checkpoint manager.
        max_shard_size / variant / token / save_peft_format / save_original_format:
            Forwarded to each sub-module's ``save_pretrained`` when
            ``save_module_weights=True``.
        save_module_weights:
            When ``False``, only each module's ``config.json`` and attached
            assets (processor / tokenizer) are written — used for the initial
            ``model_assets`` export at train begin.

        Rank-0 writes and returns; the other ranks return immediately and this
        does **not** barrier. The caller owns the barrier, because it is the one
        that knows what the other ranks go on to do —
        :meth:`OmniModelRuntime.save_model_assets` barriers right after. Without one,
        a rank can read a half-written directory.

        For the same reason ``save_module_weights=True`` is for an unsharded
        model only: a sub-module's ``state_dict`` over DTensor parameters is
        collective, so calling it on rank 0 alone would hang. Assets
        (``save_module_weights=False``) are plain host-side objects and are safe
        on a sharded model. Weight export from a sharded model goes through the
        checkpoint manager instead.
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
        """Back-compat dict view of the sub-modules."""
        return {name: getattr(self, name) for name in self._module_names}

    def _run_train_node(
        self,
        module: PretrainedOmniModule,
        node: NodeDef,
        batch: dict[str, Any],
        *,
        hook_prefix: str = "carrier",
    ) -> None:
        """Run one training node — optional pre-hook → endpoint → optional post-hook."""
        from .mixins.training_module_mixin import run_post_forward, run_pre_forward

        method = node.method
        fn = getattr(module, method, None)
        if fn is None:
            raise AttributeError(f"Node method {type(module).__name__}.{method}() is not implemented.")
        inputs = run_pre_forward(module, hook_prefix, method, batch)
        outputs = fn(**inputs)
        outputs = run_post_forward(module, hook_prefix, method, outputs)
        batch.update(outputs)

    def forward(
        self,
        batch: dict[str, Any],
        *args: Any,
        node_runner: Callable[[PretrainedOmniModule, NodeDef, dict[str, Any]], None] | None = None,
        hook_prefix: str = "carrier",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the training DAG; this is the FSDP2 root ``forward``.

        Each node is optional pre-hook → endpoint → optional post-hook for
        ``hook_prefix`` (``"carrier"`` by default). Mixins are not required on
        a native ``PretrainedOmniModule``. Nested wrap units (decoder layers,
        ``Embedding``, …) unshard on their own ``__call__``; leftover params on
        this module unshard because training enters here.

        ``node_runner`` replaces how one node runs; the graph walk, loss
        collection and return value stay here. A runtime that wraps the modules
        passes one to unwrap them and scope each node to its module's mesh;
        without one each node runs as :meth:`_run_train_node`.

        Returns the summed ``loss``, the per-node ``losses`` and ``loss_tokens``,
        per-node ``hidden_states`` (when produced), and the batch's
        ``conversation_list`` as the nodes left it. Under FSDP2 mixed precision
        every wrap unit's pre-forward casts its inputs with ``dataclasses.replace``,
        so the nodes update copies of the caller's ``ConversationItem``\\ s: a caller
        that needs what they wrote reads it from here.
        """
        del args, kwargs
        run_node = node_runner or partial(self._run_train_node, hook_prefix=hook_prefix)
        if self.training_graph is None:
            raise ValueError(
                "OmniModel.forward: this model has no training graph. Pass `training_graphs` "
                f"(or place `{DEFAULT_TRAINING_GRAPH_FILE}` next to the checkpoint) to train it."
            )

        self.training_graph.reset()
        self._losses.clear()
        self._loss_tokens.clear()
        hidden_states: dict[str, torch.Tensor] = {}

        for node in self.training_graph.iter_nodes():
            prev_hidden = batch.get("hidden_states")
            run_node(self.get_module(node.module), node, batch)
            curr_hidden = batch.get("hidden_states")
            if curr_hidden is not None and curr_hidden is not prev_hidden:
                hidden_states[node.name] = curr_hidden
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
            "hidden_states": hidden_states,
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

        Modules opt in by implementing
        ``count_loss_tokens(method=node.method, micro_batches=micro_batches)``
        returning either a scalar tensor (stored as ``node.name``) or a
        ``{loss_name: tensor}`` mapping (stored as ``{node.name}.{loss_name}``),
        reduced over the exact same process group as ``_loss_tokens``.
        """
        if self.training_graph is None:
            return {}
        counts: dict[str, torch.Tensor] = {}
        self.training_graph.reset()
        for node in self.training_graph.iter_nodes():
            module = self.get_module(node.module)
            counter = getattr(module, "count_loss_tokens", None)
            if counter is None:
                continue
            ctx = scope_fn(node.module) if scope_fn is not None else nullcontext()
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
        """Drain ``payload["generated"]`` into :attr:`_generated` (one-shot), optionally tracing it.

        ``payload`` is the FSM ``ctx`` after a node ran, or whatever a module's
        ``finalize`` returned — both carry an artefact under the same key.
        """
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
        node_runner: Callable[[NodeDef, dict[str, Any], str, dict[str, Any]], None] | None = None,
        profiler: GraphProfiler | None = None,
    ) -> list[dict[str, Any]]:
        """Run inference using the FSM.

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
        node_runner:
            Optional ``(node, ctx, state_name, generation_kwargs) -> None``
            override used by :class:`~veomni.models.seed_omni.omni_model_runtime.OmniModelRuntime`
            to execute each node through wrapped modules and scoped
            ``ParallelState`` (mirroring :meth:`forward`'s ``node_runner``).
        profiler:
            Optional :class:`GraphProfiler` for recording transitions and
            generated artefacts.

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

        # Inference must not record a graph. A denoiser that writes each step's
        # sample back into the next forward would otherwise retain every step.
        with torch.no_grad():
            return self._generate_fsm(ctx, generation_kwargs, node_runner=node_runner, profiler=profiler)

    def _generate_fsm(
        self,
        ctx: dict[str, Any],
        generation_kwargs: dict[str, Any],
        *,
        node_runner: Callable[[NodeDef, dict[str, Any], str, dict[str, Any]], None] | None = None,
        profiler: GraphProfiler | None = None,
    ) -> list[dict[str, Any]]:
        max_new_tokens = generation_kwargs.get("max_new_tokens", 2048)
        max_steps = max_new_tokens
        total_steps = 0
        while not self.generation_graph.is_stopped() and total_steps < max_steps:
            self._emit_progress(total_steps)
            state_name = self.generation_graph.current_state_name
            emitted_before = len(self._generated)
            for node in self.generation_graph.iter_nodes(ctx):
                if node_runner is not None:
                    node_runner(node, ctx, state_name, generation_kwargs)
                else:
                    module = getattr(self, node.module)
                    self._run_generation_node(module, node, ctx, generation_kwargs)
                # Per node, not per body pass: ``ctx`` is one shared dict, so a
                # second node emitting ``generated`` overwrites the first's
                # artefact before a pass-level drain could see it.
                self._collect_generated(ctx, profiler, label="generated")
            total_steps += 1
            fired = self.generation_graph.maybe_transition(ctx)
            if fired is not None and profiler is not None:
                profiler.record(f"transition: {fired.from_state} -> {fired.to_state} [{fired.condition}]")
            if total_steps == 1 and len(self._generated) == emitted_before:
                # Pass 1 emitted nothing: it was prompt prefill, so it must not
                # consume the token budget.
                max_steps += 1

        self._emit_progress(total_steps)

        # ``done`` / ``tick_yield``: the last state already finished cleanly;
        # do not finalize again. Still running means the safety cap aborted a
        # span mid-flight (often mid-image tokens, which cannot be finalized),
        # so this is a best-effort salvage, typically text-only.
        if not self.generation_graph.is_stopped():
            for name, module in self.named_omni_modules():
                self._run_module_finalize(module, ctx)
                # Drained per module for the same reason as the node loop above.
                self._collect_generated(ctx, profiler, label=f"finalize:{name} | generated")

        return list(self._generated)

    def step_tick(
        self,
        ctx: dict[str, Any],
        tick_input: dict[str, Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        *,
        system2_callback: Any | None = None,
        node_runner: Callable[[NodeDef, dict[str, Any], str, dict[str, Any]], None] | None = None,
        profiler: GraphProfiler | None = None,
    ) -> list[dict[str, Any]]:
        """Advance a Tick-Driven full-duplex session by one clock tick (e.g. 480 ms).

        Keeps every module's live KV-cache and global session state intact across
        ticks (never calls :meth:`reset`). When the previous tick paused at the
        built-in ``tick_yield`` state, this resumes at ``tick_entry``, resets
        only per-tick local state, optionally injects ``tick_input`` and any
        completed asynchronous System-2 thinking fragment, executes one FSM tick
        cycle until ``tick_yield`` / ``done``, dispatches control signals to
        ``system2_callback``, and returns ONLY the artefacts emitted during this
        tick.

        Parameters
        ----------
        ctx:
            Persistent session context dict mutated across ticks.
        tick_input:
            Optional per-tick payload merged into ``ctx`` (e.g.
            ``{"duplexomni_tick_input": {"audio_chunk": ..., "video_frame": ..., "async_thinking_chunk": ...}}``
            or newly appended ``conversation_list`` items).
        generation_kwargs:
            Per-tick generation kwargs merged over :attr:`OmniConfig.generation_kwargs`.
        system2_callback:
            Optional pluggable async System-2 interface exposing any subset of:
            - ``poll_thinking() -> str | None``: non-blocking check for completed
              System-2 thought text to inject into ``ctx["duplexomni_pending_s2"]``.
            - ``on_think(ctx, signals) -> None``: triggered when the Thinker emits
              ``[THINK]``.
            - ``on_wait(ctx, signals) -> None``: triggered when the Thinker emits
              ``[WAIT]`` (e.g. abort / pause background System-2 task).
        """
        if self.generation_graph is None:
            raise ValueError("OmniModel.step_tick: this model has no generation graph.")
        self.generation_graph.validate_modules({name: self.get_module(name) for name in self._module_names})

        if self.generation_graph.is_tick_yielded():
            self.generation_graph.resume_tick()
            for _, module in self.named_omni_modules():
                module.reset_local_inference_state()

        if tick_input:
            ctx.update(tick_input)

        # Pull any completed async System-2 thinking chunk into ctx before this tick runs.
        if system2_callback is not None and hasattr(system2_callback, "poll_thinking"):
            s2_chunk = system2_callback.poll_thinking()
            if s2_chunk:
                ctx["duplexomni_pending_s2"] = s2_chunk

        emitted_before = len(self._generated)
        resolved_kwargs = self.resolve_generation_kwargs(generation_kwargs)
        with torch.no_grad():
            self._generate_fsm(ctx, resolved_kwargs, node_runner=node_runner, profiler=profiler)

        # Dispatch control signals to the pluggable System-2 callback after the tick completes.
        signals = ctx.get("duplexomni_control_signals")
        if system2_callback is not None and signals is not None:
            if getattr(signals, "is_think", False) and hasattr(system2_callback, "on_think"):
                system2_callback.on_think(ctx, signals)
            if getattr(signals, "is_wait", False) and hasattr(system2_callback, "on_wait"):
                system2_callback.on_wait(ctx, signals)

        return list(self._generated[emitted_before:])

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


__all__ = ["LOSS_KEY", "LOSS_TOKENS_KEY", "OmniModel"]
