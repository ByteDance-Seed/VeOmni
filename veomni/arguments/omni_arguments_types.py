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

"""Launcher argument schema for SeedOmni training + inference.

A single ``base.yaml`` drives both
:class:`~veomni.trainer.omni.omni_trainer.OmniTrainer` and
:class:`~veomni.trainer.omni.omni_inferencer.OmniInferencer`.

The model blocks extend :mod:`veomni.arguments.arguments_types`. Both
:class:`~veomni.arguments.omni_model_arguments.OmniModuleRuntimeArguments`
and
:class:`~veomni.arguments.omni_model_arguments.OmniModelRuntimeArguments`
subclass ``ModelArguments``. The model fields, the ``accelerator`` /
``optimizer`` pair, HDFS localization and the cached ``fqn_to_index_mapping``
are declared once and shared with ``ModelArguments``. Only ``data`` /
``train`` / ``infer`` are Omni's own.

Omni-specific layout:

* ``model`` is an :class:`OmniModelRuntimeArguments` block — the inherited
  ``model_path``, ``model_config``, ``ops_implementation``, ``accelerator`` and
  ``optimizer``, plus the modules it composes.
* Per-module overrides live in ``model.model_config.modules`` YAML;
  :func:`build_omni_model_runtime_args` merges them into
  :attr:`OmniModelRuntimeArguments.modules` (each entry is
  :class:`OmniModuleRuntimeArguments`: same flat fields).
* ``data`` / ``train`` / ``infer`` remain launcher-wide.

The runtime argument dataclasses live in :mod:`veomni.arguments.omni_model_arguments`
alongside :mod:`veomni.arguments.arguments_types`, while the runtime handles
(:class:`~veomni.models.seed_omni.omni_model_runtime.OmniModelRuntime` and
:class:`~veomni.models.seed_omni.omni_module_runtime.OmniModuleRuntime`) live
in :mod:`veomni.models.seed_omni`, mirroring :mod:`veomni.models.model_runtime`.
"""

import math
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Optional, Union, get_args

import yaml

from ..utils import logging
from ..utils.fs import is_non_local
from .arguments_types import (
    AcceleratorConfig,
    ChannelLossConfig,
    CheckpointConfig,
    DataloaderConfig,
    ModelArguments,
    OpsImplementationConfig,
    ProfileConfig,
    TensorBoardConfig,
    WandbConfig,
)
from .omni_model_arguments import (
    OmniModelRuntimeArguments,
    OmniModuleRuntimeArguments,
    hf_module_model_config,
)
from .parser import _deep_update, _instantiate_recursive


logger = logging.get_logger(__name__)

OmniTrainingTask = Literal["online_training", "offline_embedding", "offline_training"]


def _is_omni_checkpoint_root(path: Optional[str]) -> bool:
    return bool(path) and os.path.isfile(os.path.join(str(path), "config.json"))


def _try_load_omni_checkpoint_config(path: Optional[str]):
    if not _is_omni_checkpoint_root(path):
        return None
    from ..models.seed_omni.configuration_omni import OmniConfig

    return OmniConfig.from_pretrained(str(path))


DEFAULT_SCENARIO = "default"


def _resolve_hf_checkpoint_view(model_runtime: OmniModelRuntimeArguments) -> str:
    """Set ``seed_omni_model_path`` to the weight-free split view when ``model_path`` is upstream HF.

    ``model.model_path`` is never rewritten: loggers and saved launch args keep
    the user-facing path. Downstream (module configs, assets, the collator's
    preprocessors, inference) reads :attr:`OmniModelRuntimeArguments.seed_omni_model_path`,
    while module weights still come from the HF checkpoint the view records.
    A split root sets ``seed_omni_model_path`` equal to ``model_path``.
    """
    from ..models.seed_omni.utils.hf_layout import read_hf_source, resolve_omni_checkpoint_root

    model_path = model_runtime.model_path
    view = resolve_omni_checkpoint_root(model_path)
    if view != model_path:
        source = read_hf_source(view)
        logger.info_rank0(
            f"OmniModel: `model.model_path` is a HuggingFace `{source.model_type}` checkpoint; "
            f"loading its modules through the {source.model_type} HF layout "
            f"(seed_omni_model_path: {view})."
        )
    model_runtime.seed_omni_model_path = view
    return view


def _check_hf_source_exportable(model_path: str) -> None:
    """Fail at startup, not at the first HF save, when the source cannot be written back."""
    from ..models.seed_omni.utils.hf_layout import read_hf_source, source_tensor_specs

    source = read_hf_source(model_path)
    if source is None:
        return
    try:
        weight_files = source.layout.source_weight_files(source.path)
    except FileNotFoundError as e:
        raise ValueError(
            f"`train.checkpoint.save_hf_weights` exports in the source layout, which needs recognised weights: {e} "
            "Convert the checkpoint to safetensors, or disable save_hf_weights."
        ) from e
    # Reading the source for *loading* accepts either serialization, but writing
    # it back keys the output on safetensors headers (`source_tensor_specs`), so
    # a pickle root has to be refused here rather than deep inside the writer.
    non_safetensors = sorted({name for name in weight_files.values() if not name.endswith(".safetensors")})
    if non_safetensors:
        raise ValueError(
            "`train.checkpoint.save_hf_weights` exports in the source layout, which needs safetensors weights; "
            f"this checkpoint stores {non_safetensors}. Convert the checkpoint to safetensors "
            "(e.g. `model.save_pretrained(out, safe_serialization=True)`), or disable save_hf_weights."
        )
    try:
        source_tensor_specs(source.path, weight_files)
    except ValueError as e:
        raise ValueError(f"`train.checkpoint.save_hf_weights` cannot write this source back: {e}") from e


def _validate_hf_view_modules(model_path: str, modules: dict[str, OmniModuleRuntimeArguments]) -> None:
    """Under an HF ``model_path`` every module is one the family layout cuts from that checkpoint."""
    from ..models.seed_omni.utils.hf_layout import read_hf_source

    source = read_hf_source(model_path)
    if source is None:
        return
    layout_modules = set(source.layout.modules)
    for name, module_args in modules.items():
        if name not in layout_modules:
            raise ValueError(
                f"Module {name!r} is not part of the `{source.model_type}` HF layout "
                f"(modules: {sorted(layout_modules)}); an HF `model.model_path` only loads the family's own modules. "
                "Convert the checkpoint to compose other modules."
            )
        if os.path.normpath(str(module_args.model_path)) != os.path.normpath(os.path.join(model_path, name)):
            raise ValueError(
                f"Module {name!r} sets its own model_path ({module_args.model_path!r}), but `model.model_path` is a "
                f"HuggingFace `{source.model_type}` checkpoint every module loads from. Drop the per-module "
                "model_path, or convert the checkpoint to compose modules from several sources."
            )
    overrides = {
        name: sorted(keys) for name, args in modules.items() if (keys := hf_module_model_config(args.model_config))
    }
    if overrides:
        logger.warning_rank0(
            f"Per-module model_config overrides {overrides} apply to this run, but an HF export of the "
            f"`{source.model_type}` checkpoint keeps its source config.json; an override that changes the "
            "architecture will not be reflected there."
        )


def build_omni_model_runtime_args(args: "OmniArguments", *, for_inference: bool = False) -> OmniModelRuntimeArguments:
    """Resolve ``args.model`` launcher fields into a fully populated :class:`OmniModelRuntimeArguments`.

    Set ``for_inference=True`` to apply the all-eager inference accelerator
    default on top of ``model.model_config.modules``.
    """
    model_runtime = args.model
    if not model_runtime.model_path:
        raise ValueError("`model.model_path` (split-checkpoint root) is required for OmniModel.")

    # ``model_path`` is already local: ``BaseModelArguments.__post_init__`` localizes
    # it. ``seed_omni_model_path`` is the root configs / assets / graphs are read
    # from (a weight-free view when ``model_path`` is an upstream HF checkpoint).
    seed_omni_model_path = _resolve_hf_checkpoint_view(model_runtime)
    # An ``offline_embedding`` run trains nothing, so it never exports HF weights.
    if not for_inference and args.train.checkpoint.save_hf_weights and args.train.training_task != "offline_embedding":
        _check_hf_source_exportable(seed_omni_model_path)
    omni_cfg = _try_load_omni_checkpoint_config(seed_omni_model_path)

    # The checkpoint's per-module fields are their own layer, kept separate from
    # the launcher YAML so `build_omni_module_runtime_args` can slot the inference
    # `fsdp_mode: eager` default between the two — see its docstring for the
    # full order.
    ckpt_modules = (
        {name: _checkpoint_module_fields(omni_cfg, seed_omni_model_path, name) for name in omni_cfg.module_names}
        if omni_cfg is not None
        else None
    )
    yaml_modules = model_runtime.launcher_config("modules")
    if ckpt_modules is None and yaml_modules is None:
        raise ValueError(
            "`model.model_config.modules` (per-module override YAML) is required when "
            "`model_path` is not a self-contained omni checkpoint."
        )
    # The YAML, when there is one, decides the module *set*: only modules it
    # names are built, so a launcher can compose a subset (or point a module at
    # another checkpoint) without the root's every module tagging along.
    train_modules = yaml_modules if yaml_modules is not None else {name: {} for name in ckpt_modules}

    train_graph = model_runtime.launcher_config("train_graph")
    train_graph_from_ckpt = train_graph is None and omni_cfg is not None
    if train_graph_from_ckpt:
        train_graph = omni_cfg.training_graphs or None
    if train_graph is None:
        raise ValueError(
            "`model.model_config.train_graph` is required when `model_path` has no omni "
            "`config.json` to load the training graph from."
        )

    infer_graph = model_runtime.launcher_config("infer_graph")
    infer_graph_from_ckpt = not infer_graph and omni_cfg is not None
    if infer_graph_from_ckpt:
        infer_graph = omni_cfg.generation_graphs
    # A training-only model (no sampler yet) declares no generation graph; only
    # inference needs one, and ``OmniModel.generate`` names what is missing.
    if not infer_graph and for_inference:
        raise ValueError(
            "`model.model_config.infer_graph` is required for inference when `model_path` has no omni "
            "`config.json` generation graphs."
        )

    # A checkpoint's train_type / infer_type names one of *its* scenarios, so it
    # only applies while the graphs are the checkpoint's too: a launcher graph
    # override brings its own scenario names.
    train_type = model_runtime.launcher_config("train_type")
    infer_type = model_runtime.launcher_config("infer_type")
    if train_type is None and train_graph_from_ckpt:
        train_type = omni_cfg.train_type
    if infer_type is None and infer_graph_from_ckpt:
        infer_type = omni_cfg.infer_type

    train_type = _resolve_graph_type(args, model_runtime, train_graph, "train_type", train_type)
    if infer_graph:
        infer_type = _resolve_graph_type(args, model_runtime, infer_graph, "infer_type", infer_type)
    elif model_runtime.launcher_config("infer_type") is not None:
        raise ValueError(
            f"`model.model_config.infer_type` is {model_runtime.launcher_config('infer_type')!r}, "
            "but no `infer_graph` is declared."
        )
    else:
        infer_type = None

    modules = build_omni_module_runtime_args(
        _to_module_global_args(model_runtime),
        seed_omni_model_path,
        train_modules,
        for_inference=for_inference,
        checkpoint_modules=ckpt_modules,
    )
    _validate_hf_view_modules(seed_omni_model_path, modules)
    for module_args in modules.values():
        _validate_omni_accelerator(module_args.accelerator)
    _validate_composed_wrap(model_runtime.accelerator, modules)
    _validate_omni_dp_size(model_runtime.accelerator, modules)
    training_graphs = _load_graph_map(train_graph)
    generation_graphs = _load_graph_map(infer_graph) if infer_graph else {}
    if train_type is not None and train_type not in training_graphs:
        known = ", ".join(training_graphs)
        raise KeyError(f"Unknown train_type {train_type!r}; expected one of: {known}.")
    if infer_type is not None and infer_type not in generation_graphs:
        known = ", ".join(generation_graphs)
        raise KeyError(f"Unknown infer_type {infer_type!r}; expected one of: {known}.")

    shared_fields = {f.name for f in fields(ModelArguments)}
    model_kwargs = {name: getattr(model_runtime, name) for name in shared_fields}
    return OmniModelRuntimeArguments(
        **model_kwargs,
        seed_omni_model_path=seed_omni_model_path,
        modules=modules,
        training_graphs=training_graphs,
        generation_graphs=generation_graphs,
        train_type=train_type,
        infer_type=infer_type,
        generation_kwargs={
            **(omni_cfg.generation_kwargs or {} if omni_cfg is not None else {}),
            **args.infer.generation_kwargs,
        },
    )


def _merge_selection(key: str, previous: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Merge each consuming variant before matching any site regexes."""

    def merge(lower, upper, variant="standard"):
        old = lower.get("name")
        new = upper.get("name", old)
        canonical = OpsImplementationConfig._canonical_implementation_name
        if old != new and canonical(key, old, variant) != canonical(key, new, variant):
            lower = {}
        return _deep_update(lower, upper)

    if key != "kv_round_implementation":
        return merge(previous, update)

    # The same compress_kv site constructs both handles. On ROCm the FP4
    # default can be eager even when the standard (FP8) default is Triton.
    update = update.copy()
    lower_fp4 = previous.pop("_variants", {}).get("fp4", previous)
    upper_fp4 = update.pop("_variants", {}).get("fp4", update)
    fp4 = merge(deepcopy(lower_fp4), upper_fp4, "fp4")
    result = merge(previous, update)
    if fp4 != result:
        result["_variants"] = {"fp4": fp4}
    return result


def _merge_module_layer(merged: dict[str, Any], layer: dict[str, Any]) -> None:
    """Inherit per-site kwargs and overrides only while the backend stays the same."""
    current = merged.get("ops_implementation")
    incoming = layer.get("ops_implementation")
    if isinstance(current, dict) and isinstance(incoming, dict):
        incoming = incoming.copy()
        for key in OpsImplementationConfig._PER_SITE_FIELDS:
            update = incoming.get(key)
            if not isinstance(update, dict):
                continue  # Bare names and None already replace the whole selection.
            previous = current.get(key)
            if isinstance(previous, str) and "name" not in update:
                current[key] = {"name": previous}
            elif isinstance(previous, dict):
                current[key] = _merge_selection(key, previous, incoming.pop(key))
        layer = {**layer, "ops_implementation": incoming}
    _deep_update(merged, layer)


def build_omni_module_runtime_args(
    global_args: OmniModuleRuntimeArguments,
    model_path: Union[str, os.PathLike],
    modules: Union[str, os.PathLike, dict[str, Any]],
    *,
    for_inference: bool = False,
    checkpoint_modules: Optional[dict[str, Any]] = None,
) -> dict[str, OmniModuleRuntimeArguments]:
    """Merge launcher module YAML onto ``global_args`` without loading graphs.

    Layers, weakest first:

    1. ``global_args`` — the launcher's global ``model:`` block.
    2. ``checkpoint_modules`` — the checkpoint's ``_module_entries``. The only
       layer that knows a module individually without the user restating it:
       the kernels it was exported with, its ``model_config``, an
       ``accelerator`` overlay if the entry carries one.
    3. the synthesized ``fsdp_mode: eager`` inference default (``for_inference``).
    4. ``modules`` — the launcher's per-module YAML.

    Layer 3 sits above the checkpoint rather than below it because parallelism
    belongs to a run and not to a checkpoint — the same reason ``to_hf_config``
    declines to persist ``accelerator`` at all. Were it below, a checkpoint
    carrying an ``accelerator`` block would turn an inference run distributed
    that never asked to be, and `eager` is what an inference run gets unless its
    own YAML says otherwise. A checkpoint ``accelerator`` therefore reaches
    training and is masked for inference.
    """
    modules_overrides = _load_launcher_yaml(modules)
    modules_overrides = _resolve_model_path(model_path, modules_overrides)
    checkpoint_defaults = _resolve_model_path(model_path, deepcopy(checkpoint_modules) if checkpoint_modules else {})
    # `broadcast_model_weights_from_rank0` is only meaningful for `fsdp2`; forcing
    # it off alongside `fsdp_mode: eager` keeps the single-process eager-inference
    # default from inheriting a rank0-broadcast load policy that cannot run
    # without a wrap.
    # Inference defaults to eager with mixed precision off (no fp32 master weights
    # are needed, and `model.float()` would upcast quantized fp8 weights/scales).
    inference_default = (
        {
            "broadcast_model_weights_from_rank0": False,
            "accelerator": {"fsdp_config": {"fsdp_mode": "eager", "mixed_precision": {"enable": False}}},
        }
        if for_inference
        else {}
    )

    base_dict = _module_base(asdict(global_args))
    # ``skip_sp_gather_between_modules`` is a property of the whole graph, not of
    # one module: it says every module's ``post_forward`` hands its SP shard on
    # instead of all-gathering. Enforcing the top-level value here means a
    # per-module YAML entry cannot desynchronise the two sides of a handoff.
    global_skip_sp_gather = bool(base_dict.get("accelerator", {}).get("skip_sp_gather_between_modules", False))
    runtime_modules: dict[str, OmniModuleRuntimeArguments] = {}
    for name, override in modules_overrides.items():
        merged = deepcopy(base_dict)
        for layer in (checkpoint_defaults.get(name, {}), inference_default, override or {}):
            _merge_module_layer(merged, layer)
        merged_acc = merged.setdefault("accelerator", {})
        if isinstance(merged_acc, dict):
            merged_acc["skip_sp_gather_between_modules"] = global_skip_sp_gather
            fsdp_cfg = merged_acc.get("fsdp_config")
            if (
                isinstance(fsdp_cfg, dict)
                and fsdp_cfg.get("fsdp_mode") == "fsdp2"
                and fsdp_cfg.get("extra_parallel_only")
            ):
                fsdp_cfg["offload"] = False
        runtime_modules[name] = _instantiate_recursive(OmniModuleRuntimeArguments, merged)
    return runtime_modules


def _checkpoint_module_fields(omni_cfg, checkpoint_root: str, name: str) -> dict[str, Any]:
    """What the checkpoint's entry for ``name`` contributes, keyed on launcher fields.

    An entry is already keyed on :class:`OmniModuleRuntimeArguments` names
    (``model_path``, ``model_config``, ``processor_config``,
    ``ops_implementation``). ``model_path`` goes through ``resolve_module_path``
    so an entry pointing outside the root keeps its own path instead of being
    re-derived as ``<root>/<name>``.
    """
    fields = deepcopy(omni_cfg._module_entries[name])
    fields["model_path"] = omni_cfg.resolve_module_path(checkpoint_root, name)
    return fields


def _to_module_global_args(model_runtime: OmniModelRuntimeArguments) -> OmniModuleRuntimeArguments:
    """Project omni-model defaults onto :class:`OmniModuleRuntimeArguments` for per-module merging."""
    shared_fields = {f.name for f in fields(ModelArguments)}
    model_kwargs = {name: getattr(model_runtime, name) for name in shared_fields}
    model_kwargs["model_config"] = hf_module_model_config(model_kwargs.get("model_config"), drop_root_load_keys=True)
    return OmniModuleRuntimeArguments(**model_kwargs)


def _resolve_graph_type(
    args: "OmniArguments",
    model_runtime: OmniModelRuntimeArguments,
    graph: Union[str, dict[str, str]],
    config_key: str,
    selected: Optional[str] = None,
) -> str:
    graph_field = "train_graph" if config_key == "train_type" else "infer_graph"

    if isinstance(graph, str):
        graph_map = {DEFAULT_SCENARIO: graph}
        if selected is None:
            selected = model_runtime.launcher_config(config_key) or DEFAULT_SCENARIO
    else:
        graph_map = graph or {}
        if not graph_map:
            raise ValueError(f"`model.model_config.{graph_field}` must declare at least one scenario.")
        if selected is None:
            selected = model_runtime.launcher_config(config_key)
        if selected is None:
            selected = next(iter(graph_map))
        if selected not in graph_map:
            known = ", ".join(sorted(graph_map)) or "(none)"
            raise KeyError(f"Unknown model.model_config.{config_key} {selected!r}; expected one of: {known}.")

    model_runtime.set_launcher_config(config_key, selected)
    return selected


def _graph_scenario_specs(spec: Any) -> dict[str, Any]:
    if spec is None:
        return {}
    if isinstance(spec, list):
        return {DEFAULT_SCENARIO: spec}
    if isinstance(spec, Mapping):
        if {"initial", "states"} <= set(spec):
            return {DEFAULT_SCENARIO: spec}
        return dict(spec)
    return {DEFAULT_SCENARIO: spec}


def _load_graph_map(
    spec: Optional[Union[str, os.PathLike, Mapping[str, Any], list]],
) -> dict[str, Any]:
    specs = _graph_scenario_specs(spec)
    if not specs:
        raise ValueError("Graph spec is required — declare at least one scenario.")
    graphs: dict[str, Any] = {}
    for name, scenario_spec in specs.items():
        graph = _load_launcher_yaml(scenario_spec)
        if not graph:
            raise ValueError(f"Graph scenario {str(name)!r} resolved to an empty graph (from {scenario_spec!r}).")
        graphs[str(name)] = graph
    return graphs


def _load_launcher_yaml(spec: Optional[Union[str, os.PathLike, dict, list]]):
    if spec is None:
        return {}
    if isinstance(spec, (str, os.PathLike)):
        with open(spec) as f:
            return yaml.safe_load(f)
    return deepcopy(spec)


def _resolve_model_path(
    model_path: Union[str, os.PathLike],
    modules_config: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Join a relative per-module ``model_path`` under the checkpoint root.

    A remote-scheme path counts as absolute: ``os.path.isabs("hdfs://ns/x")`` is
    ``False``, so without the extra check a fully-qualified remote path would be
    silently joined under the root as ``/local/root/hdfs://ns/x``.
    """
    if not modules_config:
        return {}
    checkpoint_root = str(model_path)
    for mod_cfg in modules_config.values():
        if not isinstance(mod_cfg, dict):
            continue
        resolved = mod_cfg.get("model_path")
        if resolved is None:
            continue
        if not os.path.isabs(resolved) and not is_non_local(resolved):
            resolved = os.path.join(checkpoint_root, resolved)
        mod_cfg["model_path"] = resolved
    return modules_config


def _module_base(global_dict: dict[str, Any]) -> dict[str, Any]:
    acc = global_dict.get("accelerator")
    if isinstance(acc, dict):
        acc["dp_replicate_size"] = -1
        acc["dp_shard_size"] = -1
    return global_dict


@dataclass
class OmniGraphProfileArguments:
    """``train.graph_profile.*`` — SeedOmni graph profiler settings."""

    train_start_step: int = field(default=1, metadata={"help": "First step to save graph profiler records for."})
    train_end_step: int = field(default=2, metadata={"help": "Last step to save graph profiler records for."})
    enable_wall_time: bool = field(default=False, metadata={"help": "Append wall-clock timing to graph records."})
    enable_cuda_events: bool = field(default=False, metadata={"help": "Append CUDA event timing to graph records."})
    enable_memory: bool = field(default=False, metadata={"help": "Append peak device memory to graph records."})

    def enable_graph_profiling(self) -> bool:
        return self.enable_wall_time or self.enable_cuda_events or self.enable_memory


@dataclass
class OmniInferArguments:
    """``infer.*`` — per-call inference knobs (prompt, generation kwargs, output)."""

    generation_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Free-form generation kwargs passed to the generation graph."},
    )
    prompt: str = field(default="", metadata={"help": "User text prompt (required at generate time)."})
    images: list[str] = field(default_factory=list, metadata={"help": "Reference image paths / URLs."})
    audios: list[str] = field(
        default_factory=list,
        metadata={"help": "Standalone audio clip paths / URLs. Sound belonging to a video goes in `videos`."},
    )
    videos: list[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Reference video paths / URLs. For a clip with sound, keep it here and set "
                "`use_audio_in_video: true` under `mm_configs` rather than also listing it under `audios`."
            )
        },
    )
    mm_configs: dict[str, Any] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Decode knobs forwarded to every media fetcher (e.g. fps / max_frames / frames_fps / "
                "image_max_pixels / video_max_pixels / audio_sampling_rate / use_audio_in_video). Free-form, "
                "and named to match "
                "training's `data.mm_configs`: both bags reach the same fetchers, so a key means the same "
                "thing on either side and each fetcher ignores the ones it does not read. Set a group in "
                "the launcher YAML, override one key with `--infer.mm_configs.<key> <value>`. Not inherited "
                "from `data.mm_configs` — an inference run states its own decode budget."
            )
        },
    )
    output_dir: str = field(default="output", metadata={"help": "Root output directory."})
    seed: int = field(default=42, metadata={"help": "Random seed."})
    enable_full_determinism: bool = field(
        default=False,
        metadata={
            "help": (
                "Opt into bitwise-reproducible generation (NCCL_DETERMINISTIC, "
                "torch.use_deterministic_algorithms, cuDNN off). Off by default, "
                "same as training and as vLLM serving: the rank-0 token broadcast "
                "already keeps a multi-rank FSM from deadlocking on a last-bit "
                "MoE scatter_add race. Turn this on only when a seeded prompt "
                "must give the same answer twice; it is a large latency tax."
            )
        },
    )


@dataclass
class OmniDataArguments:
    """``data.*`` for OmniModel."""

    train_path: str = field(
        metadata={"help": "Local path/HDFS path of the training data. Use comma to separate multiple datasets."},
    )
    train_size: int = field(
        default=10_000_000,
        metadata={"help": "Number of tokens for training to compute training steps for dynamic batch dataloader."},
    )
    train_sample: int = field(
        default=10_000,
        metadata={
            "help": "Number of samples for training to compute training steps for non-dynamic batch dataloader."
        },
    )
    data_type: Literal["seedomni", "seedomni_cached"] = field(
        default="seedomni",
        metadata={"help": "Type of the training data; `seedomni_cached` reads an offline-cache dataset."},
    )
    datasets_type: str = field(
        default="mapping",
        metadata={"help": "Type of the datasets."},
    )
    multisource_datasets_type: str = field(
        default="interleave",
        metadata={"help": "Type of the datasets for multisource training."},
    )
    source_name: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Preprocessor for samples that carry no `source_name` of their own. If multisource, "
                "dataset names are loaded from the yaml config."
            )
        },
    )
    dyn_bsz_buffer_size: int = field(
        default=200,
        metadata={"help": "Buffer size for dynamic batch size."},
    )
    max_seq_len: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length in training."},
    )
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    mm_configs: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Config for multimodal input (forwarded to the seedomni data transform, which hands it to "
                "both the source preprocessor and every media fetcher). `infer.mm_configs` is the same bag "
                "for an inference run; the decode keys mean the same thing in both. A source that stores "
                "videos as pre-decoded frame lists must set `frames_fps` to the rate the frames were taken "
                "at — a list carries no timing, and is refused rather than given a default."
            )
        },
    )

    def __post_init__(self):
        if self.data_type not in {"seedomni", "seedomni_cached"}:
            raise ValueError(
                f"OmniTrainer only builds the seedomni transforms; got data.data_type={self.data_type!r}."
            )
        self.enable_multisource = self.train_path.endswith(".yaml")

        if self.enable_multisource:
            self.dataset_name = self.multisource_datasets_type
        else:
            self.dataset_name = self.datasets_type

        if self.dataloader.num_workers == 0:
            self.dataloader.prefetch_factor = None


@dataclass
class OmniTrainingArguments:
    """``train.*`` for OmniModel — parallelism and optimizer live on ``model``."""

    dyn_bsz: bool = field(
        default=True,
        metadata={"help": "Enable dynamic batch size for padding-free training."},
    )
    micro_batch_size: int = field(
        default=1,
        metadata={"help": "Micro batch size. The number of samples per iteration on each device."},
    )
    global_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Global batch size. If None, use `micro_batch_size` * `data_parallel_size`."},
    )
    loss_reduction: Literal["sample_mean", "token_mean"] = field(
        default="sample_mean",
        metadata={
            "help": (
                "How a gradient-accumulation window is averaged. 'sample_mean' divides each "
                "micro-batch by its own supervised-token count and then weights every micro-batch "
                "equally, so a short sample and a long one contribute the same gradient; "
                "'token_mean' divides once by the window's total supervised tokens, so every "
                "token contributes equally and a sample's weight follows its length. Use "
                "'token_mean' when sources differ wildly in length (a 86k-token trace next to a "
                "9k-token answer): under 'sample_mean' the short source gets "
                "len(long)/len(short) times the per-token gradient."
            )
        },
    )
    num_train_epochs: int = field(
        default=1,
        metadata={"help": "Epochs to train."},
    )
    bsz_warmup_ratio: float = field(
        default=0,
        metadata={"help": "Ratio of batch size warmup steps."},
    )
    bsz_warmup_init_mbtoken: int = field(
        default=200,
        metadata={"help": "Initial number of tokens in a batch in warmup phase."},
    )
    dyn_bsz_runtime: Literal["main", "worker"] = field(
        default="main",
        metadata={"help": "Which process dynamic batching runs in: main process or DataLoader worker."},
    )
    dyn_bsz_count_mode: Literal["total", "effective"] = field(
        default="total",
        metadata={
            "help": (
                "How dynamic batching counts tokens when packing a micro batch. "
                "'total' (default, legacy) sums attention_mask; 'effective' sums "
                "only loss-contributing tokens (labels != IGNORE_INDEX), which "
                "balances effective tokens across DP ranks at the cost of allowing "
                "controlled physical-token overflow."
            )
        },
    )
    dyn_bsz_physical_overflow_ratio: float = field(
        default=1.5,
        metadata={
            "help": (
                "Physical-token cap multiplier used when dyn_bsz_count_mode='effective'. "
                "The cap is ceil(micro_batch_size * max_seq_len * ratio), so values "
                "> 1.0 let effective-token batching differ from total-token batching "
                "while still bounding prompt-heavy micro batches."
            )
        },
    )
    enable_full_determinism: bool = field(
        default=False,
        metadata={"help": "Enable full determinism."},
    )
    enable_batch_invariant_mode: bool = field(
        default=False,
        metadata={"help": "Enable batch invariant mode."},
    )
    sync_each_train_step: bool = field(
        default=True,
        metadata={
            "help": (
                "Synchronize the accelerator before each training step's forward/backward work. "
                "Disable to allow asynchronous dataloader and H2D work to overlap with the next step."
            )
        },
    )
    empty_cache_steps: int = field(
        default=500,
        metadata={"help": "Number of steps between two empty cache operations."},
    )
    gc_steps: int = field(
        default=500,
        metadata={"help": "Number of steps between two gc.collect. GC is disabled if it is positive."},
    )
    eval_steps: int = field(
        default=0,
        metadata={"help": "Number of steps between two evaluations. 0 to disable."},
    )
    eval_epochs: int = field(
        default=1,
        metadata={"help": "Number of epochs between two evaluations. 0 to disable."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed."},
    )
    max_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Max training steps per epoch. (for debug)"},
    )
    moe_load_balance_monitor_interval: int = field(
        default=0,
        metadata={"help": "MoE expert load heatmap interval. Not supported by OmniTrainer; must be <= 0 (disabled)."},
    )
    training_task: OmniTrainingTask = field(
        default="online_training",
        metadata={
            "help": "Training task. online_training: encode raw data online. offline_embedding: run the "
            "training graph with every module frozen and write the cache. offline_training: train from the "
            "cache; every module that mixes in OfflineEncodingMixin is built on meta."
        },
    )
    hook_prefix: str = field(
        default="carrier",
        metadata={
            "help": (
                "Global training graph hook family & CPU preprocessor mode. "
                "'carrier' (default) runs over conversation_list carriers via "
                "`@pre_forward` / `@post_forward`; 'packed' runs over flat packed "
                "tensors via `@packed_pre_forward` / `@packed_post_forward`; any "
                "custom identifier dispatches `@pre_forward(..., prefix=<name>)`."
            )
        },
    )
    offline_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Output directory for training_task='offline_embedding'."},
    )
    graph_profile: OmniGraphProfileArguments = field(default_factory=OmniGraphProfileArguments)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    tensorboard: TensorBoardConfig = field(default_factory=TensorBoardConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    channel_loss: ChannelLossConfig = field(default_factory=ChannelLossConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def __post_init__(self):
        if self.training_task not in get_args(OmniTrainingTask):
            known = ", ".join(get_args(OmniTrainingTask))
            raise ValueError(f"Unknown train.training_task {self.training_task!r}; expected one of: {known}.")
        if not isinstance(self.hook_prefix, str) or not self.hook_prefix or not self.hook_prefix.isidentifier():
            raise ValueError(
                f"Invalid train.hook_prefix {self.hook_prefix!r}; expected a non-empty Python identifier."
            )
        if self.hook_prefix != "carrier" and self.training_task in ("offline_embedding", "offline_training"):
            raise ValueError(
                f"`train.hook_prefix={self.hook_prefix!r}` is incompatible with "
                f"`train.training_task={self.training_task!r}` (offline cache requires 'carrier')."
            )
        if self.training_task == "offline_embedding" and not self.offline_cache_dir:
            raise ValueError(
                "`train.offline_cache_dir` is required when `train.training_task` is 'offline_embedding'."
            )
        if self.training_task == "offline_embedding" and self.num_train_epochs != 1:
            raise ValueError(
                "`train.training_task='offline_embedding'` writes every sample it reads, so "
                f"`train.num_train_epochs` must be 1; got {self.num_train_epochs}."
            )

        if self.dyn_bsz_physical_overflow_ratio < 1.0:
            raise ValueError(
                f"dyn_bsz_physical_overflow_ratio must be >= 1.0, got {self.dyn_bsz_physical_overflow_ratio}."
            )
        if self.loss_reduction not in ("sample_mean", "token_mean"):
            raise ValueError(
                f"Unknown train.loss_reduction {self.loss_reduction!r}; expected 'sample_mean' or 'token_mean'."
            )

        self._train_steps = -1
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))
        self.global_rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self._resolve_checkpoint_paths()
        self._resolve_profile()

    def _derive_batch_config(self, accelerator: AcceleratorConfig) -> None:
        acc = accelerator

        if self.global_batch_size is None:
            self.global_batch_size = self.micro_batch_size * acc.dp_size
            self.gradient_accumulation_steps = 1
            logger.info_rank0("`global_batch_size` is None, disable gradient accumulation.")
        elif self.global_batch_size % (self.micro_batch_size * acc.dp_size) == 0:
            self.gradient_accumulation_steps = self.global_batch_size // (self.micro_batch_size * acc.dp_size)
            logger.info_rank0(f"Set gradient accumulation to {self.gradient_accumulation_steps}.")
        else:
            raise ValueError(f"`global_batch_size` should be a multiple of {self.micro_batch_size * acc.dp_size}.")

        if self.dyn_bsz:
            if self.dyn_bsz_runtime == "main":
                self.dataloader_batch_size = 1
            else:
                self.dataloader_batch_size = self.global_batch_size // acc.dp_size // self.micro_batch_size
        else:
            self.dataloader_batch_size = self.global_batch_size // acc.dp_size

    def _resolve_checkpoint_paths(self) -> None:
        ckpt = self.checkpoint

        if ckpt.load_path == "auto":
            from ..utils.checkpoint_utils import get_checkpoint_path

            ckpt.load_path = get_checkpoint_path(
                output_dir=ckpt.output_dir,
                is_local_rank0=self.local_rank == 0,
                ckpt_manager=ckpt.manager,
            )

        if ckpt.load_path:
            load_path = Path(os.path.normpath(os.path.abspath(ckpt.load_path)))
            output_dir = Path(os.path.normpath(os.path.abspath(ckpt.output_dir)))

            try:
                load_path.relative_to(output_dir)
            except ValueError:
                logger.warning("load_checkpoint_path should be under output_dir.")

        ckpt.save_path = os.path.join(ckpt.output_dir, "checkpoints")
        ckpt.model_assets_dir = os.path.join(ckpt.output_dir, "model_assets")

    def _resolve_profile(self) -> None:
        if self.profile.enable:
            if self.profile.rank0_only:
                self.profile.this_rank = self.global_rank == 0
            else:
                logger.warning_rank0(
                    "Profiling on ALL ranks is enabled. This would save a lot of files which takes time and space."
                )
                self.profile.this_rank = True
        else:
            self.profile.this_rank = False


def _validate_omni_accelerator(accelerator: AcceleratorConfig) -> None:
    """Checks an ``AcceleratorConfig`` cannot make for itself, for the Omni launcher.

    Mesh self-checks (``init_device`` vs ``fsdp_mode`` / ``ep_size``) run in
    ``AcceleratorConfig.__post_init__``; the ``extra_parallel_stream_load`` /
    ``broadcast_model_weights_from_rank0`` exclusion runs in
    ``ModelArguments.__post_init__``. Neither is repeated here.

    Called once for the top-level default (``model.accelerator``, at ``OmniArguments.__post_init__``
    time, before modules are resolved) and once per module (in :func:`build_omni_model_runtime_args`, after
    ``modules`` merges each module's own ``accelerator:`` YAML override) so a per-module override is
    validated too, not just the global default.

    ``torch_compile`` is no longer refused outright. ``accelerator.torch_compile.enable``
    is the switch, resolved per module so a per-module ``accelerator:`` overlay can
    turn it on or off for one module.

    What is still refused here is the combination the composed path cannot run:
    CUDA Graph replay needs one mark per micro-batch across the whole graph, and
    Ulysses slices activations the graph edges reorder.
    """
    if not accelerator.torch_compile.enable:
        return
    # Reuse the runtime predicate rather than restating the spellings: a second
    # copy is how ``max-autotune`` came to be missing from one of the two guards.
    from ..distributed.torch_compile import CompileConfig as _RuntimeCompileConfig

    as_compile_config = _RuntimeCompileConfig(
        enable=True,
        backend=accelerator.torch_compile.backend,
        mode=accelerator.torch_compile.mode,
    )
    if as_compile_config.uses_cuda_graphs():
        raise ValueError(
            "accelerator.torch_compile does not support CUDA Graph replay under SeedOmni; "
            "use backend='inductor' and mode=None."
        )
    if accelerator.ulysses_size > 1 or accelerator.cp_size > 1 or accelerator.enable_async:
        raise ValueError(
            "accelerator.torch_compile does not support sequence parallelism under SeedOmni; "
            "set accelerator.ulysses_size=1, accelerator.cp_size=1, and accelerator.enable_async=False."
        )


def _validate_training_task_data(train: OmniTrainingArguments, data: OmniDataArguments) -> None:
    """Only ``offline_training`` reads an offline cache; the other tasks read raw ``seedomni`` data."""
    if (train.training_task == "offline_training") != (data.data_type == "seedomni_cached"):
        expected = "seedomni_cached" if train.training_task == "offline_training" else "seedomni"
        raise ValueError(
            f"`train.training_task={train.training_task!r}` needs `data.data_type={expected!r}`; "
            f"got {data.data_type!r}."
        )


def _validate_composed_wrap(accelerator: AcceleratorConfig, modules: dict[str, OmniModuleRuntimeArguments]) -> None:
    """Reject settings that a top-level ``fsdp_scope='model'`` wrap cannot honour.

    The parent owns compilation, FSDP wrapping and low-precision AllGather transport.
    Children cannot compile inside that wrap, bypass it with eager or ExtraParallel-only
    execution, or override its low-precision AllGather transport policy.
    """
    fsdp_config = accelerator.fsdp_config
    if fsdp_config.fsdp_scope != "model":
        return
    compiled = sorted(name for name, module_args in modules.items() if module_args.accelerator.torch_compile.enable)
    if accelerator.torch_compile.enable or compiled:
        # Only name the switches that are actually on: listing ``model.accelerator``
        # when it is off reads as if the launcher enabled it.
        enabled = (["model.accelerator"] if accelerator.torch_compile.enable else []) + compiled
        raise ValueError(
            "accelerator.torch_compile.enable is not supported with fsdp_scope='model'. "
            f"It is enabled for: {', '.join(enabled)}. That scope wraps the composed OmniModel once, "
            "so every module shares one wrap: a module cannot compile inside a parent that decides its "
            "own wrap, and the parent cannot compile blocks that are the children. Run with "
            "fsdp_scope='module', or disable torch_compile for these modules."
        )
    if fsdp_config.fsdp_mode == "eager":
        return
    conflicting = [
        name
        for name, module in modules.items()
        if module.accelerator.fsdp_config.low_precision_all_gather != fsdp_config.low_precision_all_gather
    ]
    if conflicting:
        raise ValueError(
            f"fsdp_scope='model' uses one low_precision_all_gather setting. Set it on the top-level accelerator "
            f"or use fsdp_scope='module' for overrides on {sorted(conflicting)}."
        )
    if fsdp_config.fsdp_mode == "fsdp2" and fsdp_config.extra_parallel_only:
        raise ValueError(
            "fsdp_scope='model' wraps the composed OmniModel once, so top-level "
            "fsdp_config.extra_parallel_only cannot be enabled. Run with fsdp_scope='module'."
        )
    unwrapped = sorted(
        name for name, module_args in modules.items() if module_args.accelerator.fsdp_config.fsdp_mode == "eager"
    )
    if unwrapped:
        raise ValueError(
            "fsdp_scope='model' wraps the composed OmniModel once, so no module can be loaded "
            f"unwrapped; these use fsdp_mode='eager': {unwrapped}. Run with fsdp_scope='module', or "
            "give them fsdp2 / ddp."
        )
    no_wrap = sorted(
        name
        for name, module_args in modules.items()
        if module_args.accelerator.fsdp_config.fsdp_mode == "fsdp2"
        and module_args.accelerator.fsdp_config.extra_parallel_only
    )
    if no_wrap:
        raise ValueError(
            "fsdp_scope='model' wraps the composed OmniModel once, so no module can skip that wrap; "
            f"these set fsdp_config.extra_parallel_only: {no_wrap}. Run with fsdp_scope='module'."
        )


def _validate_omni_dp_size(
    top_accelerator: AcceleratorConfig,
    modules: dict[str, OmniModuleRuntimeArguments],
) -> None:
    """Verify every distributed module and ``model.accelerator`` resolve to the same ``dp_size``.

    Each module in a SeedOmni model may independently choose Ulysses SP (``ulysses_size``)
    or Context Parallelism (``cp_size``), provided every distributed module and the outer
    ``model.accelerator`` share the **same ``dp_size``** (and therefore the same
    ``sp_size = cp_size * ulysses_size = world_size // dp_size`` with ``pp_size = tp_size = 1``).
    Because ``ParallelState`` always orders its device mesh ``[pp, dp_replicate, dp_shard, cp, ulysses, tp]``,
    matching ``dp_size`` guarantees identical ``dp_rank``, ``dp_group``, ``sp_group`` (replication group),
    and ``fsdp_group`` across all modules and the outer trainer.
    """
    distributed_modules = {
        name: mod_args for name, mod_args in modules.items() if mod_args.accelerator.fsdp_config.fsdp_mode != "eager"
    }
    if not distributed_modules:
        return

    dp_sizes = {name: mod_args.accelerator.dp_size for name, mod_args in distributed_modules.items()}
    unique_dp_sizes = set(dp_sizes.values())
    if len(unique_dp_sizes) > 1:
        details = ", ".join(
            f"{name}: dp_size={mod_args.accelerator.dp_size} "
            f"(cp_size={mod_args.accelerator.cp_size}, ulysses_size={mod_args.accelerator.ulysses_size}, "
            f"world_size={mod_args.accelerator.world_size})"
            for name, mod_args in distributed_modules.items()
        )
        raise ValueError(
            "All distributed SeedOmni modules must resolve to the same `dp_size` "
            "(i.e. identical `cp_size * ulysses_size` for a given `world_size`), "
            f"but got mismatched module topologies: {details}."
        )

    common_dp_size = next(iter(unique_dp_sizes))
    if top_accelerator.dp_size != common_dp_size:
        details = ", ".join(
            f"{name}: dp_size={mod_args.accelerator.dp_size} "
            f"(cp_size={mod_args.accelerator.cp_size}, ulysses_size={mod_args.accelerator.ulysses_size})"
            for name, mod_args in distributed_modules.items()
        )
        raise ValueError(
            f"Top-level `model.accelerator` resolved to dp_size={top_accelerator.dp_size} "
            f"(cp_size={top_accelerator.cp_size}, ulysses_size={top_accelerator.ulysses_size}, "
            f"world_size={top_accelerator.world_size}), which does not match the modules' "
            f"dp_size={common_dp_size} ({details}). Ensure `model.accelerator` and all modules "
            "resolve to the same `dp_size`."
        )


@dataclass
class OmniArguments:
    """Root launcher config for SeedOmni."""

    model: OmniModelRuntimeArguments = field(default_factory=OmniModelRuntimeArguments)
    data: OmniDataArguments = field(default_factory=OmniDataArguments)
    train: OmniTrainingArguments = field(default_factory=OmniTrainingArguments)
    infer: OmniInferArguments = field(default_factory=OmniInferArguments)

    def __post_init__(self):
        self._train_steps = -1

        num_nodes = int(os.getenv("WORLD_SIZE", 1)) // int(os.getenv("LOCAL_WORLD_SIZE", 1))
        if num_nodes > 1:
            logger.warning_rank0(
                f"Detected {num_nodes} nodes. "
                "Make sure that `train.checkpoint.output_dir` is shared by all nodes. "
                "Otherwise, each node will save checkpoints to its local directory, which may cause inconsistencies or job failures."
            )

        assert self.train.moe_load_balance_monitor_interval <= 0, (
            "OmniTrainer does not support the MoE router monitor; set train.moe_load_balance_monitor_interval=0."
        )

        self.train._derive_batch_config(self.model.accelerator)

        _validate_omni_accelerator(self.model.accelerator)
        _validate_training_task_data(self.train, self.data)

    def _to_module_global_args(self) -> OmniModuleRuntimeArguments:
        """Project ``model`` defaults onto :class:`OmniModuleRuntimeArguments` for per-module merging."""
        return _to_module_global_args(self.model)

    def compute_train_steps(self, dataset_length: Optional[int] = None):
        if self.train.dyn_bsz:
            assert self.data.max_seq_len is not None and self.data.train_size is not None, (
                "data.max_seq_len and data.train_size are required."
            )
            train_size = int(self.data.train_size * (1 + self.train.bsz_warmup_ratio / 2))
            self._train_steps = math.ceil(train_size / (self.train.global_batch_size * self.data.max_seq_len))
        else:
            if (
                dataset_length is not None
                and self.train.training_task == "offline_embedding"
                and self.data.datasets_type == "mapping"
            ):
                # Encode-only: every row must reach the cache. The sampler pads each dp rank to
                # ceil(len / dp_size) rows, so round up and keep the last, shorter batch.
                if self.train.gradient_accumulation_steps != 1 or self.data.dataloader.drop_last:
                    raise ValueError(
                        "train.training_task='offline_embedding' on a mapping dataset encodes every row, so it "
                        "needs data.dataloader.drop_last=false and no gradient accumulation (leave "
                        "train.global_batch_size unset or equal to micro_batch_size * dp_size)."
                    )
                self._train_steps = math.ceil(dataset_length / self.train.dataloader_batch_size)
            elif dataset_length is not None:
                self._train_steps = math.floor(dataset_length / self.train.dataloader_batch_size)
            else:
                self._train_steps = math.ceil(self.data.train_sample / self.train.dataloader_batch_size)

    @property
    def train_steps(self) -> int:
        if self._train_steps == -1:
            raise ValueError("Please run `compute_train_steps` first!")

        if (
            self.train.training_task == "offline_embedding"
            and self.train.max_steps is not None
            and self._train_steps > self.train.max_steps
        ):
            raise ValueError(
                "`train.max_steps` would truncate the offline_embedding dataset: "
                f"the full run requires {self._train_steps} steps, but max_steps={self.train.max_steps}. "
                "Remove `train.max_steps` or set it to at least the full step count."
            )

        if self.train.max_steps is not None and self._train_steps >= self.train.max_steps:
            logger.warning_once(f"Set train_steps to {self.train.max_steps}. It should be for debug purpose only.")
            return self.train.max_steps

        return self._train_steps


__all__ = [
    "OmniArguments",
    "OmniDataArguments",
    "OmniGraphProfileArguments",
    "OmniInferArguments",
    "OmniModelRuntimeArguments",
    "OmniModuleRuntimeArguments",
    "OmniTrainingArguments",
    "build_omni_module_runtime_args",
    "build_omni_model_runtime_args",
]
