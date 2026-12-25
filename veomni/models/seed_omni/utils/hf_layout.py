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

"""Run a SeedOmni model straight off its upstream HuggingFace checkpoint.

A family registers an :class:`OmniHFLayout` under its upstream ``model_type``
(``OMNI_HF_LAYOUT_REGISTRY["qwen3"]``). The layout says how the monolithic
checkpoint splits into modules: each module's config built from the HF
config, its assets (tokenizer / processor), and a reversible key-prefix map
from HF weight names to the module's own.

Pointing ``model.model_path`` (or :meth:`OmniModel.from_pretrained`) at such a
checkpoint then works without an offline convert:

* :func:`resolve_omni_checkpoint_root` writes a **weight-free view** of the split
  checkpoint into a per-process temp directory — module configs, assets, root
  ``config.json``, graph sidecars, and an :data:`HF_SOURCE_FILE` naming the
  source. Everything that reads a split checkpoint's configs or assets reads
  the view unchanged.
* Weights are read from the source by :class:`HFSourceKeyConverter`, which
  renames each HF key onto the module that owns it (and lets keys of sibling
  modules pass unread), then hands the result to the module's own converter.
* :func:`save_hf_source_checkpoint` reverses the rename and writes one
  checkpoint in the source's own layout: same keys, dtypes and shards, plus the
  source's non-weight files.
"""

from __future__ import annotations

import atexit
import functools
import gc
import json
import os
import shutil
import tempfile
import time
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from ....utils import helper
from ....utils.registry import Registry
from ...checkpoint.convert import (
    ConvertedCheckpointTensor,
    checkpoint_converter_fused_expert_target,
    checkpoint_converter_is_dim0_zero_pad,
    checkpoint_converter_record_skip_without_loading,
    checkpoint_converter_should_skip_without_loading,
    maybe_convert_checkpoint_tensor,
    shard_index_from_filename,
)
from .convert_registry import GraphFiles, load_family_graphs


if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from ...checkpoint.convert import CheckpointTensorConverter
    from ..modules.module_configuration_base import OmniModuleConfig


logger = helper.create_logger(__name__)

OMNI_HF_LAYOUT_REGISTRY = Registry("OmniHFLayout")
OMNI_HF_LAYOUT_DETECTORS = Registry("OmniHFLayoutDetector")

HF_SOURCE_FILE = "hf_source.json"
"""Sidecar in a weight-free view root naming the HF checkpoint its weights come from."""

_SAFE_WEIGHTS_NAME = "model.safetensors"
# Per-rank files ``HuggingFaceStorageWriter`` stages before consolidating into the save root.
_DCP_STAGING_DIRNAME = "sharded"
_SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
_PICKLE_WEIGHTS_NAME = "pytorch_model.bin"
_PICKLE_WEIGHTS_INDEX_NAME = "pytorch_model.bin.index.json"
_WEIGHT_FILE_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".h5",
    ".msgpack",
    ".onnx",
    ".gguf",
    ".npz",
)
_WEIGHT_INDEX_SUFFIXES = (".safetensors.index.json", ".bin.index.json", ".h5.index.json", ".msgpack.index.json")


def _accepts_source_path(build_config: Callable[..., Any]) -> bool:
    """Whether a family's ``build_config`` takes the checkpoint directory.

    A family declares ``build_config(hf_config, source_path)`` when its module
    configs depend on what the checkpoint stores — Janus resolves its tie flags
    against the weight files. Everything else keeps the one-argument form.
    """
    try:
        params = list(signature(build_config).parameters.values())
    except (TypeError, ValueError):  # builtins / C callables: assume the plain form
        return False
    positional = [p for p in params if p.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2 or any(p.kind is Parameter.VAR_POSITIONAL for p in params)


def read_source_weight_files(source_path: str) -> dict[str, str]:
    """``{weight key: shard filename}`` of an HF checkpoint, either serialization.

    Covers ``model.safetensors[.index.json]`` and the legacy
    ``pytorch_model.bin[.index.json]``, because both are things
    ``from_pretrained`` accepts — a family layout resolving a decision against
    the stored tensors (Janus' tie flags) must not silently fall back to the
    config just because the checkpoint uses the other format.

    Raises ``FileNotFoundError`` when the directory holds no recognised weights.
    """
    # Match the actual weight loader: a single file takes precedence over an
    # index in the same format. Otherwise a stale index can change tie decisions.
    single = os.path.join(source_path, _SAFE_WEIGHTS_NAME)
    if os.path.isfile(single):
        from safetensors import safe_open

        with safe_open(single, framework="pt", device="cpu") as f:
            return dict.fromkeys(f.keys(), _SAFE_WEIGHTS_NAME)

    index_path = os.path.join(source_path, _SAFE_WEIGHTS_INDEX_NAME)
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            return dict(json.load(f)["weight_map"])

    pickle_single = os.path.join(source_path, _PICKLE_WEIGHTS_NAME)
    if os.path.isfile(pickle_single):
        return dict.fromkeys(_pickle_state_dict_keys(pickle_single), _PICKLE_WEIGHTS_NAME)

    pickle_index = os.path.join(source_path, _PICKLE_WEIGHTS_INDEX_NAME)
    if os.path.isfile(pickle_index):
        with open(pickle_index, encoding="utf-8") as f:
            return dict(json.load(f)["weight_map"])

    raise FileNotFoundError(
        f"{source_path} has none of {_SAFE_WEIGHTS_INDEX_NAME} / {_SAFE_WEIGHTS_NAME} / "
        f"{_PICKLE_WEIGHTS_INDEX_NAME} / {_PICKLE_WEIGHTS_NAME}."
    )


def _pickle_state_dict_keys(path: str) -> list[str]:
    """Top-level keys of a ``pytorch_model.bin`` state dict, without materialising it.

    ``torch.load`` is the only reader that matches what the loader itself will
    do, and the weights are read once here rather than twice: a 1.3B checkpoint
    is a couple of GiB, so mapping it and dropping it is cheaper than keeping a
    second copy alive next to the load.
    """
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    try:
        return list(state.keys())
    finally:
        del state
        gc.collect()


def read_source_tensors(
    source_path: str, weight_files: Mapping[str, str], keys: tuple[str, ...] | list[str]
) -> dict[str, torch.Tensor]:
    """Read ``keys`` out of an HF checkpoint, safetensors or pickle.

    ``weight_files`` is :func:`read_source_weight_files`' mapping, so the shard
    each key lives in is already known and each file is opened once per format.
    The pickle path loads whole shards (there is no random access), then keeps
    only the requested keys.
    """
    wanted = set(keys)
    tensors: dict[str, torch.Tensor] = {}

    safe_files = {name for key, name in weight_files.items() if key in wanted and name.endswith(".safetensors")}
    if safe_files:
        from safetensors import safe_open

        for filename in sorted(safe_files):
            with safe_open(os.path.join(source_path, filename), framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key in wanted:
                        tensors[key] = f.get_tensor(key)

    pickle_files = {name for key, name in weight_files.items() if key in wanted and name.endswith(".bin")}
    for filename in sorted(pickle_files):
        state = torch.load(os.path.join(source_path, filename), map_location="cpu", weights_only=True, mmap=True)
        try:
            for key in state.keys() & wanted:
                tensors[key] = state[key]
        finally:
            del state
            gc.collect()

    missing = wanted - tensors.keys()
    if missing:
        raise ValueError(f"{source_path} does not store {sorted(missing)}.")
    return tensors


@dataclass(frozen=True)
class OmniHFModuleLayout:
    """How one module is cut out of the upstream checkpoint.

    ``key_prefixes`` maps HF weight-name prefixes onto this module's own, e.g.
    ``(("model.embed_tokens.", "embed_tokens."),)``. A source key belongs to
    the module whose source prefix is the **longest** match across the whole
    layout, so a backbone can claim ``"model."`` while a sibling claims
    ``"model.embed_tokens."``.

    ``build_config`` turns the upstream HF config into this module's
    :class:`OmniModuleConfig`. It receives the checkpoint directory as a second
    argument when it declares one, so a family whose config depends on what the
    checkpoint actually stores (Janus' tie flags, which upstream resolves
    against the weight files) can say so. ``build_assets`` (optional) loads the
    module's HF assets from the checkpoint directory, keyed like
    :func:`~veomni.models.seed_omni.utils.convert_registry.attach_module_assets`
    (``tokenizer`` / ``processor`` / ``image_processor`` / ``video_processor``).

    ``generated_tensors`` (optional) computes module tensors the checkpoint
    does not store, from the checkpoint directory and the module config -- a
    lookup table derived from the tokenizer, say. They load after the stored
    weights, keyed by module name, and are not exported.

    ``export_state`` (optional) turns the module's state dict, after its
    weight conversions are reverted, into the form the checkpoint stores:
    module keys that :meth:`OmniHFLayout.source_key` maps back, holding tensors
    in the source's dtypes (requantized weights and their scales, per-expert
    tensors split out of a fused one). Every rank calls it with the same
    state; a tensor it returns as a plain tensor is written by the rank that
    returns it, so a key must come from one rank only unless all ranks return
    the same value.

    ``export_weights`` (optional) streams ``(module_key, tensor)`` pairs
    directly from a live FSDP2/EP module without materializing the full state
    dict at once — used by online RL weight-refit loops alongside
    :meth:`OmniHFLayout.source_key`.
    """

    key_prefixes: tuple[tuple[str, str], ...]
    build_config: Callable[..., OmniModuleConfig]
    build_assets: Callable[[str], dict[str, Any]] | None = None
    generated_tensors: Callable[[str, OmniModuleConfig], dict[str, torch.Tensor]] | None = None
    export_state: Callable[[torch.nn.Module, dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None
    export_weights: Callable[[torch.nn.Module], Iterable[tuple[str, torch.Tensor]]] | None = None

    def config_for(self, hf_config: PretrainedConfig, source_path: str | None = None) -> OmniModuleConfig:
        """Call ``build_config`` with ``source_path`` only when it asks for it.

        Most families map the upstream config field by field and never look at
        the checkpoint; those keep the one-argument signature.
        """
        if _accepts_source_path(self.build_config):
            return self.build_config(hf_config, source_path)
        return self.build_config(hf_config)


@dataclass(frozen=True)
class OmniHFLayout:
    """A family's split of its upstream HF checkpoint into SeedOmni modules.

    ``graph_dir`` / ``training_graphs`` / ``generation_graphs`` name the
    family's default graph YAML (see :func:`load_family_graphs`); a launcher
    graph overrides them. ``infer_type`` selects the default generation scenario.

    ``tied_source_keys`` maps a source key to the source key it duplicates
    when the model ties them (a checkpoint may store ``lm_head.weight`` beside
    ``model.embed_tokens.weight`` although the config ties the two). When no
    live module produces the duplicate, the export writes the original's
    current value under it instead of the stale source copy.
    """

    modules: Mapping[str, OmniHFModuleLayout]
    tied_source_keys: Mapping[str, str] = field(default_factory=dict)
    graph_dir: str | None = None
    training_graphs: GraphFiles | None = None
    generation_graphs: GraphFiles | None = None
    infer_type: str | None = None
    generation_kwargs: Mapping[str, Any] | None = None
    load_hf_config: Callable[[str], PretrainedConfig] | None = field(default=None, compare=False)

    @cached_property
    def _rules(self) -> list[tuple[str, str, str]]:
        """``(source_prefix, module, module_prefix)``, longest source prefix first."""
        rules = [
            (source, name, target) for name, module in self.modules.items() for source, target in module.key_prefixes
        ]
        counts: dict[str, int] = {}
        for source, _, _ in rules:
            counts[source] = counts.get(source, 0) + 1
        duplicated = sorted(source for source, count in counts.items() if count > 1)
        if duplicated:
            raise ValueError(f"OmniHFLayout claims source prefixes {duplicated} for more than one module.")
        return sorted(rules, key=lambda rule: len(rule[0]), reverse=True)

    @cached_property
    def _source_index(self) -> tuple[tuple[int, dict[str, tuple[str, str]]], ...]:
        """``((length, {source_prefix: (module, module_prefix)}), ...)``, longest first.

        A layout may list thousands of full-key renames; looking a key's prefix
        up per distinct prefix length keeps :meth:`route` independent of that.
        """
        by_length: dict[int, dict[str, tuple[str, str]]] = {}
        for source, name, target in self._rules:
            by_length.setdefault(len(source), {})[source] = (name, target)
        return tuple(sorted(by_length.items(), reverse=True))

    @cached_property
    def _target_index(self) -> dict[str, tuple[tuple[int, dict[str, tuple[str, ...]]], ...]]:
        """Per module, ``((length, {module_prefix: (source_prefix, ...)}), ...)``, longest first.

        A module may list more than one source spelling for the same target — the
        qwen3-omni family does, because 5.23.0 inserted the ``*ThinkerModel`` hop
        and a checkpoint may carry either spelling. Every spelling is kept here in
        the order the module declared them, and :meth:`source_key` picks whichever
        one the source actually contains. Keeping only the first would make the
        reverse direction always emit the newest spelling, which a released
        checkpoint does not have.
        """
        collected: dict[str, dict[int, dict[str, list[str]]]] = {}
        for source, name, target in self._rules:
            bucket = collected.setdefault(name, {}).setdefault(len(target), {}).setdefault(target, [])
            if source not in bucket:
                bucket.append(source)
        return {
            name: tuple(
                sorted(
                    (
                        (length, {target: tuple(sources) for target, sources in rules.items()})
                        for length, rules in by_length.items()
                    ),
                    key=lambda item: item[0],
                    reverse=True,
                )
            )
            for name, by_length in collected.items()
        }

    def route(self, source_key: str) -> tuple[str, str] | None:
        """``(module, module_key)`` owning ``source_key``, or ``None`` when no module claims it."""
        for length, rules in self._source_index:
            rule = rules.get(source_key[:length])
            if rule is not None:
                name, target = rule
                return name, target + source_key[length:]
        return None

    def source_key(self, module: str, module_key: str, available: Collection[str] | None = None) -> str | None:
        """The HF key ``module_key`` of ``module`` was read from, or ``None`` when it maps to none.

        The reverse of :meth:`route`: the result must route back to the same
        module and key, which rejects a module key that only looks like it
        belongs to a prefix another module claims more specifically.

        ``available`` is the source checkpoint's key set (or any container `in`
        works on). A module may accept several source spellings for one target —
        the qwen3-omni family lists both the pre- and post-5.23 form — so the
        caller passes the keys the checkpoint actually has and the matching
        spelling is chosen. Without it the first spelling the module declared is
        used, which is only unambiguous when a module lists one.
        """
        for length, rules in self._target_index.get(module, ()):
            sources = rules.get(module_key[:length])
            if sources is None:
                continue
            for source in sources:
                if available is not None and source + module_key[length:] not in available:
                    continue
                key = source + module_key[length:]
                if self.route(key) == (module, module_key):
                    return key
        return None

    def read_hf_config(self, source_path: str) -> PretrainedConfig:
        if self.load_hf_config is not None:
            return self.load_hf_config(source_path)
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(source_path)

    def build_module_configs(self, source_path: str) -> dict[str, OmniModuleConfig]:
        hf_config = self.read_hf_config(source_path)
        return {name: module.config_for(hf_config, source_path) for name, module in self.modules.items()}

    def build_module_assets(self, source_path: str) -> dict[str, dict[str, Any]]:
        return {
            name: module.build_assets(source_path) if module.build_assets is not None else {}
            for name, module in self.modules.items()
        }

    def load_graphs(
        self,
        *,
        training_graph: str | None = None,
        generation_graph: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The family's default graphs, or ``({}, {})`` when none are declared or found.

        Run outside a VeOmni checkout, the default YAML is not on disk; the view
        then carries no graphs and the launcher has to supply them.
        """
        if self.graph_dir is None and training_graph is None and generation_graph is None:
            return {}, {}
        try:
            return load_family_graphs(
                self.graph_dir or "",
                training=self.training_graphs or {},
                generation=self.generation_graphs or {},
                training_graph=training_graph,
                generation_graph=generation_graph,
            )
        except FileNotFoundError as e:
            logger.warning_rank0(f"OmniHFLayout: no default graphs ({e}); the launcher must supply them.")
            return {}, {}

    def source_weight_files(self, source_path: str) -> dict[str, str]:
        """``{weight key: shard filename}`` of the source checkpoint."""
        return read_source_weight_files(source_path)

    def validate_module_state(self, source_path: str, name: str, model: torch.nn.Module) -> None:
        """Validate a module against source weights before parallel wrapping.

        The default is a no-op. A family layout may override this for source
        formats whose key/shape contract cannot be expressed by prefixes alone.
        Called after module construction and before source weights are loaded.
        """

    def resolve_source_path(self, source_path: str) -> str:
        """Return the canonical source root used for configs, assets, and exports."""
        return source_path

    def resolve_weights_path(self, source_path: str) -> str:
        """Directory :func:`load_model_weights` reads safetensors from for ``source_path``."""
        return source_path

    def extract_module_save_state(
        self,
        module_name: str,
        model: torch.nn.Module,
        parallel_state: Any = None,
    ) -> Mapping[str, torch.Tensor]:
        """``{module_key: tensor}`` to export for live ``model`` of ``module_name``."""
        from ....checkpoint.dcp_checkpointer import ModelState, _export_extra_parallel_layout_key

        del module_name
        state = {}
        for key, tensor in ModelState(model, parallel_state=parallel_state).state_dict().items():
            key = _export_extra_parallel_layout_key(key)
            if key is not None:
                if key in state:
                    raise RuntimeError(f"Duplicate exported ExtraParallel tensor key: {key}")
                state[key] = tensor
        return state

    def build_fqn_to_index_mapping(self, weight_files: Mapping[str, str]) -> dict[str, int]:
        """Map each source key in ``weight_files`` to its 1-based ``HuggingFaceStorageWriter`` shard index."""
        single_file = set(weight_files.values()) == {_SAFE_WEIGHTS_NAME}
        return {
            key: 1 if single_file else shard_index_from_filename(filename) for key, filename in weight_files.items()
        }

    def finalize_exported_shards(
        self,
        source_path: str,
        save_path: str,
        weight_files: Mapping[str, str],
    ) -> None:
        """Finalize consolidated safetensors shard filenames in ``save_path`` on rank 0."""
        del source_path
        if set(weight_files.values()) != {_SAFE_WEIGHTS_NAME}:
            return
        _restore_single_file_name(save_path)

    def convert_to_split(
        self,
        source_path: str,
        output_dir: str,
        *,
        training_graph: str | None = None,
        generation_graph: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """Optional streaming offline splitter returning :func:`_save_converted_omni` kwargs.

        Return ``None`` (the default) to let :func:`convert_with_hf_layout` load
        each module on CPU and save it. Families whose checkpoints are too large
        to materialize in host RAM override this to stream tensors straight into
        module subfolders and return ``{"module_names": [...], ...}``.
        """
        del source_path, output_dir, training_graph, generation_graph, kwargs
        return None


@dataclass(frozen=True)
class HFSource:
    """The upstream HF checkpoint a weight-free view reads its weights from."""

    path: str
    model_type: str

    @classmethod
    def from_path(cls, path: str, model_type: str) -> HFSource:
        layout = get_hf_layout(model_type, os.path.realpath(path))
        return cls(path=os.path.realpath(layout.resolve_source_path(path)), model_type=model_type)

    @property
    def layout(self) -> OmniHFLayout:
        return get_hf_layout(self.model_type, self.path)

    @property
    def weights_path(self) -> str:
        return self.layout.resolve_weights_path(self.path)


@functools.lru_cache(maxsize=None)
def get_hf_layout(model_type: str, source_path: str | None = None) -> OmniHFLayout:
    """The layout registered for ``model_type``, built for the checkpoint at ``source_path``.

    A registered factory takes the checkpoint directory (``None`` when there is
    none to read), so a layout whose key map depends on the checkpoint -- a
    per-layer rename needs the layer count -- can read its config. A layout
    built for one path is reused for it.
    """
    import inspect

    import veomni.models.seed_omni.modules  # noqa: F401  (registers every family's layout)

    factory = OMNI_HF_LAYOUT_REGISTRY[model_type]
    if inspect.signature(factory).parameters:
        return factory(source_path)
    return factory()


def has_hf_layout(model_type: str | None) -> bool:
    import veomni.models.seed_omni.modules  # noqa: F401

    return model_type is not None and model_type in OMNI_HF_LAYOUT_REGISTRY.valid_keys()


def read_hf_source(checkpoint_root: str | os.PathLike | None) -> HFSource | None:
    """The :class:`HFSource` a view root records, or ``None`` for a regular split checkpoint."""
    if not checkpoint_root:
        return None
    path = os.path.join(str(checkpoint_root), HF_SOURCE_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return HFSource(path=payload["path"], model_type=payload["model_type"])


def _read_root_model_type(path: str) -> str | None:
    config_path = os.path.join(path, "config.json")
    model_type = None
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as f:
            model_type = json.load(f).get("model_type")
    if model_type in (None, "qwen3_vl_text"):
        # Families with multi-directory releases register a detector next to
        # their layout. The generic layer must not import one concrete family.
        import veomni.models.seed_omni.modules  # noqa: F401

        for name in OMNI_HF_LAYOUT_DETECTORS.valid_keys():
            detected = OMNI_HF_LAYOUT_DETECTORS[name](path)
            if detected is not None:
                return detected
    return model_type


_VIEW_CACHE: dict[str, str] = {}


def resolve_omni_checkpoint_root(path: str | os.PathLike | None) -> str | os.PathLike | None:
    """Return ``path`` itself for a split checkpoint, or a weight-free view of an HF one.

    Detection is by the root ``config.json``'s ``model_type`` (or a recognized
    component tree): ``omni`` and unrecognized config-less paths pass through;
    a type with a registered :class:`OmniHFLayout` gets a view; any other type is an error,
    since reading it as an omni root would only fail later and more obscurely.
    The view is built once per process and source.
    """
    if not path:
        return path
    if os.path.isfile(os.path.join(path, HF_SOURCE_FILE)):
        return path
    model_type = _read_root_model_type(str(path))
    if model_type is None or model_type == "omni":
        return path
    if not has_hf_layout(model_type):
        raise ValueError(
            f"{path} is a HuggingFace `{model_type}` checkpoint, and no SeedOmni HF layout is registered "
            f"for `{model_type}`. Convert it with scripts/seed_omni/convert_model.py, or register an "
            "OmniHFLayout for the family."
        )
    source = HFSource.from_path(str(path), model_type)
    view = _VIEW_CACHE.get(source.path)
    if view is None or not os.path.isfile(os.path.join(view, HF_SOURCE_FILE)):
        view = _write_hf_view(source)
        _VIEW_CACHE[source.path] = view
    return view


def _write_hf_view(source: HFSource) -> str:
    """Write the weight-free split view of ``source`` into a fresh temp directory."""
    from ..configuration_omni import OmniConfig

    layout = source.layout
    view = tempfile.mkdtemp(prefix=f"veomni_omni_{source.model_type}_")
    atexit.register(shutil.rmtree, view, True)

    module_configs = layout.build_module_configs(source.path)
    training_graphs, generation_graphs = layout.load_graphs()
    config = OmniConfig(
        _module_entries={name: {"model_path": name} for name in module_configs},
        training_graphs=training_graphs,
        generation_graphs=generation_graphs,
        infer_type=layout.infer_type,
        generation_kwargs=dict(layout.generation_kwargs) if layout.generation_kwargs is not None else None,
    )
    config._module_configs = dict(module_configs)
    config.save_pretrained(view)
    for name, assets in layout.build_module_assets(source.path).items():
        for asset in assets.values():
            if asset is not None and hasattr(asset, "save_pretrained"):
                asset.save_pretrained(os.path.join(view, name))
    with open(os.path.join(view, HF_SOURCE_FILE), "w", encoding="utf-8") as f:
        json.dump({"path": source.path, "model_type": source.model_type}, f, indent=2)
        f.write("\n")
    logger.info_rank0(f"OmniHFLayout: `{source.model_type}` checkpoint {source.path} → weight-free view {view}.")
    return view


class HFSourceKeyConverter:
    """Read one module's weights straight from the upstream HF checkpoint.

    Claims every source key: a key the layout routes to this module is renamed
    and handed to the module's own converter (``inner``); any other key belongs
    to a sibling module (or to none) and is skipped without being read. So is a
    ``tied_source_keys`` duplicate whose target the module does not have (it
    ties that weight instead of storing it). ``generated`` yields the module's
    :attr:`OmniHFModuleLayout.generated_tensors`, emitted at :meth:`finalize`.

    A loader that must see module keys before converting -- the per-rank
    streaming loader decides what to slice by the destination parameter --
    renames with :meth:`module_key` itself and converts with ``inner``,
    emitting this converter's :meth:`finalize`.
    """

    def __init__(
        self,
        layout: OmniHFLayout,
        module_name: str,
        inner: CheckpointTensorConverter | None = None,
        absent_tied_keys: frozenset[str] = frozenset(),
        generated: Callable[[], dict[str, torch.Tensor]] | None = None,
    ) -> None:
        self.layout = layout
        self.module_name = module_name
        self.inner = inner
        self.absent_tied_keys = absent_tied_keys
        self.generated = generated
        self.skipped = 0

    def module_key(self, name: str) -> str | None:
        """The module key source key ``name`` loads into, or ``None`` when this module does not read it."""
        if name in self.absent_tied_keys:
            return None
        routed = self.layout.route(name)
        if routed is None or routed[0] != self.module_name:
            return None
        return routed[1]

    def can_handle(self, name: str) -> bool:
        return True

    def should_skip_without_loading(self, name: str) -> bool:
        target = self.module_key(name)
        return target is None or checkpoint_converter_should_skip_without_loading(self.inner, target)

    def record_skip_without_loading(self, name: str) -> None:
        target = self.module_key(name)
        if target is None:
            self.skipped += 1
        else:
            checkpoint_converter_record_skip_without_loading(self.inner, target)

    def convert(self, name: str, tensor: torch.Tensor) -> ConvertedCheckpointTensor | None:
        target = self.module_key(name)
        if target is None:
            self.skipped += 1
            return None
        return maybe_convert_checkpoint_tensor(target, tensor, self.inner)

    def generated_tensors(self) -> list[ConvertedCheckpointTensor]:
        """The module tensors the checkpoint does not store, under module keys."""
        if self.generated is None:
            return []
        return [ConvertedCheckpointTensor(name, tensor) for name, tensor in self.generated().items()]

    def finalize(self) -> list[ConvertedCheckpointTensor]:
        results = list(self.inner.finalize()) if self.inner is not None else []
        return results + self.generated_tensors()

    def is_dim0_zero_pad(self, name: str) -> bool:
        target = self.module_key(name)
        return target is not None and checkpoint_converter_is_dim0_zero_pad(self.inner, target)

    def fused_expert_target(self, name: str) -> tuple[str, int] | None:
        target = self.module_key(name)
        return None if target is None else checkpoint_converter_fused_expert_target(self.inner, target)

    def for_expert_range(self, start: int, num_local: int) -> HFSourceKeyConverter:
        """A range-restricted copy. It emits no generated tensors: those are whole and come from the full converter."""
        return HFSourceKeyConverter(
            self.layout,
            self.module_name,
            self.inner.for_expert_range(start, num_local),
            self.absent_tied_keys,
        )


def attach_hf_source_converter(model: torch.nn.Module, source: HFSource, module_name: str) -> None:
    """Make the VeOmni weight loaders read ``model`` (module ``module_name``) from ``source``.

    Covers ``load_model_weights``, ``rank0_load_and_broadcast_weights`` and
    ``load_model_weights_ep_sharded``, which renames with
    :meth:`HFSourceKeyConverter.module_key` itself.

    Installed on the instance, ahead of the class's own converter factory,
    which then sees the module's key names exactly as it would reading a split
    checkpoint.
    """
    layout = source.layout
    if module_name not in layout.modules:
        raise KeyError(
            f"Module {module_name!r} is not part of the `{source.model_type}` HF layout "
            f"(modules: {sorted(layout.modules)}). Under an HF model_path every module must come from the layout."
        )
    layout.validate_module_state(source.path, module_name, model)
    inner_factory = getattr(type(model), "_create_checkpoint_tensor_converter", None)
    # Read off the bare module now: the factory may later be handed a LoRA
    # wrapper, whose names carry a ``base_model.model.`` prefix.
    module_keys = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    module_keys.update(name for name, _ in model.named_buffers(remove_duplicate=False))
    absent_tied = frozenset(
        key
        for key in layout.tied_source_keys
        if (routed := layout.route(key)) is not None and routed[0] == module_name and routed[1] not in module_keys
    )

    module_layout = layout.modules[module_name]
    module_config = model.config

    def generated() -> dict[str, torch.Tensor]:
        return module_layout.generated_tensors(source.path, module_config)

    def factory(live_model: torch.nn.Module) -> HFSourceKeyConverter:
        inner = inner_factory(live_model) if inner_factory is not None else None
        return HFSourceKeyConverter(
            layout,
            module_name,
            inner,
            absent_tied,
            generated if module_layout.generated_tensors is not None else None,
        )

    model._create_checkpoint_tensor_converter = factory


_AUTO_DEVICE_MAPS = ("auto", "balanced", "balanced_low_0", "sequential")


def _device_str(device: str | int | torch.device) -> str:
    if isinstance(device, int):
        from ....utils.device import get_device_type

        return f"{get_device_type()}:{device}"
    return str(device)


def resolve_hf_source_device_map(
    model: torch.nn.Module,
    device_map: str | int | torch.device | Mapping[str, Any] | None,
    max_memory: dict[int | str, int | str] | None = None,
) -> dict[str, str | int | torch.device]:
    """``from_pretrained``'s ``device_map`` semantics for a meta-built ``model``.

    ``None`` is CPU, a device is ``{"": device}``, a mapping passes through, and
    ``"auto"`` / ``"balanced"`` / ``"balanced_low_0"`` / ``"sequential"`` are
    planned with accelerate over ``model._no_split_modules``, as HF does.
    """
    if device_map is None:
        return {"": "cpu"}
    if isinstance(device_map, Mapping):
        return dict(device_map)
    if not isinstance(device_map, str) or device_map not in _AUTO_DEVICE_MAPS:
        return {"": device_map}

    from accelerate import infer_auto_device_map
    from accelerate.utils import get_balanced_memory, get_max_memory

    no_split = list(getattr(model, "_no_split_modules", None) or [])
    if device_map == "sequential":
        budget = get_max_memory(max_memory)
    else:
        budget = get_balanced_memory(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split,
            low_zero=device_map == "balanced_low_0",
        )
    return infer_auto_device_map(model, max_memory=budget, no_split_module_classes=no_split)


def load_module_from_hf_source(
    module_cls: type,
    config: OmniModuleConfig,
    source: HFSource,
    module_name: str,
    *,
    device_map: str | int | torch.device | Mapping[str, Any] | None,
    max_memory: dict[int | str, int | str] | None = None,
    torch_dtype: torch.dtype | None = None,
    attn_implementation: str | None = None,
) -> torch.nn.Module:
    """Build module ``module_name`` from ``config`` and load its weights from ``source`` per ``device_map``.

    The unwrapped counterpart of ``from_pretrained`` for a module whose weights
    live in an upstream HF checkpoint (eager inference, bare
    :meth:`OmniModel.from_pretrained`). ``device_map`` / ``max_memory`` follow
    :func:`resolve_hf_source_device_map`. A map that spans several devices loads
    on CPU first and is then dispatched by accelerate, so host memory must hold
    the module once. Assets are not bound here.
    """
    from ...checkpoint.weights import init_empty_weights, load_model_weights

    init_kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        init_kwargs["torch_dtype"] = torch_dtype
    if attn_implementation is not None:
        init_kwargs["attn_implementation"] = attn_implementation
    with init_empty_weights():
        model = module_cls._from_config(config, **init_kwargs)
    attach_hf_source_converter(model, source, module_name)

    device_map = resolve_hf_source_device_map(model, device_map, max_memory)
    devices = {_device_str(device) for device in device_map.values()}
    if "disk" in devices:
        raise ValueError(
            f"Loading '{module_name}' from a HuggingFace checkpoint cannot offload to disk: {device_map}."
        )
    if len(devices) == 1:
        load_model_weights(model, source.weights_path, init_device=devices.pop())
        return model

    from accelerate import dispatch_model

    load_model_weights(model, source.weights_path, init_device="cpu")
    dispatch_model(
        model,
        device_map=device_map,
        skip_keys=getattr(model, "_skip_keys_device_placement", None),
    )
    return model


def _resolve_local_model_path(model_path: str) -> str:
    """Return ``model_path`` when it is a local directory, else fetch a Hub snapshot."""
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download

    return snapshot_download(model_path)


def convert_with_hf_layout(
    model_path: str,
    *,
    output_dir: str | None = None,
    training_graph: str | None = None,
    generation_graph: str | None = None,
    attn_implementation: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Offline split through the family's :class:`OmniHFLayout` — the same key map the runtime load uses.

    Returns the kwargs :func:`~veomni.models.seed_omni.utils.convert_registry.convert_checkpoint`
    writes out. Accepts either a local directory or a Hugging Face Hub repo ID
    (resolved to a local snapshot before layout lookup). When ``output_dir`` is
    supplied and the layout overrides :meth:`OmniHFLayout.convert_to_split`,
    that streaming path handles the module subfolders directly. Otherwise
    modules load on CPU in the checkpoint's own ``dtype``.
    ``attn_implementation`` is forwarded to every module build, so an explicit
    selection is recorded in the exported config; unset keeps the config
    default, and a backend this host cannot run fails at build time.
    """
    from ..modules import OMNI_MODEL_REGISTRY
    from .convert_registry import attach_module_assets

    local_path = _resolve_local_model_path(model_path)
    model_type = _read_root_model_type(local_path)
    source = HFSource.from_path(local_path, model_type)
    layout = source.layout
    if output_dir is not None:
        split_kwargs = dict(kwargs)
        if attn_implementation is not None:
            split_kwargs["attn_implementation"] = attn_implementation
        streamed = layout.convert_to_split(
            source.path,
            output_dir,
            training_graph=training_graph,
            generation_graph=generation_graph,
            **split_kwargs,
        )
        if streamed is not None:
            return streamed
    if kwargs:
        raise TypeError(
            f"convert_with_hf_layout got unexpected keyword argument(s) {sorted(kwargs)} for model_type={model_type!r}."
        )
    hf_config = layout.read_hf_config(source.path)
    default_dtype = getattr(hf_config, "dtype", None) or getattr(hf_config, "torch_dtype", None)
    module_configs = {name: module.config_for(hf_config, source.path) for name, module in layout.modules.items()}
    assets = layout.build_module_assets(source.path)
    modules = {}
    for name, module_config in module_configs.items():
        logger.info_rank0(f"convert: loading module '{name}' from {source.path}")
        module_dtype = getattr(module_config, "dtype", None) or default_dtype
        if isinstance(module_dtype, str):
            module_dtype = getattr(torch, module_dtype)
        module_cls = OMNI_MODEL_REGISTRY[module_config.model_type]()
        module = load_module_from_hf_source(
            module_cls,
            module_config,
            source,
            name,
            device_map="cpu",
            torch_dtype=module_dtype,
            attn_implementation=attn_implementation,
        )
        modules[name] = attach_module_assets(module, **assets[name])
    training_graphs, generation_graphs = layout.load_graphs(
        training_graph=training_graph, generation_graph=generation_graph
    )
    return {
        "modules": modules,
        "training_graphs": training_graphs,
        "generation_graphs": generation_graphs,
        "infer_type": layout.infer_type if layout.infer_type in generation_graphs else None,
        "generation_kwargs": dict(layout.generation_kwargs) if layout.generation_kwargs is not None else None,
    }


def source_tensor_specs(source_path: str, weight_files: Mapping[str, str]) -> dict[str, tuple[torch.dtype, tuple]]:
    """``{key: (dtype, shape)}`` of every source tensor, read from the safetensors headers only."""
    from safetensors import safe_open

    specs: dict[str, tuple[torch.dtype, tuple]] = {}
    by_file: dict[str, list[str]] = {}
    for key, filename in weight_files.items():
        by_file.setdefault(filename, []).append(key)
    for filename, keys in by_file.items():
        with safe_open(os.path.join(source_path, filename), framework="pt", device="cpu") as f:
            for key in keys:
                tensor_slice = f.get_slice(key)
                dtype = tensor_slice.get_dtype()
                if dtype not in _SAFETENSORS_DTYPES:
                    raise ValueError(
                        f"{filename}: tensor {key!r} has safetensors dtype {dtype}, which is not supported."
                    )
                specs[key] = (_SAFETENSORS_DTYPES[dtype], tuple(tensor_slice.get_shape()))
    return specs


_SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    **({"F8_E8M0": torch.float8_e8m0fnu} if hasattr(torch, "float8_e8m0fnu") else {}),
}


_WIDENING_FLOAT_DTYPES = (torch.float64, torch.float32, torch.bfloat16, torch.float16)


def _to_source_dtype(module: str, key: str, tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``tensor`` cast to the source's ``dtype``; only casts between plain float dtypes are allowed.

    A cast into a quantized storage dtype (fp8, packed int8) would write the
    values without their scales -- a checkpoint that loads and is wrong. Such
    a module must declare :attr:`OmniHFModuleLayout.export_state`.
    """
    if tensor.dtype == dtype:
        return tensor
    if tensor.dtype in _WIDENING_FLOAT_DTYPES and dtype in _WIDENING_FLOAT_DTYPES:
        return tensor.to(dtype)
    raise TypeError(
        f"save_hf_source_checkpoint: module '{module}' exports {key!r} as {tensor.dtype}, but the source stores "
        f"it as {dtype}. Casting would drop its quantization; the module layout must declare export_state."
    )


def _all_ranks_union(names: Iterable[str]) -> list[str]:
    """``names`` from every rank, in first-seen order."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return list(names)
    gathered: list[list[str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, list(names))
    return list(dict.fromkeys(key for keys in gathered for key in keys or ()))


_SHARDED_CARRY_BYTES = 64 << 20


def _read_carried_tensors(
    source_path: str,
    weight_files: Mapping[str, str],
    source_specs: Mapping[str, tuple[torch.dtype, tuple[int, ...]]],
    keys: list[str],
) -> dict[str, torch.Tensor]:
    """Read ``keys`` from ``source_path``, splitting large tensors along dim 0 across ranks.

    Small tensors go whole to one rank each, round-robin; a tensor at or above
    ``_SHARDED_CARRY_BYTES`` (e.g. a multi-GB frozen embedding table) is sliced
    into a ``Shard(0)`` :class:`DTensor` so no single process reads, holds, or
    stages it whole during ``dcp.save``, and the patched DCP consolidator
    streams its dim-0 shards directly to the output file in bounded chunks.
    """
    from safetensors import safe_open
    from torch.distributed.tensor import DeviceMesh, DTensor, Shard

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    sharded: list[str] = []
    whole: list[str] = []
    for key in keys:
        dtype, shape = source_specs[key]
        meta = torch.empty(shape, dtype=dtype, device="meta")
        if (
            world_size > 1
            and shape
            and shape[0] >= world_size
            and meta.numel() * meta.element_size() >= _SHARDED_CARRY_BYTES
        ):
            sharded.append(key)
        else:
            whole.append(key)

    mine_whole = whole[rank::world_size]
    by_file: dict[str, list[tuple[str, bool]]] = {}
    for key in mine_whole:
        by_file.setdefault(weight_files[key], []).append((key, False))
    for key in sharded:
        by_file.setdefault(weight_files[key], []).append((key, True))

    mesh = DeviceMesh("cpu", list(range(world_size)), _init_backend=False) if sharded else None
    tensors: dict[str, torch.Tensor] = {}
    for filename, entries in by_file.items():
        with safe_open(os.path.join(source_path, filename), framework="pt", device="cpu") as f:
            for key, is_sharded in entries:
                if not is_sharded:
                    tensors[key] = f.get_tensor(key)
                    continue
                dtype, shape = source_specs[key]
                rows = shape[0]
                chunk = (rows + world_size - 1) // world_size
                start = min(rank * chunk, rows)
                end = min((rank + 1) * chunk, rows)
                local = f.get_slice(key)[start:end]
                stride = torch.empty(shape, dtype=dtype, device="meta").stride()
                tensors[key] = DTensor.from_local(
                    local, mesh, [Shard(0)], run_check=False, shape=torch.Size(shape), stride=stride
                )
    return tensors


def copy_source_non_weight_files(source_path: str, save_path: str) -> None:
    """Copy the source's top-level non-weight files (config, tokenizer, generation config, …)."""
    os.makedirs(save_path, exist_ok=True)
    for entry in sorted(os.listdir(source_path)):
        src = os.path.join(source_path, entry)
        if not os.path.isfile(src) or entry.endswith(_WEIGHT_FILE_SUFFIXES + _WEIGHT_INDEX_SUFFIXES):
            continue
        shutil.copyfile(src, os.path.join(save_path, entry))


def _tied_parameter_names(model: torch.nn.Module) -> dict[str, tuple[str, ...]]:
    """``{name: other names of the same parameter}`` for every tied parameter of ``model``."""
    names: dict[int, list[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(param), []).append(name)
    return {
        name: tuple(other for other in group if other != name)
        for group in names.values()
        if len(group) > 1
        for name in group
    }


@torch.no_grad()
def save_hf_source_checkpoint(
    source: HFSource,
    modules: Mapping[str, tuple[torch.nn.Module, Any]],
    save_path: str,
) -> None:
    """Write ``modules``' live weights back as one checkpoint in ``source``'s own layout.

    ``modules`` maps a layout module name to ``(model, parallel_state)``; all
    ranks must call this. Each module's flat state dict goes through the
    module's :attr:`OmniHFModuleLayout.export_state` when it declares one, is
    renamed back to source keys through the layout's prefixes, and is cast to
    the source dtype -- between float dtypes only; a cast into a quantized
    dtype is refused. Every exported key must land on a source key of the same
    shape, except a tied alias the source does not store: a module whose
    checkpoint tensor converter renames or reshapes tensors, or that adds a
    parameter the source lacks, loads from the source but cannot be written
    back to it without an ``export_state``, so that raises instead of
    exporting the stale source copy. Source keys no live module produced —
    modules that stayed frozen, a sibling built on meta, or weights no module
    claims — are copied from the source verbatim, spread over the ranks,
    except a declared tied duplicate
    (:attr:`OmniHFLayout.tied_source_keys`), which takes its original's value.
    The result keeps the source's shard files and non-weight files, so it
    loads wherever the source does.
    """
    from torch.distributed.checkpoint import HuggingFaceStorageWriter

    from ....checkpoint.dcp_checkpointer import (
        _export_extra_parallel_layout_key,
        _reject_unproven_extra_parallel_optimizer,
    )
    from ....checkpoint.dcp_consolidation import apply_dcp_consolidation_patch
    from ....utils.dist_utils import raise_if_any_rank_failed
    from ....utils.save_safetensor_utils import _consolidate_hf_safetensors, _consolidation_process_group

    apply_dcp_consolidation_patch()
    layout = source.layout
    weight_files = layout.source_weight_files(source.path)
    source_specs = source_tensor_specs(source.path, weight_files)

    save_state: dict[str, torch.Tensor] = {}
    # Keys some rank produced. A module's export_state may hand a key to one
    # rank only, so "produced" is decided across ranks, not from save_state.
    produced: set[str] = set()
    for name, (model, parallel_state) in modules.items():
        _reject_unproven_extra_parallel_optimizer({"model": model}, parallel_state)
        error = None
        try:
            module_state = layout.extract_module_save_state(name, model, parallel_state)
            normalized_state = {}
            for key, tensor in module_state.items():
                key = _export_extra_parallel_layout_key(key)
                if key is None:
                    continue
                if key in normalized_state:
                    raise ValueError(f"Multiple checkpoint tensors map to export key {key}")
                normalized_state[key] = tensor
            module_state = normalized_state
            tied = _tied_parameter_names(model)
            # The hook answers in *source* terms, so it must see the source's own key
            # layout: a model that declares weight conversions has a state dict in
            # transformers' fused form, and an `export_state` written against the
            # release layout would see names it does not know. `_revert_...` is a
            # no-op for a model that declares none.
            from ....utils.save_safetensor_utils import _revert_model_weight_conversions_for_hf

            module_state = _revert_model_weight_conversions_for_hf(model, module_state)
            module_layout = layout.modules[name]
            # Keys this module computes instead of loading (:meth:`OmniHFModuleLayout.
            # generated_tensors`). The source has no such tensor by construction, so
            # they are neither written back nor counted as unmapped.
            generated_keys = (
                set(module_layout.generated_tensors(source.path, model.config))
                if module_layout.generated_tensors is not None
                else set()
            )
            export_state = module_layout.export_state
            exported_keys = list(module_state)
            if export_state is not None:
                module_state = export_state(model, module_state)
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, f"preparing SeedOmni HF module {name}")
        if export_state is not None:
            exported_keys = _all_ranks_union(module_state)
        error = None
        try:
            unmapped, reshaped, bad_dtypes = [], [], []
            for key in exported_keys:
                source_key = layout.source_key(name, key, weight_files)
                if source_key is None or source_key not in weight_files:
                    if key in generated_keys:
                        continue
                    # A tied alias the source does not store (``tie_word_embeddings``
                    # checkpoints omit ``lm_head.weight``) is written through its original.
                    if not any(
                        layout.source_key(name, alias, weight_files) in weight_files for alias in tied.get(key, ())
                    ):
                        unmapped.append(key)
                    continue
                if source_key in produced:
                    raise ValueError(f"Source key {source_key!r} is produced by more than one module.")
                produced.add(source_key)
                if key not in module_state:
                    continue
                tensor = module_state[key]
                dtype, shape = source_specs[source_key]
                if tuple(tensor.shape) != shape:
                    reshaped.append(f"{key} {tuple(tensor.shape)} vs {source_key} {shape}")
                    continue
                try:
                    save_state[source_key] = _to_source_dtype(name, key, tensor, dtype)
                except TypeError as exc:
                    bad_dtypes.append(str(exc))
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, f"mapping SeedOmni HF module {name}")
        error = None
        try:
            if export_state is not None:
                # An exported key may live on one rank only; every rank must agree to raise.
                reshaped = _all_ranks_union(reshaped)
                bad_dtypes = _all_ranks_union(bad_dtypes)
            if bad_dtypes:
                raise TypeError(bad_dtypes[0])
            if unmapped or reshaped:
                raise ValueError(
                    f"save_hf_source_checkpoint: module '{name}' cannot be written back in the `{source.model_type}` "
                    f"source layout. Keys with no source key: {unmapped}; keys whose shape differs from the source: "
                    f"{reshaped}. A module whose checkpoint tensor converter renames or reshapes tensors cannot export "
                    "to its upstream layout without an export_state; disable train.checkpoint.save_hf_weights, "
                    "or train from a split checkpoint."
                )
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, f"validating SeedOmni HF module {name}")

    for key, original in layout.tied_source_keys.items():
        if key in weight_files and key not in produced and original in produced:
            produced.add(key)
            if original in save_state:
                save_state[key] = save_state[original].clone()
    carried = [key for key in weight_files if key not in produced]
    if carried:
        logger.info_rank0(
            f"save_hf_source_checkpoint: copying {len(carried)} source tensor(s) no live module produced."
        )
        # Spread the copy over the ranks: a frozen sibling module's weights can
        # be most of the checkpoint, more than one process should hold.
        save_state.update(_read_carried_tensors(source.path, weight_files, source_specs, carried))

    fqn_to_index_mapping = layout.build_fqn_to_index_mapping(weight_files)
    sharded_path = os.path.join(save_path, _DCP_STAGING_DIRNAME)
    storage_writer = HuggingFaceStorageWriter(
        path=sharded_path,
        save_distributed=True,
        fqn_to_index_mapping=fqn_to_index_mapping,
        enable_consolidation=False,
    )
    if dist.is_initialized():
        dist.barrier()
    start = time.time()
    group = _consolidation_process_group() if dist.is_initialized() else None
    dcp.save(state_dict=save_state, storage_writer=storage_writer, process_group=group)
    del save_state
    if dist.is_initialized():
        dist.barrier(group=group)
    _consolidate_hf_safetensors(sharded_path, save_path, fqn_to_index_mapping, process_group=group)

    if not dist.is_initialized() or dist.get_rank() == 0:
        shutil.rmtree(sharded_path, ignore_errors=True)
        layout.finalize_exported_shards(source.path, save_path, weight_files)
        copy_source_non_weight_files(source.path, save_path)
    if dist.is_initialized():
        dist.barrier(group=group)
    helper.empty_cache()
    logger.info_rank0(
        f"save_hf_source_checkpoint: `{source.model_type}` checkpoint saved at {save_path} "
        f"in {time.time() - start:.2f}s."
    )


def _restore_single_file_name(save_path: str) -> None:
    shards = [name for name in os.listdir(save_path) if name.endswith(".safetensors")]
    if len(shards) != 1:
        raise RuntimeError(f"Expected one safetensors file in {save_path}, found {shards}.")
    os.replace(os.path.join(save_path, shards[0]), os.path.join(save_path, _SAFE_WEIGHTS_NAME))
    index = os.path.join(save_path, _SAFE_WEIGHTS_INDEX_NAME)
    if os.path.isfile(index):
        os.remove(index)


__all__ = [
    "HF_SOURCE_FILE",
    "OMNI_HF_LAYOUT_REGISTRY",
    "HFSource",
    "HFSourceKeyConverter",
    "OmniHFLayout",
    "OmniHFModuleLayout",
    "attach_hf_source_converter",
    "convert_with_hf_layout",
    "copy_source_non_weight_files",
    "get_hf_layout",
    "has_hf_layout",
    "OMNI_HF_LAYOUT_DETECTORS",
    "load_module_from_hf_source",
    "read_hf_source",
    "resolve_omni_checkpoint_root",
    "save_hf_source_checkpoint",
    "read_source_weight_files",
    "source_tensor_specs",
]
