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

"""VeOmni runtime argument dataclasses for composed SeedOmni models and modules.

:class:`OmniModuleRuntimeArguments` is one module's slice of a composed Omni model
(the inherited :class:`~veomni.arguments.arguments_types.ModelArguments` fields plus
its one-way projection onto an HF :class:`OmniModuleConfig` descriptor).

:class:`OmniModelRuntimeArguments` is one composed Omni model: the inherited
``ModelArguments`` defaults plus the per-module slices it decomposes into and
every training / generation graph scenario.

Neither inherits :class:`~veomni.models.seed_omni.configuration_omni.OmniConfig`
or :class:`~veomni.models.seed_omni.modules.module_configuration_base.OmniModuleConfig`:
those are HuggingFace checkpoint shapes; these dataclasses are the launcher /
runtime view, and :meth:`to_hf_config` is the one-way projection.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional

from .arguments_types import ModelArguments


LAUNCHER_CONFIG_KEYS = frozenset({"modules", "train_graph", "train_type", "infer_graph", "infer_type"})
ROOT_LOAD_CONFIG_KEYS = frozenset({"device_map", "torch_dtype"})


def hf_module_model_config(model_config: Optional[dict], *, drop_root_load_keys: bool = False) -> dict:
    """Drop launcher layout keys before merging or exporting per-module ``model_config``."""
    if not model_config:
        return {}
    dropped = LAUNCHER_CONFIG_KEYS | ROOT_LOAD_CONFIG_KEYS if drop_root_load_keys else LAUNCHER_CONFIG_KEYS
    return {key: value for key, value in model_config.items() if key not in dropped}


@dataclass
class OmniModuleRuntimeArguments(ModelArguments):
    """Per-module runtime — one module's slice of a composed Omni model.

    ``ModelArguments`` already is a complete training unit: the model
    fields plus this module's own ``accelerator`` and ``optimizer``, with
    ``model_path`` localized and ``fqn_to_index_mapping`` parsed lazily and cached
    per index path (several modules routinely share one checkpoint). All this adds
    is the projection onto an HF module descriptor.
    """

    def to_hf_config(self) -> dict:
        """Project onto this module's ``OmniConfig._module_entries`` entry.

        The module's name is the key that entry is filed under, so it is not
        repeated inside it.

        ``model_path`` is carried through explicitly: by the time this runs,
        ``build_omni_module_runtime_args`` / ``_resolve_model_path`` has already
        resolved it to an absolute path — usually ``<checkpoint_root>/<name>``,
        but a launcher YAML module override may point it at a wholly different
        checkpoint (e.g. Qwen3 visual-instruction-tuning composing
        ``qwen3_llm``/``qwen3_text_encoder`` from one HF model with
        ``qwen3vl_vision`` from another). Dropping it and re-deriving
        ``checkpoint_root/name`` downstream (as
        :meth:`~veomni.models.seed_omni.modules.module_configuration_base.OmniModuleConfig.resolve_path`
        does for an entry without one) would silently resolve to the wrong path
        for that module.

        Kernels are projected too, so a checkpoint remembers what each module
        was trained with: ``build_omni_module_runtime_args`` layers the entry under
        the launcher's per-module YAML, and a bare ``OmniModel.from_pretrained``
        applies it to the module config.
        """
        entry: dict = {}
        if self.model_path:
            entry["model_path"] = self.model_path
        if self.ops_implementation is not None:
            entry["ops_implementation"] = self.ops_implementation.to_dict()
        if model_config := hf_module_model_config(self.model_config):
            entry["model_config"] = deepcopy(model_config)
        if self.processor_config:
            entry["processor_config"] = deepcopy(self.processor_config)
        return entry


@dataclass
class OmniModelRuntimeArguments(ModelArguments):
    """One composed Omni model — a training unit plus the modules it decomposes into.

    YAML supplies the inherited ``model_path``, ``model_config``,
    ``ops_implementation``, ``accelerator`` and ``optimizer``, which double as the
    defaults each module's own block is merged over. :func:`~veomni.arguments.omni_arguments_types.build_omni_model_runtime_args`
    fills ``modules``, the graph scenario maps, and the scenario keys.
    """

    modules: dict[str, OmniModuleRuntimeArguments] = field(default_factory=dict)
    training_graphs: dict[str, Any] = field(default_factory=dict)
    generation_graphs: dict[str, Any] = field(default_factory=dict)
    train_type: Optional[str] = None
    infer_type: Optional[str] = None
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    # Filled by ``build_omni_model_runtime_args``: the weight-free split view when
    # ``model_path`` is an upstream HF checkpoint, otherwise equal to ``model_path``.
    # A launcher value is overwritten; ``model_path`` itself is never rewritten.
    seed_omni_model_path: Optional[str] = None

    def launcher_config(self, key: str, default: Any = None) -> Any:
        """Read a launcher layout key from ``model_config`` (``modules``, graphs, …)."""
        return (self.model_config or {}).get(key, default)

    def set_launcher_config(self, key: str, value: Any) -> None:
        if self.model_config is None:
            self.model_config = {}
        self.model_config[key] = value

    @property
    def resolved_model_path(self) -> str:
        """Root every SeedOmni consumer reads for configs / assets / graphs.

        Prefer :attr:`seed_omni_model_path` (set during args resolution). Fall
        back to :attr:`model_path` only when the runtime was built without going
        through :func:`~veomni.arguments.omni_arguments_types.build_omni_model_runtime_args`.
        """
        path = self.seed_omni_model_path or self.model_path
        if not path:
            raise ValueError("`model.model_path` (split-checkpoint root) is required for OmniModel.")
        return path

    @property
    def module_names(self) -> list[str]:
        return list(self.modules)

    @property
    def train_types(self) -> list[str]:
        return list(self.training_graphs)

    @property
    def infer_types(self) -> list[str]:
        return list(self.generation_graphs)

    @property
    def training_graph(self) -> list[dict]:
        from ..models.seed_omni.configuration_omni import select_graph

        graph = select_graph(
            self.training_graphs,
            self.train_type,
            empty_hint="Populate `model.model_config.train_graph` with at least one scenario.",
            unknown_hint="train_type",
        )
        return list(graph)

    @property
    def generation_graph(self) -> dict:
        from ..models.seed_omni.configuration_omni import select_graph

        return select_graph(
            self.generation_graphs,
            self.infer_type,
            empty_hint="Populate `model.model_config.infer_graph` with at least one scenario.",
            unknown_hint="infer_type",
        )

    def module_checkpoint_subfolder(self, name: str) -> str:
        if name not in self.modules:
            known = ", ".join(self.modules) or "(none)"
            raise KeyError(f"Module {name!r} not found in model runtime; known modules: {known}.")
        return name

    def to_hf_config(self):
        """Project onto the checkpoint-shaped HF :class:`~veomni.models.seed_omni.configuration_omni.OmniConfig`.

        Both scenario maps are carried whole, with the keys that select them:
        ``OmniConfig.training_graph`` / ``generation_graph`` are read-only views
        of ``training_graphs[train_type]`` / ``generation_graphs[infer_type]``,
        so handing over only the active graph would lose every other scenario a
        launcher declared.
        """
        from ..models.seed_omni.configuration_omni import OmniConfig

        module_entries = {name: mod.to_hf_config() for name, mod in self.modules.items()}
        return OmniConfig.from_dict(
            {
                "_module_entries": module_entries,
                "training_graphs": deepcopy(self.training_graphs),
                "generation_graphs": deepcopy(self.generation_graphs),
                "train_type": self.train_type,
                "infer_type": self.infer_type,
                "generation_kwargs": dict(self.generation_kwargs),
            }
        )


__all__ = [
    "LAUNCHER_CONFIG_KEYS",
    "OmniModelRuntimeArguments",
    "OmniModuleRuntimeArguments",
    "hf_module_model_config",
]
