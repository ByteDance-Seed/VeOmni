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

"""Plugin discovery and public extension hooks for VeOmni.

Third-party or downstream packages (for example custom kernel or model
adapter overlays) register themselves via standard Python entry points::

    [project.entry-points."veomni.plugins"]
    my_plugin = "my_pkg:register_plugin"

Plugins register custom ops directly through ``veomni.ops.register_op`` and
custom modeling adapters through ``register_modeling_resolver``.
Set ``VEOMNI_DISABLE_PLUGINS=1`` to disable entry-point discovery (used by
OSS purity checks and isolated tests).
"""

from __future__ import annotations

import importlib.metadata
import os
from dataclasses import dataclass
from typing import Any, Callable

from .utils import logging


logger = logging.get_logger(__name__)

PLUGIN_ENTRY_POINT_GROUP = "veomni.plugins"

_plugins_loaded: bool = False
_loaded_plugin_names: list[str] = []


@dataclass(frozen=True)
class ModelingResolverSpec:
    """Declarative modeling resolver registered by a plugin."""

    name: str
    can_handle: Callable[[Any], bool]
    build_loader: Callable[[Any], Any]
    build_config: Callable[..., Any] | None = None
    priority: int = 0


_modeling_resolvers: dict[str, ModelingResolverSpec] = {}


def load_plugins(*, force: bool = False) -> list[str]:
    """Discover and invoke all ``veomni.plugins`` entry points once.

    No-op when ``VEOMNI_DISABLE_PLUGINS=1`` is set.
    """
    global _plugins_loaded

    if os.environ.get("VEOMNI_DISABLE_PLUGINS", "0") == "1":
        return []

    if _plugins_loaded and not force:
        return list(_loaded_plugin_names)

    eps = sorted(
        importlib.metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP),
        key=lambda ep: ep.name,
    )
    seen_ep_names: set[str] = set()

    for ep in eps:
        if ep.name in seen_ep_names:
            raise RuntimeError(f"Duplicate VeOmni plugin entry point name {ep.name!r}")
        seen_ep_names.add(ep.name)
        if ep.name in _loaded_plugin_names and not force:
            continue
        try:
            register_fn = ep.load()
            if callable(register_fn):
                register_fn()
        except Exception as exc:
            raise RuntimeError(f"Failed to load VeOmni plugin {ep.name!r}: {exc}") from exc
        if ep.name not in _loaded_plugin_names:
            _loaded_plugin_names.append(ep.name)
        logger.info_rank0(f"Loaded VeOmni plugin entry point: {ep.name}")

    _plugins_loaded = True
    return list(_loaded_plugin_names)


def get_loaded_plugins() -> list[str]:
    """Return names of loaded entry-point plugins."""
    return list(_loaded_plugin_names)


def register_modeling_resolver(
    name: str,
    *,
    can_handle: Callable[[Any], bool],
    build_loader: Callable[[Any], Any],
    build_config: Callable[..., Any] | None = None,
    priority: int = 0,
) -> None:
    """Register a custom modeling resolver for ``veomni.models.loader``.

    Higher ``priority`` values are consulted first. If ``build_config`` is
    provided, it must return a VeOmni-compatible config exposing ``ops_config``
    (or ``None`` to fall through to default config resolution).
    """
    if name in _modeling_resolvers:
        raise ValueError(
            f"Modeling resolver {name!r} is already registered; call unregister_modeling_resolver({name!r}) first."
        )
    _modeling_resolvers[name] = ModelingResolverSpec(
        name=name,
        can_handle=can_handle,
        build_loader=build_loader,
        build_config=build_config,
        priority=priority,
    )


def unregister_modeling_resolver(name: str) -> None:
    """Remove a previously registered modeling resolver."""
    _modeling_resolvers.pop(name, None)


def _sorted_modeling_resolvers() -> list[ModelingResolverSpec]:
    return sorted(_modeling_resolvers.values(), key=lambda spec: (-spec.priority, spec.name))


def resolve_modeling_loader(model_config: Any) -> Any | None:
    """Return a custom ``BaseModelLoader`` if a registered resolver handles ``model_config``."""
    for spec in _sorted_modeling_resolvers():
        if spec.can_handle(model_config):
            return spec.build_loader(model_config)
    return None


def resolve_modeling_config(config_path: str, **kwargs) -> Any | None:
    """Allow a registered modeling resolver to load a custom config, or return ``None``."""
    for spec in _sorted_modeling_resolvers():
        if spec.build_config is None:
            continue
        cfg = spec.build_config(config_path, **kwargs)
        if cfg is not None:
            return cfg
    return None
