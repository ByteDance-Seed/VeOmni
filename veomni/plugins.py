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

Alternatively, plugins may call the registration APIs here explicitly.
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

_ops_hooks: dict[str, Callable[[Any], None]] = {}
_ops_resolvers: dict[tuple[str, str], Callable[[], Any]] = {}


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

    _plugins_loaded = True
    try:
        eps = importlib.metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP)
    except Exception as exc:
        logger.warning_rank0(f"Failed to enumerate {PLUGIN_ENTRY_POINT_GROUP!r} entry points: {exc}")
        return list(_loaded_plugin_names)

    for ep in eps:
        if ep.name in _loaded_plugin_names and not force:
            continue
        try:
            register_fn = ep.load()
            if callable(register_fn):
                register_fn()
            _loaded_plugin_names.append(ep.name)
            logger.info_rank0(f"Loaded VeOmni plugin entry point: {ep.name}")
        except Exception as exc:
            logger.warning_rank0(f"Failed to load VeOmni plugin {ep.name!r}: {exc}")

    return list(_loaded_plugin_names)


def get_loaded_plugins() -> list[str]:
    """Return names of loaded entry-point plugins."""
    return list(_loaded_plugin_names)


def register_ops_hook(name: str, hook: Callable[[Any], None]) -> None:
    """Register a callback invoked at the end of ``apply_ops_config(ops_config)``."""
    _ops_hooks[name] = hook


def unregister_ops_hook(name: str) -> None:
    """Remove a previously registered ops hook."""
    _ops_hooks.pop(name, None)


def run_ops_hooks(ops_config: Any) -> None:
    """Invoke all registered ops hooks in registration order."""
    for _name, hook in list(_ops_hooks.items()):
        hook(ops_config)


def register_ops_resolver(op_name: str, backend_name: str, resolver: Callable[[], Any]) -> None:
    """Register a lazy backend resolver for ``(op_name, backend_name)``."""
    _ops_resolvers[(op_name, backend_name)] = resolver


def resolve_custom_ops_backend(op_name: str, backend_name: str) -> Any | None:
    """Resolve a plugin-registered backend for ``(op_name, backend_name)``, or ``None``."""
    resolver = _ops_resolvers.get((op_name, backend_name))
    if resolver is None:
        return None
    return resolver()


def list_custom_ops_backends(op_name: str) -> list[str]:
    """List plugin-registered backend names for ``op_name``."""
    return sorted(backend for (op, backend) in _ops_resolvers if op == op_name)


def register_modeling_resolver(
    name: str,
    *,
    can_handle: Callable[[Any], bool],
    build_loader: Callable[[Any], Any],
    build_config: Callable[..., Any] | None = None,
    priority: int = 0,
) -> None:
    """Register a custom modeling resolver for ``veomni.models.loader``.

    Higher ``priority`` values are consulted first.
    """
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
    return sorted(_modeling_resolvers.values(), key=lambda spec: spec.priority, reverse=True)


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
