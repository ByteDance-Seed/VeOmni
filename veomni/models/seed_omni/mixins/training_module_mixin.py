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

"""Training-graph hooks shared by every SeedOmni sub-model.

Hook families are keyed by a string ``hook_prefix`` (``"carrier"`` by default):

* **carrier** (default): ``@pre_forward(...)`` / ``@post_forward(...)`` (or
  explicitly ``@carrier_pre_forward`` / ``@carrier_post_forward``) over
  ``conversation_list`` carriers.
* **packed**: ``@packed_pre_forward(...)`` / ``@packed_post_forward(...)``
  (equivalent to ``@pre_forward(..., prefix="packed")``) over the flat
  mask-based packed tensor schema in ``modules/base/packing.py``.
* **custom**: any third prefix can be registered directly via
  ``@pre_forward(..., prefix="<name>")`` / ``@post_forward(..., prefix="<name>")``
  without modifying :class:`TrainingModuleMixin` or the graph executor.
"""

from __future__ import annotations

from typing import Any, Callable

from torch.nn import Module

from .base_mixin import hook_name, mark_hook


def _pre_marker(prefix: str) -> str:
    return "_omni_pre_context" if prefix == "carrier" else f"_omni_{prefix}_pre_context"


def _post_marker(prefix: str) -> str:
    return "_omni_post_context" if prefix == "carrier" else f"_omni_{prefix}_post_context"


def _validate_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not prefix or not prefix.isidentifier():
        raise ValueError(f"Invalid hook_prefix {prefix!r}; expected a non-empty Python identifier.")
    return prefix


def pre_forward(*contexts: str, prefix: str = "carrier") -> Callable[[Callable], Callable]:
    """Decorator: register a pre-forward hook for ``contexts`` under ``prefix``."""

    if not contexts:
        raise ValueError("@pre_forward requires at least one context.")
    marker = _pre_marker(_validate_prefix(prefix))

    def decorator(fn: Callable) -> Callable:
        return mark_hook(fn, marker, tuple(contexts))

    return decorator


def post_forward(*contexts: str, prefix: str = "carrier") -> Callable[[Callable], Callable]:
    """Decorator: register a post-forward hook for ``contexts`` under ``prefix``."""

    if not contexts:
        raise ValueError("@post_forward requires at least one context.")
    marker = _post_marker(_validate_prefix(prefix))

    def decorator(fn: Callable) -> Callable:
        return mark_hook(fn, marker, tuple(contexts))

    return decorator


def carrier_pre_forward(*contexts: str) -> Callable[[Callable], Callable]:
    """Decorator: register a **carrier** pre-forward hook (alias for ``@pre_forward(..., prefix="carrier")``)."""
    return pre_forward(*contexts, prefix="carrier")


def carrier_post_forward(*contexts: str) -> Callable[[Callable], Callable]:
    """Decorator: register a **carrier** post-forward hook (alias for ``@post_forward(..., prefix="carrier")``)."""
    return post_forward(*contexts, prefix="carrier")


def packed_pre_forward(*contexts: str) -> Callable[[Callable], Callable]:
    """Decorator: register a **packed** pre-forward hook (alias for ``@pre_forward(..., prefix="packed")``)."""
    return pre_forward(*contexts, prefix="packed")


def packed_post_forward(*contexts: str) -> Callable[[Callable], Callable]:
    """Decorator: register a **packed** post-forward hook (alias for ``@post_forward(..., prefix="packed")``)."""
    return post_forward(*contexts, prefix="packed")


def has_training_hook(cls: type, hook_prefix: str, method: str) -> bool:
    """Return True if ``cls`` registers a pre- or post-forward hook for ``(hook_prefix, method)``."""
    _validate_prefix(hook_prefix)
    return (
        hook_name(cls, _pre_marker(hook_prefix), method) is not None
        or hook_name(cls, _post_marker(hook_prefix), method) is not None
    )


def module_supports_hook_prefix(module_cls: type, hook_prefix: str, method: str) -> bool:
    """Return True if ``module_cls`` can execute ``method`` under ``hook_prefix``.

    ``"carrier"`` is always supported for backward compatibility. Any other
    prefix requires at least one of:

    1. ``hook_prefix`` listed in ``module_cls.supported_hook_prefixes`` (for
       pass-through modules that intentionally need no hook).
    2. A ``@pre_forward(..., prefix=hook_prefix)`` or
       ``@post_forward(..., prefix=hook_prefix)`` hook registered for ``method``.
    3. An explicit ``{hook_prefix}_pre_forward`` / ``{hook_prefix}_post_forward``
       method override on ``module_cls`` (excluding the generic dispatcher
       methods inherited unchanged from :class:`TrainingModuleMixin`).
    """
    _validate_prefix(hook_prefix)
    if hook_prefix == "carrier":
        return True
    if hook_prefix in getattr(module_cls, "supported_hook_prefixes", ()):
        return True
    if has_training_hook(module_cls, hook_prefix, method):
        return True
    for phase in ("pre_forward", "post_forward"):
        attr_name = f"{hook_prefix}_{phase}"
        fn = getattr(module_cls, attr_name, None)
        if fn is not None and fn is not getattr(TrainingModuleMixin, attr_name, None):
            return True
    return False


def _run_hook(raw: Any, hook_prefix: str, phase: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
    _validate_prefix(hook_prefix)
    attr = f"{hook_prefix}_{phase}"
    if hook_prefix == "carrier":
        cls_attr = getattr(type(raw), attr, None)
        if cls_attr is not None and cls_attr is not getattr(TrainingModuleMixin, attr, None):
            return getattr(raw, attr)(method=method, **payload)
        legacy_fn = getattr(raw, phase, None)
        if legacy_fn is not None:
            return legacy_fn(method=method, **payload)
    else:
        cls_attr = getattr(type(raw), attr, None)
        if cls_attr is not None and cls_attr is not getattr(TrainingModuleMixin, f"dispatch_{phase}", None):
            return getattr(raw, attr)(method=method, **payload)
    dispatch_fn = getattr(raw, f"dispatch_{phase}", None)
    if dispatch_fn is not None:
        return dispatch_fn(hook_prefix, method, **payload)
    return payload


def run_pre_forward(raw: Any, hook_prefix: str, method: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Dispatch the pre-forward hook for ``(hook_prefix, method)`` on ``raw``."""
    return _run_hook(raw, hook_prefix, "pre_forward", method, inputs)


def run_post_forward(raw: Any, hook_prefix: str, method: str, outputs: dict[str, Any]) -> dict[str, Any]:
    """Dispatch the post-forward hook for ``(hook_prefix, method)`` on ``raw``."""
    return _run_hook(raw, hook_prefix, "post_forward", method, outputs)


class TrainingModuleMixin:
    """Training-graph hooks dispatched by ``(hook_prefix, method)``.

    Hook-name lookup is :func:`~veomni.models.seed_omni.mixins.base_mixin.hook_name`.

    Module-local ``TrainingMixin`` subclasses should define ``__init__`` to set
    training-side runtime caches after ``super().__init__(...)``.
    """

    def dispatch_pre_forward(self, hook_prefix: str, method: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch to the ``@pre_forward(method, prefix=hook_prefix)`` hook."""
        name = hook_name(type(self), _pre_marker(hook_prefix), method)
        if name is None:
            return kwargs
        return getattr(self, name)(**kwargs)

    def dispatch_post_forward(self, hook_prefix: str, method: str, **outputs: Any) -> dict[str, Any]:
        """Dispatch to the ``@post_forward(method, prefix=hook_prefix)`` hook."""
        name = hook_name(type(self), _post_marker(hook_prefix), method)
        if name is None:
            return outputs
        return getattr(self, name)(**outputs)

    def carrier_pre_forward(self, method: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch to the ``@carrier_pre_forward(method)`` / ``@pre_forward(method)`` hook."""
        return self.dispatch_pre_forward("carrier", method, **kwargs)

    def carrier_post_forward(self, method: str, **outputs: Any) -> dict[str, Any]:
        """Dispatch to the ``@carrier_post_forward(method)`` / ``@post_forward(method)`` hook."""
        return self.dispatch_post_forward("carrier", method, **outputs)

    # Backward-compatible aliases.
    pre_forward = carrier_pre_forward
    post_forward = carrier_post_forward

    def packed_pre_forward(self, method: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch to the ``@packed_pre_forward(method)`` hook."""
        return self.dispatch_pre_forward("packed", method, **kwargs)

    def packed_post_forward(self, method: str, **outputs: Any) -> dict[str, Any]:
        """Dispatch to the ``@packed_post_forward(method)`` hook."""
        return self.dispatch_post_forward("packed", method, **outputs)

    def forward(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Training-graph ``forward`` endpoint.

        Override on the native ``modeling.py`` class when this module appears in
        the training graph. The default skips mixin layers and delegates to the
        first concrete ``forward`` below this mixin in MRO so a stub here does
        not shadow HF-native implementations.
        """
        # Scan only past this mixin: a class above it whose ``forward`` calls
        # ``super().forward()`` lands here and must not be dispatched to again.
        mro = type(self).__mro__
        for base in mro[mro.index(TrainingModuleMixin) + 1 :]:
            if base is Module:
                continue
            impl = base.__dict__.get("forward")
            if impl is None:
                continue
            return impl(self, *args, **kwargs)
        raise NotImplementedError(
            f"{type(self).__name__}.forward(*args, **kwargs) is not implemented. "
            "Override it on the native modeling class if this module appears in the training graph."
        )

    def dummy_inputs(self, *, batch_size: int, device: Any, dtype: Any) -> dict[str, Any]:
        """Zero-tensor placeholders for training-side dummy forward."""
        del batch_size, device, dtype
        return {}


__all__ = [
    "TrainingModuleMixin",
    "carrier_post_forward",
    "carrier_pre_forward",
    "has_training_hook",
    "module_supports_hook_prefix",
    "packed_post_forward",
    "packed_pre_forward",
    "post_forward",
    "pre_forward",
    "run_post_forward",
    "run_pre_forward",
]
