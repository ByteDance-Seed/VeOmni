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

"""Training-graph hooks shared by every SeedOmni sub-model."""

from __future__ import annotations

from typing import Any, Callable

from torch.nn import Module

from .base_mixin import hook_name, mark_hook


def pre_forward(*contexts: str) -> Callable[[Callable], Callable]:
    """Decorator: register a **pre-hook** for one or more training call-sites."""

    if not contexts:
        raise ValueError("@pre_forward requires at least one context.")

    def decorator(fn: Callable) -> Callable:
        return mark_hook(fn, "_omni_pre_context", tuple(contexts))

    return decorator


def post_forward(*contexts: str) -> Callable[[Callable], Callable]:
    """Decorator: register a **post-hook** for one or more training call-sites."""

    if not contexts:
        raise ValueError("@post_forward requires at least one context.")

    def decorator(fn: Callable) -> Callable:
        return mark_hook(fn, "_omni_post_context", tuple(contexts))

    return decorator


class TrainingModuleMixin:
    """Training-graph hooks — ``pre_forward`` / ``post_forward`` / ``forward`` / ``dummy_inputs``.

    Hook-name lookup is :func:`~veomni.models.seed_omni.mixins.base_mixin.hook_name`.

    Module-local ``TrainingMixin`` subclasses should define ``__init__`` to set
    training-side runtime caches after ``super().__init__(...)``.
    """

    def pre_forward(self, method: str, **kwargs: Any) -> dict[str, Any]:
        """Dispatch to the ``@pre_forward(method)``-decorated hook for this call-site."""
        name = hook_name(type(self), "_omni_pre_context", method)
        if name is None:
            return kwargs
        return getattr(self, name)(**kwargs)

    def post_forward(self, method: str, **outputs: Any) -> dict[str, Any]:
        """Dispatch to the ``@post_forward(method)``-decorated hook for this call-site."""
        name = hook_name(type(self), "_omni_post_context", method)
        if name is None:
            return outputs
        return getattr(self, name)(**outputs)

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


__all__ = ["TrainingModuleMixin", "post_forward", "pre_forward"]
