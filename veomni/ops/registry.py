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

"""Operation registry.

``OP_REGISTRY`` stores ``OpEntry`` rows keyed by
``(op, variant, impl, device)``. Authors register with the public
triple; ``requirement.device`` (or ``ANY_DEVICE``) fills the fourth key.
``resolve_op`` still takes the triple and adds the current device.
Hardware ``requirement`` and software ``requires`` decide availability.
``VeomniOp`` is a local handle that calls ``entry.wrapper``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from inspect import Parameter, signature
from typing import Any, Callable

import torch
from torch import Tensor

from ..utils.device import get_device_type
from ..utils.import_utils import is_package_available
from .platform import ANY_DEVICE, KernelRequirement


Output = Tensor | tuple[Tensor, ...]


@dataclass(frozen=True)
class SavedState:
    """Tensors and non-tensor metadata produced by a raw ``forward``.

    ``tensors`` are what autograd ``save_for_backward`` stores. ``metadata``
    holds dims, flags, nested-handle specs, and other non-tensors.
    """

    tensors: tuple[Tensor, ...]
    metadata: Any = None


def _make_autograd_fn(raw_forward: Callable, raw_backward: Callable) -> Callable:
    """Build a modeling wrapper from raw ``forward`` / ``backward``."""

    raw_parameters = signature(raw_forward).parameters
    positional_parameters = tuple(
        parameter
        for parameter in raw_parameters.values()
        if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    )
    accepts_grad_enabled = "grad_enabled" in raw_parameters

    class _OpFn(torch.autograd.Function):
        """Generated Function that calls the raw pair and unpacks ``SavedState``."""

        @staticmethod
        def forward(ctx: Any, *args: Any) -> Output:
            """Run raw ``forward`` and stash tensors plus metadata on ``ctx``."""
            *tensors, attrs = args
            output, saved = raw_forward(*tensors, **attrs)
            if not isinstance(saved, SavedState):
                raise TypeError("raw forward must return (output, SavedState)")

            ctx.save_for_backward(*saved.tensors)
            ctx.saved_metadata = saved.metadata
            ctx.n_tensors = len(tensors)

            if not (
                isinstance(output, Tensor)
                or (isinstance(output, tuple) and output and all(isinstance(item, Tensor) for item in output))
            ):
                raise TypeError("raw forward output must be a Tensor or a non-empty tuple of Tensors")

            ctx.output_is_tuple = isinstance(output, tuple)
            if torch.compiler.is_compiling():
                # Dynamo's AutogradFunctionApplyVariable appends every intermediate
                # FX tensor node in ``forward`` after the declared outputs. If a
                # trailing no-op op (such as ``.to(x.dtype)`` or ``.contiguous()``)
                # returns the same Tensor object as an earlier intermediate node,
                # C++ autograd overwrites the output's ``output_nr_`` with the
                # intermediate slot and routes ``grad_output`` to an unused slot.
                output = tuple(item.clone() for item in output) if ctx.output_is_tuple else output.clone()
            return output

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
            """Rebuild ``SavedState`` and return grads for the positional tensors."""
            saved = SavedState(ctx.saved_tensors, ctx.saved_metadata)
            grad_output: Output = grad_outputs if ctx.output_is_tuple else grad_outputs[0]
            grads = raw_backward(grad_output, saved)

            if not isinstance(grads, tuple):
                raise TypeError("raw backward must return a tuple of grads matching the positional tensors")
            if len(grads) != ctx.n_tensors:
                raise ValueError(f"raw backward returned {len(grads)} grads, expected {ctx.n_tensors}")
            return (*grads, None)

    def wrapper(*tensors: Tensor | None, **attrs: Any) -> Output:
        """Bind positional tensors, then pack keyword-only attrs for ``apply``."""
        bound_tensors = list(tensors)
        attrs = dict(attrs)
        # Autograd fixes backward arity from the actual ``apply`` arguments,
        # so materialize the raw signature's optional tensor slots as well.
        for parameter in positional_parameters[len(bound_tensors) :]:
            if parameter.name in attrs:
                bound_tensors.append(attrs.pop(parameter.name))
            elif parameter.default is not Parameter.empty:
                bound_tensors.append(parameter.default)
            else:
                break
        # Function.forward always runs under no_grad. Opt-in raw pairs that
        # accept ``grad_enabled`` still see the caller's autograd mode.
        if accepts_grad_enabled:
            attrs.setdefault("grad_enabled", torch.is_grad_enabled())
        # Nothing needs a backward, so skip the autograd node. This is not only
        # cheaper: Dynamo cannot bind ``_OpFn.forward`` in inference mode, where
        # the variadic tensors are followed by a non-tensor argument. Inlining it
        # reports ``args = []`` and fails with "failed to bind arguments when
        # attempting to inline", which breaks every ``torch.compile``d forward
        # that runs under ``no_grad``/``inference_mode``. Calling the raw pair
        # directly keeps that path compilable and produces the same values.
        needs_graph = torch.is_grad_enabled() and any(
            isinstance(tensor, Tensor) and tensor.requires_grad for tensor in bound_tensors
        )
        if not needs_graph:
            return raw_forward(*bound_tensors, **attrs)[0]
        return _OpFn.apply(*bound_tensors, attrs)

    return wrapper


@dataclass(frozen=True)
class AllGatherSpec:
    """FSDP2 low-precision parameter all-gather capability declared by an ``OpEntry``.

    An op row's ``all_gather(owner, path, attr, op)`` provider returns an
    ``AllGatherSpec`` when the handle's resolved ``dtype`` supports quantized
    FSDP2 parameter all-gather, or ``None`` to keep ordinary mixed-precision
    all-gather.
    """

    dtype: str
    collect_targets: Callable[[], Sequence[tuple[str, Any]]]
    build_hook: Callable[[Any, str], Any]
    key: Any = None
    reject_unselected_aliases: bool = True


@dataclass
class OpEntry:
    """One registered row.

    Either a raw ``forward`` / ``backward`` pair (the wrapper is generated)
    or an opaque ``wrapper``. ``description`` records stable implementation
    semantics for discovery. Hardware ``requirement`` and software
    ``requires`` are optional and independently participate in resolution.
    ``default`` marks device-specific rows that act as the host default for
    ``(op, variant)`` in registration order. Optional ``all_gather`` declares
    how FSDP2 can gather this op's parameters directly in low precision based
    on the handle's resolved ``dtype`` and kwargs.
    """

    op: str
    variant: str
    impl: str
    description: str = field(kw_only=True)
    forward: Callable | None = None
    backward: Callable | None = None
    wrapper: Callable | None = None
    requirement: KernelRequirement | None = None
    requires: tuple[str, ...] = ()
    default: bool = False
    all_gather: Callable[[Any, str, str, VeomniOp], AllGatherSpec | None] | None = None

    def __post_init__(self) -> None:
        """Validate the raw/wrapper pairing and generate the wrapper if needed."""
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("description must be a non-empty string")
        if not isinstance(self.requires, tuple) or not all(
            isinstance(package, str) and package.strip() for package in self.requires
        ):
            raise TypeError("requires must be a tuple of non-empty import package names")
        if len(set(self.requires)) != len(self.requires):
            raise ValueError("requires must not contain duplicate package names")
        if not isinstance(self.default, bool):
            raise TypeError("default must be a bool")
        if self.all_gather is not None and not callable(self.all_gather):
            raise TypeError("all_gather must be callable or None")
        if self.default and self.requirement is None:
            raise ValueError(
                "default=True requires a device-specific requirement; eager is already the fallback default"
            )
        if (self.forward is None) != (self.backward is None):
            raise ValueError("forward and backward must both be set or both be None")
        if self.forward is None and self.wrapper is None:
            raise ValueError("wrapper is required when raw is None")
        if self.forward is not None and self.wrapper is not None:
            raise ValueError("do not pass wrapper with raw math")
        if self.wrapper is None:
            self.wrapper = _make_autograd_fn(self.forward, self.backward)


def _entry_device(entry: OpEntry) -> str:
    """Return the fourth key for ``entry``."""
    if entry.requirement is None:
        return ANY_DEVICE
    return entry.requirement.device


class OpRegistry:
    """Global ``OpEntry`` table keyed by ``(op, variant, impl, device)``."""

    def __init__(self) -> None:
        """Create an empty registry table."""
        self._entries: dict[tuple[str, str, str, str], OpEntry] = {}

    def _requires_satisfied(self, entry: OpEntry) -> bool:
        """Return whether software package requirements for ``entry`` are satisfied."""
        from ..utils import import_utils

        device = _entry_device(entry)
        for package in entry.requires:
            if device == "mlu" and package == "apex":
                if not import_utils.is_apex_mlu_available():
                    return False
            elif device == "mlu" and package == "liger_kernel":
                if not import_utils.is_liger_kernel_mlu_available():
                    return False
            elif not is_package_available(package):
                return False
        return True

    def _entry_is_available(self, entry: OpEntry) -> bool:
        """Return whether both hardware and software requirements are satisfied."""
        hardware_matches = entry.requirement is None or entry.requirement.matches()
        return hardware_matches and self._requires_satisfied(entry)

    def register(self, entry: OpEntry) -> None:
        """Insert ``entry``. Duplicate ``(op, variant, impl, device)`` keys raise."""
        if not isinstance(entry, OpEntry):
            raise TypeError(f"OP_REGISTRY.register expects OpEntry, got {type(entry).__name__}")

        device = _entry_device(entry)
        key = (entry.op, entry.variant, entry.impl, device)
        if key in self._entries:
            raise ValueError(
                f"Duplicate op registration: op={entry.op!r}, "
                f"variant={entry.variant!r}, impl={entry.impl!r}, device={device!r}"
            )
        self._entries[key] = entry

    def _select_entry(self, op: str, variant: str, impl: str, device: str) -> OpEntry | None:
        """Select the device override, falling back to the device-agnostic row."""
        entry = self._entries.get((op, variant, impl, device))
        if entry is not None:
            return entry
        return self._entries.get((op, variant, impl, ANY_DEVICE))

    def resolve(self, op: str, variant: str, impl: str | None = None) -> OpEntry:
        """Return the row for ``(op, variant, impl)`` on this device.

        When ``impl`` is ``None``, selects ``self.default_impl(op, variant)``
        for the active device first. Looks up
        ``(op, variant, impl, current_device)``, then ``ANY_DEVICE``. Unknown
        triples raise ``KeyError``. A row that exists only for other devices,
        whose hardware ``requirement`` does not match, or whose software
        ``requires`` are missing raises ``RuntimeError``.
        """
        device = get_device_type()
        if impl is None:
            impl = self.default_impl(op, variant, device=device)
        entry = self._select_entry(op, variant, impl, device)
        if entry is None:
            devices = [
                entry_device
                for (entry_op, entry_variant, entry_impl, entry_device) in self._entries
                if entry_op == op and entry_variant == variant and entry_impl == impl
            ]
            if devices:
                raise RuntimeError(
                    f"Op {op!r} variant={variant!r} impl={impl!r} "
                    f"is not registered for device {device!r} (have {sorted(devices)})"
                )
            raise KeyError(
                f"Unknown op {op!r} variant={variant!r} impl={impl!r} "
                f"(registered impls: {self.list_registered(op, variant)})"
            )
        if entry.requirement is not None:
            try:
                entry.requirement.check()
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Op {op!r} variant={variant!r} impl={impl!r} requirement is not satisfied: {exc}"
                ) from exc
        missing_packages = tuple(package for package in entry.requires if not is_package_available(package))
        if missing_packages:
            packages = ", ".join(repr(package) for package in missing_packages)
            raise RuntimeError(
                f"Op {op!r} variant={variant!r} impl={impl!r} requires unavailable package(s): {packages}"
            )
        return entry

    def list_registered(self, op: str, variant: str) -> list[str]:
        """Return unique registered impl names for ``(op, variant)``."""
        seen: list[str] = []
        for entry_op, entry_variant, impl, _device in self._entries:
            if entry_op == op and entry_variant == variant and impl not in seen:
                seen.append(impl)
        return seen

    def list_available(self, op: str, variant: str) -> list[str]:
        """Return impl names whose hardware and optional packages are available."""
        device = get_device_type()
        seen: list[str] = []
        for (entry_op, entry_variant, impl, entry_device), entry in self._entries.items():
            if entry_op != op or entry_variant != variant:
                continue
            if entry_device not in (device, ANY_DEVICE):
                continue
            if entry is not self._select_entry(op, variant, impl, device):
                continue
            if not self._entry_is_available(entry):
                continue
            if impl not in seen:
                seen.append(impl)
        return seen

    def list_entries(self, op: str, variant: str) -> list[OpEntry]:
        """Return every registered row for ``(op, variant)``.

        Device-specific rows are kept distinct, so the same implementation
        name can appear more than once with different requirements.
        """
        return [
            entry
            for (entry_op, entry_variant, _impl, _device), entry in self._entries.items()
            if entry_op == op and entry_variant == variant
        ]

    def default_impl(self, op: str, variant: str, *, device: str | None = None) -> str:
        """Return the default impl name for ``(op, variant)`` on ``device``.

        Checks ``default=True`` rows for ``device`` in registration order,
        returning the first whose hardware and software requirements are
        satisfied. Returns ``eager`` when no default candidate is available,
        independent of registration order. Explicit implementations are
        validated by ``resolve`` and never fall back.
        """
        if device is None:
            device = get_device_type()
        entries = self.list_entries(op, variant)
        if not entries:
            raise KeyError(f"Unknown op {op!r} variant={variant!r}")

        for entry in entries:
            if _entry_device(entry) == device and entry.default and self._entry_is_available(entry):
                return entry.impl
        return "eager"


OP_REGISTRY = OpRegistry()


def register_op(
    op: str,
    variant: str,
    impl: str,
    forward: Callable | None = None,
    backward: Callable | None = None,
    *,
    description: str,
    wrapper: Callable | None = None,
    requirement: KernelRequirement | None = None,
    requires: tuple[str, ...] = (),
    default: bool = False,
    all_gather: Callable[[Any, str, str, VeomniOp], AllGatherSpec | None] | None = None,
) -> None:
    """Register one row on ``OP_REGISTRY``.

    Pass a raw pair or an opaque ``wrapper``, not both. ``description`` is
    required discovery metadata and should describe stable implementation
    semantics rather than duplicating hardware constraints.
    ``requirement.device`` (or ``ANY_DEVICE``) is the fourth key.
    ``requires`` lists import package names checked without importing them.
    ``default=True`` marks a device-specific row as a host default candidate
    in registration order. ``resolve_op`` resolves ``impl=None`` through
    ``default_impl(op, variant)``. ``all_gather`` optionally declares an
    FSDP2 low-precision parameter all-gather provider for this row.
    """
    OP_REGISTRY.register(
        OpEntry(
            op=op,
            variant=variant,
            impl=impl,
            description=description,
            forward=forward,
            backward=backward,
            wrapper=wrapper,
            requirement=requirement,
            requires=requires,
            default=default,
            all_gather=all_gather,
        )
    )


def resolve_op(op: str, variant: str, impl: str | None = None) -> OpEntry:
    """Look up ``(op, variant, impl)`` in ``OP_REGISTRY``."""
    return OP_REGISTRY.resolve(op, variant, impl)


@dataclass
class SiteOverride:
    """Regex override for a subset of sites within one op family."""

    site: str
    name: str | None = None
    kwargs: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self._pattern = re.compile(self.site)

    def matches(self, site: str) -> bool:
        """Return whether ``site`` matches this override pattern."""
        return self._pattern.fullmatch(site) is not None


@dataclass
class OpsSelection:
    """Per-site op selection: default row name, row kwargs, and optional site overrides."""

    name: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)
    overrides: list[SiteOverride] = field(default_factory=list)

    def resolve(
        self,
        site: str | None = None,
        *,
        default_name: str | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Resolve ``(impl, kwargs)`` for ``site``, applying matching overrides in order.

        When ``self.name`` is ``None``, ``default_name`` supplies the resolved host
        default row so an override that switches to a different row resets inherited
        kwargs while an override targeting the same row merges them.
        """
        name = self.name if self.name is not None else default_name
        kwargs = dict(self.kwargs)
        if not self.overrides or site is None:
            return name, kwargs
        for rule in self.overrides:
            if not rule.matches(site):
                continue
            if rule.name is not None and rule.name != name:
                name = rule.name
                kwargs = dict(rule.kwargs or {})
            else:
                if rule.name is not None:
                    name = rule.name
                if rule.kwargs:
                    kwargs.update(rule.kwargs)
        return name, kwargs

    def all_impls(self) -> list[str | None]:
        """Every row name reachable from the default or any override."""
        seen: list[str | None] = [self.name]
        for rule in self.overrides:
            if rule.name is not None and rule.name not in seen:
                seen.append(rule.name)
        return seen

    @classmethod
    def from_config_value(cls, raw: Any) -> OpsSelection:
        """Accept a bare row name, an ``OpsSelection``, or a YAML mapping."""
        if raw is None:
            return cls()
        if isinstance(raw, str):
            return cls(name=raw)
        if isinstance(raw, OpsSelection):
            return raw
        selection = cls(
            name=raw.get("name"),
            kwargs=dict(raw.get("kwargs") or {}),
            overrides=[
                SiteOverride(**item) if isinstance(item, dict) else item for item in raw.get("overrides") or ()
            ],
        )
        # Compare normalized selections: omitted kwargs and an empty dict are equivalent.
        variants = {}
        for variant, value in raw.get("_variants", {}).items():
            branch = cls.from_config_value(value)
            if branch != selection:
                variants[variant] = branch
        if variants:
            return _VariantOpsSelection(selection.name, selection.kwargs, selection.overrides, _variants=variants)
        return selection


@dataclass
class _VariantOpsSelection(OpsSelection):
    """Only split selections add a field to the serialized checkpoint."""

    _variants: dict[str, OpsSelection] = field(kw_only=True)

    def all_impls(self) -> list[str | None]:
        """List the implementations used by the base selection and its variants."""
        names = super().all_impls()
        for selection in self._variants.values():
            names.extend(name for name in selection.all_impls() if name not in names)
        return names


def _kwargs_cache_key(kwargs: dict[str, Any]) -> tuple | None:
    """Return a hashable intern key for immutable ``kwargs``, or ``None`` to bypass interning."""
    if not kwargs:
        return ()
    try:
        key = tuple(sorted(kwargs.items()))
        hash(key)
    except TypeError:
        return None
    return key


class VeomniOp:
    """Local handle for one ``(op, variant, impl)`` row plus optional row kwargs.

    Interned by ``(op, variant, impl, kwargs)`` when ``kwargs`` are hashable
    (immutable); handles with mutable or unhashable kwargs bypass interning so
    later mutations cannot poison cached handles. Always calls ``entry.wrapper``.
    Compound Functions must use ``resolve_op(...).forward`` / ``.backward``, not
    this handle.
    """

    _intern: dict[tuple[str, str, str, tuple], VeomniOp] = {}

    def __new__(
        cls,
        op: str,
        variant: str,
        impl: str | OpsSelection | None = None,
        *,
        site: str | None = None,
    ):
        """Return the interned handle for the resolved row and its kwargs."""
        kwargs: dict[str, Any] = {}
        # Some models read the checkpoint mapping directly, without argument normalization.
        if isinstance(impl, _VariantOpsSelection) and op == "kv_round":
            impl = impl._variants.get(variant, impl)
        if isinstance(impl, OpsSelection):
            default_name = OP_REGISTRY.default_impl(op, variant) if impl.name is None else None
            impl, kwargs = impl.resolve(site, default_name=default_name)
        kwargs_key = _kwargs_cache_key(kwargs)
        if impl is not None and kwargs_key is not None:
            cached = cls._intern.get((op, variant, impl, kwargs_key))
            if cached is not None:
                return cached
        entry = resolve_op(op, variant, impl)
        if kwargs_key is not None:
            key = (op, variant, entry.impl, kwargs_key)
            cached = cls._intern.get(key)
            if cached is not None:
                return cached
        instance = super().__new__(cls)
        instance.op = op
        instance.variant = variant
        instance.impl = entry.impl
        instance.kwargs = kwargs
        instance._entry = entry
        if kwargs_key is not None:
            cls._intern[(op, variant, entry.impl, kwargs_key)] = instance
        return instance

    def __init__(
        self,
        op: str,
        variant: str,
        impl: str | OpsSelection | None = None,
        *,
        site: str | None = None,
    ):
        """Resolve the registry row and intern this handle."""
        return None

    def __copy__(self):
        """Interned handles are identity-copied."""
        return self

    def __deepcopy__(self, memo):
        """Interned handles are shared across deepcopy, including nn.Module clones."""
        memo[id(self)] = self
        return self

    def __reduce__(self):
        """Rebuild through the interned row and its kwargs rather than a bare ``__new__``."""
        if self.kwargs:
            return (VeomniOp, (self.op, self.variant, OpsSelection(name=self.impl, kwargs=self.kwargs)))
        return (VeomniOp, (self.op, self.variant, self.impl))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call ``entry.wrapper``. Handle kwargs override call-site kwargs."""
        if self._entry.wrapper is None:
            raise RuntimeError(f"VeomniOp({self.op!r}, {self.variant!r}, {self.impl!r}) has no wrapper")
        if not self.kwargs:
            return self._entry.wrapper(*args, **kwargs)
        return self._entry.wrapper(*args, **{**kwargs, **self.kwargs})

    @property
    def entry(self) -> OpEntry:
        """The resolved ``OpEntry`` for this handle."""
        return self._entry

    def __repr__(self) -> str:
        """Return ``VeomniOp(op=..., variant=..., impl=...)``."""
        if self.kwargs:
            return f"VeomniOp(op={self.op!r}, variant={self.variant!r}, impl={self.impl!r}, kwargs={self.kwargs!r})"
        return f"VeomniOp(op={self.op!r}, variant={self.variant!r}, impl={self.impl!r})"
