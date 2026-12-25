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

"""Host-resident optimizer state shared by the swap optimizers.

An optimizer whose state lives in host memory keeps every state tensor of the
run there (pinned by default) and streams one budget-sized batch at a time to
the device. The placement logic is identical across algorithms; only the state
keys and the update math differ, so this module owns the former:

* one host buffer per state key, per parameter;
* one device shell whose (untyped) storage is released between uses;
* the parameter -> param-group map and the per-parameter state byte size;
* the stream, batch-budget and deferred-free machinery.

``state_dict`` stays on the concrete optimizer because the exported key sets
differ (``step`` only exists for AdamW). ``load_state_dict`` is shared: the
host buffers are filled directly, and a small hook consumes non-host keys.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Iterable, Sequence

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor

from ..utils import logging
from ..utils.device import (
    STREAM_DEVICE_TYPES,
    create_stream,
    get_current_stream,
    get_device_id,
    get_device_type,
    get_torch_device,
    switch_to_specified_stream,
)
from ..utils.dtensor_utils import rewrap_dtensor_local


logger = logging.get_logger(__name__)


def _to_local(tensor: Tensor) -> Tensor:
    """Return the local shard of a DTensor, or the tensor itself otherwise."""
    if isinstance(tensor, DTensor):
        return tensor.to_local()
    return tensor


def _storage_nbytes(tensor: Tensor) -> int:
    return tensor.untyped_storage().nbytes()


# Effectively unlimited budget: used when free device memory cannot be
# determined, or on CPU where there is no accelerator memory to budget, so all
# states are swapped in a single batch.
_INFINITE_BUDGET = 1 << 62


class HostStateMixin:
    """Swap machinery for an optimizer whose state lives in host memory.

    The mixin assumes the concrete optimizer sets ``self._state_keys`` before it
    calls ``_init_states()``, and that ``self.param_groups`` / ``self.state``
    exist (i.e. ``Optimizer.__init__`` has already run).

    Peak device memory is ``params + grads + one batch of state`` plus whatever
    the update math keeps alive, because a batch's device storages are released
    before the next batch is swapped in.
    """

    # ---------------------------------------------------------------- setup

    def _setup_host_state(self, *, device_memory_fraction: float, pin_memory: bool) -> None:
        self.device_memory_fraction = float(device_memory_fraction)
        # Resolve the backend before the pinning gate: pinning is only
        # meaningful when an accelerator backend exists.
        self._device_type = get_device_type()
        # Pinned host buffers need an accelerator backend (``async_offload`` gates
        # pinning the same way); a host with no accelerator cannot serve it.
        self.pin_memory = bool(pin_memory) and self._device_type != "cpu"

        # Two copy streams so H2D and D2H overlap instead of serializing on one
        # stream. Only the backends whose stream/event API has been exercised
        # take this path.
        self._use_streams = self._device_type in STREAM_DEVICE_TYPES
        self._in_stream: Any | None = create_stream() if self._use_streams else None
        self._out_stream: Any | None = create_stream() if self._use_streams else None

        self._host_states: dict[Tensor, dict[str, Tensor]] = {}
        self._device_states: dict[Tensor, dict[str, Tensor]] = {}
        # Pristine DTensor shells per state key. ``state[p][key]`` is rebound to
        # its host buffer by ``_bind_host_states`` for DCP, so compute reads the
        # shell here instead of the (possibly rebound) live state entry.
        self._device_shells: dict[Tensor, dict[str, Tensor]] = {}
        self._swap_in_events: dict[Tensor, Any] = {}
        # Storages with an in-flight D2H on ``_out_stream``; freed only after the
        # stream drains.
        self._pending_free: list[Tensor] = []
        self._group_by_param: dict[Tensor, dict[str, Any]] = {}
        self._param_bytes: dict[Tensor, int] = {}
        self._last_free_bytes: int | None = None

    def _alloc_host_buffer(self, local_shard: Tensor) -> Tensor:
        """Zero-initialized host buffer for one state shard.

        Page-locked host memory is a finite machine resource: on exhaustion the
        optimizer degrades to pageable buffers once -- the same fallback
        ``async_offload`` uses -- instead of failing the whole run at build time.
        Backends that cannot pin at all report that differently (``RuntimeError``
        for a failed allocation, ``NotImplementedError``/``TypeError`` for an
        unsupported call), so all three fall back here.
        """
        shape = tuple(local_shard.shape)
        try:
            return torch.zeros(shape, dtype=local_shard.dtype, device="cpu", pin_memory=self.pin_memory)
        except (RuntimeError, NotImplementedError, TypeError):
            if not self.pin_memory:
                raise
            logger.warning_rank0(
                "Pinned host allocation for optimizer states failed (page-locked memory "
                "exhausted?); continuing with pageable host buffers."
            )
            self.pin_memory = False
            return torch.zeros(shape, dtype=local_shard.dtype, device="cpu", pin_memory=False)

    def _init_states(self) -> None:
        """Migrate every trainable parameter's state to host buffers."""
        # Precompute per-step invariants first: ``_ensure_param_state`` reads the
        # param-to-group map, and the per-param state sizes never change during
        # training (they are derived from the parameter, not from its state).
        self._group_by_param = {}
        self._param_bytes = {}
        for group in self.param_groups:
            for p in group["params"]:
                self._group_by_param[p] = group
                local_shard = _to_local(p)
                self._param_bytes[p] = local_shard.numel() * local_shard.element_size() * len(self._state_keys)

        # Frozen parameters get their state on the first step that sees a
        # gradient, as stock optimizers do (see ``_ensure_param_state``). Meta
        # parameters have no storage to swap, so leave them to materialization.
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad and not p.is_meta:
                    self._ensure_param_state(p)

    def _ensure_param_state(self, p: Tensor) -> None:
        """Allocate ``p``'s host/device state if it has none yet.

        Stock optimizers create state when a parameter first receives a gradient,
        so a parameter that is frozen at construction (and later unfrozen) must
        get its buffers on that first step, not at construction. Allocation
        happens once per parameter; when it fires from ``step()`` it briefly
        materializes one local shard on the device (``empty_like``) and frees
        that storage again immediately.
        """
        if p in self._host_states:
            return

        host_state: dict[str, Tensor] = {}
        device_state: dict[str, Tensor] = {}
        shells: dict[str, Tensor] = {}
        for key in self._state_keys:
            # Only shape/dtype/placements are taken from this DTensor; the
            # zero-filled storage is freed immediately below, so skip the fill.
            dtensor = torch.empty_like(p)
            self.state[p][key] = dtensor
            local_shard = _to_local(dtensor)
            host_state[key] = self._alloc_host_buffer(local_shard)
            device_state[key] = local_shard
            shells[key] = dtensor
            local_shard.untyped_storage().resize_(0)

        self._host_states[p] = host_state
        self._device_states[p] = device_state
        self._device_shells[p] = shells
        self._on_state_created(p)

    def _on_state_created(self, p: Tensor) -> None:
        """Hook for state entries that are not host-backed tensors (e.g. ``step``)."""

    # ----------------------------------------------------------- checkpoint

    def _bind_host_states(self) -> None:
        """Rebind every state holder to its live host buffer for DCP to read.

        The DTensor shells keep their mesh/placements; their local becomes the
        host buffer, so DCP never materializes state on the accelerator.
        """
        for p in self._host_states:
            self._bind_param_host_state(p)

    def _bind_param_host_state(self, p: Tensor) -> None:
        """Rebind one parameter's state holders to its live host buffers."""
        for key, host_tensor in self._host_states[p].items():
            holder = self._device_shells[p][key]
            if isinstance(holder, DTensor):
                self.state[p][key] = rewrap_dtensor_local(
                    host_tensor,
                    mesh=holder.device_mesh,
                    placements=holder.placements,
                    shape=torch.Size(holder.shape),
                    stride=holder.stride(),
                )
            else:
                self.state[p][key] = host_tensor

    def _load_host_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state into the host buffers without staging it on device.

        Shared by every host-state optimizer. The concrete class supplies the
        differences through small hooks: structural group options, non-host keys
        (AdamW's ``step``), and per-parameter reset.

        As in ``torch.optim.Optimizer``, the checkpoint *replaces* the state: a
        parameter it does not carry goes back to zero state instead of keeping
        this optimizer instance's history.
        """
        groups = self.param_groups
        saved_groups = state_dict["param_groups"]
        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        # Checkpoint ids are the integer keys ``Optimizer.state_dict`` assigns;
        # they map onto this run's parameter objects by group position.
        id_map: dict[int, Tensor] = {}
        for group, saved_group in zip(groups, saved_groups):
            if len(group["params"]) != len(saved_group["params"]):
                raise ValueError(
                    "loaded state dict contains a parameter group that doesn't match the optimizer's group"
                )
            self._validate_load_group(group, saved_group)
            id_map.update(zip(saved_group["params"], group["params"]))

        # Validate every host-backed shape before mutating param groups or copying
        # any host buffer, so a bad checkpoint leaves the live optimizer untouched.
        for key, value in state_dict["state"].items():
            p = id_map.get(key)
            if p is None or not isinstance(value, dict):
                continue
            for state_key in self._state_keys:
                loaded = value.get(state_key)
                if not isinstance(loaded, Tensor):
                    continue
                host_state = self._host_states.get(p)
                expected = host_state[state_key].shape if host_state is not None else _to_local(p).shape
                local = _to_local(loaded).shape
                if local != expected:
                    raise ValueError(
                        f"optimizer state {state_key!r} has shape {tuple(local)} in the checkpoint but "
                        f"{tuple(expected)} here; DCP should reshard before this point."
                    )

        for group, saved_group in zip(groups, saved_groups):
            group.update(self._load_group_options(saved_group))

        loaded_keys: dict[Tensor, set[str]] = {}
        loaded_params: set[Tensor] = set()
        for key, value in state_dict["state"].items():
            p = id_map.get(key)
            if p is None or not isinstance(value, dict):
                continue
            # A parameter absent from the checkpoint still gets an entry from the
            # flattened loader carrying only empty dicts; judge presence by values.
            if any(isinstance(v, (Tensor, int, float)) for v in value.values()):
                loaded_params.add(p)
            loaded_keys[p] = self._load_param_state(p, value)

        # ``torch.optim.Optimizer.load_state_dict`` installs a fresh state mapping,
        # so an unseen parameter (or a host key omitted from a partial entry)
        # carries no history there; reset ours to match.
        for p, host_state in self._host_states.items():
            restored = loaded_keys.get(p, set())
            for state_key, host_tensor in host_state.items():
                if state_key not in restored:
                    host_tensor.zero_()
            if p not in loaded_params:
                self._reset_param_history(p)

        self._bind_host_states()

    def _load_param_state(self, p: Tensor, value: dict[str, Any]) -> set[str]:
        """Copy one parameter's checkpoint state into its host buffers.

        Returns the set of host state keys copied from ``value``.
        """
        host_state = self._host_states.get(p)
        if host_state is None:
            # An entry whose values are all empty dicts marks a parameter absent
            # from the checkpoint (the flattened loader reconstructs it that way).
            if not any(k in self._state_keys and isinstance(v, Tensor) for k, v in value.items()):
                return set()
            # The checkpoint carries state for a parameter this optimizer was built
            # with frozen. Stock ``load_state_dict`` restores it regardless of
            # ``requires_grad``, so allocate the host buffers first.
            self._ensure_param_state(p)
            host_state = self._host_states[p]
        restored: set[str] = set()
        for key, loaded in value.items():
            if isinstance(loaded, DTensor):
                loaded = _to_local(loaded)
            if self._load_extra_state_key(p, key, loaded):
                continue
            if key in host_state and isinstance(loaded, Tensor):
                if loaded.shape != host_state[key].shape:
                    raise ValueError(
                        f"optimizer state {key!r} has shape {tuple(loaded.shape)} in the checkpoint but "
                        f"{tuple(host_state[key].shape)} here; DCP should reshard before this point."
                    )
                host_state[key].copy_(loaded.detach().to(host_state[key].device))
                restored.add(key)
        return restored

    def _validate_load_group(self, group: dict[str, Any], saved_group: dict[str, Any]) -> None:
        """Hook: reject a checkpoint whose structural group options differ."""

    def _load_group_options(self, saved_group: dict[str, Any]) -> dict[str, Any]:
        """Hook: group options to merge from the checkpoint (``params`` excluded)."""
        return {k: v for k, v in saved_group.items() if k != "params"}

    def _load_extra_state_key(self, p: Tensor, key: str, loaded: Any) -> bool:
        """Hook: consume a non-host state key. Return ``True`` when handled."""
        return False

    def _reset_param_history(self, p: Tensor) -> None:
        """Hook: reset non-host history for a parameter absent from the checkpoint."""

    def swap_all_to_device(self) -> None:
        """Swap in every parameter's states to the device (tests only)."""
        self._release_pending_storages()
        for p, host_state in self._host_states.items():
            for key, host_tensor in host_state.items():
                local_shard = self._device_states[p][key]
                if _storage_nbytes(local_shard) == 0:
                    local_shard.untyped_storage().resize_(host_tensor.numel() * host_tensor.element_size())
                local_shard.copy_(host_tensor)

    def swap_all_to_host(self) -> None:
        """Copy every parameter's states to host and free device storage."""
        self._release_pending_storages()
        for p, host_state in self._host_states.items():
            for key, host_tensor in host_state.items():
                local_shard = self._device_states[p][key]
                if _storage_nbytes(local_shard) == 0:
                    continue
                host_tensor.copy_(local_shard)
                local_shard.untyped_storage().resize_(0)

    # ---------------------------------------------------------- step pieces

    def _device_free_bytes(self) -> int:
        """Bytes this process can still allocate on the device.

        Driver-level free (``mem_get_info``) plus the allocator's cached-but-unused
        blocks (``reserved - allocated``).
        """
        device = get_torch_device()
        try:
            free, _total = device.mem_get_info()
            cached = int(device.memory_reserved()) - int(device.memory_allocated())
            return int(free) + max(cached, 0)
        except (AttributeError, RuntimeError, NotImplementedError):
            try:
                total = int(device.get_device_properties(get_device_id()).total_memory)
                return total - int(device.memory_allocated())
            except (AttributeError, RuntimeError, NotImplementedError):
                pass
        logger.warning_once(
            "Host-state optimizer could not determine free device memory; swapping every state in at once. "
            "Peak device memory is then unbounded by state_offload_device_memory_fraction."
        )
        return _INFINITE_BUDGET  # pragma: no cover

    def _batch_budget_bytes(self, params: Sequence[Tensor] | None = None) -> int:
        """Bytes of optimizer state swapped in per batch.

        The fraction is applied to the live free device memory; the rest is
        headroom for the step's own temporaries. ``_swap_in_batch`` passes the
        not-yet-processed ``params`` so a test (or a future subclass) can force
        a batch size from them; the default ignores the argument.
        """
        if self._device_type == "cpu":
            return _INFINITE_BUDGET
        free = self._device_free_bytes()
        self._last_free_bytes = free
        if free >= _INFINITE_BUDGET:
            # ``_device_free_bytes`` already warned that the bound is gone; a
            # fraction of an "infinite" number is still meant to be unbounded.
            return _INFINITE_BUDGET
        return max(int(free * self.device_memory_fraction), 0)

    def _budget_advice(self, param_bytes: int, free: int | None = None) -> str:
        """Remediation sentence for a parameter whose state exceeds the batch budget.

        The budget is a fraction of the free device memory, so the same parameter
        can be admissible at a larger fraction; only when free memory itself
        cannot hold it does the advice switch to shrinking the per-rank state.
        """
        if free is None:
            free = self._device_free_bytes()
        if free >= _INFINITE_BUDGET:
            return ""
        if free > 0 and param_bytes <= free:
            # Round upward to two decimals so the recommended fraction actually
            # admits ``param_bytes`` under ``int(free * fraction)``.
            recommended = math.ceil((param_bytes * 100) / free) / 100
            if recommended < 1.0 and int(free * recommended) < param_bytes:
                recommended = min(1.0, round(recommended + 0.01, 2))
            return f" Raise model.optimizer.state_offload_device_memory_fraction to at least {recommended:.2f}."
        return (
            " Even a fraction of 1.0 does not fit it: reduce the per-rank state size "
            "(more FSDP sharding, fewer experts per rank)."
        )

    def _release_pending_storages(self) -> None:
        """Release device storages whose host copies have finished."""
        if not self._pending_free:
            return
        if self._use_streams:
            self._out_stream.synchronize()
        for local_shard in self._pending_free:
            if _storage_nbytes(local_shard) != 0:
                local_shard.untyped_storage().resize_(0)
        self._pending_free.clear()

    def _swap_in_param(self, p: Tensor) -> None:
        """Copy ``p``'s states from host to device (caller owns the stream context)."""
        host_state = self._host_states[p]
        for key, host_tensor in host_state.items():
            local_shard = self._device_states[p][key]
            if _storage_nbytes(local_shard) == 0:
                local_shard.untyped_storage().resize_(host_tensor.numel() * host_tensor.element_size())
            local_shard.copy_(host_tensor, non_blocking=self._use_streams)
        if self._use_streams:
            self._swap_in_events[p] = get_current_stream().record_event()

    def _swap_out_param(self, p: Tensor) -> None:
        """Queue a device->host copy and defer the storage free (caller owns the stream)."""
        for key, host_tensor in self._host_states[p].items():
            local_shard = self._device_states[p][key]
            if _storage_nbytes(local_shard) == 0:
                continue
            host_tensor.copy_(local_shard, non_blocking=self._use_streams)
            self._pending_free.append(local_shard)

    def _swap_out_param_on_out_stream(self, p: Tensor) -> None:
        """Swap ``p`` back to host on the out stream, after the compute stream is done."""
        if not self._use_streams:
            self._swap_out_param(p)
            return
        compute_stream = get_current_stream()
        with switch_to_specified_stream(self._out_stream):
            get_current_stream().wait_stream(compute_stream)
            self._swap_out_param(p)

    def _wait_swapped_in(self, p: Tensor) -> None:
        event = self._swap_in_events.pop(p, None)
        if event is not None:
            get_current_stream().wait_event(event)

    def _swap_batches(self, params: Sequence[Tensor]) -> Iterable[list[Tensor]]:
        """Yield memory-budgeted batches of ``params`` in their original order."""
        index = 0
        while index < len(params):
            end = self._swap_in_batch(params, index)
            yield list(params[index:end])
            index = end

    def _swap_in_batch(self, params: Sequence[Tensor], index: int) -> int:
        """Swap ``params[index:]`` in to the device up to the memory budget.

        Returns the exclusive end index of the swapped-in range. The caller
        consumes exactly those parameters before asking for the next batch, so
        peak device state stays bounded by the budget.
        """
        self._release_pending_storages()
        stream_context = switch_to_specified_stream(self._in_stream) if self._use_streams else nullcontext()
        bytes_moved = 0
        self._last_free_bytes = None
        budget = self._batch_budget_bytes(params[index:])
        with stream_context:
            while index < len(params):
                param_bytes = self._param_bytes[params[index]]
                if bytes_moved != 0 and bytes_moved + param_bytes > budget:
                    break
                # bytes_moved == 0 marks the batch's first parameter: it must
                # fit within the budget or the batch cannot start at all. Empty
                # shards (uneven EP/FSDP sharding) move zero bytes and leave
                # this check armed for the next real parameter.
                if bytes_moved == 0 and param_bytes > budget:
                    # Hard failure, no silent over-budget swap: the budget is the
                    # only thing bounding peak device state, and exceeding it just
                    # moves the OOM into the update math where it is harder to
                    # attribute. The budget is a fraction of *free* memory, so the
                    # same parameter can be admissible at a larger fraction; say
                    # which one, when the free memory can actually hold it.
                    raise RuntimeError(
                        "State offload could not fit one parameter's state on device: "
                        f"{param_bytes / 2**30:.2f} GiB needed, {budget / 2**30:.2f} GiB budgeted "
                        f"(state_offload_device_memory_fraction={self.device_memory_fraction})."
                        + self._budget_advice(param_bytes, free=self._last_free_bytes)
                    )
                self._swap_in_param(params[index])
                bytes_moved += param_bytes
                index += 1
        return index
