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

"""FSDP2 meta-device adapter weight loading + init for the native LoRA stack.

Native replacements for the ``peft``-based helpers previously in
``veomni/utils/lora_utils.py``:

* :func:`build_lora_key_overrides` — bare base-key -> wrapped-FQN map so a base
  checkpoint loads into ``...base_layer.weight`` destinations.
* :func:`load_lora_weights` — every rank reads the PEFT-format adapter file.
* :func:`rank0_load_and_broadcast_lora_weights` — rank-0 reads then broadcasts.
* :func:`init_lora_parameter` — post-load kaiming/zero init for un-loaded LoRA
  params, with a missing-name-set guard that prevents clobbering loaded weights.

All adapter files are read natively (safetensors / torch), never via ``peft``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from ..distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from ..models.checkpoint.weights import _dispatch_parameter
from ..utils import logging
from ..utils.device import get_device_type
from .state_dict import (
    collect_lora_adapter_parameters,
    collect_optional_lora_embedding_parameters,
    insert_adapter_name,
    is_adapter_lora_key,
    load_adapter_state_dict,
)


if TYPE_CHECKING:
    from transformers import PreTrainedModel

    from ..distributed.parallel_plan import ParallelPlan

logger = logging.get_logger(__name__)

_DEFAULT_ADAPTER = "default"


def _is_moe_lora_wrapper(module: nn.Module) -> bool:
    """True for either MoE-LoRA wrapper flavour (lazy import; False pre-Phase-2)."""
    try:
        from .moe_layers import is_lora_moe_experts
    except Exception:
        return False
    return is_lora_moe_experts(module)


def build_lora_key_overrides(model: nn.Module) -> dict[str, str]:
    """Map bare base-model param names to their wrapped ``base_layer`` FQNs.

    When a base checkpoint is loaded into a LoRA-wrapped model, each target
    ``nn.Linear`` is replaced by a :class:`~veomni.lora.layers.LoraLinear`
    storing the original weight under ``base_layer``. This produces the
    remapping so callers can translate checkpoint keys, e.g.::

        "layers.0.self_attn.q_proj.weight"
        -> "base_model.model.layers.0.self_attn.q_proj.base_layer.weight"

    MoE-LoRA wrappers lift a bare fused ``nn.Parameter`` under
    ``<spec>.base_layer.weight`` and mark the holder ``_is_bare_param_holder``
    so the source key carries no ``.weight`` suffix.
    """
    overrides: dict[str, str] = {}
    for fqn, module in model.named_modules():
        if not hasattr(module, "base_layer"):
            continue
        inner = fqn[len("base_model.model.") :] if fqn.startswith("base_model.model.") else fqn
        inner_dot = inner + ("." if inner else "")
        wrap_dot = fqn + ("." if fqn else "") + "base_layer."
        if getattr(module.base_layer, "_is_bare_param_holder", False):
            overrides[inner] = wrap_dot + "weight"
            continue
        for pname, _ in module.base_layer.named_parameters():
            overrides[inner_dot + pname] = wrap_dot + pname
        for bname, _ in module.base_layer.named_buffers():
            overrides[inner_dot + bname] = wrap_dot + bname
    return overrides


def make_peft_key_mapper(model: nn.Module, is_peft_model: bool) -> Callable[[str], str]:
    """Return a fn mapping a *bare* base-model FQN to its live-model destination.

    Centralises the checkpoint-key remap every weight loader
    (:func:`~veomni.models.checkpoint.weights.load_model_weights` /
    ``load_model_weights_ep_sharded`` / ``rank0_load_and_broadcast_weights``)
    needs when a base checkpoint is loaded into a LoRA-wrapped model:

    * ``is_peft_model=False`` -> identity (the checkpoint key is already the
      live-model key).
    * ``is_peft_model=True``  -> :func:`build_lora_key_overrides` remap (wrapped
      targets go to ``...base_layer.weight``) with a plain ``base_model.model.``
      prefix fallback for un-wrapped params.

    Apply it *after* ``maybe_convert_checkpoint_tensor`` so converter-produced
    merged keys (e.g. the Qwen3-MoE per-expert -> fused ``...experts.gate_up_proj``)
    also flow through the ``base_layer.weight`` rename when their experts module is
    wrapped by ``LoraSharedExperts`` / ``LoraIndependentExperts``.
    """
    if not is_peft_model:
        return lambda bare_name: bare_name
    overrides = build_lora_key_overrides(model)
    return lambda bare_name: overrides.get(bare_name, "base_model.model." + bare_name)


def _expected_on_disk_shape(
    model: nn.Module,
    name: str,
    param: nn.Parameter,
    parallel_plan: ParallelPlan | None,
) -> tuple[int, ...]:
    """Return the exact on-disk shape expected for ``name`` (accounting for EP dim-0 sharding)."""
    orig_shape = tuple(param.data.shape)
    if parallel_plan is None:
        return orig_shape
    shard_group = parallel_plan._get_shard_parameter_groupname(name)
    if not shard_group or parallel_plan.is_persistent_parameter(name) or not orig_shape:
        return orig_shape

    para_size = 1
    spec_info = getattr(param, "spec_info", None) or (getattr(model, "_fqn2spec_info", None) or {}).get(name)
    if spec_info is not None and getattr(spec_info, "para_name", None) == shard_group:
        from torch.distributed.tensor import Shard

        if (
            isinstance(getattr(spec_info, "placement", None), Shard)
            and getattr(spec_info, "para_mesh", None) is not None
        ):
            para_size = int(spec_info.para_mesh.size(-1))
    elif is_parallel_state_initialized():
        ps = get_parallel_state()
        if ps.extra_parallel_enabled(shard_group):
            para_size = int(ps.extra_parallel_sizes[shard_group])
    return (orig_shape[0] * para_size, *orig_shape[1:])


def validate_lora_adapter_state_dict(
    model: nn.Module,
    remapped_sd: Mapping[str, torch.Tensor | tuple[int, ...] | torch.Size],
    *,
    adapter_name: str = _DEFAULT_ADAPTER,
    parallel_plan: ParallelPlan | None = None,
) -> None:
    """Validate remapped adapter keys and shapes before mutating ``model``."""
    required = collect_lora_adapter_parameters(model, adapter_name=adapter_name)
    optional = collect_optional_lora_embedding_parameters(model, adapter_name=adapter_name)
    allowed = {**optional, **required}
    unexpected = sorted(set(remapped_sd) - set(allowed))
    missing = sorted(set(required) - set(remapped_sd))
    if unexpected or missing:
        details: list[str] = []
        if missing:
            details.append(f"missing {len(missing)} key(s) (e.g. {missing[0]!r})")
        if unexpected:
            details.append(f"unexpected {len(unexpected)} key(s) (e.g. {unexpected[0]!r})")
        raise ValueError(
            f"Adapter state dict for {adapter_name!r} does not match model LoRA parameters: "
            + "; ".join(details)
            + "."
        )

    for name, value in remapped_sd.items():
        actual_shape = tuple(value.shape) if isinstance(value, torch.Tensor) else tuple(value)
        expected_shape = _expected_on_disk_shape(model, name, allowed[name], parallel_plan)
        if actual_shape != expected_shape:
            raise ValueError(f"Adapter tensor {name!r} shape mismatch: got {actual_shape}, expected {expected_shape}.")


@torch.no_grad()
def load_lora_weights(
    model: nn.Module | PreTrainedModel,
    adapter_path: str,
    init_device: str | None = None,
    dtensor_factory: Callable[[torch.Tensor, Any, Any], torch.Tensor] | None = None,
    parameter_names_to_load: set | None = None,
    parallel_plan: ParallelPlan | None = None,
    adapter_name: str = _DEFAULT_ADAPTER,
) -> None:
    """Load adapter weights on every rank (shared-filesystem path).

    Reads the PEFT-format adapter file natively, remaps on-disk keys
    (``...lora_A.weight``) to live-model keys (``...lora_A.<adapter>.weight``),
    validates keys and tensor shapes before mutating ``model``, and dispatches
    tensors into the (possibly sharded) model.
    """
    init_device = init_device or get_device_type()
    raw_sd = load_adapter_state_dict(adapter_path, device=init_device)
    remapped_sd = {insert_adapter_name(name, adapter_name): tensor for name, tensor in raw_sd.items()}
    validate_lora_adapter_state_dict(model, remapped_sd, adapter_name=adapter_name, parallel_plan=parallel_plan)
    for name, tensor in remapped_sd.items():
        _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan=parallel_plan)
        if parameter_names_to_load is not None:
            parameter_names_to_load.discard(name)


@torch.no_grad()
def rank0_load_and_broadcast_lora_weights(
    model: nn.Module | PreTrainedModel,
    adapter_path: str,
    init_device: str | None = None,
    dtensor_factory: Callable[[torch.Tensor, Any, Any], torch.Tensor] | None = None,
    parameter_names_to_load: set | None = None,
    parallel_plan: ParallelPlan | None = None,
    adapter_name: str = _DEFAULT_ADAPTER,
) -> None:
    """Rank-0 reads the adapter file, then broadcasts each tensor to all ranks."""
    init_device = init_device or get_device_type()
    dist_active = dist.is_available() and dist.is_initialized()
    global_rank = (
        get_parallel_state().global_rank
        if dist_active and is_parallel_state_initialized()
        else (dist.get_rank() if dist_active else 0)
    )

    adapter_sd: dict[str, torch.Tensor] = {}
    rank0_error: Exception | None = None
    rank0_error_info: tuple[str, str] | None = None
    if global_rank == 0:
        try:
            raw_sd = load_adapter_state_dict(adapter_path, device="cpu")
            adapter_sd = {insert_adapter_name(k, adapter_name): v for k, v in raw_sd.items()}
            if adapter_sd:
                first_raw = next(iter(raw_sd))
                first_remapped = next(iter(adapter_sd))
                logger.info_rank0(
                    f"Loaded {len(adapter_sd)} adapter weight(s) from {adapter_path}, "
                    f"key remap example: {first_raw} -> {first_remapped}"
                )
        except Exception as exc:
            if not dist_active:
                raise
            rank0_error = exc
            rank0_error_info = (type(exc).__name__, str(exc))

    if not dist_active:
        validate_lora_adapter_state_dict(model, adapter_sd, adapter_name=adapter_name, parallel_plan=parallel_plan)
        for name, tensor in adapter_sd.items():
            _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan=parallel_plan)
            if parameter_names_to_load is not None:
                parameter_names_to_load.discard(name)
        return

    torch_device = torch.device(init_device)

    manifest: list[tuple[str, tuple[int, ...], torch.dtype]] = (
        [(name, tuple(adapter_sd[name].shape), adapter_sd[name].dtype) for name in sorted(adapter_sd)]
        if global_rank == 0 and rank0_error_info is None
        else []
    )
    payload_box: list[tuple[list[tuple[str, tuple[int, ...], torch.dtype]], tuple[str, str] | None]] = [
        (manifest, rank0_error_info)
    ]
    dist.broadcast_object_list(payload_box, src=0)
    manifest, broadcast_error = payload_box[0]
    if broadcast_error is not None:
        if rank0_error is not None:
            raise rank0_error
        err_type, err_msg = broadcast_error
        raise RuntimeError(f"Rank 0 failed to load LoRA adapter from {adapter_path!r} ({err_type}): {err_msg}")

    # Every rank validates the manifest before any tensor broadcast or mutation.
    validate_lora_adapter_state_dict(
        model,
        {name: shape for name, shape, _ in manifest},
        adapter_name=adapter_name,
        parallel_plan=parallel_plan,
    )
    if not manifest:
        return

    for name, shape, dtype in manifest:
        if global_rank == 0:
            tensor = adapter_sd[name].to(torch_device, non_blocking=True)
        else:
            tensor = torch.empty(shape, dtype=dtype, device=torch_device)

        start_time = time.perf_counter()
        dist.broadcast(tensor, src=0)
        logger.info_rank0(
            f"{name=}, {shape=}, {dtype=}, broadcast time (ms): {1000 * (time.perf_counter() - start_time)}"
        )
        _dispatch_parameter(model, name, tensor, dtensor_factory, parallel_plan=parallel_plan)
        if parameter_names_to_load is not None:
            parameter_names_to_load.discard(name)
        del tensor

    logger.info_rank0(f"rank0_load_and_broadcast_lora_weights: loaded {len(manifest)} adapter param(s)")


def init_lora_parameter(
    model: nn.Module,
    name: str,
    parameter_names_left: set[str] | None = None,
) -> None:
    """Initialise one un-loaded LoRA tensor (kaiming ``A`` / zero ``B``).

    Walks ``model`` along ``name`` to the owning LoRA module and calls its
    ``reset_lora_parameters``. For MoE wrappers the decision is made at
    *wrapper* granularity using ``parameter_names_left`` (see
    :func:`_reset_moe_wrapper`): reset only when every LoRA tensor on that
    wrapper is missing; never touch a fully- or partially-loaded wrapper.
    """
    module: nn.Module = model
    prefix_parts: list[str] = []
    for piece in name.split("."):
        if _is_moe_lora_wrapper(module):
            _reset_moe_wrapper(module, ".".join(prefix_parts), parameter_names_left)
            return
        if piece.startswith("lora_"):
            break
        if not hasattr(module, piece):
            return
        module = getattr(module, piece)
        prefix_parts.append(piece)

    if _is_moe_lora_wrapper(module):
        _reset_moe_wrapper(module, ".".join(prefix_parts), parameter_names_left)
        return

    if hasattr(module, "reset_lora_parameters"):
        _reset_dense_wrapper(module, ".".join(prefix_parts), name, parameter_names_left)


def _reset_dense_wrapper(
    module: nn.Module,
    wrapper_prefix: str,
    name: str,
    parameter_names_left: set[str] | None,
) -> None:
    """Fresh-init a dense LoRA wrapper's params with the same fail-closed guard as MoE.

    Stateless so repeated ``to_empty()`` / subsequent loads never hit stale flags:
    * **all** LoRA tensors for the adapter missing -> reset once (on the canonical first key);
    * **none** missing -> no-op;
    * **subset** missing -> raise (never clobber loaded weights or leave uninitialized ``B``).
    """
    lora_a = getattr(module, "lora_A", {})
    parts = name.split(".")
    adapters = [adapter for adapter in lora_a if is_adapter_lora_key(parts, adapter)] or list(lora_a)

    if parameter_names_left is None:
        if "lora_A" in parts:
            for adapter in adapters:
                module.reset_lora_parameters(adapter, init_lora_weights=True)
        return

    for adapter in adapters:
        lora_names = sorted(
            f"{wrapper_prefix}.{local_name}" if wrapper_prefix else local_name
            for local_name, _ in module.named_parameters()
            if is_adapter_lora_key(local_name.split("."), adapter)
        )
        if not lora_names:
            continue
        missing = [n for n in lora_names if n in parameter_names_left]
        if not missing:
            continue
        if len(missing) != len(lora_names):
            loaded = sorted(set(lora_names) - set(missing))
            raise RuntimeError(
                f"Dense LoRA wrapper {wrapper_prefix!r} (adapter {adapter!r}) is only partially loaded: "
                f"{len(missing)}/{len(lora_names)} LoRA tensor(s) missing "
                f"(e.g. {missing[0]!r}). Refusing to reset the wrapper because that "
                f"would clobber already-loaded weights "
                f"(e.g. {loaded[0]!r}). Provide a complete adapter or omit "
                f"adapter_path for a fresh init."
            )
        if name == lora_names[0]:
            module.reset_lora_parameters(adapter, init_lora_weights=True)


def _moe_wrapper_lora_names(module: nn.Module, wrapper_prefix: str) -> list[str]:
    """FQNs of every LoRA ``A``/``B`` tensor owned by a MoE wrapper."""
    names: list[str] = []
    for local_name, _ in module.named_parameters():
        parts = local_name.split(".")
        if "lora_A" not in parts and "lora_B" not in parts:
            continue
        names.append(f"{wrapper_prefix}.{local_name}" if wrapper_prefix else local_name)
    return names


def _reset_moe_wrapper(
    module: nn.Module,
    wrapper_prefix: str,
    parameter_names_left: set[str] | None,
) -> None:
    """Fresh-init a MoE wrapper's LoRA params (kaiming ``A`` / zero ``B``).

    Decision is at wrapper granularity against ``parameter_names_left`` (the
    set of FQNs the weight loader did not fill). After ``model.to_empty(...)``
    every param is non-meta garbage, so a meta-device guard cannot tell "fresh"
    from "already loaded"; the missing-name set is the source of truth:

    * **all** wrapper LoRA names missing → reset once (idempotent via
      ``_lora_fresh_reset_done``);
    * **none** missing → no-op (loaded weights must not be clobbered);
    * **subset** missing → raise (partial adapter resume is fail-closed).
    """
    if getattr(module, "_lora_fresh_reset_done", False):
        return

    lora_names = _moe_wrapper_lora_names(module, wrapper_prefix)
    if not lora_names:
        return

    left = parameter_names_left if parameter_names_left is not None else set()
    missing = [n for n in lora_names if n in left]
    if not missing:
        return
    if len(missing) != len(lora_names):
        loaded = sorted(set(lora_names) - set(missing))
        raise RuntimeError(
            f"MoE LoRA wrapper {wrapper_prefix!r} is only partially loaded: "
            f"{len(missing)}/{len(lora_names)} LoRA tensor(s) missing "
            f"(e.g. {missing[0]!r}). Refusing to reset the wrapper because that "
            f"would clobber already-loaded weights "
            f"(e.g. {loaded[0]!r}). Provide a complete adapter or omit "
            f"adapter_path for a fresh init."
        )

    module.reset_lora_parameters(init_lora_weights=True)
    module._lora_fresh_reset_done = True
