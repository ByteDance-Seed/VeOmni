# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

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

import hashlib
import json
import math
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import partial, wraps
from itertools import chain
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.distributed._tensor import DTensor, Shard
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    _flatten_optim_state_dict,
    _get_fqns,
    _state_dict_fn,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim import AdamW
from torch.optim.optimizer import Optimizer

from ..distributed.parallel_state import get_parallel_state
from ..utils import logging
from .adafactor import DistributedAdafactor
from .cpu_offload_adamw import CPUOffloadAdamW, resolve_moment_dtype, select_cpu_offload_groups
from .master_fp32_adamw import FullFP32AdamW, MasterFP32AdamW, _proven_dcp_state_layout
from .muon import DistributedMuon, infer_head_block_counts, split_muon_adamw_params
from .qwen38_muon import Qwen38MuonAdamW, _cuda_step_preflight, _optimizer_uses_cuda, add_qwen38_plans


if TYPE_CHECKING:
    from ..arguments import OptimizerConfig


def _collect_ep_replicated_lora_param_ids(model: "nn.Module") -> set[int]:
    """Return ``id(p)`` of every LoRA Parameter that is *replicated* across the EP mesh.

    ``LoraSharedExperts`` (Mode 2) wraps a MoE experts module so that its
    extra LoRA tensors live alongside the EP-sharded base experts inside the
    same module. ``build_parallelize_model`` therefore pulls the LoRA
    parameters into the inner ``fully_shard(..., mesh=ep_fsdp, Shard(1))``
    wrap together with the base ``gate_up_proj`` / ``down_proj``. From the
    optimizer's point of view they look like "ep params" (their DTensor
    mesh has ``ep_fsdp`` as a dim) and the ExtraParallel-aware grad clipper
    would all-reduce their squared norms across the ``ep`` group — which
    is correct for the EP-sliced base experts but **double-counts** the
    shared LoRA whose values are identical on every EP rank (they are
    replicated by construction; ``LoraSharedExperts._ensure_ep_grad_sync_hooks``
    keeps their gradients in lock-step across the EP group).

    These parameters remain in their owning optimizer bucket because their
    FSDP mesh differs from ordinary parameters. The clipper uses this sidecar
    to count their synchronized gradients only once across the EP group.

    Detection by class name (``LoraSharedExperts``) so this stays free of
    a circular import (``veomni.lora.moe_layers`` already imports from
    ``veomni.distributed.parallel_state``).

    Call-order requirement
    ----------------------
    Must run after FSDP wrapping has converted params to DTensors, hence
    after :func:`build_parallelize_model`. Otherwise the snapshotted
    ``id(p)`` values point at the pre-wrap ``nn.Parameter`` objects, which
    get replaced by new DTensor-backed parameters when ``fully_shard``
    rewraps the wrapper module -- the snapshot then goes stale (Python may
    reuse those addresses for unrelated objects, causing false positives
    in :func:`extra_parallel_fsdp2_clip_grad_norm`).

    ``id(p)`` stability after this point is guaranteed because
    ``build_optimizer`` populates ``model._extra_parallel_param_groups``
    from the same post-wrap Parameter objects in the same call, and those
    lists hold long-lived references that prevent garbage collection.
    """
    from torch.distributed._tensor import DTensor

    from ..lora.moe_layers import _is_lora_param_name

    out: set[int] = set()
    for mod in model.modules():
        # Walk the MRO so we still match after FSDP2's ``fully_shard`` rebases the
        # class to ``FSDPLoraSharedExperts(LoraSharedExperts, FSDPModule)``
        # (see torch's ``_fully_shard``); a bare ``__class__.__name__`` check
        # would silently skip every wrapper post-FSDP.
        if any(b.__name__ == "LoraSharedExperts" for b in type(mod).__mro__):
            for n, p in mod.named_parameters(recurse=True):
                if not p.requires_grad or not _is_lora_param_name(n):
                    continue
                # A plain ``nn.Parameter`` here used to mean "build_optimizer ran
                # before build_parallelize_model" -- a real misuse, because the
                # snapshot would be stale the moment FSDP2 rewrapped the module.
                # Under ``extra_parallel_only`` there is no wrap to wait for, so
                # these stay plain tensors by design and the snapshot is already
                # final. Distinguish the two by asking whether the model was
                # wrapped at all, rather than by the parameter's type.
                if not isinstance(p, DTensor) and getattr(get_parallel_state(), "extra_parallel_only", False):
                    out.add(id(p))
                    continue
                assert isinstance(p, DTensor), (
                    f"_collect_ep_replicated_lora_param_ids: LoRA param {n!r} on a "
                    f"LoraSharedExperts wrapper is not a DTensor -- call "
                    f"build_parallelize_model before build_optimizer so FSDP2 has "
                    f"converted these params to DTensors before we snapshot id(p)."
                )
                out.add(id(p))
    return out


logger = logging.get_logger(__name__)


def filter_empty_param_groups(
    param_groups: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop param groups with no trainable parameters.

    VLM trainers pass separate vit/backbone groups; when vit is frozen the vit
    group is empty. PyTorch DCP only persists optimizer state for non-empty
    groups, so keeping empty groups breaks resume (KeyError: 'betas' on
    optimizer.step() after set_optimizer_state_dict).

    ``params`` may be a generator/iterator. We materialize it into a list so
    that (a) an empty iterator is detected correctly (``bool(generator)`` is
    always True regardless of contents) and (b) it is not exhausted before the
    optimizer consumes it. Frozen params (``requires_grad=False``) are dropped
    too: they never receive optimizer state, so a group containing only frozen
    params is effectively empty and would hit the same resume ``KeyError``.
    Non-empty groups are returned as shallow copies with the filtered
    ``params`` list.
    """
    total = 0
    non_empty: List[Dict[str, Any]] = []
    for group in param_groups:
        total += 1
        params = group.get("params")
        if params is None:
            continue
        params_list = [p for p in params if getattr(p, "requires_grad", True)]
        if not params_list:
            continue
        new_group = dict(group)
        new_group["params"] = params_list
        non_empty.append(new_group)
    if len(non_empty) < total:
        logger.info_rank0(
            "Dropped %d empty optimizer param group(s) before optimizer construction.",
            total - len(non_empty),
        )
    return non_empty


def _same_owned_optimizer_tensor(current, incoming):
    """Recognize a DCP-filled target tensor without taking a second copy."""
    if current is incoming:
        return True
    if not torch.is_tensor(current) or not torch.is_tensor(incoming):
        return False
    if isinstance(current, DTensor) != isinstance(incoming, DTensor):
        return False
    if current.layout != torch.strided or incoming.layout != torch.strided:
        return False
    if (
        current.device != incoming.device
        or current.dtype != incoming.dtype
        or current.shape != incoming.shape
        or current.stride() != incoming.stride()
    ):
        return False
    if isinstance(current, DTensor):
        if current.device_mesh != incoming.device_mesh or current.placements != incoming.placements:
            return False
        current, incoming = current.to_local(), incoming.to_local()
    if current.layout != torch.strided or incoming.layout != torch.strided or current.numel() == 0:
        return False
    return (
        current.device == incoming.device
        and current.dtype == incoming.dtype
        and current.shape == incoming.shape
        and current.stride() == incoming.stride()
        and current.storage_offset() == incoming.storage_offset()
        and current.data_ptr() == incoming.data_ptr()
    )


@contextmanager
def _dcp_reuse_owned_anyprecision_state(optimizer):
    """Permit reuse only for fresh state buffers created by the proven DCP loader."""
    if type(optimizer) is not AnyPrecisionAdamW or any(
        getattr(optimizer, name, None)
        for name in ("_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks")
    ):
        yield
        return
    marker = "_veomni_dcp_reuse_owned_state"
    if marker in vars(optimizer):
        raise RuntimeError("AnyPrecisionAdamW DCP state reuse is already active")
    setattr(optimizer, marker, True)
    try:
        yield
    finally:
        delattr(optimizer, marker)


# https://github.com/meta-llama/llama-recipes/blob/v0.0.4/src/llama_recipes/policies/anyprecision_optimizer.py
class AnyPrecisionAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        use_kahan_summation=True,
        momentum_dtype=torch.bfloat16,
        variance_dtype=torch.bfloat16,
        compensation_buffer_dtype=torch.bfloat16,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "use_kahan_summation": use_kahan_summation,
            "momentum_dtype": momentum_dtype,
            "variance_dtype": variance_dtype,
            "compensation_buffer_dtype": compensation_buffer_dtype,
        }
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict):
        """Restore each moment at its configured dtype without a parameter-dtype cast."""
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            result = hook(self, state_dict)
            if result is not None:
                state_dict = result
        groups = self.param_groups
        saved_groups = deepcopy(state_dict["param_groups"])
        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        if any(
            len(group["params"]) != len(saved["params"]) for group, saved in zip(groups, saved_groups, strict=True)
        ):
            raise ValueError("loaded state dict contains a parameter group that doesn't match the optimizer's group")

        id_map = dict(
            zip(
                chain.from_iterable(group["params"] for group in saved_groups),
                chain.from_iterable(group["params"] for group in groups),
                strict=True,
            )
        )
        group_by_id = {key: group for group in saved_groups for key in group["params"]}
        restored = defaultdict(dict)
        for key, saved in state_dict["state"].items():
            if key not in id_map:
                restored[key] = deepcopy(saved)
                continue
            param = id_map[key]
            group = group_by_id[key]
            previous = self.state.get(param, {})
            reuse_owned = getattr(self, "_veomni_dcp_reuse_owned_state", False) is True
            fields = {"step", "exp_avg", "exp_avg_sq"}
            if group.get("use_kahan_summation"):
                fields.add("compensation")
            if saved and set(saved) != fields:
                raise RuntimeError("AnyPrecisionAdamW checkpoint contains incomplete or unsupported state")
            result = dict(saved)
            if result and (
                not torch.is_tensor(result["step"])
                or isinstance(result["step"], DTensor)
                or result["step"].shape != ()
            ):
                raise RuntimeError("AnyPrecisionAdamW checkpoint step must be a scalar tensor")
            if result:
                value = result["step"]
                if reuse_owned and _same_owned_optimizer_tensor(previous.get("step"), value):
                    result["step"] = previous["step"]
                else:
                    result["step"] = value.detach().clone()
            for field, dtype_key in (
                ("exp_avg", "momentum_dtype"),
                ("exp_avg_sq", "variance_dtype"),
                ("compensation", "compensation_buffer_dtype"),
            ):
                if field not in result:
                    continue
                value = result[field]
                if not torch.is_tensor(value) or value.dtype != group[dtype_key] or value.shape != param.shape:
                    raise RuntimeError(f"AnyPrecisionAdamW checkpoint has an incompatible {field} tensor")
                if isinstance(param, DTensor) != isinstance(value, DTensor) or (
                    isinstance(param, DTensor)
                    and (
                        value.device_mesh != param.device_mesh
                        or value.placements != param.placements
                        or value.to_local().shape != param.to_local().shape
                    )
                ):
                    raise RuntimeError(f"AnyPrecisionAdamW checkpoint has an incompatible {field} layout")
                if reuse_owned and _same_owned_optimizer_tensor(previous.get(field), value):
                    result[field] = previous[field]
                else:
                    result[field] = value.to(device=param.device).detach().clone()
            restored[param] = result

        for group, saved in zip(groups, saved_groups, strict=True):
            saved["params"] = group["params"]
            if "param_names" in group and "param_names" not in saved:
                saved["param_names"] = group["param_names"]
        self.__setstate__({"state": restored, "param_groups": saved_groups})
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.
        """

        if closure is not None:
            with torch.enable_grad():
                closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            use_kahan_summation = group["use_kahan_summation"]

            momentum_dtype = group["momentum_dtype"]
            variance_dtype = group["variance_dtype"]
            compensation_buffer_dtype = group["compensation_buffer_dtype"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("AnyPrecisionAdamW does not support sparse gradients.")

                state = self.state[p]
                # State initialization
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0)

                    # momentum - EMA of gradient values
                    state["exp_avg"] = torch.zeros_like(p, dtype=momentum_dtype)

                    # variance uncentered - EMA of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=variance_dtype)

                    # optional Kahan summation - accumulated error tracker
                    if use_kahan_summation:
                        state["compensation"] = torch.zeros_like(p, dtype=compensation_buffer_dtype)

                # Main processing
                # update the steps for each param group update
                state["step"] += 1
                step = state["step"]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                grad = p.grad

                if weight_decay:  # weight decay, AdamW style
                    p.data.mul_(1 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)  # update momentum
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # update uncentered variance

                bias_correction1 = 1 - beta1**step  # adjust using bias1
                step_size = lr / bias_correction1

                denom_correction = (1 - beta2**step) ** 0.5  # adjust using bias2 and avoids math import
                centered_variance = (exp_avg_sq.sqrt() / denom_correction).add_(eps, alpha=1)

                if use_kahan_summation:  # lr update to compensation
                    compensation = state["compensation"]
                    compensation.addcdiv_(exp_avg, centered_variance, value=-step_size)

                    # update weights with compensation (Kahan summation)
                    # save error back to compensation for next iteration
                    temp_buffer = p.detach().clone()
                    p.data.add_(compensation)
                    compensation.add_(temp_buffer.sub_(p.data))
                else:  # usual AdamW updates
                    p.data.addcdiv_(exp_avg, centered_variance, value=-step_size)


def _validate_optimizer_serializer(opt: Optimizer) -> None:
    """Reject unrecognized instance-level ``state_dict`` wrappers that can rewrite packed IDs."""
    raw_attr = vars(opt).get("state_dict")
    if raw_attr is None:
        return
    resolved = _state_dict_fn(opt, "state_dict")
    class_fn = getattr(type(opt), "state_dict", None)
    if (
        isinstance(resolved, partial)
        and resolved.func is class_fn
        and (
            (resolved.args == (opt,) and not resolved.keywords)
            or (not resolved.args and resolved.keywords == {"self": opt})
        )
    ):
        return
    if getattr(resolved, "__func__", None) is class_fn and getattr(resolved, "__self__", None) is opt:
        return
    raise RuntimeError(
        "Sparse optimizer checkpointing does not support custom instance-patched state_dict wrappers; "
        "use optimizer state_dict hooks or a class-level state_dict method instead."
    )


def _empty_optimizer_state_dict(model, opt):
    packed_groups = []
    id_to_name = {}

    def capture_params(leaf):
        packed_groups.extend([list(group["params"]) for group in leaf.param_groups])

    def capture_ids(_leaf, packed):
        names = {}
        for runtime_name, param in model.named_parameters():
            fqns = _get_fqns(model, runtime_name)
            if len(fqns) != 1:
                raise ValueError(f"Expected one checkpoint name for parameter {runtime_name}")
            names[id(param)] = next(iter(fqns))
        for params, group in zip(packed_groups, packed["param_groups"], strict=True):
            for param, saved_id in zip(params, group["params"], strict=True):
                param_name = names[id(param)]
                if saved_id in id_to_name and id_to_name[saved_id] != param_name:
                    raise RuntimeError("Ambiguous parameter mapping in optimizer state_dict")
                id_to_name[saved_id] = param_name

    # Capture after user pre-hooks and before user post-hooks can change either
    # the serialized or live groups. Concurrent serialization must be excluded.
    pre_hook = opt.register_state_dict_pre_hook(capture_params)
    try:
        post_hook = opt.register_state_dict_post_hook(capture_ids, prepend=True)
        try:
            # PyTorch's DCP instance wrapper can perform a synthetic step
            # when state is empty. Its resolver unwraps that known wrapper
            # while preserving optimizer class methods and registered hooks.
            _validate_optimizer_serializer(opt)
            raw = _state_dict_fn(opt, "state_dict")()
        finally:
            post_hook.remove()
    finally:
        pre_hook.remove()
    state = {id_to_name[key]: value for key, value in raw["state"].items()}
    groups = [
        {**saved_group, "params": [id_to_name[key] for key in saved_group["params"]]}
        for saved_group in raw["param_groups"]
    ]
    return _flatten_optim_state_dict({"state": state, "param_groups": groups})


@contextmanager
def _dcp_restore_frozen_ownership(optimizer):
    frozen = [param for group in optimizer.param_groups for param in group["params"] if not param.requires_grad]
    changed = []
    try:
        for param in frozen:
            param.requires_grad_(True)
            changed.append(param)
        yield
    finally:
        for param in changed:
            param.requires_grad_(False)


@contextmanager
def _dcp_avoid_synthetic_optimizer_step(optimizer):
    param = next((param for group in optimizer.param_groups for param in group["params"]), None)
    if param is None:
        raise RuntimeError("Cannot restore a MultiOptimizer leaf without parameters")
    sentinel = {} if not optimizer.state else None
    if sentinel is not None:
        optimizer.state[param] = sentinel
    called = False

    def before_load(current, state_dict):
        nonlocal called
        called = True
        if sentinel is not None:
            if current.state.get(param) is not sentinel or sentinel:
                raise RuntimeError("Optimizer state changed while preparing checkpoint restore")
            current.state.pop(param)
        return {**state_dict, "state": {k: v for k, v in state_dict["state"].items() if not isinstance(v, dict) or v}}

    before_load._veomni_internal_dcp_filter = True
    handle = optimizer.register_load_state_dict_pre_hook(before_load, prepend=True)
    try:
        yield
        if not called:
            raise RuntimeError("Optimizer bypassed checkpoint load-state hooks")
    finally:
        handle.remove()
        if sentinel is not None and optimizer.state.get(param) is sentinel:
            optimizer.state.pop(param)


@contextmanager
def _dcp_swap_load_template(optimizer):
    from .swap_adamw import SwapAdamW

    staged = getattr(optimizer, "_veomni_dcp_staged_state", None)
    if type(optimizer) is not SwapAdamW or staged is None:
        yield
        return
    if "_veomni_dcp_live_state" in vars(optimizer):
        raise RuntimeError("SwapAdamW checkpoint load is already active")
    live = optimizer.state
    optimizer._veomni_dcp_live_state = live
    # PyTorch probes absent parameters through ``state[param]``. Keep those
    # empty probe entries out of the proven source-owner inventory.
    optimizer.state = defaultdict(dict, staged)
    try:
        yield
    finally:
        optimizer.state = live
        del optimizer._veomni_dcp_live_state


class MultiOptimizer(Optimizer, Stateful):
    """
    A container that handles multiple optimizers (for extra_parallel and non-extra_parallel parameters when extra_parallel+fsdp2 is enabled)

    Mapping of name -> torch.optim.Optimizer with convenience methods.
    Compatible with torch.distributed.checkpoint optimizer APIs that accept a Mapping.

    This class is needed for ExtraParallel+FSDP2 case because ExtraParallel and non-ExtraParallel param have different FSDP sharding dimension (dim-0 vs. dim-1)
    """

    def __init__(
        self,
        root_model: nn.Module,
        optimizers: dict,  # {"para_1": opt_1, "para_2": opt_2, ..., "parak": opt_k, "non_extra_parallel": opt_{k+1}}
        key_names: list[str],
        *,
        qwen38_cuda_guard=False,
        qwen38_cuda_group=None,
    ):
        self.model = root_model
        self.optimizers_dict = optimizers
        self._is_multi_optimizer: bool = True
        self.key_names = key_names
        self._qwen38_cuda_guard = qwen38_cuda_guard
        self._qwen38_cuda_group = qwen38_cuda_group
        self._qwen38_ple_world_profile = any(
            isinstance(opt, Qwen38MuonAdamW) and opt._ple_world_profile for opt in optimizers.values()
        )

    @property
    def param_groups(self):
        """Expose the live leaf groups to trainer and metric consumers."""
        return [group for name in self.key_names for group in self.optimizers_dict[name].param_groups]

    def step(self, closure=None):
        restore_failed = getattr(self, "_veomni_dcp_restore_failed", False)
        if restore_failed and not self._qwen38_ple_world_profile:
            raise RuntimeError("MultiOptimizer cannot train after a failed checkpoint restore; rebuild the optimizer")
        children = tuple(self.optimizers_dict.values())
        qwen_children = tuple(opt for opt in children if isinstance(opt, Qwen38MuonAdamW))
        uses_cuda, cuda_error = False, None
        try:
            uses_cuda = bool(qwen_children) and any(_optimizer_uses_cuda(opt) for opt in children)
            if uses_cuda and not self._qwen38_cuda_guard and torch.distributed.is_initialized():
                raise RuntimeError("Distributed MultiOptimizer requires qwen38_cuda_guard on every participant")
            if self._qwen38_cuda_guard or uses_cuda:
                _cuda_step_preflight(children, self._qwen38_cuda_group, closure=closure is not None)
        except BaseException as exc:
            cuda_error = exc
        if self._qwen38_ple_world_profile:
            from torch.optim.optimizer import _global_optimizer_post_hooks, _global_optimizer_pre_hooks

            preflight_error = cuda_error
            if (
                closure is not None
                or _global_optimizer_pre_hooks
                or _global_optimizer_post_hooks
                or len(qwen_children) != len(children)
                or any(
                    not opt._ple_world_profile or opt._optimizer_step_pre_hooks or opt._optimizer_step_post_hooks
                    for opt in qwen_children
                )
            ):
                if preflight_error is None:
                    preflight_error = ValueError(
                        "File-backed optimizer requires coordinated children and no closures or step hooks"
                    )
            if not qwen_children and preflight_error is not None:
                raise preflight_error
            for index, opt in enumerate(qwen_children):
                opt._prepare_file_step(
                    restore_failed=restore_failed if index == 0 else False,
                    preflight_error=preflight_error if index == 0 else None,
                )
        elif cuda_error is not None:
            raise cuda_error
        if self._qwen38_cuda_guard or uses_cuda:
            for opt in qwen_children:
                opt._cuda_parent_preflight = True
        if self._qwen38_ple_world_profile:
            for opt in qwen_children:
                opt._ple_parent_preflight = True
        loss = None
        try:
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for opt in children:
                opt.step()
        except BaseException:
            if self._qwen38_ple_world_profile:
                for opt in qwen_children:
                    opt._ple_state_poisoned = True
            raise
        finally:
            for opt in qwen_children:
                opt._cuda_parent_preflight = False
                opt._ple_parent_preflight = False
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers_dict.values():
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(
        self,
    ) -> Dict[str, Any]:
        # A snapshot must not let a raw DCP load overwrite live optimizer
        # tensors before ``load_state_dict`` can reject unproven provenance.
        import copy

        from .checkpoint_adapter import rank_local_adamw_adapter
        from .muon import DistributedMuon
        from .swap_adamw import SwapAdamW

        for optimizer in self.optimizers_dict.values():
            if type(optimizer) not in (
                torch.optim.AdamW,
                AnyPrecisionAdamW,
                DistributedAdafactor,
                DistributedMuon,
                SwapAdamW,
            ) and (rank_local_adamw_adapter(optimizer) is None):
                raise RuntimeError("Cannot construct a MultiOptimizer snapshot for an unsupported optimizer leaf")
        return {
            key: value.detach().clone() if torch.is_tensor(value) else copy.deepcopy(value)
            for key, value in self._sparse_state_dict().items()
        }

    def _sparse_state_dict(
        self,
        *,
        coordinate=False,
        group=None,
    ) -> Dict[str, Any]:
        """Return a flattened optimizer state dict without materializing state.

        Unlike ``state_dict()``, this serializes an empty leaf's parameter
        groups without calling PyTorch's synthetic optimizer initialization.
        The groups must still be saved because their LR may have been updated
        by a scheduler even when no parameter has received a gradient.
        """
        merged: Dict[str, Any] = {}
        for name in self.key_names:
            error, sd = None, None
            try:
                opt = self.optimizers_dict.get(name)
                from .checkpoint_adapter import rank_local_adamw_context

                with rank_local_adamw_context(opt), _dcp_swap_load_template(opt):
                    if not opt.state and not getattr(opt, "_veomni_dcp_staged_state", None):
                        sd = _empty_optimizer_state_dict(self.model, opt)
                    else:
                        sd = get_optimizer_state_dict(
                            self.model, opt, options=StateDictOptions(flatten_optimizer_state_dict=True)
                        )
                overlap = set(merged) & set(sd)
                if overlap:
                    raise KeyError(
                        f"Key clash detected while merging state dict for optimizer '{name}': {', '.join(sorted(overlap))}"
                    )
            except BaseException as exc:
                error = exc
            if coordinate:
                from ..utils.dist_utils import raise_if_any_rank_failed

                raise_if_any_rank_failed(error, f"serializing optimizer leaf {name}", group=group)
            elif error is not None:
                raise error
            merged.update(sd)

        return merged

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        raise RuntimeError(
            "Unverified MultiOptimizer state cannot establish group and scheduler identity; "
            "restore through DistributedCheckpointer or an explicitly verified migration."
        )

    def _dcp_load_state_dict(self, state_dict: Dict[str, Any], *, group=None) -> None:
        for name in self.key_names:
            error = None
            try:
                optimizer = self.optimizers_dict[name]
                from .checkpoint_adapter import rank_local_adamw_context

                # DCP already filled these owned buffers. Generic Optimizer.load_state_dict
                # casts floating states to the parameter dtype, which can round these FP32 statistics.
                # Restore them in a prepended load post-hook so user-registered post-hooks still see
                # the FP32 buffers and any replacements they make are preserved.
                adafactor_buffers = (
                    {
                        p: {k: v for k, v in fields.items() if torch.is_tensor(v)}
                        for p, fields in optimizer.state.items()
                    }
                    if type(optimizer) is DistributedAdafactor
                    else {}
                )

                adafactor_hook = None
                if adafactor_buffers:

                    def _preserve_adafactor_buffers(opt, _buffers=adafactor_buffers):
                        for param, fields in _buffers.items():
                            opt.state[param].update(fields)

                    adafactor_hook = optimizer.register_load_state_dict_post_hook(
                        _preserve_adafactor_buffers, prepend=True
                    )

                try:
                    with (
                        rank_local_adamw_context(optimizer),
                        _dcp_restore_frozen_ownership(optimizer),
                        _proven_dcp_state_layout(),
                        _dcp_swap_load_template(optimizer),
                        _dcp_reuse_owned_anyprecision_state(optimizer),
                        _dcp_avoid_synthetic_optimizer_step(optimizer),
                    ):
                        set_optimizer_state_dict(
                            self.model,
                            optimizer,
                            optim_state_dict=state_dict,
                            options=StateDictOptions(flatten_optimizer_state_dict=True),
                        )
                finally:
                    if adafactor_hook is not None:
                        adafactor_hook.remove()
            except BaseException as exc:
                error = exc
            from ..utils.dist_utils import raise_if_any_rank_failed

            raise_if_any_rank_failed(error, f"loading optimizer leaf {name}", group=group)

    def register_step_pre_hook(self, hook):
        return [opt.register_step_pre_hook(hook) for opt in self.optimizers_dict.values()]

    def __len__(self) -> int:
        return len(self.optimizers_dict)


def _qwen38_cuda_training_group(parallel_state):
    if parallel_state.tp_size != 1 or parallel_state.pp_size != 1:
        raise ValueError("Distributed Qwen3.8 Muon CUDA preflight requires TP=PP=1")
    group = parallel_state.fsdp_group
    if torch.distributed.get_world_size() > 1:
        if group is None or torch.distributed.get_world_size(group) != torch.distributed.get_world_size():
            raise ValueError("Qwen3.8 Muon CUDA preflight requires the complete training process group")
    return group


def _qwen38_cuda_domain(optimizer_type, parallel_state, optimizers):
    if optimizer_type != "qwen38_muon":
        return False
    mesh = getattr(parallel_state, "device_mesh", None)
    return (
        (mesh is not None and mesh.device_type == "cuda")
        or any(_optimizer_uses_cuda(opt) for opt in optimizers)
        or (torch.distributed.is_initialized() and torch.distributed.get_backend() == "nccl")
    )


def _file_profile_value(value):
    """Encode supported group options without truncating numerical values."""
    if value is None or type(value) in (bool, int, str):
        return [type(value).__name__, value]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("File-backed optimizer group options must be finite")
        return ["float", value.hex()]
    if isinstance(value, torch.dtype):
        return ["dtype", str(value)]
    if isinstance(value, torch.device):
        return ["device", value.type]
    if isinstance(value, torch.Tensor):
        if isinstance(value, DTensor) or value.layout != torch.strided or value.numel() != 1 or value.requires_grad:
            raise ValueError("File-backed optimizer supports only detached scalar tensor options")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return ["tensor", str(value.dtype), tuple(value.shape), bytes(raw.tolist()).hex()]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_file_profile_value(element) for element in value]]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return ["dict", [[key, _file_profile_value(item)] for key, item in sorted(value.items())]]
    raise ValueError(f"Unsupported file-backed optimizer option type: {type(value).__name__}")


def _file_profile_group_signature(model, param_groups):
    """Describe the common logical work, excluding owner-specific mesh members."""
    if not param_groups:
        raise ValueError("File-backed optimizer has no parameter groups")
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    rows = []
    for group in param_groups:
        parameters = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None:
                raise ValueError("File-backed optimizer contains an unnamed parameter")
            if isinstance(parameter, DTensor):
                layout = (tuple(parameter.device_mesh.mesh_dim_names or ()), tuple(map(str, parameter.placements)))
            else:
                layout = None
            parameters.append(
                (name, tuple(parameter.shape), str(parameter.dtype), bool(parameter.requires_grad), layout)
            )
        options = []
        for key, value in sorted(group.items()):
            if key == "params":
                continue
            if key == "qwen38_ple_step_layout":
                layout = json.loads(value)
                if not isinstance(layout, list) or len(layout) != 2 or layout[0] != "owner-grid-v1":
                    raise ValueError("Invalid PLE owner step layout")
                if layout[1] is None:
                    value = (layout[0], None)
                else:
                    grid = torch.as_tensor(layout[1])
                    if (
                        grid.dtype != torch.int64
                        or grid.ndim == 0
                        or grid.numel() == 0
                        or torch.unique(grid).numel() != grid.numel()
                        or (
                            torch.distributed.is_initialized()
                            and (
                                torch.any(grid < 0)
                                or torch.any(grid >= torch.distributed.get_world_size())
                                or not torch.any(grid == torch.distributed.get_rank())
                            )
                        )
                    ):
                        raise ValueError("Invalid PLE owner mesh")
                    value = (layout[0], tuple(grid.shape))
            options.append((key, _file_profile_value(value)))
        rows.append((tuple(parameters), tuple(options)))
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    return len(rows), hashlib.sha256(encoded).hexdigest()


_QWEN_BUILD_DEFER_CUDA = ContextVar("qwen_build_defer_cuda", default=False)


def _coordinate_qwen_builder(builder):
    @wraps(builder)
    def coordinated(*args, **kwargs):
        optimizer_type = kwargs.get("optimizer_type", args[6] if len(args) > 6 else "adamw")
        if optimizer_type != "qwen38_muon" or not torch.distributed.is_initialized() or _QWEN_BUILD_DEFER_CUDA.get():
            return builder(*args, **kwargs)
        # A file-backed run must agree on the complete logical work before any
        # rank enters profile-specific collectives or constructs an optimizer.
        import inspect

        from ..utils.dist_utils import raise_if_any_rank_failed
        from .ple_world_profile import require_same_rank_value

        bound, profile, error = None, False, None
        try:
            bound = inspect.signature(builder).bind(*args, **kwargs)
            bound.apply_defaults()
            config = bound.arguments.get("optimizer_config")
            # The lower-level ExtraParallel builder has no optimizer_config.
            # It may be called directly for ordinary Muon, but file-backed PLE
            # must enter through build_optimizer's all-rank profile preflight.
            direct_options = bound.arguments.get("cpu_offload_kwargs") or {}
            if (
                direct_options.get("ple_moments_world_profile")
                or direct_options.get("ple_moments_scratch_dir") is not None
            ):
                raise RuntimeError("File-backed PLE requires the certified build_optimizer factory")
            profile = bool(getattr(config, "qwen38_ple_moments_world_profile", False))
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, "inspecting file-backed optimizer configuration")
        require_same_rank_value(profile, "file-backed optimizer profile")
        if profile:
            signature, error = None, None
            try:
                model = bound.arguments["model"]
                groups = bound.arguments["param_groups"]
                if groups is None:
                    groups = [{"params": [p for p in model.parameters() if p.requires_grad]}]
                elif not isinstance(groups, (tuple, list)) or any(
                    not isinstance(group.get("params"), (tuple, list)) for group in groups
                ):
                    raise ValueError("File-backed optimizer requires reusable parameter group sequences")
                signature = (
                    _file_profile_group_signature(model, groups),
                    tuple(
                        _file_profile_value(bound.arguments[name])
                        for name in (
                            "lr",
                            "betas",
                            "eps",
                            "weight_decay",
                            "fused",
                            "no_decay_modules",
                            "no_decay_params",
                            "cpu_offload_param_patterns",
                            "cpu_offload_resident_moment_dtype",
                            "cpu_offload_cpu_moment_dtype",
                        )
                    ),
                    tuple(
                        _file_profile_value(getattr(config, name, None))
                        for name in (
                            "qwen38_ple_moments_scratch_dir",
                            "cpu_offload_param_patterns",
                            "cpu_offload_resident_moment_dtype",
                            "cpu_offload_cpu_moment_dtype",
                        )
                    ),
                    _should_build_extra_parallel_aware(model),
                )
            except BaseException as exc:
                error = exc
            raise_if_any_rank_failed(error, "inspecting file-backed optimizer groups")
            require_same_rank_value(signature, "file-backed optimizer groups and hyperparameters")
        token = _QWEN_BUILD_DEFER_CUDA.set(True)
        result, error = None, None
        try:
            result = builder(*args, **kwargs)
        except BaseException as exc:
            error = exc
        finally:
            _QWEN_BUILD_DEFER_CUDA.reset(token)
        raise_if_any_rank_failed(error, "building Qwen3.8 Muon optimizer")
        parallel_state, error = None, None
        try:
            parallel_state = get_parallel_state()
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, "getting Qwen3.8 optimizer parallel state")
        children = tuple(result.optimizers_dict.values())
        cuda_guard, cuda_group, error = False, None, None
        try:
            cuda_guard = _qwen38_cuda_domain(optimizer_type, parallel_state, children)
            if cuda_guard:
                cuda_group = _qwen38_cuda_training_group(parallel_state)
        except BaseException as exc:
            error = exc
        raise_if_any_rank_failed(error, "configuring Qwen3.8 CUDA training group")
        result._qwen38_cuda_guard = cuda_guard
        result._qwen38_cuda_group = cuda_group
        for child in children:
            if isinstance(child, Qwen38MuonAdamW):
                child._cuda_precision_group = cuda_group
        return result

    return coordinated


def _should_build_extra_parallel_aware(model: "nn.Module") -> bool:
    ps = get_parallel_state()
    if ps.dp_mode == "fsdp2" and ps.any_extra_parallel_enabled:
        return True

    return False


def _make_param_groups_for_subset(
    model: "nn.Module",
    params: Iterable[torch.nn.Parameter],
    weight_decay: float,
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    decay_param_names = set(get_parameter_names(model, no_decay_modules, no_decay_params))
    name_by_param = {p: n for n, p in model.named_parameters()}
    params = [p for p in params if p.requires_grad]
    decayed = [p for p in params if name_by_param.get(p) in decay_param_names]
    undecayed = [p for p in params if name_by_param.get(p) not in decay_param_names]
    groups: List[Dict[str, Any]] = []
    if decayed:
        groups.append({"params": decayed, "weight_decay": weight_decay})
    if undecayed:
        groups.append({"params": undecayed, "weight_decay": 0.0})
    return groups


# adapted from https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/trainer_pt_utils.py#L1123
def get_parameter_names(model, forbidden_layer_types, forbidden_param_names):
    forbidden_layer_types = [] if forbidden_layer_types is None else forbidden_layer_types
    forbidden_param_names = [] if forbidden_param_names is None else forbidden_param_names
    result = []
    for name, child in model.named_children():
        child_params = get_parameter_names(child, forbidden_layer_types, forbidden_param_names)
        result += [
            f"{name}.{n}"
            for n in child_params
            if child.__class__.__name__ not in forbidden_layer_types
            and not any(forbidden in f"{name}.{n}".lower() for forbidden in forbidden_param_names)
        ]

    result += [
        k for k in model._parameters.keys() if not any(forbidden in k.lower() for forbidden in forbidden_param_names)
    ]
    return result


def _collect_muon_kwargs(optimizer_cfg: "OptimizerConfig") -> Dict[str, Any]:
    """Pull Muon-specific hyperparameters out of ``OptimizerConfig``.

    ``lr`` is forwarded unresolved (``None`` when unset) so that the Muon-vs-AdamW
    LR policy lives in one place, ``_build_muon_with_adamw``. It is coerced here
    because YAML resolves exponent literals without a decimal point (``3e-4``) to
    a string, which would otherwise reach the LR scheduler untouched.
    """
    return {
        "lr": None if optimizer_cfg.muon_lr is None else float(optimizer_cfg.muon_lr),
        "momentum": optimizer_cfg.muon_momentum,
        "nesterov": optimizer_cfg.muon_nesterov,
        "weight_decay": optimizer_cfg.muon_weight_decay,
        "ns_steps": optimizer_cfg.muon_ns_steps,
        "ns_coefficients": tuple(optimizer_cfg.muon_ns_coefficients),
        "eps": optimizer_cfg.muon_eps,
        "adjust_lr_fn": optimizer_cfg.muon_adjust_lr_fn,
        "ns_implementation": optimizer_cfg.muon_ns_implementation,
        "gram_ns_reset_iterations": tuple(optimizer_cfg.muon_gram_ns_reset_iterations),
        # Resolved against the model in _build_muon_with_adamw, not ctor kwargs.
        "head_group_size": int(optimizer_cfg.muon_head_group_size),
        "head_split_modules": tuple(optimizer_cfg.muon_head_split_modules),
        # NS workspace bound; only meaningful on the muon_expert_zero_comm path.
        "expert_ns_max_experts": int(optimizer_cfg.muon_expert_ns_max_experts),
        # Surface for startup summary only; not a DistributedMuon ctor kwarg.
        "expert_zero_comm": bool(optimizer_cfg.muon_expert_zero_comm),
    }


def _collect_extra_parallel_specs(model: "nn.Module") -> Dict[int, Any]:
    """Map post-wrap ``id(param)`` to its ``SpecInfo`` (``fully_shard`` strips attrs off params)."""
    fqn2spec_info = getattr(model, "_fqn2spec_info", None)
    if not fqn2spec_info:
        return {}
    return {id(p): fqn2spec_info[fqn] for fqn, p in model.named_parameters() if fqn in fqn2spec_info}


def _build_adafactor(
    param_groups: Sequence[Dict[str, Any]],
    lr: float,
    weight_decay: float,
    *,
    model: Optional["nn.Module"] = None,
) -> DistributedAdafactor:
    if any(
        getattr(p, "_veomni_optimizer_compute_device", None) is not None
        for group in param_groups
        for p in group["params"]
        if p.requires_grad
    ):
        raise ValueError(
            "DistributedAdafactor does not support selectively CPU-offloaded parameters "
            "(CPU-resident expert shards are incompatible with DistributedAdafactor EP accelerator reductions)."
        )
    extra_parallel_specs = _collect_extra_parallel_specs(model) if model is not None else None
    return DistributedAdafactor(
        param_groups,
        lr=lr,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        weight_decay=weight_decay,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        extra_parallel_specs=extra_parallel_specs,
    )


def _build_state_offload_optimizer(
    optimizer_type: str,
    param_groups: Sequence[Dict[str, Any]],
    *,
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    optimizer_config: Optional["OptimizerConfig"],
) -> "Optimizer":
    """Build the optimizer whose moment states live in host buffers.

    ``model.optimizer.state_offload='cpu'`` is a placement choice, not an algorithm: the
    algorithm dispatch lives here, so a new offloadable algorithm is one branch
    rather than one helper per algorithm. Muon is handled in
    ``_build_muon_with_adamw`` instead: its momentum is one buffer per parameter
    with its own step schedule, so it shares ``HostStateMixin`` but not the
    ``SwapAdamW`` loop.
    """
    if optimizer_type == "adamw":
        from .swap_adamw import SwapAdamW

        return SwapAdamW(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            device_memory_fraction=(
                0.8 if optimizer_config is None else optimizer_config.state_offload_device_memory_fraction
            ),
            pin_memory=True if optimizer_config is None else optimizer_config.state_offload_pin_memory,
        )
    else:
        raise ValueError(
            "model.optimizer.state_offload='cpu' is only supported for type='adamw' or 'muon'; "
            f"got type={optimizer_type!r}."
        )


@_coordinate_qwen_builder
def build_optimizer(
    model: "nn.Module",
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    fused: bool = False,
    optimizer_type: str = "adamw",
    param_groups: Optional[Sequence[Dict[str, Any]]] = None,
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
    muon_kwargs: Optional[Dict[str, Any]] = None,
    optimizer_config: Optional["OptimizerConfig"] = None,
    cpu_offload_param_patterns: Optional[List[str]] = None,
    cpu_offload_resident_moment_dtype: Optional[str] = None,
    cpu_offload_cpu_moment_dtype: Optional[str] = None,
    ple_profile_receipt=None,
) -> "torch.optim.Optimizer":
    """Build the optimizer.

    ``optimizer_config`` lets callers hand over the whole ``OptimizerConfig`` so
    that optimizer-specific knobs (currently Muon's ``muon_*`` fields and
    ``state_offload='cpu'``'s ``state_offload_device_memory_fraction``/``state_offload_pin_memory``)
    are read here rather than unpacked by every trainer. It does *not* supply
    ``lr``, ``weight_decay`` or the ``no_decay_*`` lists — those stay explicit
    arguments, because callers such as the VLM trainer drive the AdamW side from
    their own param groups. Each caller group keeps its ``lr`` and ``weight_decay``
    and is split into decay and no-decay subgroups by ``no_decay_*``, as the
    default groups are.
    ``muon_kwargs`` overrides the config key by key, for callers that build Muon
    without an ``OptimizerConfig`` at all.

    ``fused`` drives the stock ``AdamW`` path only: the state-offload optimizer
    selects the fused kernel from the backend (``FUSED_ADAMW_DEVICE_TYPES``) and
    takes the elementwise path elsewhere.
    """
    if isinstance(betas, list):
        betas = tuple(betas)
    if optimizer_type == "muon":
        if any(
            parameter.requires_grad and getattr(parameter, "_veomni_optimizer_compute_device", None) is not None
            for parameter in model.parameters()
        ):
            raise ValueError("DistributedMuon does not support selectively CPU-offloaded parameters")
        if optimizer_config is not None:
            muon_kwargs = {**_collect_muon_kwargs(optimizer_config), **(muon_kwargs or {})}
        if param_groups is not None:
            logger.warning_rank0(
                "build_optimizer(optimizer_type='muon') ignores the provided "
                "param_groups argument; all parameters are re-split by "
                "split_muon_adamw_params. To control vit vs. backbone learning "
                "rates with Muon, file a follow-up or use AdamW for now."
            )
        return _build_muon_with_adamw(
            model,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
            no_decay_modules=no_decay_modules,
            no_decay_params=no_decay_params,
            muon_kwargs=muon_kwargs,
            optimizer_config=optimizer_config,
        )

    if param_groups is not None:
        param_groups = filter_empty_param_groups(param_groups)
        if not param_groups:
            raise ValueError("All optimizer param groups are empty; no trainable parameters to optimize.")

    cpu_offload_kwargs = {}
    if optimizer_type == "qwen38_muon":
        from .ple_world_profile import _FactoryPermit, validate_build_config

        validate_build_config(optimizer_type, optimizer_config, ple_profile_receipt)
        scratch = getattr(optimizer_config, "qwen38_ple_moments_scratch_dir", None)
        world_profile = getattr(optimizer_config, "qwen38_ple_moments_world_profile", False)
        if scratch is not None or world_profile:
            cpu_offload_kwargs.update(
                ple_moments_scratch_dir=scratch,
                ple_moments_world_profile=world_profile,
                ple_world_receipt=ple_profile_receipt,
                ple_factory_permit=_FactoryPermit(ple_profile_receipt) if ple_profile_receipt is not None else None,
            )
    if optimizer_type in ("cpu_offload_adamw", "qwen38_muon"):
        for key, override in (
            ("resident_moment_dtype", cpu_offload_resident_moment_dtype),
            ("cpu_moment_dtype", cpu_offload_cpu_moment_dtype),
        ):
            value = override if override is not None else getattr(optimizer_config, f"cpu_offload_{key}", "float32")
            cpu_offload_kwargs[key] = resolve_moment_dtype(value)
        patterns = cpu_offload_param_patterns
        if patterns is None and optimizer_config is not None:
            patterns = optimizer_config.cpu_offload_param_patterns
        if param_groups is None:
            param_groups = _make_param_groups_for_subset(
                model, model.parameters(), weight_decay, no_decay_modules, no_decay_params
            )
        if optimizer_type == "qwen38_muon":
            resolved_groups = []
            for group in param_groups:
                if "weight_decay" in group:
                    resolved_groups.append(group)
                else:
                    for decay_group in _make_param_groups_for_subset(
                        model, group["params"], weight_decay, no_decay_modules, no_decay_params
                    ):
                        resolved_groups.append({**group, **decay_group})
            param_groups = resolved_groups
        resident_only = patterns is None or (isinstance(patterns, list) and not patterns)
        if optimizer_type == "cpu_offload_adamw" or not resident_only:
            param_groups = select_cpu_offload_groups(model, param_groups, patterns)
        else:
            if any(group.get("cpu_offload", False) for group in param_groups):
                raise ValueError("CPU offload requires explicit cpu_offload_param_patterns")
            param_groups = [{**group, "cpu_offload": False} for group in param_groups]
        if optimizer_type == "qwen38_muon":
            param_groups = add_qwen38_plans(model, param_groups)

    if _should_build_extra_parallel_aware(model):
        return build_extra_parallel_fsdp2_optimizer(
            model,
            lr,
            betas,
            eps,
            weight_decay,
            fused,
            optimizer_type,
            param_groups,
            no_decay_modules,
            no_decay_params,
            cpu_offload_kwargs=cpu_offload_kwargs,
            optimizer_config=optimizer_config,
        )
    if param_groups is None:
        decay_param_names = get_parameter_names(model, no_decay_modules, no_decay_params)
        param_groups = [
            {
                "params": [p for n, p in model.named_parameters() if n in decay_param_names and p.requires_grad],
                "weight_decay": weight_decay,
            },
        ]
        no_decay_parameters, no_decay_parameter_names = [], []
        for n, p in model.named_parameters():
            if n not in decay_param_names and p.requires_grad:
                no_decay_parameter_names.append(n)
                no_decay_parameters.append(p)

        if len(no_decay_parameters) > 0:
            logger.info_rank0(f"Parameters without weight decay: {no_decay_parameter_names}")
            param_groups.append({"params": no_decay_parameters, "weight_decay": 0.0})
    else:
        # Split each caller group by no_decay_* as the ExtraParallel+FSDP2 path does,
        # keeping the group's lr, weight_decay and other custom settings.
        split_param_groups: List[Dict[str, Any]] = []
        for group_config in param_groups:
            group_weight_decay = group_config.get("weight_decay", weight_decay)
            group_subgroups = _make_param_groups_for_subset(
                model, group_config["params"], group_weight_decay, no_decay_modules, no_decay_params
            )
            for subgroup in group_subgroups:
                subgroup["lr"] = group_config.get("lr", lr)
                for key, value in group_config.items():
                    if key not in ["params", "lr", "weight_decay"]:
                        subgroup[key] = value
            split_param_groups.extend(group_subgroups)
        param_groups = split_param_groups

    # Filter again to cover the auto-built groups above: if the model has no
    # decayed params requiring grad, the decay group is empty and would carry
    # the same DCP-resume KeyError as an empty VLM vit group.
    param_groups = filter_empty_param_groups(param_groups)
    if not param_groups:
        raise ValueError("All optimizer param groups are empty; no trainable parameters to optimize.")

    if optimizer_config is not None and optimizer_config.state_offload == "cpu":
        # State offload is a placement choice, not a new algorithm: dispatch on it
        # first; the algorithm branch lives in the helper.
        return _build_state_offload_optimizer(
            optimizer_type,
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            optimizer_config=optimizer_config,
        )

    if optimizer_type == "adamw":
        foreach = not fused
        fused = fused
        optim = AdamW(param_groups, lr, betas, eps, weight_decay, fused=fused, foreach=foreach)
    elif optimizer_type == "qwen38_muon":
        cuda_group = None
        local_cuda = any(param.device.type == "cuda" for group in param_groups for param in group["params"])
        cuda_guard = local_cuda
        if torch.distributed.is_initialized() and not _QWEN_BUILD_DEFER_CUDA.get():
            flags = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(flags, local_cuda)
            cuda_guard = any(flags) or torch.distributed.get_backend() == "nccl"
        if cuda_guard and torch.distributed.is_initialized():
            cuda_group = _qwen38_cuda_training_group(get_parallel_state())
        optim = Qwen38MuonAdamW(
            param_groups, lr, betas, eps, weight_decay, cuda_precision_group=cuda_group, **cpu_offload_kwargs
        )
    elif optimizer_type == "cpu_offload_adamw":
        optim = CPUOffloadAdamW(param_groups, lr, betas, eps, weight_decay, **cpu_offload_kwargs)
    elif optimizer_type == "full_fp32_adamw":
        optim = FullFP32AdamW(param_groups, lr, betas, eps, weight_decay)
    elif optimizer_type == "master_fp32_adamw":
        optim = MasterFP32AdamW(param_groups, lr, betas, eps, weight_decay)
    elif optimizer_type == "adafactor":
        optim = _build_adafactor(param_groups, lr=lr, weight_decay=weight_decay, model=model)
    elif optimizer_type == "anyprecision_adamw":
        optim = AnyPrecisionAdamW(param_groups, lr, betas, eps, weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer selection: {optimizer_type!r}.")

    if optimizer_type in ("cpu_offload_adamw", "full_fp32_adamw", "master_fp32_adamw", "qwen38_muon"):
        if optimizer_type == "qwen38_muon":
            return MultiOptimizer(
                model,
                {"qwen38_muon": optim},
                ["qwen38_muon"],
                qwen38_cuda_guard=cuda_guard,
                qwen38_cuda_group=cuda_group,
            )
        return MultiOptimizer(model, {"adamw": optim}, ["adamw"])
    return optim


def _is_extra_parallel_param(p: torch.nn.Parameter, extra_parallel_names: Sequence[str]) -> Optional[str]:
    """Return the ExtraParallel name for a plan-sharded param, or ``None``.

    Under FSDP2 a plan shard is a DTensor on the ``{para}_fsdp`` mesh. Without the
    wrap (``extra_parallel_only``) it stays a plain local tensor, and only the
    ``spec_info`` the plan attached says it holds distinct rows on every rank.
    """
    if DTensor is None or not isinstance(p, DTensor):
        spec_info = getattr(p, "spec_info", None)
        if spec_info is not None and isinstance(spec_info.placement, Shard):
            if spec_info.para_name in extra_parallel_names:
                return spec_info.para_name
        return None
    mesh = getattr(p, "device_mesh", None)
    names = getattr(mesh, "mesh_dim_names", []) if mesh is not None else []
    for para in extra_parallel_names:
        if f"{para}_fsdp" in names:
            return para
    return None


def _muon_param_groups(
    params: List[torch.nn.Parameter],
    head_blocks_by_param: Dict[int, int],
) -> Union[List[torch.nn.Parameter], List[Dict[str, Any]]]:
    """Split ``params`` into one Muon param group per head-block count.

    Groups are emitted in ascending block order so every rank iterates them in
    the same order: the all-to-all pairing in ``DistributedMuon`` is
    position-based.
    """
    if not head_blocks_by_param:
        return list(params)

    by_blocks: Dict[int, List[torch.nn.Parameter]] = {}
    for p in params:
        by_blocks.setdefault(head_blocks_by_param.get(id(p), 1), []).append(p)
    # The unsplit group stays free of ``head_blocks`` so its DCP state dict keys
    # match a run with head splitting disabled.
    return [
        {"params": group_params} if blocks == 1 else {"params": group_params, "head_blocks": blocks}
        for blocks, group_params in sorted(by_blocks.items())
    ]


def _build_muon_with_adamw(
    model: "nn.Module",
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    fused: bool,
    no_decay_modules: Optional[List[str]],
    no_decay_params: Optional[List[str]],
    muon_kwargs: Optional[Dict[str, Any]],
    optimizer_config: Optional["OptimizerConfig"] = None,
) -> "MultiOptimizer":
    """Build a Muon (2D/3D hidden weights) + AdamW (everything else) MultiOptimizer.

    ExtraParallel params are split into separate sub-optimizers so DCP state
    dict keys and grad-clipping metadata stay keyed by mesh.
    """
    muon_kwargs = dict(muon_kwargs or {})
    # Placement for Muon's momentum buffer. The AdamW half of this multi-optimizer
    # has its own state-offload branch below; Muon needs its own because its
    # momentum is one tensor per parameter, not two, and is read every step.
    state_offload = optimizer_config is not None and optimizer_config.state_offload == "cpu"
    state_offload_pin_memory = True if optimizer_config is None else optimizer_config.state_offload_pin_memory
    state_offload_fraction = 0.8 if optimizer_config is None else optimizer_config.state_offload_device_memory_fraction
    # Summary-only keys; not DistributedMuon ctor args.
    expert_zero_comm = bool(muon_kwargs.pop("expert_zero_comm", False))
    adamw_lr = float(lr)
    head_group_size = int(muon_kwargs.pop("head_group_size", 0) or 0)
    head_split_modules = tuple(muon_kwargs.pop("head_split_modules", None) or ())
    if head_group_size < 0:
        raise ValueError(f"muon_head_group_size must be >= 0 (0 disables head splitting), got {head_group_size}")
    if head_group_size >= 1 and not head_split_modules:
        raise ValueError(
            f"muon_head_group_size={head_group_size} requires muon_head_split_modules: there is no "
            "default list, because which attention projections benefit from head splitting depends "
            "on the architecture. List the modules to split as leaf names or dotted path suffixes, "
            "e.g. ['self_attn.q_b_proj'] for DeepSeek V4/V3 MLA up-projections or "
            "['q_proj', 'k_proj', 'v_proj'] for GQA attention."
        )
    # The single owner of the Muon-vs-AdamW LR policy: an unset Muon LR either
    # inherits the AdamW LR (match_rms_adamw) or takes the Moonlight-style 25x.
    muon_lr_explicit = muon_kwargs.get("lr") is not None
    if not muon_lr_explicit:
        adjust_lr_fn = muon_kwargs.get("adjust_lr_fn", "match_rms_adamw")
        muon_kwargs["lr"] = adamw_lr if adjust_lr_fn == "match_rms_adamw" else 25.0 * adamw_lr
    muon_params, adamw_params, muon_names, adamw_names = split_muon_adamw_params(
        model,
        no_decay_modules=no_decay_modules,
        no_decay_params=no_decay_params,
    )
    if not muon_params:
        raise ValueError(
            "Muon optimizer was selected but the model has no eligible 2D/3D parameters. "
            "Falling back to AdamW would be silent so we raise instead."
        )

    head_blocks_by_param: Dict[int, int] = {}
    head_split_names: List[str] = []
    if head_group_size >= 1:
        blocks_by_fqn = infer_head_block_counts(model, head_group_size, head_split_modules)
        muon_name_set = set(muon_names)
        param_by_name = dict(model.named_parameters())
        for fqn, blocks in sorted(blocks_by_fqn.items()):
            if fqn not in muon_name_set:  # routed to AdamW, nothing to scope
                continue
            head_blocks_by_param[id(param_by_name[fqn])] = blocks
            head_split_names.append(fqn)
        if not head_split_names:
            logger.warning_rank0(
                f"[Muon] muon_head_group_size={head_group_size} matched no attention projection; "
                f"every param stays on full-matrix Muon. Check muon_head_split_modules="
                f"{list(head_split_modules)} against this architecture's attention module names."
            )

    extra_parallel_aware = _should_build_extra_parallel_aware(model)
    parallel_state = get_parallel_state() if extra_parallel_aware else None
    extra_parallel_names = list(parallel_state.extra_parallel_names) if extra_parallel_aware else []

    def _split_by_ep(
        params: List[torch.nn.Parameter],
    ) -> Tuple[Dict[str, List[torch.nn.Parameter]], List[torch.nn.Parameter]]:
        per_para: Dict[str, List[torch.nn.Parameter]] = {p: [] for p in extra_parallel_names}
        non_para: List[torch.nn.Parameter] = []
        if not extra_parallel_aware:
            return per_para, list(params)
        for p in params:
            para = _is_extra_parallel_param(p, extra_parallel_names)
            if para is not None:
                per_para[para].append(p)
            else:
                non_para.append(p)
        return per_para, non_para

    muon_per_para, muon_non_para = _split_by_ep(muon_params)
    adamw_per_para, adamw_non_para = _split_by_ep(adamw_params)

    muon_lr = float(muon_kwargs.get("lr", 2e-2))
    adjust_lr_fn = muon_kwargs.get("adjust_lr_fn", "match_rms_adamw")
    ns_implementation = muon_kwargs.get("ns_implementation", "gram_quack")
    ns_steps = int(muon_kwargs.get("ns_steps", 5))
    lr_source = (
        "explicit"
        if muon_lr_explicit
        else (
            "inherit optimizer.lr (match_rms_adamw)"
            if adjust_lr_fn == "match_rms_adamw"
            else "25x optimizer.lr (original)"
        )
    )
    logger.info_rank0(
        f"Muon optimizer: {len(muon_params)} param(s) on Muon, {len(adamw_params)} on AdamW. "
        f"First few Muon params: {muon_names[:5]}; first few AdamW params: {adamw_names[:5]}."
    )
    logger.info_rank0(
        "[Muon] "
        f"ns_implementation={ns_implementation}, ns_steps={ns_steps}, "
        f"adjust_lr_fn={adjust_lr_fn}, "
        f"muon_lr={muon_lr:g} ({lr_source}), adamw_lr={adamw_lr:g}, "
        f"muon_weight_decay={float(muon_kwargs.get('weight_decay', 0.0)):g}, "
        f"adamw_weight_decay={float(weight_decay):g}, "
        f"momentum={float(muon_kwargs.get('momentum', 0.95)):g}, "
        f"nesterov={bool(muon_kwargs.get('nesterov', True))}, "
        f"expert_zero_comm={expert_zero_comm} "
        "(applied at FSDP parallelize; see [muon_expert_zero_comm] logs), "
        f"expert_ns_max_experts={int(muon_kwargs.get('expert_ns_max_experts', -1))} "
        "(-1 = NS chunking disabled)."
    )
    if head_split_names:
        blocks_hist: Dict[int, int] = {}
        for blocks in head_blocks_by_param.values():
            blocks_hist[blocks] = blocks_hist.get(blocks, 0) + 1
        logger.info_rank0(
            f"[Muon] head split: {len(head_split_names)} param(s) orthogonalized in blocks of "
            f"{head_group_size} head(s); {{blocks: params}}={dict(sorted(blocks_hist.items()))}; "
            f"first few: {head_split_names[:3]}."
        )
    if extra_parallel_aware:
        for para in extra_parallel_names:
            logger.info_rank0(
                f"Muon split for {para}: muon_{para}={len(muon_per_para[para])}, "
                f"adamw_{para}={len(adamw_per_para[para])}, "
                f"muon_non_extra_parallel={len(muon_non_para)}, adamw_non_extra_parallel={len(adamw_non_para)}"
            )

    def _make_muon(params: List[torch.nn.Parameter]) -> DistributedMuon:
        return DistributedMuon(
            _muon_param_groups(params, head_blocks_by_param),
            lr=muon_kwargs.get("lr", 2e-2),
            weight_decay=muon_kwargs.get("weight_decay", 0.0),
            momentum=muon_kwargs.get("momentum", 0.95),
            nesterov=muon_kwargs.get("nesterov", True),
            ns_coefficients=tuple(muon_kwargs.get("ns_coefficients", (3.4445, -4.7750, 2.0315))),
            eps=muon_kwargs.get("eps", 1e-7),
            ns_steps=muon_kwargs.get("ns_steps", 5),
            adjust_lr_fn=muon_kwargs.get("adjust_lr_fn", "match_rms_adamw"),
            ns_implementation=muon_kwargs.get("ns_implementation", "gram_quack"),
            gram_ns_reset_iterations=muon_kwargs.get("gram_ns_reset_iterations", (2,)),
            expert_ns_max_experts=muon_kwargs.get("expert_ns_max_experts", -1),
            state_offload=state_offload,
            state_offload_pin_memory=state_offload_pin_memory,
            state_offload_device_memory_fraction=state_offload_fraction,
        )

    def _make_adamw(params: List[torch.nn.Parameter]) -> Optimizer:
        groups = _make_param_groups_for_subset(model, params, weight_decay, no_decay_modules, no_decay_params)
        if state_offload:
            # Same placement choice as the Muon half: the AdamW leaf (embeddings,
            # lm_head, norms) keeps its two moments on the host too.
            from .swap_adamw import SwapAdamW

            return SwapAdamW(
                groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                device_memory_fraction=(
                    0.8 if optimizer_config is None else optimizer_config.state_offload_device_memory_fraction
                ),
                pin_memory=state_offload_pin_memory,
            )
        foreach = not fused
        return AdamW(groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=fused, foreach=foreach)

    optimizer_dict: Dict[str, Optimizer] = {}
    if extra_parallel_aware:
        for para in extra_parallel_names:
            if muon_per_para[para]:
                optimizer_dict[f"muon_{para}"] = _make_muon(muon_per_para[para])
        if muon_non_para:
            optimizer_dict["muon_non_extra_parallel"] = _make_muon(muon_non_para)
    else:
        optimizer_dict["muon"] = _make_muon(muon_non_para)

    if extra_parallel_aware:
        for para in extra_parallel_names:
            if adamw_per_para[para]:
                optimizer_dict[para] = _make_adamw(adamw_per_para[para])
        if adamw_non_para:
            optimizer_dict["non_extra_parallel"] = _make_adamw(adamw_non_para)
    elif adamw_params:
        optimizer_dict["adamw"] = _make_adamw(adamw_non_para)

    # Say where the state actually landed. A run configured for host momentum
    # looks identical in the logs whether the offload took or silently did nothing.
    if state_offload:
        for name, sub in optimizer_dict.items():
            if not hasattr(sub, "state_offload"):
                continue
            resident = sum(
                local.numel() * local.element_size()
                for group in sub.param_groups
                for p in group["params"]
                for local in (p.to_local() if hasattr(p, "to_local") else p,)
            )
            logger.info_rank0(
                f"[state_offload] {name}: {type(sub).__name__} keeps momentum on host "
                f"({resident / 1024**3:.2f} GiB of local shard momentum, streamed in budget-sized batches)"
            )

    # Grad clipping groups by mesh, not by optimizer type.
    if extra_parallel_aware:
        model._extra_parallel_param_groups = {
            para: list(muon_per_para[para]) + list(adamw_per_para[para]) for para in extra_parallel_names
        }
        model._extra_parallel_param_groups["non_extra_parallel"] = list(muon_non_para) + list(adamw_non_para)

    return MultiOptimizer(model, optimizer_dict, key_names=list(optimizer_dict.keys()))


@_coordinate_qwen_builder
def build_extra_parallel_fsdp2_optimizer(
    model: "nn.Module",
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    fused: bool = False,
    optimizer_type: str = "adamw",
    param_groups: Optional[List[Dict[str, Any]]] = None,
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
    cpu_offload_kwargs: Optional[Dict[str, Any]] = None,
    optimizer_config: Optional["OptimizerConfig"] = None,
):
    """
    Build a MultiOptimizer instance when model is parallelized with ExtraParallel+FSDP2

    If param_groups provided, it can be a list of dicts with arbitrary parameter groups:
    - Example: [{"params": params1, "lr": lr1},
                {"params": params2, "lr": lr2},
                {"params": params3, "lr": lr3}]
    - Each group's params are automatically split into ExtraParallel1, ExtraParallel2, ... and non-ExtraParallel based on DTensor mesh
    - Custom learning rates and other optimizer settings are preserved per group
    """
    if isinstance(betas, list):
        betas = tuple(betas)
    parallel_state = get_parallel_state()

    # Collect all ExtraParallel and non-ExtraParallel parameters across all groups
    extra_parallel_groups = {
        para: []  # List[Dict[str, Any]]
        for para in parallel_state.extra_parallel_names
    }
    non_extra_parallel_groups: List[Dict[str, Any]] = []

    # Process custom param_groups if provided
    if param_groups is not None:
        # Validate param_groups structure
        assert isinstance(param_groups, list), "param_groups must be a list"

        # Process each parameter group
        for group_config in param_groups:
            assert "params" in group_config, (
                f"Each group in param_groups must contain 'params' key, got: {group_config}"
            )

            # Extract group-specific settings
            group_lr = group_config.get("lr", lr)
            group_weight_decay = group_config.get("weight_decay", weight_decay)
            group_params = group_config["params"]

            # Split this group's params into ExtraParallel and non-ExtraParallel
            group_extra_parallel_params = {
                para: []  # List[torch.nn.Parameter]
                for para in parallel_state.extra_parallel_names
            }
            group_non_extra_parallel_params: List[torch.nn.Parameter] = []

            for p in group_params:
                if not p.requires_grad:
                    continue

                para = _is_extra_parallel_param(p, parallel_state.extra_parallel_names)
                if para is not None:
                    group_extra_parallel_params[para].append(p)
                else:
                    group_non_extra_parallel_params.append(p)

            def split_weight_decay(
                params, group_config=group_config, group_lr=group_lr, group_weight_decay=group_weight_decay
            ):
                groups = _make_param_groups_for_subset(
                    model, params, group_weight_decay, no_decay_modules, no_decay_params
                )
                for subgroup in groups:
                    subgroup["lr"] = group_lr
                    subgroup.update(
                        {
                            key: value
                            for key, value in group_config.items()
                            if key not in ("params", "lr", "weight_decay")
                        }
                    )
                return groups

            # Keep legacy EP decay subgroup boundaries and explicit group options.
            for para in parallel_state.extra_parallel_names:
                if group_extra_parallel_params[para]:
                    group_para_subgroups = split_weight_decay(group_extra_parallel_params[para])
                    extra_parallel_groups[para].extend(group_para_subgroups)

            if group_non_extra_parallel_params:
                group_non_extra_parallel_subgroups = split_weight_decay(group_non_extra_parallel_params)
                non_extra_parallel_groups.extend(group_non_extra_parallel_subgroups)
    else:
        # Default case (param_groups is None): all model parameters with uniform settings(lr)
        extra_parallel_params = {
            para: []  # List[torch.nn.Parameter]
            for para in parallel_state.extra_parallel_names
        }
        non_extra_parallel_params: List[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue

            para = _is_extra_parallel_param(p, parallel_state.extra_parallel_names)
            if para is not None:
                logger.debug_rank0(f"Adding {name} to {para}_params in extra_parallel+fsdp2 optimizer")
                extra_parallel_params[para].append(p)
            else:
                logger.debug_rank0(f"Adding {name} to non_extra_parallel_params in extra_parallel+fsdp2 optimizer")
                non_extra_parallel_params.append(p)

        # Build param groups with weight decay handling
        extra_parallel_groups = {
            para: _make_param_groups_for_subset(
                model, extra_parallel_params[para], weight_decay, no_decay_modules, no_decay_params
            )
            for para in parallel_state.extra_parallel_names
        }
        non_extra_parallel_groups = _make_param_groups_for_subset(
            model, non_extra_parallel_params, weight_decay, no_decay_modules, no_decay_params
        )

    # Each SwapAdamW leaf owns its own swap stream: the MultiOptimizer steps its
    # leaves serially and every leaf drains its stream at the end of its own
    # ``step``, so there is no cross-leaf copy to serialize.

    def _build(groups: Sequence[Dict[str, Any]]) -> Optimizer:
        if optimizer_config is not None and optimizer_config.state_offload == "cpu":
            # Same outer dispatch as the dense path: offload decides placement,
            # the helper decides the algorithm.
            return _build_state_offload_optimizer(
                optimizer_type,
                groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                optimizer_config=optimizer_config,
            )
        if optimizer_type == "adamw":
            nonlocal fused
            foreach = not fused
            _fused = fused
            return AdamW(groups, lr, betas, eps, weight_decay, fused=_fused, foreach=foreach)
        elif optimizer_type == "qwen38_muon":
            return Qwen38MuonAdamW(groups, lr, betas, eps, weight_decay, **(cpu_offload_kwargs or {}))
        elif optimizer_type == "cpu_offload_adamw":
            return CPUOffloadAdamW(groups, lr, betas, eps, weight_decay, **(cpu_offload_kwargs or {}))
        elif optimizer_type == "full_fp32_adamw":
            return FullFP32AdamW(groups, lr, betas, eps, weight_decay)
        elif optimizer_type == "master_fp32_adamw":
            return MasterFP32AdamW(groups, lr, betas, eps, weight_decay)
        elif optimizer_type == "adafactor":
            return _build_adafactor(groups, lr=lr, weight_decay=weight_decay, model=model)
        elif optimizer_type == "anyprecision_adamw":
            return AnyPrecisionAdamW(groups, lr, betas, eps, weight_decay)
        else:
            raise ValueError(f"Unsupported ExtraParallel optimizer selection: {optimizer_type!r}.")

    optimizer_dict: Dict[str, Optimizer] = {}
    for para in parallel_state.extra_parallel_names:
        if extra_parallel_groups[para]:
            optimizer_dict[para] = _build(extra_parallel_groups[para])
    if non_extra_parallel_groups:
        optimizer_dict["non_extra_parallel"] = _build(non_extra_parallel_groups)

    # cache for ExtraParallel-aware grad clipping helpers
    model._extra_parallel_param_groups = {
        para: [p for g in extra_parallel_groups[para] for p in g.get("params", [])]
        if extra_parallel_groups[para]
        else []
        for para in parallel_state.extra_parallel_names
    }
    model._extra_parallel_param_groups["non_extra_parallel"] = (
        [p for g in non_extra_parallel_groups for p in g.get("params", [])] if non_extra_parallel_groups else []
    )
    # Sidecar set for the grad clipper: ids of ``LoraSharedExperts`` LoRA params
    # that landed in some ``extra_parallel_params[para]`` bucket above. They live
    # on the inner ``ep_fsdp`` FSDP mesh (so they cannot be moved to the
    # ``non_extra_parallel`` optimizer — its DTensors are on a different mesh and
    # ``foreach_*`` ops reject mixed-mesh tensor lists), but unlike the EP-sliced
    # base experts and Mode-1 per-expert LoRA they are *replicated* across the
    # EP group (kept in lock-step by ``LoraSharedExperts._ensure_ep_grad_sync_hooks``).
    # ``extra_parallel_fsdp2_clip_grad_norm`` uses this set to skip the EP all-reduce
    # for these params; otherwise their squared norms are summed once per EP rank
    # and the global norm comes out larger than the EP=1 baseline, breaking
    # cross-EP grad-norm parity (and therefore any optimizer step that depends
    # on the clipped grad).
    model._ep_replicated_lora_param_ids = _collect_ep_replicated_lora_param_ids(model)

    key_names = list(optimizer_dict.keys())

    # Build MultiOptimizer and attach a pre-step hook to sanitize DTensor states
    cuda_group = None
    cuda_guard = (
        False
        if _QWEN_BUILD_DEFER_CUDA.get()
        else _qwen38_cuda_domain(optimizer_type, parallel_state, optimizer_dict.values())
    )
    if optimizer_type == "qwen38_muon" and torch.distributed.is_initialized() and not _QWEN_BUILD_DEFER_CUDA.get():
        cuda_guard = cuda_guard or torch.distributed.get_backend() == "nccl"
        if cuda_guard:
            cuda_group = _qwen38_cuda_training_group(parallel_state)
    multi_opt = MultiOptimizer(
        model, optimizer_dict, key_names=key_names, qwen38_cuda_guard=cuda_guard, qwen38_cuda_group=cuda_group
    )

    return multi_opt
