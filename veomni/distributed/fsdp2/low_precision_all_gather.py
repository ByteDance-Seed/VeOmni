# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Native FSDP2 low-precision all-gather extensions for DeepGEMM FP8 experts and dense MXFP8 projections."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from ...arguments.arguments_types import (
    SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES,
    normalize_low_precision_all_gather,
)
from ...ops.kernels.moe_experts.shared.fp8_weight import FP8ExpertWeight
from ...ops.registry import VeomniOp
from ...ops.torchao import MXFP8_BLOCK_SIZE, _require_mxfp8_runtime
from ...utils.device import IS_CUDA_AVAILABLE, get_device_type, get_torch_device
from .low_precision_weight import MXFP8AllGather


class _ExpertAllGather:
    def __init__(self, shape, shard_dim):
        self.shape = tuple(shape)
        self.shard_dim = shard_dim

    def pre(self, local, mesh, outer_size, outer_stride, module, mp_policy):
        from ...ops.kernels.moe_experts.shared.deepgemm import quantize_weights

        qdata, scale, _, _ = quantize_weights(local, store_transpose=False, round_bf16=True)
        gathered = scale.new_empty((mesh.size(), *scale.shape))
        work = dist.all_gather_into_tensor(gathered.flatten(), scale.flatten(), group=mesh.get_group(), async_op=True)
        # Keep both buffers alive until completion. Compact scales cannot be a
        # second native extension output: Torch 2.11's Shard(1) copy-out reshapes
        # every output using the original parameter's (much larger) shard shape.
        # Byte views preserve the FP8 bits and avoid ATen's scalar float8-copy
        # conversion kernels in native FSDP packing and nonzero-dim copy-out.
        return (qdata.view(torch.uint8),), (gathered, scale, work)

    def post(self, local, outputs, metadata, param_dtype, *, out=None):
        gathered, local_scale, work = metadata
        work.wait()
        # Scale AG was launched on FSDP's copy-in stream. Its consumer runs on
        # the copy-out stream; prevent the allocator recycling that input early.
        stream = get_torch_device().current_stream(gathered.device)
        gathered.record_stream(stream)
        local_scale.record_stream(stream)
        scale = torch.cat(gathered.unbind(0), dim=self.shard_dim)
        qdata = outputs[0].view(torch.float8_e4m3fn).view(self.shape)
        if out is not None:
            target = out.to_local() if isinstance(out, DTensor) else out
            target.qdata.view(torch.uint8).copy_(qdata.view(torch.uint8))
            target.scale.copy_(scale)
            return None
        weight = FP8ExpertWeight(qdata, scale)
        # Native FSDP owns the qdata all-gather buffer; ask it to allocate/free
        # scales on the same unshard/reshard lifecycle too.
        return weight, (scale,)


def _deepgemm_experts(model):
    return (
        (name, module)
        for name, module in model.named_modules()
        if getattr(getattr(module, "veomni_moe", None), "impl", None) == "deepgemm"
    )


def has_fp8_all_gather_targets(model: nn.Module) -> bool:
    """Whether this model binds any DeepGEMM FP8 routed expert modules."""
    return next(_deepgemm_experts(model), None) is not None


def register_deepgemm_fp8_all_gather(model: torch.nn.Module) -> int:
    """Install hooks after FSDP wrapping/materialization and before first forward.

    Select only modules whose instance-local moe_experts handle uses DeepGEMM.
    Master shards remain ordinary tensors. Complete 128x128 blocks must fit
    inside each shard; uneven and block-splitting layouts fail before training.
    This integration targets the pinned Torch 2.11 eager FSDP extension API.
    Models without matching experts register no hooks. Selected experts must
    satisfy all shape, device and FSDP checks regardless of model scope.
    """
    selected = {}
    for name, module in _deepgemm_experts(model):
        params = list(module.named_parameters(recurse=False))
        if len(params) != 2 or any(p.ndim != 3 for _, p in params):
            raise ValueError(f"FP8 all-gather requires two merged expert weights: {name}.")
        for param_name, param in params:
            selected[id(param)] = f"{name}.{param_name}"
    if not selected:
        return 0
    pending = []
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        state = module._get_fsdp_state()
        group = state._fsdp_param_group
        if group is None:
            continue
        for param in group.fsdp_params:
            if id(param.sharded_param) not in selected:
                continue
            name = selected[id(param.sharded_param)]
            if group._reset_sharded_params or hasattr(param, "_unsharded_param"):
                raise ValueError("Install FP8 all-gather before FSDP's first forward/unshard.")
            if param.offload_to_cpu or (
                param.post_forward_mesh_info is not None and param.post_forward_mesh_info is not param.mesh_info
            ):
                raise ValueError("FP8 all-gather does not support CPU offload or partial resharding.")
            if param.mp_policy.param_dtype != torch.bfloat16:
                raise ValueError("FP8 all-gather requires FSDP mixed_precision.param_dtype='bfloat16'.")
            local = param._sharded_local_tensor
            shape, dim, world = param._orig_size, param.fsdp_placement.dim, param.shard_mesh_from_root.size()
            if (
                not IS_CUDA_AVAILABLE
                or local.device.type != get_device_type()
                or torch.version.hip is not None
                or get_torch_device().get_device_capability(local.device) not in ((9, 0), (10, 0))
                or local.dtype not in (torch.float32, torch.bfloat16)
                or not local.is_contiguous()
                or min(local.shape) == 0
                or local.shape[1] % 128
                or local.shape[2] % 128
                or shape[dim] % world
            ):
                raise ValueError(
                    f"FP8 all-gather needs contiguous CUDA BF16/FP32, even shards and full 128x128 blocks: {name}, {tuple(local.shape)}."
                )
            if hasattr(local, "fsdp_pre_all_gather") or hasattr(local, "fsdp_post_all_gather"):
                raise ValueError(f"An all-gather extension is already installed on {name}.")
            pending.append((local, _ExpertAllGather(shape, dim)))
    if len(pending) != len(selected):
        raise ValueError("Every selected expert must be managed by native FSDP2.")
    # Validate all parameters before installing any hooks.
    for local, hook in pending:
        local.fsdp_pre_all_gather = MethodType(hook.pre, local)
        local.fsdp_post_all_gather = MethodType(hook.post, local)
    return len(pending)


def _mxfp8_projections(model: nn.Module):
    """Yield the actual projections consumed by bound dense MXFP8 rows, including aliases."""
    for path, owner in model.named_modules(remove_duplicate=False):
        for attr, op in vars(owner).items():
            if not (
                isinstance(op, VeomniOp)
                and op.variant == "standard"
                and op.op in ("linear", "gated_mlp")
                and op.impl == "torchao"
                and op.kwargs.get("dtype") == "mxfp8"
            ):
                continue
            # Linear sites call veomni_<attr>(self.<attr>, x). A gated MLP
            # consumes all three children through the same handle.
            if op.op == "linear":
                if not attr.startswith("veomni_"):
                    owner_attr = f"{path}.{attr}" if path else attr
                    raise ValueError(
                        f"MXFP8 all-gather expects linear VeomniOp attribute '{owner_attr}' "
                        "to be named 'veomni_<child_attr>'."
                    )
                names = (attr.removeprefix("veomni_"),)
            else:
                names = ("gate_proj", "up_proj", "down_proj")
            for name in names:
                yield f"{path}.{name}" if path else name, getattr(owner, name, None), op


def has_mxfp8_all_gather_targets(model: nn.Module) -> bool:
    """Whether this model bound an MXFP8 dense projection or gated MLP."""
    return next(_mxfp8_projections(model), None) is not None


def _validate_shared_mxfp8_weight_units(model: nn.Module, aliases: Mapping[str, str] | None) -> None:
    for alias, first_name in (aliases or {}).items():
        if model.get_parameter(alias) is not model.get_parameter(first_name):
            raise ValueError(f"Shared MXFP8 weights must belong to the same FSDP unit: {first_name}, {alias}.")


def _selected_weights(model):
    selected = {}
    shared_aliases = {}
    selected_names = set()
    for path, layer, op in _mxfp8_projections(model):
        fqn = f"{path}.weight"
        if layer is None:
            raise ValueError(f"MXFP8 all-gather could not find child projection module at '{path}'.")
        if type(layer) is not nn.Linear:
            raise ValueError(f"MXFP8 all-gather requires a plain nn.Linear at {fqn}, got {type(layer).__name__}.")
        emulated = op.kwargs.get("emulated")
        if emulated is None:
            emulated = False
        elif type(emulated) is not bool:
            raise ValueError(f"MXFP8 emulated must be a bool or None: {path}.")
        param_id = id(layer.weight)
        first_name, first_mode = selected.setdefault(param_id, (fqn, emulated))
        if first_mode != emulated:
            raise ValueError(f"Shared MXFP8 weight has conflicting emulated modes: {first_name}, {fqn}.")
        if first_name != fqn:
            shared_aliases[fqn] = first_name
        selected_names.add(fqn)
    # FSDP exposes the same gathered weight at every alias. An eager consumer
    # (for example a tied embedding) cannot read the two MXFP8 representations.
    if selected:
        for fqn, weight in model.named_parameters(remove_duplicate=False):
            if id(weight) in selected and fqn not in selected_names:
                raise ValueError(f"Selected MXFP8 weight {selected[id(weight)][0]} is also used by {fqn}.")
    return selected, shared_aliases


def shared_mxfp8_weight_aliases(model: nn.Module) -> dict[str, str]:
    """Validate the original consumers and record selected ties before FSDP replaces parameters."""
    _, aliases = _selected_weights(model)
    return aliases


def _validate_mxfp8_param(param, fqn: str) -> None:
    """Reject an FSDP parameter whose layout the MXFP8 transport cannot serve.

    Split out from :func:`register_mxfp8_all_gather` so each rejection is
    reachable in a unit test; a tensor-parallel wrap in particular cannot be
    built on a CPU-only Gloo mesh.
    """
    if param.is_dtensor:
        # A DTensor parameter means the wrap also carries a TP spec; FSDP would
        # re-wrap the gathered payload with that spec, which the compute-only
        # MXFP8 view cannot express. Say so rather than letting it fall through
        # to the shard-shape message below.
        raise ValueError(
            f"MXFP8 all-gather does not support tensor parallel; {fqn} is sharded by TP as well as FSDP2."
        )
    shape = param._orig_size
    local = param._sharded_local_tensor
    world = param.shard_mesh_from_root.size()
    if (
        param.fsdp_placement.dim != 0
        or len(shape) != 2
        or shape[0] % world
        or tuple(local.shape) != (shape[0] // world, shape[1])
        or any(n == 0 or n % MXFP8_BLOCK_SIZE for n in local.shape)
        or not local.is_contiguous()
        or local.is_meta
        or local.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(f"MXFP8 all-gather needs an even dim-0 shard of complete 32-element blocks: {fqn}.")


def register_mxfp8_all_gather(model: nn.Module) -> int:
    """Bind native extensions after materialization and before the first unshard."""
    selected, _ = _selected_weights(model)
    if not selected:
        return 0

    pending = []
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        group = module._get_fsdp_state()._fsdp_param_group
        if group is None:
            continue
        for param in group.fsdp_params:
            if id(param.sharded_param) not in selected:
                continue
            fqn, emulated = selected[id(param.sharded_param)]
            if group._reset_sharded_params or hasattr(param, "_unsharded_param"):
                raise ValueError(f"Install MXFP8 all-gather before the first FSDP unshard of {fqn}.")
            if param.offload_to_cpu or (
                param.post_forward_mesh_info is not None and param.post_forward_mesh_info is not param.mesh_info
            ):
                raise ValueError(f"MXFP8 all-gather requires accelerator shards and full or no resharding: {fqn}.")
            if param.mp_policy.param_dtype != torch.bfloat16:
                raise ValueError(f"MXFP8 all-gather requires BF16 mixed precision: {fqn}.")
            _validate_mxfp8_param(param, fqn)
            local = param._sharded_local_tensor
            if hasattr(local, "fsdp_pre_all_gather") or hasattr(local, "fsdp_post_all_gather"):
                raise ValueError(f"An FSDP all-gather hook is already installed on {fqn}.")
            _require_mxfp8_runtime(None if emulated else local.device)
            pending.append((local, MXFP8AllGather(emulated)))

    if len(pending) != len(selected):
        raise ValueError("Every selected MXFP8 weight must be managed by native FSDP2.")
    for local, hooks in pending:
        local.fsdp_pre_all_gather = MethodType(hooks.pre, local)
        local.fsdp_post_all_gather = MethodType(hooks.post, local)
    return len(pending)


@dataclass(frozen=True)
class _AllGatherTransport:
    """Registry entry for one quantized FSDP2 parameter all-gather transport."""

    name: str
    has_targets: Callable[[nn.Module], bool]
    register: Callable[[nn.Module], int]
    pre_shard: Callable[[nn.Module], Any] | None = None
    post_shard: Callable[[nn.Module, Any], None] | None = None


# Concrete low-precision all-gather transports keyed by mode name. New formats
# (e.g. FP4 or dense FP8) plug in here without adding new config flags or
# runtime parameters.
_TRANSPORTS: dict[str, _AllGatherTransport] = {
    "fp8": _AllGatherTransport(
        name="fp8",
        has_targets=has_fp8_all_gather_targets,
        register=register_deepgemm_fp8_all_gather,
    ),
    "mxfp8": _AllGatherTransport(
        name="mxfp8",
        has_targets=has_mxfp8_all_gather_targets,
        register=register_mxfp8_all_gather,
        pre_shard=shared_mxfp8_weight_aliases,
        post_shard=_validate_shared_mxfp8_weight_units,
    ),
}

assert set(_TRANSPORTS) | {"auto"} == set(SUPPORTED_LOW_PRECISION_ALL_GATHER_MODES)


def resolve_low_precision_all_gather(
    model: nn.Module,
    modes,
    mixed_precision,
    *,
    fsdp_mode: str = "fsdp2",
    offload: bool = False,
    extra_parallel_only: bool = False,
    compile_enabled: bool = False,
    sharded: bool = True,
) -> tuple[str, ...]:
    """Validate and resolve active low-precision all-gather transports for ``model``.

    Returns the concrete transport names (e.g. ``("fp8",)``, ``("mxfp8",)``, or
    ``("fp8", "mxfp8")``) that have matching bound ops on ``model``. Requested
    transports with no matching ops are ignored so a shared accelerator policy
    can be inherited by modules without those ops. A single-rank FSDP2 mesh
    (``sharded=False``) shards nothing and degrades cleanly to ordinary all-gather.
    """
    requested = normalize_low_precision_all_gather(modes)
    if not requested:
        return ()

    candidates = tuple(_TRANSPORTS) if requested == ("auto",) else requested
    active = tuple(name for name in candidates if _TRANSPORTS[name].has_targets(model))
    if not active:
        return ()

    if fsdp_mode == "fsdp2" and not sharded:
        return ()

    if (
        fsdp_mode != "fsdp2"
        or extra_parallel_only
        or offload
        or mixed_precision is None
        or not mixed_precision.enable
        or mixed_precision.param_dtype != "bfloat16"
    ):
        raise ValueError(
            f"low_precision_all_gather ({', '.join(active)}) requires native FSDP2 "
            "with BF16 mixed precision and no CPU offload."
        )
    if compile_enabled:
        raise ValueError(f"low_precision_all_gather ({', '.join(active)}) does not support torch.compile.")
    return active


def prepare_low_precision_all_gather(model: nn.Module, transports: Sequence[str]) -> dict[str, Any]:
    """Run pre-sharding validation/snapshots for each active transport."""
    state: dict[str, Any] = {}
    for name in transports:
        fn = _TRANSPORTS[name].pre_shard
        if fn is not None:
            state[name] = fn(model)
    return state


def validate_low_precision_all_gather_after_shard(
    model: nn.Module, transports: Sequence[str], state: Mapping[str, Any]
) -> None:
    """Validate post-sharding invariants (such as shared-weight FSDP unit placement)."""
    for name in transports:
        fn = _TRANSPORTS[name].post_shard
        if fn is not None:
            fn(model, state.get(name))


def register_low_precision_all_gather(model: nn.Module, transports: Sequence[str]) -> dict[str, int]:
    """Install native FSDP2 all-gather hooks for each active transport."""
    counts: dict[str, int] = {}
    for name in transports:
        counts[name] = _TRANSPORTS[name].register(model)
    return counts
