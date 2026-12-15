# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0.

"""Opt-in AdamW with FP32 master weights and BF16 moments.

Only local shards are touched; state tensors retain the parameter DTensor layout.
BF16 parameters are compute copies. The FP32 master is updated directly,
including decoupled weight decay; only the compute copy is rounded.
"""

import copy
import math
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from itertools import chain

import torch
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

from .checkpoint_adapter import register_rank_local_adamw


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _validated_step(step):
    if not torch.is_tensor(step) or isinstance(step, DTensor) or step.shape != () or step.dtype != torch.float32:
        raise RuntimeError("Optimizer checkpoint step must be an FP32 scalar; explicit migration is required")
    value = step.item()
    if not math.isfinite(value) or value < 0 or value != math.floor(value):
        raise RuntimeError("Optimizer checkpoint step must be a finite nonnegative integer")
    return step


def _wrap_local_like_parameter(local, param):
    if not isinstance(param, DTensor):
        return local
    if local.device.type == "cpu" and param.device_mesh.device_type != "cpu":
        metadata = DTensor.from_local(
            local.to("meta"),
            param.device_mesh,
            param.placements,
            run_check=False,
            shape=param.shape,
            stride=param.stride(),
        )
        return DTensor(local, metadata._spec, requires_grad=False)
    return DTensor.from_local(
        local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
    )


_PROVEN_DCP_STATE_LAYOUT = ContextVar("_PROVEN_DCP_STATE_LAYOUT", default=False)


@contextmanager
def _proven_dcp_state_layout():
    token = _PROVEN_DCP_STATE_LAYOUT.set(True)
    try:
        yield
    finally:
        _PROVEN_DCP_STATE_LAYOUT.reset(token)


def _align_state_to_parameter(tensor, param):
    """Restore an ExtraParallel-dropped DTensor to the parameter's runtime mesh.

    DCP stores ExtraParallel state on the temporary full ``(fsdp, extra)`` mesh,
    then drops the extra dimension before handing it back to the optimizer. The
    resulting local shard is correct, but its mesh and global metadata are not
    equal to the parameter's runtime layout. Rebuild that DTensor around the
    same local storage so a custom optimizer loader can consume a real cold
    resume without silently changing the state layout.
    """
    if not isinstance(param, DTensor):
        if isinstance(tensor, DTensor):
            raise RuntimeError("Optimizer checkpoint DTensor layout does not match parameter")
        return tensor
    if not isinstance(tensor, DTensor):
        raise RuntimeError("Optimizer checkpoint DTensor layout does not match parameter")
    if tensor.device_mesh == param.device_mesh and tensor.placements == param.placements:
        return tensor

    if not _PROVEN_DCP_STATE_LAYOUT.get():
        raise RuntimeError("Optimizer checkpoint DTensor mesh/placements do not match parameter")

    # A single ExtraParallel dimension is removed on load. Keep the FSDP/HSDP
    # prefix placements and reject every other mismatch rather than guessing.
    if len(tensor.placements) + 1 != len(param.placements):
        raise RuntimeError("Optimizer checkpoint DTensor mesh/placements do not match parameter")
    if tuple(tensor.placements) != tuple(param.placements[: len(tensor.placements)]):
        raise RuntimeError("Optimizer checkpoint DTensor mesh/placements do not match parameter")
    local = tensor.to_local()
    if local.shape != param.to_local().shape:
        raise RuntimeError("Optimizer checkpoint DTensor local shape does not match parameter")
    if tensor.device_mesh.device_type != param.device_mesh.device_type:
        raise RuntimeError("Optimizer checkpoint DTensor device type does not match parameter")

    return _wrap_local_like_parameter(local, param)


def _validate_chunk_size(chunk_size):
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("AdamW chunk_size must be a positive integer")


class MasterFP32AdamW(Optimizer):
    requires_exact_state_dtypes = True
    moment_dtype = torch.bfloat16

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, chunk_size=4194304):
        _validate_chunk_size(chunk_size)
        if lr < 0 or eps < 0 or weight_decay < 0:
            raise ValueError("Invalid AdamW hyperparameters")
        if not all(0 <= beta < 1 for beta in betas):
            raise ValueError("Invalid AdamW betas")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, chunk_size=chunk_size))

    def add_param_group(self, param_group):
        _validate_chunk_size(param_group.get("chunk_size", self.defaults["chunk_size"]))
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        # PyTorch's default loader casts floating-point state to the compute
        # parameter dtype, temporarily materializing BF16 copies of FP32 state.
        # Preserve its group validation, unassigned state and load-hook contract
        # while keeping our explicitly validated state precision.
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            result = hook(self, state_dict)
            if result is not None:
                state_dict = result
        state_dict = self._prepare_load_state_dict(state_dict)

        groups = self.param_groups
        saved_groups = copy.deepcopy(state_dict["param_groups"])
        for saved in saved_groups:
            _validate_chunk_size(saved.get("chunk_size"))
        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        if any(
            len(group["params"]) != len(saved["params"]) for group, saved in zip(groups, saved_groups, strict=True)
        ):
            raise ValueError(
                "loaded state dict contains a parameter group that doesn't match the size of optimizer's group"
            )
        if any(
            group.get("qwen3_image_row_mask") != saved.get("qwen3_image_row_mask")
            for group, saved in zip(groups, saved_groups, strict=True)
        ):
            raise RuntimeError(
                "Optimizer checkpoint Qwen3 image row-mask identity differs; explicit migration is required"
            )
        if any(
            group.get("qwen3_image_row_mask") is not None
            and (group.get("weight_decay") != 0.0 or saved.get("weight_decay") != 0.0)
            for group, saved in zip(groups, saved_groups, strict=True)
        ):
            raise RuntimeError("Optimizer checkpoint Qwen3 image row-mask requires zero weight decay")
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
            param = id_map.get(key)
            if param is None:
                restored[key] = saved
                continue
            restored[param] = self._restore_parameter_state(param, dict(saved), group_by_id[key])

        for group, saved in zip(groups, saved_groups, strict=True):
            saved["params"] = group["params"]
            if "param_names" in group and "param_names" not in saved:
                saved["param_names"] = group["param_names"]
        self.__setstate__({"state": restored, "param_groups": saved_groups})
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    def _prepare_load_state_dict(self, state_dict):
        """Normalize subclass-specific checkpoint entries after user pre-hooks."""
        return state_dict

    def _restore_parameter_state(self, param, saved, group):
        """Validate and place one entry between the shared pre/post load hooks."""
        if saved and set(saved) != {"step", "master_weight", "exp_avg", "exp_avg_sq"}:
            raise RuntimeError("Legacy AdamW checkpoint requires explicit migration")
        if saved:
            _validated_step(saved["step"])
        for name in ("master_weight", "exp_avg", "exp_avg_sq"):
            if name in saved:
                expected_dtype = torch.float32 if name == "master_weight" else self.moment_dtype
                tensor = _align_state_to_parameter(saved[name], param)
                if tensor.dtype != expected_dtype or tensor.shape != param.shape:
                    raise RuntimeError(f"Optimizer state {name} requires explicit precision/shape migration")
                saved[name] = tensor.to(device=param.device)
        if saved and torch.is_tensor(saved["step"]) and (group.get("capturable") or group.get("fused")):
            saved["step"] = saved["step"].to(dtype=torch.float32, device=param.device)
        return saved

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("MasterFP32AdamW does not support sparse gradients")
                if p.dtype not in (torch.bfloat16, torch.float32):
                    raise RuntimeError("MasterFP32AdamW supports BF16/FP32 parameters only")
                state = self.state[p]
                if not state:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32, device="cpu")
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key] = torch.zeros_like(p, dtype=self.moment_dtype)
                    state["master_weight"] = p.detach().to(dtype=torch.float32, copy=True)
                if "master_weight" not in state:
                    raise RuntimeError("Missing master_weight state: legacy checkpoint migration must be explicit")
                local = [_local(t) for t in (p, p.grad, state["exp_avg"], state["exp_avg_sq"], state["master_weight"])]
                if not all(t.is_contiguous() for t in local):
                    raise RuntimeError("MasterFP32AdamW requires contiguous local shards")
                w, g, m, v, c = [t.view(-1) for t in local]
                state["step"] += 1
                step = int(state["step"].item())
                lr = group["lr"]
                correction1 = 1 - beta1**step
                correction2 = math.sqrt(1 - beta2**step)
                for start in range(0, w.numel(), group["chunk_size"]):
                    section = slice(start, start + group["chunk_size"])
                    grad = g[section].float()
                    first = m[section].float().clone()
                    second = v[section].float().clone()
                    first.lerp_(grad, 1 - beta1)
                    second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    m[section].copy_(first)
                    v[section].copy_(second)
                    denom = second.sqrt().div_(correction2).add_(group["eps"])
                    effective = c[section]
                    effective.mul_(1 - lr * group["weight_decay"])
                    effective.addcdiv_(first, denom, value=-lr / correction1)
                    w[section].copy_(effective)
        return loss


class FullFP32AdamW(MasterFP32AdamW):
    """FP32 master and FP32 moments with BF16/FP32 compute parameters."""

    moment_dtype = torch.float32


def _master_state_dtype(optimizer, _param, field):
    return torch.float32 if field in ("step", "master_weight") else optimizer.moment_dtype


for _optimizer_type in (MasterFP32AdamW, FullFP32AdamW):
    register_rank_local_adamw(
        _optimizer_type,
        lambda _optimizer: nullcontext(),
        lambda optimizer: ("master-fp32-adamw-v1", str(optimizer.moment_dtype)),
        _master_state_dtype,
        lambda _optimizer, _param: False,
    )
