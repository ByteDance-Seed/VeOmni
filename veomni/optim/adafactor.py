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

"""FSDP2/DTensor-aware Adafactor optimizer built on Hugging Face's ``Adafactor``."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from transformers.optimization import Adafactor

from ..utils.dtensor_utils import rewrap_dtensor_local


def _reduced_placement(placement, axis):
    if not isinstance(placement, (Shard, _StridedShard)):
        return placement
    if placement.dim == axis:
        return Replicate()
    dim = placement.dim - (placement.dim > axis)
    if isinstance(placement, _StridedShard):
        return _StridedShard(dim, split_factor=placement.split_factor)
    return Shard(dim)


def _replicate_partial_dtensor(value: torch.Tensor) -> torch.Tensor:
    """Finish reductions before an Adafactor statistic is reused in a sharded update."""
    if not isinstance(value, DTensor) or not any(isinstance(placement, Partial) for placement in value.placements):
        return value
    placements = tuple(Replicate() if isinstance(placement, Partial) else placement for placement in value.placements)
    return value.redistribute(placements=placements)


def _mean_over_dim(tensor: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Compute mean along ``dim`` without emitting ``ReduceOp.AVG`` on DTensors.

    NPU/HCCL rejects ``ReduceOp.AVG`` (which PyTorch DTensor emits for ``Partial("avg")``
    from ``tensor.mean(dim=...)`` on a sharded axis). Summing and dividing emits
    ``Partial("sum")`` / ``ReduceOp.SUM`` instead and works across GPU, NPU, and CPU.
    """
    if not isinstance(tensor, DTensor):
        return tensor.mean(dim=dim, keepdim=keepdim)
    total = _replicate_partial_dtensor(tensor.sum(dim=dim, keepdim=keepdim))
    return total.div_(tensor.shape[dim])


def _non_persistent_ep_spec(param: torch.nn.Parameter, extra_parallel_specs: dict[int, object] | None = None):
    """Return ``spec_info`` when ``param`` is sharded on a stripped ExtraParallel axis."""
    spec_info = extra_parallel_specs.get(id(param)) if extra_parallel_specs else None
    if spec_info is None:
        spec_info = getattr(param, "spec_info", None)
    if (
        spec_info is not None
        and isinstance(spec_info.placement, Shard)
        and getattr(spec_info, "persistent_fsdp_shard_dim", None) is None
    ):
        return spec_info
    return None


def _distributed_rms(tensor: torch.Tensor, ep_spec) -> torch.Tensor:
    """Compute global RMS across FSDP2 DTensors and non-persistent ExtraParallel groups.

    Uses ``(tensor * tensor).sum()`` rather than ``.mean()`` so all reductions use
    ``ReduceOp.SUM`` (safe on both NCCL and NPU/HCCL).
    """
    if not isinstance(tensor, DTensor) and ep_spec is None:
        return Adafactor._rms(tensor)
    sq_sum = _replicate_partial_dtensor((tensor * tensor).sum())
    local_sq = sq_sum.to_local() if isinstance(sq_sum, DTensor) else sq_sum
    total_numel = int(tensor.numel())
    if ep_spec is not None and dist.is_available() and dist.is_initialized():
        para_mesh = getattr(ep_spec, "para_mesh", None)
        if para_mesh is not None and para_mesh.size() > 1:
            local_sq = local_sq.clone()
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=para_mesh.get_group())
            total_numel *= int(para_mesh.size())
    return (local_sq / total_numel).sqrt()


def _adafactor_state_like(value: torch.Tensor, reference: torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(reference, DTensor):
        if not isinstance(value, DTensor):
            raise RuntimeError(f"Adafactor state {name!r} lost its DTensor placement")
        return value.to(dtype=reference.dtype)
    return value.to(reference)


class DistributedAdafactor(Adafactor):
    """Hugging Face Adafactor with placement-correct FSDP2/DTensor statistic states.

    Neither ``torch.optim.Adafactor`` (hardcodes ``scale_parameter=True`` and
    ``rho_t = min(lr, 1/sqrt(t))``, and fails on DTensors under both ``foreach=False``
    and ``foreach=True``) nor vanilla ``transformers.optimization.Adafactor``
    (initializes factored row/column states as plain tensors rather than DTensors)
    runs under PyTorch FSDP2. This subclass keeps numerical parity with
    ``transformers.optimization.Adafactor`` while preserving DTensor placements,
    reducing with ``ReduceOp.SUM`` (NPU/HCCL safe), and coordinating global RMS
    and factoring across non-persistent ExtraParallel groups.

    For 2D non-persistent ExtraParallel parameters whose stripped ExtraParallel
    shard dimension falls in the last two dimensions (e.g., 2D expert biases
    sharded on dim 0), factoring is disabled (unfactored ``exp_avg_sq``) so
    DTensor placements stay EP- and DCP-consistent. Note that changing
    ``para_size`` between ``1`` (factored) and ``> 1`` (unfactored) on such 2D
    parameters changes their optimizer state keys on checkpoint resume.
    """

    def __init__(self, *args, extra_parallel_specs: dict[int, object] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        # Keyed by `id(param)` outside `defaults`/`param_groups` so DCP state dicts stay clean.
        self._extra_parallel_specs = extra_parallel_specs or {}

    def _uses_factored_state(self, param, group, ep_spec):
        factored, use_first_moment = self._get_options(group, param.shape)
        if factored and ep_spec is not None:
            # Factoring a stripped EP axis would produce different layouts on EP owners.
            factored = ep_spec.placement.dim % param.ndim < param.ndim - 2
        return factored, use_first_moment

    def checkpoint_tensor_layouts(self, param, group):
        """Derive shapes and placements for this parameter without a synthetic step."""
        factored, first = self._uses_factored_state(
            param, group, _non_persistent_ep_spec(param, self._extra_parallel_specs)
        )
        reductions = (
            {"exp_avg_sq_row": param.ndim - 1, "exp_avg_sq_col": param.ndim - 2} if factored else {"exp_avg_sq": None}
        )
        if first:
            reductions["exp_avg"] = None
        local = param.to_local() if isinstance(param, DTensor) else param
        dtype = torch.float32 if param.dtype in (torch.float16, torch.bfloat16) else param.dtype
        layouts = {}
        for field, axis in reductions.items():
            shape, local_shape = tuple(param.shape), tuple(local.shape)
            placements = getattr(param, "placements", None)
            if axis is not None:
                shape = shape[:axis] + shape[axis + 1 :]
                local_shape = local_shape[:axis] + local_shape[axis + 1 :]
                if placements is not None:
                    placements = tuple(_reduced_placement(p, axis) for p in placements)
            layouts[field] = (shape, local_shape, dtype, placements)
        return factored, layouts

    def allocate_checkpoint_tensor(self, param, layout):
        shape, local_shape, dtype, placements = layout
        local = torch.zeros(local_shape, dtype=dtype, device=param.device)
        if placements is None:
            return local
        stride = torch.empty(shape, device="meta").stride()
        return rewrap_dtensor_local(
            local, mesh=param.device_mesh, placements=placements, shape=torch.Size(shape), stride=stride
        )

    @staticmethod
    def _approx_sq_grad(exp_avg_sq_row: torch.Tensor, exp_avg_sq_col: torch.Tensor) -> torch.Tensor:
        row_mean = _mean_over_dim(exp_avg_sq_row, dim=-1, keepdim=True)
        r_factor = (exp_avg_sq_row / row_mean).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                if grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients.")

                state = self.state[p]
                ep_spec = _non_persistent_ep_spec(p, self._extra_parallel_specs)
                factored, use_first_moment = self._uses_factored_state(p, group, ep_spec)

                squared_update = (grad**2) + group["eps"][0]
                row_update = _mean_over_dim(squared_update, dim=-1) if factored else None
                col_update = _mean_over_dim(squared_update, dim=-2) if factored else None

                expected_sq_keys = ("exp_avg_sq_row", "exp_avg_sq_col") if factored else ("exp_avg_sq",)
                has_expected_state = (
                    state.get("factored", factored) == factored
                    and all(key in state for key in expected_sq_keys)
                    and (not use_first_moment or "exp_avg" in state)
                )
                if not has_expected_state:
                    # Also resets stale `step` and incompatible/cold moment keys when DCP
                    # resumes across topologies that toggle factoring (e.g. para_size=1 <-> >1),
                    # where `_init_optim_state` pre-fills destination moment keys before load.
                    state.clear()
                    state["step"] = 0
                    state["factored"] = factored
                    if use_first_moment:
                        state["exp_avg"] = torch.zeros_like(grad)
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros_like(row_update)
                        state["exp_avg_sq_col"] = torch.zeros_like(col_update)
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                    state["RMS"] = 0.0
                else:
                    state["factored"] = factored
                    if use_first_moment:
                        state["exp_avg"] = _adafactor_state_like(state["exp_avg"], grad, "exp_avg")
                    if factored:
                        state["exp_avg_sq_row"] = _adafactor_state_like(
                            state["exp_avg_sq_row"], row_update, "exp_avg_sq_row"
                        )
                        state["exp_avg_sq_col"] = _adafactor_state_like(
                            state["exp_avg_sq_col"], col_update, "exp_avg_sq_col"
                        )
                    else:
                        state["exp_avg_sq"] = _adafactor_state_like(state["exp_avg_sq"], grad, "exp_avg_sq")

                p_data_fp32 = p.float() if p.dtype in {torch.float16, torch.bfloat16} else p
                state["step"] += 1
                # Keep `state["RMS"]` as a plain Python float (and skip the all-reduce
                # entirely when `scale_parameter=False`) so DCP ExtraParallel state
                # conversion never encounters a 0-D DTensor.
                if group["scale_parameter"]:
                    rms = _distributed_rms(p_data_fp32, ep_spec)
                    state["RMS"] = float(rms.item())
                else:
                    state["RMS"] = 0.0
                lr = self._get_lr(group, state)
                beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])

                if factored:
                    exp_avg_sq_row = state["exp_avg_sq_row"]
                    exp_avg_sq_col = state["exp_avg_sq_col"]
                    exp_avg_sq_row.mul_(beta2t).add_(row_update, alpha=1.0 - beta2t)
                    exp_avg_sq_col.mul_(beta2t).add_(col_update, alpha=1.0 - beta2t)
                    update = self._approx_sq_grad(exp_avg_sq_row, exp_avg_sq_col)
                    update.mul_(grad)
                else:
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg_sq.mul_(beta2t).add_(squared_update, alpha=1.0 - beta2t)
                    update = exp_avg_sq.rsqrt().mul_(grad)

                update_rms = _distributed_rms(update, ep_spec)
                clip_denom = (update_rms / group["clip_threshold"]).clamp_(min=1.0)
                if isinstance(update, DTensor) and not isinstance(clip_denom, DTensor):
                    clip_denom = DTensor.from_local(
                        clip_denom,
                        device_mesh=update.device_mesh,
                        placements=[Replicate()] * update.device_mesh.ndim,
                    )
                update.div_(clip_denom)
                update.mul_(lr)
                if use_first_moment:
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(group["beta1"]).add_(update, alpha=1.0 - group["beta1"])
                    update = exp_avg
                if group["weight_decay"] != 0:
                    p_data_fp32.add_(p_data_fp32, alpha=-group["weight_decay"] * lr)
                p_data_fp32.add_(-update)
                if p.dtype in {torch.float16, torch.bfloat16}:
                    p.copy_(p_data_fp32)

        return loss


__all__ = ["DistributedAdafactor"]
