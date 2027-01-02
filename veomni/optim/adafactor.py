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
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from transformers.optimization import Adafactor


# Cap local elements held across Phase-1 -> Phase-2 in one coalesced step batch
# (~128 MiB of FP32 update temporaries) so large models bound peak memory while
# coalescing hundreds of parameters into a constant number of collectives.
_COALESCE_MAX_LOCAL_NUMEL = 32 * 1024 * 1024


class _UnsupportedCoalescedPlacement(Exception):
    """Signal fallback to the single-parameter DTensor path for exotic placements."""


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        stride[idx] = acc
        acc *= shape[idx]
    return tuple(stride)


def _sum_reduce_axes_and_placements(
    tensor: DTensor,
    reduced_dim: int | None,
) -> tuple[tuple[int, ...], tuple[Any, ...]]:
    """Return ``(reduce_axes, target_placements)`` for summing a DTensor locally.

    ``reduced_dim`` is the tensor dimension summed away (e.g. ``-1`` / ``-2`` for
    factored row/column statistics without ``keepdim``), or ``None`` for a
    full-tensor sum (RMS).
    """
    mesh = tensor.device_mesh
    target_dim = reduced_dim % tensor.ndim if reduced_dim is not None else None
    reduce_axes: list[int] = []
    target_placements: list[Any] = []
    for axis, placement in enumerate(tensor.placements):
        if isinstance(placement, Shard):
            if target_dim is None or placement.dim == target_dim:
                target_placements.append(Replicate())
                if mesh.size(axis) > 1:
                    reduce_axes.append(axis)
            elif placement.dim > target_dim:
                target_placements.append(Shard(placement.dim - 1))
            else:
                target_placements.append(placement)
        elif isinstance(placement, Partial):
            if placement.reduce_op != "sum":
                raise _UnsupportedCoalescedPlacement
            target_placements.append(Replicate())
            if mesh.size(axis) > 1:
                reduce_axes.append(axis)
        elif isinstance(placement, Replicate):
            target_placements.append(Replicate())
        else:
            raise _UnsupportedCoalescedPlacement
    return tuple(reduce_axes), tuple(target_placements)


def _run_coalesced_all_reduces(
    buckets: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor]]],
) -> None:
    """Pack pending local reduction tensors into one ``all_reduce`` per bucket key.

    Each bucket maps ``(device_mesh, reduce_axes, dtype)`` to a list of
    ``(source_scalar_or_tensor, destination_tensor)`` pairs. When
    ``source is destination`` the reduction runs in place on ``destination``.
    """
    for (mesh, reduce_axes, reduce_dtype), entries in buckets.items():
        if not entries:
            continue
        total_numel = sum(src.numel() for src, _ in entries)
        if total_numel == 0:
            continue
        device = entries[0][1].device
        flat = torch.empty(total_numel, dtype=reduce_dtype, device=device)
        offset = 0
        for src, _ in entries:
            count = src.numel()
            if count == 0:
                continue
            flat[offset : offset + count].copy_(src.reshape(-1))
            offset += count
        for axis in reduce_axes:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=mesh.get_group(axis))
        offset = 0
        for _, dst in entries:
            count = dst.numel()
            if count == 0:
                continue
            dst.copy_(flat[offset : offset + count].view_as(dst))
            offset += count


def _run_coalesced_group_all_reduces(
    group_buckets: dict[tuple[Any, torch.dtype], list[torch.Tensor]],
) -> None:
    """Pack pending 0-D scalar tensors into one ``all_reduce`` per process group."""
    for (group, dtype), tensors in group_buckets.items():
        if not tensors:
            continue
        device = tensors[0].device
        flat = torch.empty(len(tensors), dtype=dtype, device=device)
        for idx, tensor in enumerate(tensors):
            flat[idx] = tensor
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
        for idx, tensor in enumerate(tensors):
            tensor.copy_(flat[idx])


def _resolve_ep_para_group(ep_spec) -> tuple[Any | None, int]:
    """Return ``(para_group, para_size)`` when non-persistent EP spans > 1 rank."""
    if ep_spec is not None and dist.is_available() and dist.is_initialized():
        para_mesh = getattr(ep_spec, "para_mesh", None)
        if para_mesh is not None and para_mesh.size() > 1:
            return para_mesh.get_group(), int(para_mesh.size())
    return None, 1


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

    @staticmethod
    def _approx_sq_grad(exp_avg_sq_row: torch.Tensor, exp_avg_sq_col: torch.Tensor) -> torch.Tensor:
        row_mean = _mean_over_dim(exp_avg_sq_row, dim=-1, keepdim=True)
        r_factor = (exp_avg_sq_row / row_mean).rsqrt_().unsqueeze(-1)
        c_factor = exp_avg_sq_col.unsqueeze(-2).rsqrt()
        return torch.mul(r_factor, c_factor)

    @staticmethod
    def _resolve_factoring(group: dict[str, Any], grad: torch.Tensor, ep_spec) -> tuple[bool, bool]:
        factored, use_first_moment = DistributedAdafactor._get_options(group, grad.shape)
        if factored and ep_spec is not None:
            ep_dim = ep_spec.placement.dim
            if ep_dim < 0:
                ep_dim += grad.ndim
            if ep_dim >= grad.ndim - 2:
                # Factoring reduces the last two dims; if the stripped ExtraParallel
                # shard axis is one of them (e.g. 2D expert biases with Shard(0)),
                # keep unfactored state so placements stay EP- and DCP-consistent.
                factored = False
        return factored, use_first_moment

    def _init_or_validate_state(
        self,
        p: torch.nn.Parameter,
        grad: torch.Tensor,
        *,
        factored: bool,
        use_first_moment: bool,
        row_local_shape: tuple[int, ...] | None = None,
        col_local_shape: tuple[int, ...] | None = None,
        row_placements: tuple[Any, ...] | None = None,
        col_placements: tuple[Any, ...] | None = None,
        grad_local: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Initialize or validate per-parameter Adafactor state.

        Returns ``(state, has_expected_state)``. When ``row_local_shape`` /
        ``col_local_shape`` and ``row_placements`` / ``col_placements`` are
        provided by the coalesced path, factored state tensors are allocated
        directly without waiting for row/column all-reduces.
        """
        state = self.state[p]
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
                if row_local_shape is not None and col_local_shape is not None:
                    if isinstance(grad, DTensor):
                        assert grad_local is not None
                        assert row_placements is not None and col_placements is not None
                        row_global_shape = tuple(grad.shape[:-1])
                        col_global_shape = tuple(grad.shape[:-2]) + (grad.shape[-1],)
                        state["exp_avg_sq_row"] = DTensor.from_local(
                            torch.zeros(row_local_shape, dtype=grad.dtype, device=grad.device),
                            device_mesh=grad.device_mesh,
                            placements=row_placements,
                            shape=torch.Size(row_global_shape),
                            stride=_contiguous_stride(row_global_shape),
                            run_check=False,
                        )
                        state["exp_avg_sq_col"] = DTensor.from_local(
                            torch.zeros(col_local_shape, dtype=grad.dtype, device=grad.device),
                            device_mesh=grad.device_mesh,
                            placements=col_placements,
                            shape=torch.Size(col_global_shape),
                            stride=_contiguous_stride(col_global_shape),
                            run_check=False,
                        )
                    else:
                        state["exp_avg_sq_row"] = torch.zeros(row_local_shape, dtype=grad.dtype, device=grad.device)
                        state["exp_avg_sq_col"] = torch.zeros(col_local_shape, dtype=grad.dtype, device=grad.device)
                else:
                    row_shape = tuple(grad.shape[:-1])
                    col_shape = tuple(grad.shape[:-2]) + (grad.shape[-1],)
                    if isinstance(grad, DTensor):
                        _, r_pl = _sum_reduce_axes_and_placements(grad, grad.ndim - 1)
                        _, c_pl = _sum_reduce_axes_and_placements(grad, grad.ndim - 2)
                        state["exp_avg_sq_row"] = DTensor.from_local(
                            torch.zeros(
                                tuple(grad_local.shape[:-1]) if grad_local is not None else row_shape,
                                dtype=grad.dtype,
                                device=grad.device,
                            ),
                            device_mesh=grad.device_mesh,
                            placements=r_pl,
                            shape=torch.Size(row_shape),
                            stride=_contiguous_stride(row_shape),
                            run_check=False,
                        )
                        state["exp_avg_sq_col"] = DTensor.from_local(
                            torch.zeros(
                                tuple(grad_local.shape[:-2]) + (grad_local.shape[-1],)
                                if grad_local is not None
                                else col_shape,
                                dtype=grad.dtype,
                                device=grad.device,
                            ),
                            device_mesh=grad.device_mesh,
                            placements=c_pl,
                            shape=torch.Size(col_shape),
                            stride=_contiguous_stride(col_shape),
                            run_check=False,
                        )
                    else:
                        state["exp_avg_sq_row"] = torch.zeros(row_shape, dtype=grad.dtype, device=grad.device)
                        state["exp_avg_sq_col"] = torch.zeros(col_shape, dtype=grad.dtype, device=grad.device)
            else:
                state["exp_avg_sq"] = torch.zeros_like(grad)
            state["RMS"] = 0.0
        else:
            state["factored"] = factored
            ref_grad = grad
            if use_first_moment:
                state["exp_avg"] = _adafactor_state_like(state["exp_avg"], ref_grad, "exp_avg")
            if factored:
                if isinstance(ref_grad, DTensor):
                    _, r_pl = _sum_reduce_axes_and_placements(ref_grad, ref_grad.ndim - 1)
                    _, c_pl = _sum_reduce_axes_and_placements(ref_grad, ref_grad.ndim - 2)
                    row_shape = tuple(ref_grad.shape[:-1])
                    col_shape = tuple(ref_grad.shape[:-2]) + (ref_grad.shape[-1],)
                    row_ref = DTensor.from_local(
                        torch.empty(0, dtype=ref_grad.dtype, device=ref_grad.device),
                        device_mesh=ref_grad.device_mesh,
                        placements=r_pl,
                        shape=torch.Size(row_shape),
                        stride=_contiguous_stride(row_shape),
                        run_check=False,
                    )
                    col_ref = DTensor.from_local(
                        torch.empty(0, dtype=ref_grad.dtype, device=ref_grad.device),
                        device_mesh=ref_grad.device_mesh,
                        placements=c_pl,
                        shape=torch.Size(col_shape),
                        stride=_contiguous_stride(col_shape),
                        run_check=False,
                    )
                    state["exp_avg_sq_row"] = _adafactor_state_like(state["exp_avg_sq_row"], row_ref, "exp_avg_sq_row")
                    state["exp_avg_sq_col"] = _adafactor_state_like(state["exp_avg_sq_col"], col_ref, "exp_avg_sq_col")
                else:
                    state["exp_avg_sq_row"] = state["exp_avg_sq_row"].to(dtype=ref_grad.dtype)
                    state["exp_avg_sq_col"] = state["exp_avg_sq_col"].to(dtype=ref_grad.dtype)
            else:
                state["exp_avg_sq"] = _adafactor_state_like(state["exp_avg_sq"], ref_grad, "exp_avg_sq")
        return state, has_expected_state

    @staticmethod
    def _can_coalesce(p: torch.nn.Parameter) -> bool:
        grad = p.grad
        if grad is None:
            return False
        p_is_dt = isinstance(p, DTensor)
        g_is_dt = isinstance(grad, DTensor)
        if p_is_dt != g_is_dt:
            return False
        if not p_is_dt:
            return True
        if p.device_mesh != grad.device_mesh or p.placements != grad.placements:
            return False
        # Partial placements (e.g. Partial("sum") / Partial("avg")) require
        # redistributing the scaled update itself before dividing by clip_denom,
        # so route them through the single-parameter fallback.
        if any(isinstance(pl, Partial) for pl in p.placements):
            return False
        try:
            _sum_reduce_axes_and_placements(grad, None)
            if grad.ndim >= 2:
                _sum_reduce_axes_and_placements(grad, grad.ndim - 1)
                _sum_reduce_axes_and_placements(grad, grad.ndim - 2)
        except _UnsupportedCoalescedPlacement:
            return False
        return True

    def _flush_coalesced_batch(self, batch: list[tuple[dict[str, Any], torch.nn.Parameter]]) -> None:
        """Execute one memory-bounded batch with at most two coalesced all-reduce rounds.

        Round 1 exchanges all mutually independent pre-update statistics
        (factored row/column squared-grad sums and parameter RMS squared sums)
        across all parameters in the batch. Round 2 exchanges all post-update
        RMS squared sums in one vectorized reduction.
        """
        if not batch:
            return

        phase1_buckets: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        phase1_ep_buckets: dict[tuple[Any, torch.dtype], list[torch.Tensor]] = {}
        rms_readback: list[tuple[dict[str, Any], torch.Tensor]] = []
        items: list[dict[str, Any]] = []

        # Phase 1a: local statistics & state initialization (no collectives yet).
        for group, p in batch:
            grad = p.grad
            is_dt = isinstance(grad, DTensor)
            grad_local = grad.to_local() if is_dt else grad
            p_local = p.to_local() if is_dt else p

            ep_spec = _non_persistent_ep_spec(p, self._extra_parallel_specs)
            factored, use_first_moment = self._resolve_factoring(group, grad, ep_spec)
            para_group, para_size = _resolve_ep_para_group(ep_spec)

            row_local_shape = tuple(grad_local.shape[:-1]) if factored else None
            col_local_shape = (tuple(grad_local.shape[:-2]) + (grad_local.shape[-1],)) if factored else None
            if is_dt:
                param_axes, _ = _sum_reduce_axes_and_placements(p, None)
                if factored:
                    row_axes, row_placements = _sum_reduce_axes_and_placements(grad, grad.ndim - 1)
                    col_axes, col_placements = _sum_reduce_axes_and_placements(grad, grad.ndim - 2)
                else:
                    row_axes = col_axes = ()
                    row_placements = col_placements = None
            else:
                param_axes = row_axes = col_axes = ()
                row_placements = col_placements = None

            state, _ = self._init_or_validate_state(
                p,
                grad,
                factored=factored,
                use_first_moment=use_first_moment,
                row_local_shape=row_local_shape,
                col_local_shape=col_local_shape,
                row_placements=row_placements,
                col_placements=col_placements,
                grad_local=grad_local,
            )

            grad_fp32_local = grad_local.float() if grad_local.dtype in {torch.float16, torch.bfloat16} else grad_local
            squared_local = grad_fp32_local.pow(2)
            squared_local.add_(group["eps"][0])

            if factored:
                row_sum_local = squared_local.sum(dim=-1)
                col_sum_local = squared_local.sum(dim=-2)
                del squared_local
                squared_local = None
                if is_dt:
                    if row_axes and row_sum_local.numel() > 0:
                        phase1_buckets.setdefault((grad.device_mesh, row_axes, row_sum_local.dtype), []).append(
                            (row_sum_local, row_sum_local)
                        )
                    if col_axes and col_sum_local.numel() > 0:
                        phase1_buckets.setdefault((grad.device_mesh, col_axes, col_sum_local.dtype), []).append(
                            (col_sum_local, col_sum_local)
                        )
            else:
                row_sum_local = col_sum_local = None

            total_numel = int(p.numel()) * para_size
            if group["scale_parameter"]:
                p_fp32_local = p_local.float() if p_local.dtype in {torch.float16, torch.bfloat16} else p_local
                param_sq_local = (p_fp32_local * p_fp32_local).sum()
                if is_dt and param_axes:
                    phase1_buckets.setdefault((p.device_mesh, param_axes, param_sq_local.dtype), []).append(
                        (param_sq_local, param_sq_local)
                    )
                if para_group is not None:
                    phase1_ep_buckets.setdefault((para_group, param_sq_local.dtype), []).append(param_sq_local)
            else:
                param_sq_local = None
                state["RMS"] = 0.0

            items.append(
                {
                    "group": group,
                    "p": p,
                    "p_local": p_local,
                    "grad": grad,
                    "grad_local": grad_local,
                    "state": state,
                    "is_dt": is_dt,
                    "factored": factored,
                    "use_first_moment": use_first_moment,
                    "row_sum_local": row_sum_local,
                    "col_sum_local": col_sum_local,
                    "squared_local": squared_local,
                    "param_sq_local": param_sq_local,
                    "total_numel": total_numel,
                    "param_axes": param_axes,
                    "para_group": para_group,
                }
            )

        # Phase 1b: coalesced all-reduces for row/col squared sums & param RMS.
        _run_coalesced_all_reduces(phase1_buckets)
        _run_coalesced_group_all_reduces(phase1_ep_buckets)

        for item in items:
            group = item["group"]
            state = item["state"]
            if item["factored"]:
                item["row_sum_local"].div_(item["grad"].shape[-1])
                item["col_sum_local"].div_(item["grad"].shape[-2])
            if group["scale_parameter"]:
                param_sq_local = item["param_sq_local"]
                rms_t = (param_sq_local / item["total_numel"]).sqrt()
                rms_readback.append((state, rms_t))

        # Single host transfer for all RMS scalars in the batch (0 syncs when scale_parameter=False).
        if rms_readback:
            rms_vals = torch.stack([t for _, t in rms_readback]).tolist()
            for (state, _), val in zip(rms_readback, rms_vals, strict=True):
                state["RMS"] = float(val)

        # Phase 2a: update moments, reduce any sharded-last-dim row means, then build local updates.
        phase2_row_mean_buckets: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        phase2_buckets: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        phase2_ep_buckets: dict[tuple[Any, torch.dtype], list[torch.Tensor]] = {}

        for item in items:
            group = item["group"]
            state = item["state"]
            factored = item["factored"]

            state["step"] += 1
            lr = self._get_lr(group, state)
            beta2t = 1.0 - math.pow(state["step"], group["decay_rate"])
            item["lr"] = lr
            item["beta2t"] = beta2t

            if factored:
                row_state = state["exp_avg_sq_row"]
                col_state = state["exp_avg_sq_col"]
                row_state_local = row_state.to_local() if item["is_dt"] else row_state
                col_state_local = col_state.to_local() if item["is_dt"] else col_state
                row_state_local.mul_(beta2t).add_(item["row_sum_local"], alpha=1.0 - beta2t)
                col_state_local.mul_(beta2t).add_(item["col_sum_local"], alpha=1.0 - beta2t)
                item["row_state_local"] = row_state_local
                item["col_state_local"] = col_state_local
                if item["is_dt"]:
                    # When the last dim of exp_avg_sq_row is itself sharded (e.g. a 2D weight
                    # with Shard(0) whose row state is 1-D Shard(0)), DTensor's mean(dim=-1)
                    # computes the global mean across that mesh axis. Batch those scalar sums.
                    row_mean_axes = tuple(
                        axis
                        for axis, pl in enumerate(row_state.placements)
                        if isinstance(pl, Shard)
                        and pl.dim == row_state.ndim - 1
                        and row_state.device_mesh.size(axis) > 1
                    )
                    if row_mean_axes:
                        row_local_sum = row_state_local.sum(dim=-1, keepdim=True)
                        item["row_mean_axes"] = row_mean_axes
                        item["row_local_sum"] = row_local_sum
                        phase2_row_mean_buckets.setdefault(
                            (row_state.device_mesh, row_mean_axes, row_local_sum.dtype), []
                        ).append((row_local_sum, row_local_sum))
                        continue
                    item["row_mean_axes"] = ()
                item["row_mean_local"] = row_state_local.mean(dim=-1, keepdim=True)

        _run_coalesced_all_reduces(phase2_row_mean_buckets)

        for item in items:
            group = item["group"]
            state = item["state"]
            factored = item["factored"]
            lr = item["lr"]
            grad_local = item["grad_local"]

            grad_fp32_local = grad_local.float() if grad_local.dtype in {torch.float16, torch.bfloat16} else grad_local
            if factored:
                row_state = state["exp_avg_sq_row"]
                row_state_local = item["row_state_local"]
                col_state_local = item["col_state_local"]
                if item.get("row_mean_axes"):
                    row_mean_local = item["row_local_sum"] / row_state.shape[-1]
                    item["row_local_sum"] = None
                else:
                    row_mean_local = item["row_mean_local"]
                r_factor = row_state_local.div(row_mean_local).rsqrt_().unsqueeze(-1)
                c_factor = col_state_local.unsqueeze(-2).rsqrt()
                update_local = torch.mul(r_factor, c_factor)
                update_local.mul_(grad_fp32_local)
            else:
                sq_state = state["exp_avg_sq"]
                sq_state_local = sq_state.to_local() if item["is_dt"] else sq_state
                sq_state_local.mul_(item["beta2t"]).add_(item["squared_local"], alpha=1.0 - item["beta2t"])
                update_local = sq_state_local.rsqrt().mul_(grad_fp32_local)
                item["squared_local"] = None

            item["update_local"] = update_local
            if not item["is_dt"] and item["para_group"] is None:
                item["update_rms_scalar"] = Adafactor._rms(update_local)
            else:
                update_sq_local = (update_local * update_local).sum()
                item["update_rms_scalar"] = update_sq_local
                if item["is_dt"] and item["param_axes"]:
                    phase2_buckets.setdefault(
                        (item["p"].device_mesh, item["param_axes"], update_sq_local.dtype), []
                    ).append((update_sq_local, update_sq_local))
                if item["para_group"] is not None:
                    phase2_ep_buckets.setdefault((item["para_group"], update_sq_local.dtype), []).append(
                        update_sq_local
                    )

        # Phase 2b: coalesced all-reduces for all update RMS squared sums.
        _run_coalesced_all_reduces(phase2_buckets)
        _run_coalesced_group_all_reduces(phase2_ep_buckets)

        # Phase 2c: clip & apply updates locally (matching DTensor placements are invariant).
        for item in items:
            group = item["group"]
            p = item["p"]
            p_local = item["p_local"]
            state = item["state"]
            lr = item["lr"]
            update_local = item["update_local"]
            if not item["is_dt"] and item["para_group"] is None:
                update_rms = item["update_rms_scalar"]
            else:
                update_rms = (item["update_rms_scalar"] / item["total_numel"]).sqrt()
            clip_denom = (update_rms / group["clip_threshold"]).clamp_(min=1.0)
            update_local.div_(clip_denom).mul_(lr)
            if item["use_first_moment"]:
                exp_avg = state["exp_avg"]
                exp_avg_local = exp_avg.to_local() if item["is_dt"] else exp_avg
                exp_avg_local.mul_(group["beta1"]).add_(update_local, alpha=1.0 - group["beta1"])
                update_local = exp_avg_local
            p_fp32_local = p_local.float() if p_local.dtype in {torch.float16, torch.bfloat16} else p_local
            if group["weight_decay"] != 0:
                p_fp32_local.add_(p_fp32_local, alpha=-group["weight_decay"] * lr)
            p_fp32_local.add_(update_local, alpha=-1.0)
            if p_local.dtype in {torch.float16, torch.bfloat16}:
                p_local.copy_(p_fp32_local)
            item["update_local"] = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        batch: list[tuple[dict[str, Any], torch.nn.Parameter]] = []
        batch_local_numel = 0

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients.")

                p_local_numel = p.to_local().numel() if isinstance(p, DTensor) else p.numel()
                if self._can_coalesce(p):
                    if batch and batch_local_numel + p_local_numel > _COALESCE_MAX_LOCAL_NUMEL:
                        self._flush_coalesced_batch(batch)
                        batch = []
                        batch_local_numel = 0
                    batch.append((group, p))
                    batch_local_numel += p_local_numel
                    continue

                if batch:
                    self._flush_coalesced_batch(batch)
                    batch = []
                    batch_local_numel = 0

                grad = p.grad
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                if grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients.")

                ep_spec = _non_persistent_ep_spec(p, self._extra_parallel_specs)
                factored, use_first_moment = self._resolve_factoring(group, grad, ep_spec)

                squared_update = (grad**2) + group["eps"][0]
                row_update = _mean_over_dim(squared_update, dim=-1) if factored else None
                col_update = _mean_over_dim(squared_update, dim=-2) if factored else None

                grad_local = grad.to_local() if isinstance(grad, DTensor) else grad
                state, _ = self._init_or_validate_state(
                    p,
                    grad,
                    factored=factored,
                    use_first_moment=use_first_moment,
                    grad_local=grad_local,
                )
                if factored:
                    assert row_update is not None and col_update is not None
                    state["exp_avg_sq_row"] = _adafactor_state_like(
                        state["exp_avg_sq_row"], row_update, "exp_avg_sq_row"
                    )
                    state["exp_avg_sq_col"] = _adafactor_state_like(
                        state["exp_avg_sq_col"], col_update, "exp_avg_sq_col"
                    )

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

        if batch:
            self._flush_coalesced_batch(batch)

        return loss


__all__ = ["DistributedAdafactor"]
