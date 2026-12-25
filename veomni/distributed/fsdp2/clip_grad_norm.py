import itertools
import logging
import math
from collections.abc import Callable
from typing import List

import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor, Shard

from ...utils.device import get_device_type
from ...utils.logging import get_logger
from ..parallel_state import get_parallel_state


logger = get_logger(__name__)


def clip_grad_norm(
    model,
    max_norm: float | None,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    pre_clip_hook: Callable[[], None] | None = None,
) -> float | torch.Tensor:
    """Clip FSDP2 gradients, skipping the norm/clip pass when ``max_norm`` is ``None`` or ``<= 0``.

    When ``extra_parallel_only`` is active, replicated-parameter gradient
    averaging still runs before returning ``0.0`` so optimizer steps see
    synchronized gradients even with clipping disabled.
    """
    if getattr(get_parallel_state(), "extra_parallel_only", False):
        _average_extra_parallel_only_replicated_grads(model)
    if pre_clip_hook is not None:
        pre_clip_hook()
    if max_norm is None or max_norm <= 0:
        return 0.0
    if hasattr(model, "_extra_parallel_param_groups"):
        return extra_parallel_fsdp2_clip_grad_norm(
            model,
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )

    if getattr(model, "_fsdp_cpu_offload_enabled", False):
        return _cpu_offload_fsdp2_clip_grad_norm(
            model,
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm,
        norm_type=norm_type,
        error_if_nonfinite=error_if_nonfinite,
        foreach=foreach,
    )
    if isinstance(grad_norm, DTensor):
        grad_norm = grad_norm.full_tensor()
    return grad_norm


@torch.no_grad()
def _average_extra_parallel_only_replicated_grads(model) -> None:
    """Average grads of replicated params across ``fsdp_group`` when FSDP2 wrap is skipped."""
    ps = get_parallel_state()
    group = ps.fsdp_group
    group_size = dist.get_world_size(group) if group is not None else 1
    if group_size <= 1:
        return
    ep_param_groups = getattr(model, "_extra_parallel_param_groups", None)
    if ep_param_groups is not None:
        replicated_params = ep_param_groups.get("non_extra_parallel", [])
    else:
        replicated_params = [
            p
            for p in model.parameters()
            if p.requires_grad
            and not isinstance(p, DTensor)
            and not isinstance(getattr(getattr(p, "spec_info", None), "placement", None), Shard)
        ]
    for param in replicated_params:
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=group)
        param.grad.div_(group_size)


def _fsdp_grad_norm_reduce_groups(ps) -> List[tuple[str, dist.ProcessGroup | None]]:
    """Return process groups that own distinct FSDP gradient shards."""
    if ps.dp_mode != "fsdp2":
        return []
    if not ps.dp_replicate_enabled:
        return [("fsdp", ps.fsdp_group)]
    # In HSDP, replicas already hold equivalent gradients after backward; reduce
    # only across the shard side of the FSDP mesh.
    if ps.dp_shard_sp_enabled:
        # When SP participates in FSDP sharding, the shard group is dp_shard_sp.
        return [("fsdp_shard_sp", ps.dp_shard_sp_group)]
    if ps.dp_shard_size > 1:
        return [("fsdp_shard", ps.dp_shard_group)]
    return []


@torch.no_grad()
def _cpu_offload_fsdp2_clip_grad_norm(
    model, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False, foreach: bool | None = None
) -> torch.Tensor:
    ps = get_parallel_state()
    params = [p for p in model.parameters() if p.grad is not None]
    total_norm_or_pth_sum = _fsdp2_reduce_group(
        params=params,
        norm_type=norm_type,
        reduce_groups=_fsdp_grad_norm_reduce_groups(ps),
    )
    total_norm = _finalize_total_norm(total_norm_or_pth_sum, norm_type)
    _raise_if_nonfinite(total_norm, norm_type, error_if_nonfinite)

    torch.nn.utils.clip_grads_with_norm_(params, max_norm, total_norm, foreach=foreach)

    return total_norm


@torch.no_grad()
def extra_parallel_fsdp2_clip_grad_norm(
    model, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False, foreach: bool | None = None
) -> torch.Tensor:
    """
    ExtraParallel-aware gradient clipping for composable FSDP2:

    - Compute local norms for non-ExtraParallel and ExtraParallel parameter groups separately.
    - For finite p: sum p-th powers across the appropriate groups, then take 1/p.
      • non-ExtraParallel: all-reduce over FSDP group.
      • ExtraParallel: all-reduce over Para-FSDP (e.g. ep_fsdp, emb_fsdp) group, then over Para (e.g. ep, emb) group.
      • persistent 2D ExtraParallel: all-reduce once over the flattened Para-FSDP × Para mesh.
    - For inf-norm: take elementwise MAX with the same reduction groups (MAX).
    - Use a single global clip coefficient for both groups.
    """
    ps = get_parallel_state()
    extra_parallel_group = {
        para: ps.extra_parallel_group(para) if ps.extra_parallel_enabled(para) else None
        for para in ps.extra_parallel_names
    }
    # For Para (e.g. ep, emb) params sharded by FSDP2 along hidden dimension
    extra_parallel_fsdp_group = {
        para: ps.extra_parallel_fsdp_device_mesh[para][f"{para}_fsdp"].get_group()
        if ps.extra_parallel_enabled(para) and ps.extra_parallel_fsdp_device_mesh[para] is not None
        else None
        for para in ps.extra_parallel_names
    }

    # ``LoraSharedExperts`` Mode-2 LoRA params live on the same inner ``ep_fsdp``
    # FSDP mesh as the EP-sharded base experts (the optimizer cannot place them
    # in the ``non_extra_parallel`` bucket without crossing meshes — see the
    # comment near ``_ep_replicated_lora_param_ids`` in
    # ``veomni/optim/optimizer.py``), but they are *replicated* across the EP
    # group rather than EP-sliced. Including them in the EP-mesh all-reduce path
    # below would sum their squared norms once per EP rank, inflating the global
    # grad norm by ~``sqrt(ep_size)`` for the shared-LoRA bucket and breaking
    # EP=1/EP=N grad-norm parity. Split them off into a separate
    # ``extra_parallel_replicated_params`` bucket whose reduction skips the
    # ``ep`` group (only the ``ep_fsdp`` reduction stays — that one is a no-op
    # at ``ep_fsdp_size=1`` but is the right shape if it grows in the future).
    ep_replicated_ids: set[int] = getattr(model, "_ep_replicated_lora_param_ids", set())
    persistent_ids: set[int] = getattr(model, "_persistent_extra_parallel_param_ids", set())
    extra_parallel_params = {
        para: [
            p
            for p in model._extra_parallel_param_groups.get(para, [])
            if p.grad is not None and id(p) not in ep_replicated_ids and id(p) not in persistent_ids
        ]
        for para in ps.extra_parallel_names
    }
    extra_parallel_replicated_params = {
        para: [
            p
            for p in model._extra_parallel_param_groups.get(para, [])
            if p.grad is not None and id(p) in ep_replicated_ids and id(p) not in persistent_ids
        ]
        for para in ps.extra_parallel_names
    }
    persistent_extra_parallel_params = {
        para: [
            p
            for p in model._extra_parallel_param_groups.get(para, [])
            if p.grad is not None and id(p) in persistent_ids
        ]
        for para in ps.extra_parallel_names
    }
    non_extra_parallel_params: List[torch.nn.Parameter] = [
        p for p in model._extra_parallel_param_groups.get("non_extra_parallel", []) if p.grad is not None
    ]

    # Compute and reduce non-ExtraParallel. Without the FSDP2 wrap these are whole
    # replicas holding identical averaged grads, so summing over the FSDP group
    # would count each one once per rank.
    non_extra_parallel_total = _fsdp2_reduce_group(
        params=non_extra_parallel_params,
        norm_type=norm_type,
        reduce_groups=[] if getattr(ps, "extra_parallel_only", False) else _fsdp_grad_norm_reduce_groups(ps),
    )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug_rank0(f"non_extra_parallel total grad norm: {non_extra_parallel_total}")

    if logger.isEnabledFor(logging.DEBUG):
        for para in ps.extra_parallel_names:
            logger.debug_rank0(
                f"{para}_params reduces groups: {extra_parallel_fsdp_group[para]=}, {extra_parallel_group[para]=}"
            )

    # Compute and reduce ExtraParallel: first across para_fsdp (e.g. ep_fsdp, emb_fsdp), then across para (e.g. ep, emb)
    extra_parallel_total = {
        para: torch.tensor(0.0, device=torch.device(get_device_type()), dtype=torch.float32)
        for para in ps.extra_parallel_names
    }
    for para in ps.extra_parallel_names:
        if len(extra_parallel_params[para]) > 0:
            para_total = _fsdp2_reduce_group(
                params=extra_parallel_params[para],
                norm_type=norm_type,
                reduce_groups=[
                    (f"{para}_fsdp", extra_parallel_fsdp_group[para]),
                    (f"{para}", extra_parallel_group[para]),
                ],
            )
            extra_parallel_total[para] = para_total
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug_rank0(f"{para} total grad norm: {para_total}")

    # Replicated-across-Para subgroup (currently only Mode-2 shared LoRA on the
    # ``ep`` mesh): reduce ONLY across para_fsdp -- skipping the ``para`` (e.g.
    # ``ep``) reduction prevents double-counting since every Para rank holds the
    # same gradient.
    extra_parallel_replicated_total = {
        para: torch.tensor(0.0, device=torch.device(get_device_type()), dtype=torch.float32)
        for para in ps.extra_parallel_names
    }
    for para in ps.extra_parallel_names:
        if len(extra_parallel_replicated_params[para]) > 0:
            para_total = _fsdp2_reduce_group(
                params=extra_parallel_replicated_params[para],
                norm_type=norm_type,
                reduce_groups=[
                    (f"{para}_fsdp", extra_parallel_fsdp_group[para]),
                ],
            )
            extra_parallel_replicated_total[para] = para_total
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug_rank0(f"{para} replicated total grad norm: {para_total}")

    # Persistent 2D ExtraParallel parameters are not managed by FSDP. Their
    # local DTensor shards are unique across both mesh axes, so reduce their
    # norm statistic exactly once over the pre-created flattened mesh.
    persistent_extra_parallel_total = {
        para: torch.tensor(0.0, device=torch.device(get_device_type()), dtype=torch.float32)
        for para in ps.extra_parallel_names
    }
    for para in ps.extra_parallel_names:
        if len(persistent_extra_parallel_params[para]) > 0:
            para_total = _fsdp2_reduce_group(
                params=persistent_extra_parallel_params[para],
                norm_type=norm_type,
                reduce_groups=[(f"{para}_flat", ps.extra_parallel_flat_group(para))],
            )
            persistent_extra_parallel_total[para] = para_total
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug_rank0(f"{para} persistent 2D total grad norm: {para_total}")

    if math.isinf(norm_type):
        # ``torch.maximum`` is a 2-arg elementwise op, not variadic. Unpacking
        # ``*extra_parallel_total.values(), *extra_parallel_replicated_total.values()``
        # silently worked only when the combined dict size was 1 (single
        # ``extra_parallel_names`` entry + only one of the two buckets
        # populated). Reduce iteratively so the path holds for any number
        # of parallelism axes (``ep`` + ``emb`` + ...) and for the Mode-2
        # shared-LoRA case where both ``extra_parallel_total["ep"]`` and
        # ``extra_parallel_replicated_total["ep"]`` are populated.
        total_norm = non_extra_parallel_total
        for t in itertools.chain(
            extra_parallel_total.values(),
            extra_parallel_replicated_total.values(),
            persistent_extra_parallel_total.values(),
        ):
            total_norm = torch.maximum(total_norm, t)
    else:
        total_norm = _finalize_total_norm(
            non_extra_parallel_total
            + sum(extra_parallel_total.values())
            + sum(extra_parallel_replicated_total.values())
            + sum(persistent_extra_parallel_total.values()),
            norm_type,
        )

    _raise_if_nonfinite(total_norm, norm_type, error_if_nonfinite)

    # Apply the same clip coefficient to all groups device-side without a host sync;
    # non-finite norms map to scale 1.0 so NaN/Inf is never broadcast into finite grads.
    for para in ps.extra_parallel_names:
        _clip_grads_with_finite_safe_norm_(extra_parallel_params[para], max_norm, total_norm, foreach=foreach)
        _clip_grads_with_finite_safe_norm_(
            extra_parallel_replicated_params[para], max_norm, total_norm, foreach=foreach
        )
        _clip_grads_with_finite_safe_norm_(
            persistent_extra_parallel_params[para], max_norm, total_norm, foreach=foreach
        )
    _clip_grads_with_finite_safe_norm_(non_extra_parallel_params, max_norm, total_norm, foreach=foreach)

    return total_norm


@torch.no_grad()
def _clip_grads_with_finite_safe_norm_(
    parameters: List[torch.nn.Parameter],
    max_norm: float,
    total_norm: torch.Tensor,
    foreach: bool | None = None,
) -> None:
    """Scale gradients by ``min(max_norm / (total_norm + 1e-6), 1.0)`` when ``total_norm`` is finite,
    and by ``1.0`` (no-op) when ``total_norm`` is NaN/Inf, with zero host synchronization.
    """
    if not parameters:
        return
    max_norm_f = float(max_norm)
    if max_norm_f >= 1e-6:
        safe_norm = torch.where(torch.isfinite(total_norm), total_norm, torch.zeros_like(total_norm))
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm_f, safe_norm, foreach=foreach)
        return

    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return
    clip_coef = torch.clamp(max_norm_f / (total_norm + 1e-6), max=1.0)
    safe_coef = torch.where(torch.isfinite(total_norm), clip_coef, torch.ones_like(total_norm))
    by_device: dict[torch.device, List[torch.Tensor]] = {}
    for g in grads:
        by_device.setdefault(g.device, []).append(g)
    for device, device_grads in by_device.items():
        coef_dev = safe_coef.to(device)
        if foreach is not False and all(not isinstance(g, DTensor) for g in device_grads):
            try:
                torch._foreach_mul_(device_grads, coef_dev)
                continue
            except RuntimeError:
                pass
        for g in device_grads:
            g.mul_(coef_dev)


def _finalize_total_norm(total_norm_or_pth_sum: torch.Tensor, norm_type: float) -> torch.Tensor:
    if math.isinf(norm_type):
        return total_norm_or_pth_sum
    return total_norm_or_pth_sum ** (1.0 / float(norm_type))


def _raise_if_nonfinite(total_norm: torch.Tensor, norm_type: float, error_if_nonfinite: bool) -> None:
    if not error_if_nonfinite:
        return
    if bool((~torch.isfinite(total_norm)).item()):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, "
            "so it cannot be clipped. To disable this error and scale the gradients by the non-finite norm anyway, "
            "set `error_if_nonfinite=False`"
        )


def _local_pth_sum(params: List[torch.nn.Parameter], p: float) -> torch.Tensor:
    """Compute the local p-th norm sum without materializing fp32 gradients."""
    reduce_device = torch.device(get_device_type())
    res = torch.tensor(0.0, device=reduce_device, dtype=torch.float32)

    with torch.no_grad():
        fast_grads: List[torch.Tensor] = []
        for param in params:
            g = param.grad
            if g is None:
                continue
            if isinstance(g, DTensor):
                g = g.to_local()
            g = g.detach()
            # ``dtype`` controls accumulation inside the reduction kernel. In
            # contrast, ``g.to(float32)`` creates a full-size temporary, which
            # can exceed the remaining VRAM for multi-billion-element experts.
            if g.dtype in (torch.float16, torch.bfloat16, torch.float32):
                fast_grads.append(g)
            else:
                # Preserve the previous implementation's behavior for wider
                # or uncommon dtypes. The memory-sensitive training dtypes
                # above use in-kernel FP32 accumulation without this copy.
                norm = torch.linalg.vector_norm(g.to(torch.float32), ord=p)
                res = res + norm.pow(p).to(device=reduce_device, dtype=torch.float32)
        if fast_grads:
            # Grouped by device as well as dtype: a group can mix a CPU-resident
            # offloaded table with accelerator parameters of the same dtype, and
            # ``_foreach_norm`` then returns scalars on each gradient's own device,
            # which ``torch.stack`` refuses.
            by_device_dtype: dict[tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
            for g in fast_grads:
                by_device_dtype.setdefault((g.device, g.dtype), []).append(g)
            for grads in by_device_dtype.values():
                norms = torch._foreach_norm(grads, ord=p, dtype=torch.float32)
                stacked = torch.stack(norms).to(device=reduce_device, dtype=torch.float32)
                res = res + stacked.pow(p).sum()
    return res


def _local_max(params: List[torch.nn.Parameter]) -> torch.Tensor:
    reduce_device = torch.device(get_device_type())
    mx = None
    for q in params:
        g = q.grad
        if g is None:
            continue
        if isinstance(g, DTensor):
            g_local = g.to_local()
        else:
            g_local = g
        if mx is None:
            mx = torch.tensor(0.0, device=reduce_device, dtype=torch.float32)
        gn = torch.max(torch.abs(g_local.detach().to(torch.float32)))
        mx = torch.maximum(mx, gn.to(reduce_device))
    if mx is None:
        mx = torch.tensor(0.0, device=reduce_device, dtype=torch.float32)
    return mx


def _fsdp2_reduce_group(
    params: List[torch.nn.Parameter],
    norm_type: float,
    reduce_groups: List[tuple[str, dist.ProcessGroup | None]],
) -> torch.Tensor:
    """Compute local group statistic and reduce over provided groups.

    For finite p, returns the globally-reduced sum of p-th powers (not the final norm).
    For inf, returns the globally-reduced max.
    """
    if math.isinf(norm_type):
        val = _local_max(params)
        for _, group in reduce_groups:
            if group is not None:
                dist.all_reduce(val, op=dist.ReduceOp.MAX, group=group)
        return val
    else:
        p = float(norm_type)
        val = _local_pth_sum(params, p)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug_rank0(f"local total grad norm: {val}. ProcessGroups to sum {reduce_groups}")
        for name, group in reduce_groups:
            if group is not None:
                dist.all_reduce(val, op=dist.ReduceOp.SUM, group=group)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug_rank0(f"After Sum of group {name} total grad norm is {val}")
        return val
