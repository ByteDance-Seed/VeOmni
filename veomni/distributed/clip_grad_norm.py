import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor

from .fsdp2 import clip_grad_norm as fsdp2_clip_grad_norm
from .fsdp2.clip_grad_norm import (
    _average_extra_parallel_only_replicated_grads,
    _finalize_total_norm,
    _fsdp2_reduce_group,
)
from .parallel_state import ParallelState, get_parallel_state


if TYPE_CHECKING:
    from ..models.seed_omni.omni_module_runtime import OmniModuleRuntime


@torch.no_grad()
def _allreduce_ddp_sp_grads(model: torch.nn.Module, parallel_state: ParallelState) -> None:
    """Average a DDP module's gradients over ``fsdp_group`` (``dp_sp``).

    DDP wraps with ``process_group=dp_group``. Turning on Ulysses shrinks ``dp``
    (``dp_size = world / sp_size``), so at ``dp_size == 1`` DDP's all-reduce is a
    no-op while each rank still holds gradients from only its ``1 / sp_size``
    slice of the sequence — the optimizer would then step on a partial gradient,
    with no shape error to reveal it. The same holds for batch-dim Omni SP, where
    a DDP vision tower slices the replicated image batch.

    ``dp_sp`` is exactly FSDP2's effective sync surface (``dp_replicate``
    included, so HSDP is covered too), which is why FSDP2 does not have this bug
    and why averaging over it makes the two dp modes numerically equivalent.
    Averaging over ``dp_sp`` after DDP already averaged over ``dp`` is not a
    double count: every rank of a ``dp`` group holds the same value going in, so
    the second average reproduces the plain mean over all ``dp_sp`` ranks.
    """
    group = parallel_state.fsdp_group
    if group is None:
        return

    group_size = dist.get_world_size(group)
    if group_size <= 1:
        return

    # One collective per gradient, so the set of gradients has to be the same on
    # every rank of the group. Keying it on ``requires_grad`` rather than on
    # ``grad is not None`` keeps that true even when a parameter goes unused on
    # some ranks only: a zero grad is what an unused parameter contributed, and
    # skipping it instead would desynchronize the collectives and hang.
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        # Defensive: DDP replicates plain tensors, so a DTensor grad would only
        # show up if TP were applied under it, and TP is inert today (the wrap
        # passes no ``parallelize_plan``, which makes it a no-op). ``dp_sp``
        # excludes ``tp``, so every rank of the group holds the same TP shard and
        # reducing the local shards is the right thing if that changes.
        grad = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
        # SUM + divide rather than ReduceOp.AVG, which the NPU backend rejects.
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=group)
        grad.div_(group_size)


def _is_grad_clip_disabled(max_norm: float | None) -> bool:
    """Return True when ``max_norm`` follows the disabled-clipping convention (``None`` or ``<= 0``)."""
    return max_norm is None or max_norm <= 0


def veomni_clip_grad_norm(
    model,
    max_norm: float | None,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
    pre_clip_hook: Callable[[], None] | None = None,
):
    """Clip model gradients under the active ``ParallelState``.

    Non-positive (``<= 0``) or ``None`` ``max_norm`` disables gradient clipping,
    skips the grad-norm reduction pass, and returns ``0.0`` after completing any
    required DDP+SP or ``extra_parallel_only`` gradient synchronization.
    """
    parallel_state = get_parallel_state()
    dp_mode = parallel_state.dp_mode
    if dp_mode == "fsdp2":
        grad_norm = fsdp2_clip_grad_norm(
            model, max_norm, norm_type, error_if_nonfinite, foreach, pre_clip_hook=pre_clip_hook
        )
    elif dp_mode == "ddp":
        if parallel_state.sp_size > 1:
            _allreduce_ddp_sp_grads(model, parallel_state)
        if pre_clip_hook is not None:
            pre_clip_hook()
        if _is_grad_clip_disabled(max_norm):
            return 0.0
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, foreach=foreach)
        if isinstance(grad_norm, DTensor):
            # TP grads would make the norm a DTensor too, and ``.item()`` below
            # reads a DTensor's local shard rather than the global value. The
            # clipping itself is already global -- ``clip_grad_norm_`` applies it
            # internally on DTensors -- so this corrects only what gets reported.
            # Same conversion the fsdp2 path makes before returning.
            grad_norm = grad_norm.full_tensor()
    else:
        raise RuntimeError(f"Unknown dp mode {dp_mode}")

    return grad_norm


# The two clippers below serve an OmniModel, where every module runs under its own
# ParallelState. `OmniModuleRuntime.clip_grad_norm` (omni_module_runtime.py) calls
# `veomni_omni_module_clip_grad_norm` to clip one module and return its norm;
# `OmniModelRuntime.clip_grad_norm` (omni_model_runtime.py) calls
# `veomni_omni_model_clip_grad_norm` to combine those per-module norms.


def veomni_omni_module_clip_grad_norm(
    model: torch.nn.Module,
    max_norm: float | None,
    norm_type: float = 2.0,
) -> float:
    """Gradient-norm clipping for a single OmniModule under its own parallelism.

    An ``OmniModule`` may be wrapped as FSDP2, FSDP2 + ExtraParallel, or DDP, so
    the world-complete sum of p-th powers is reduced over the right process group
    for this module's topology, finalized into the module norm, then used to clip
    this module's params:

    * FSDP2: local shard p-th-sum, all-reduce SUM over ``fsdp_group``.
    * FSDP2 + ExtraParallel: non-ExtraParallel params over ``fsdp_group``;
      ExtraParallel params over ``{ep}_fsdp`` then ``{ep}`` (mirrors
      ``extra_parallel_fsdp2_clip_grad_norm``).
    * DDP (``sp_size == 1``): local p-th-sum — grads already all-reduced on
      ``dp_group`` by DDP.
    * DDP + SP (``sp_size > 1``): first average grads over ``fsdp_group``
      (see :func:`_allreduce_ddp_sp_grads`), then local p-th-sum.

    When ``max_norm`` is ``None`` or ``<= 0``, gradient clipping and norm
    reduction are skipped (returning ``0.0``) after any required DDP+SP or
    ``extra_parallel_only`` gradient synchronization has completed.

    The reduced scalar is identical across ranks, so the returned norm is
    rank-consistent.
    """
    norm_type = float(norm_type)
    ps = get_parallel_state()
    if ps.dp_mode == "ddp" and ps.sp_size > 1:
        _allreduce_ddp_sp_grads(model, ps)
    elif getattr(ps, "extra_parallel_only", False):
        _average_extra_parallel_only_replicated_grads(model)

    if _is_grad_clip_disabled(max_norm):
        return 0.0

    pth_sums: list[torch.Tensor] = []
    groups_to_clip: list[list[torch.nn.Parameter]] = []

    ep_param_groups = getattr(model, "_extra_parallel_param_groups", None)
    if ep_param_groups is not None and ps.any_extra_parallel_enabled:
        non_ep = [p for p in ep_param_groups.get("non_extra_parallel", []) if p.grad is not None]
        if non_ep:
            reduce_groups = [] if getattr(ps, "extra_parallel_only", False) else [("fsdp", ps.fsdp_group)]
            pth_sums.append(_fsdp2_reduce_group(non_ep, norm_type, reduce_groups))
            groups_to_clip.append(non_ep)
        for para in ps.extra_parallel_names:
            if not ps.extra_parallel_enabled(para):
                continue
            ep_params = [p for p in ep_param_groups.get(para, []) if p.grad is not None]
            if not ep_params:
                continue
            ep_fsdp_group = ps.extra_parallel_fsdp_device_mesh[para][f"{para}_fsdp"].get_group()
            pth_sums.append(
                _fsdp2_reduce_group(
                    ep_params,
                    norm_type,
                    [(f"{para}_fsdp", ep_fsdp_group), (para, ps.extra_parallel_group(para))],
                )
            )
            groups_to_clip.append(ep_params)
    else:
        params = [p for p in model.parameters() if p.grad is not None]
        if params:
            # FSDP2 DTensor grads are sharded -> SUM local p-th powers over fsdp_group.
            # Plain Tensor grads are full replicas (e.g. Omni connector under a process
            # whose ParallelState is still fsdp2) — do NOT world-SUM those.
            dt_params = [p for p in params if isinstance(p.grad, DTensor)]
            dense_params = [p for p in params if not isinstance(p.grad, DTensor)]
            if dt_params:
                reduce_groups = [("fsdp", ps.fsdp_group)] if ps.dp_mode == "fsdp2" else []
                pth_sums.append(_fsdp2_reduce_group(dt_params, norm_type, reduce_groups))
                groups_to_clip.append(dt_params)
            if dense_params:
                pth_sums.append(_fsdp2_reduce_group(dense_params, norm_type, []))
                groups_to_clip.append(dense_params)

    if not pth_sums:
        return 0.0

    if math.isinf(norm_type):
        total_norm = torch.stack(pth_sums).amax()
    else:
        total_norm = _finalize_total_norm(torch.stack(pth_sums).sum(), norm_type)

    if bool(torch.isfinite(total_norm).item()):
        for params in groups_to_clip:
            torch.nn.utils.clip_grads_with_norm_(params, max_norm, total_norm)

    return total_norm.item()


def veomni_omni_model_clip_grad_norm(
    module_runtimes: Mapping[str, "OmniModuleRuntime"],
    max_grad_norm: float | None,
    grad_clip_scope: str = "per_module",
) -> float:
    """Clip grads across OmniModule runtimes according to ``grad_clip_scope``.

    * ``per_module`` (default): each module clips against **its own**
      ``args.optimizer.max_grad_norm`` — every OmniModule carries its own
      optimizer config, so *max_grad_norm* here is only the model-level value
      they inherit from. Returns ``sqrt(sum n_i^2)`` of the per-module (pre-clip)
      norms for logging.
    * ``global`` (not enabled yet: ``OptimizerConfig`` rejects it): measure
      each module with ``max_norm=inf`` (no scale), ``total = sqrt(sum n_i^2)``,
      then if ``total > max_grad_norm`` scale **all**
      module grads by one coefficient — single-model / seedream
      ``gradient_clip_val`` semantics. A single threshold is inherent to this
      scope, so the per-module values do not apply.

    Each ``clip_grad_norm`` enters the module's own ``ParallelState``; the
    ``global`` rescale re-enters it via ``_scoped()`` for the same reason.
    """
    total, _, _ = _omni_model_clip_grad_norm_with_details(
        module_runtimes, max_grad_norm, grad_clip_scope=grad_clip_scope
    )
    return total


def _omni_model_clip_grad_norm_with_details(
    module_runtimes: Mapping[str, "OmniModuleRuntime"],
    max_grad_norm: float | None,
    grad_clip_scope: str = "per_module",
) -> tuple[float, dict[str, float], bool]:
    """Clip grads across OmniModule runtimes and return ``(total_norm, module_norms, clipped)``."""
    if not module_runtimes:
        return 0.0, {}, False

    scope = grad_clip_scope or "per_module"
    if scope == "per_module":
        module_norms: dict[str, float] = {}
        any_clipped = False
        for name, rt in module_runtimes.items():
            rt_max = rt.args.optimizer.max_grad_norm
            norm = float(rt.clip_grad_norm(rt_max))
            module_norms[name] = norm
            if not _is_grad_clip_disabled(rt_max) and math.isfinite(norm) and norm > float(rt_max):
                any_clipped = True
        return math.sqrt(sum(g * g for g in module_norms.values())), module_norms, any_clipped

    if scope != "global":
        raise ValueError(f"Unknown grad_clip_scope={scope!r}; expected 'per_module' or 'global'")

    if _is_grad_clip_disabled(max_grad_norm):
        for rt in module_runtimes.values():
            rt.clip_grad_norm(0.0)
        return 0.0, dict.fromkeys(module_runtimes, 0.0), False

    module_norms = {name: float(rt.clip_grad_norm(float("inf"))) for name, rt in module_runtimes.items()}
    total = math.sqrt(sum(g * g for g in module_norms.values()))
    clipped = bool(math.isfinite(total) and total > float(max_grad_norm))
    if clipped:
        coeff = float(max_grad_norm) / (total + 1e-6)
        for rt in module_runtimes.values():
            with rt._scoped():
                for p in rt.model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(coeff)
    return total, module_norms, clipped
