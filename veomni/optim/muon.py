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

"""DTensor-aware Muon optimizer for FSDP2 and MoE expert weights.

``DistributedMuon`` keeps upstream ``torch.optim.Muon`` numerics for 2D
weights and adds batched Newton-Schulz for 3D MoE expert stacks. Sharded
params are gathered only when the NS iteration needs the full trailing
``[M, K]`` matrix.

The per-group ``head_blocks`` option orthogonalizes a head-stacked attention
projection in row blocks (one block per head group) instead of as one matrix.
"""

from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.optim.optimizer import Optimizer

from ..utils import logging
from ..utils.device import IS_CUDA_AVAILABLE, get_device_type, get_gpu_compute_capability
from .host_state import HostStateMixin


logger = logging.get_logger(__name__)


try:
    # Reuse upstream's private NS constants and the LR-adjust helper so we
    # match its math without copying it.
    from torch.optim._muon import (
        DEFAULT_A,
        DEFAULT_B,
        DEFAULT_C,
        DEFAULT_NS_STEPS,
        EPS,
        _adjust_lr,
    )

    _MUON_AVAILABLE = True
except ImportError:  # pragma: no cover - torch < 2.9 fallback
    _MUON_AVAILABLE = False
    DEFAULT_A = 3.4445
    DEFAULT_B = -4.7750
    DEFAULT_C = 2.0315
    DEFAULT_NS_STEPS = 5
    EPS = 1e-7
    _adjust_lr = None  # type: ignore[assignment]


__all__ = [
    "DEFAULT_NS_COEFFICIENTS",
    "DEFAULT_NS_STEPS",
    "DistributedMuon",
    "batched_gram_newton_schulz",
    "NS_IMPLEMENTATIONS",
    "batched_newton_schulz",
    "infer_head_block_counts",
    "run_newton_schulz",
    "split_muon_adamw_params",
]


DEFAULT_NS_COEFFICIENTS: Tuple[float, float, float] = (DEFAULT_A, DEFAULT_B, DEFAULT_C)

# 2D weights that route, mix or gate rather than transform features are kept on
# AdamW. Newton-Schulz orthogonalizes a matrix and then scales it by
# ``0.2 * sqrt(max(A, B))``, which is the wrong geometry for a matrix that only
# selects or mixes, and a large multiplier on a small row block.
_DEFAULT_ADAMW_NAME_PATTERNS: Tuple[str, ...] = (
    "embed_tokens",
    "embedding",
    "lm_head",
    "markov_head",
    "confidence_head",
    "output_layer",
    "conv1d",
    ".gate.",
    ".router.",
    "shared_expert_gate",
    "_hc.fn",
    "hc_head.",
    "weights_proj",
    # Compressor/indexer `gate_proj` are softmax gates over pooled KV entries, so
    # they are scoped rather than matched by a bare `gate_proj`, which would also
    # catch the shared-expert and MLP feature projections.
    "compressor.gate_proj",
    "indexer.gate_proj",
)

# Attribute names carrying a head count and a per-head row stride. MLA modules
# keep the true stride as ``qk_head_dim``; ``head_dim`` is only the rope part.
_HEAD_COUNT_ATTRS: Tuple[str, ...] = ("num_heads", "n_heads", "num_attention_heads", "num_key_value_heads")
_HEAD_STRIDE_ATTRS: Tuple[str, ...] = ("head_dim", "qk_head_dim")


def _as_coeff_schedule(
    ns_coefficients: Sequence[Any],
    ns_steps: int,
) -> Tuple[Tuple[float, float, float], ...]:
    """Expand a single (a,b,c) or validate a per-step coefficient schedule."""
    if ns_steps >= 100:
        raise ValueError("Number of steps must be less than 100 for computational efficiency")
    if len(ns_coefficients) == 0:
        raise ValueError("ns_coefficients must not be empty")

    # Single triple: (a, b, c) reused for every step (torch.optim.Muon style).
    first = ns_coefficients[0]
    if len(ns_coefficients) == 3 and not isinstance(first, (list, tuple)):
        a, b, c = (float(ns_coefficients[0]), float(ns_coefficients[1]), float(ns_coefficients[2]))
        return tuple((a, b, c) for _ in range(ns_steps))

    # Flat sequences that are not a single (a,b,c) are invalid.
    if all(not isinstance(x, (list, tuple)) for x in ns_coefficients):
        raise ValueError(
            "Coefficients must be a tuple of exactly 3 values (a, b, c), or a "
            f"sequence of (a, b, c) triples; got length-{len(ns_coefficients)} flat sequence"
        )

    schedule: List[Tuple[float, float, float]] = []
    for row in ns_coefficients:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"Per-step ns_coefficients must be a sequence of (a, b, c) triples; got {row!r}")
        schedule.append((float(row[0]), float(row[1]), float(row[2])))
    if not schedule:
        raise ValueError("ns_coefficients schedule is empty")
    return tuple(schedule)


def _flatten_matrix_batch(grad: Tensor) -> Tuple[Tensor, torch.Size]:
    """Reshape ``[..., M, K]`` into ``[B, M, K]`` while remembering the original shape."""
    if grad.ndim < 2:
        raise ValueError(f"Input must have ndim >= 2, got shape {tuple(grad.shape)}")
    original_shape = grad.shape
    if grad.ndim == 2:
        return grad.unsqueeze(0), original_shape
    if grad.ndim == 3:
        return grad, original_shape
    return grad.reshape(-1, grad.shape[-2], grad.shape[-1]), original_shape


def _split_row_blocks(update: Tensor, blocks: int) -> Tensor:
    """View a 2D ``[M, K]`` update as ``[blocks, M // blocks, K]`` row blocks."""
    if update.ndim != 2:
        raise ValueError(f"Head-group splitting expects a 2D update, got shape {tuple(update.shape)}")
    rows = int(update.shape[0])
    if blocks < 1 or rows % blocks != 0:
        raise ValueError(f"Cannot split {rows} rows into {blocks} equal head blocks")
    return update.reshape(blocks, rows // blocks, update.shape[1])


@torch.no_grad()
def batched_newton_schulz(
    grad: Tensor,
    ns_coefficients: Tuple[float, float, float] = DEFAULT_NS_COEFFICIENTS,
    ns_steps: int = DEFAULT_NS_STEPS,
    eps: float = EPS,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Run quintic Newton-Schulz on each trailing ``[M, K]`` matrix."""
    schedule = _as_coeff_schedule(ns_coefficients, ns_steps)
    if grad.ndim < 2:
        raise ValueError(f"Input must have ndim >= 2, got shape {tuple(grad.shape)}")

    original_dtype = grad.dtype
    orig_shape = grad.shape

    # Keep the Gram matrix on the smaller trailing dimension. Transpose before casting
    # so tall/wide inputs materialize only one contiguous [B, min(M,K), max(M,K)] buffer.
    transposed = grad.size(-2) > grad.size(-1)
    src = grad.mT if transposed else grad
    if src.dtype == compute_dtype:
        ortho = src.clone(memory_format=torch.contiguous_format)
    else:
        ortho = src.to(compute_dtype, memory_format=torch.contiguous_format)

    norm = ortho.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    ortho.div_(norm)

    if not schedule:
        if transposed:
            ortho = ortho.mT.contiguous()
        return ortho.to(original_dtype).reshape(orig_shape)

    # Reuse ping-pong workspaces across all NS iterations (zero allocations inside the loop).
    if ortho.ndim == 2:
        d = ortho.size(0)
        ortho_next = torch.empty_like(ortho)
        A = torch.empty((d, d), dtype=compute_dtype, device=ortho.device)
        gram_update = torch.empty((d, d), dtype=compute_dtype, device=ortho.device)
        for a, b, c in schedule:
            torch.mm(ortho, ortho.mT, out=A)
            torch.addmm(A, A, A, beta=b, alpha=c, out=gram_update)
            torch.addmm(ortho, gram_update, ortho, beta=a, out=ortho_next)
            ortho, ortho_next = ortho_next, ortho
        if transposed:
            out_dst = torch.empty(orig_shape, dtype=original_dtype, device=ortho.device)
            out_dst.copy_(ortho.mT)
            return out_dst
        out_2d = ortho if compute_dtype == original_dtype else ortho.to(original_dtype)
        return out_2d.reshape(orig_shape)

    batch_shape = ortho.shape[:-2]
    d, k = ortho.size(-2), ortho.size(-1)
    batch_size = 1
    for dim_size in batch_shape:
        batch_size *= dim_size
    ortho_3d = ortho.reshape(batch_size, d, k)
    ortho_next_3d = torch.empty_like(ortho_3d)
    A_3d = torch.empty((batch_size, d, d), dtype=compute_dtype, device=ortho.device)
    gram_update_3d = torch.empty((batch_size, d, d), dtype=compute_dtype, device=ortho.device)
    for a, b, c in schedule:
        torch.bmm(ortho_3d, ortho_3d.mT, out=A_3d)
        torch.baddbmm(A_3d, A_3d, A_3d, beta=b, alpha=c, out=gram_update_3d)
        torch.baddbmm(ortho_3d, gram_update_3d, ortho_3d, beta=a, out=ortho_next_3d)
        ortho_3d, ortho_next_3d = ortho_next_3d, ortho_3d

    out = ortho_3d.reshape(*batch_shape, d, k)
    if transposed:
        out_dst = torch.empty(orig_shape, dtype=original_dtype, device=out.device)
        out_dst.copy_(out.mT)
        return out_dst
    if compute_dtype == original_dtype:
        return out.reshape(orig_shape)
    return out.to(original_dtype).reshape(orig_shape)


@torch.no_grad()
def batched_gram_newton_schulz(
    grad: Tensor,
    ns_coefficients: Sequence[Any] = DEFAULT_NS_COEFFICIENTS,
    ns_steps: int = DEFAULT_NS_STEPS,
    eps: float = EPS,
    compute_dtype: torch.dtype = torch.float16,
    reset_iterations: Sequence[int] = (2,),
) -> Tensor:
    """Pure-PyTorch Gram Newton-Schulz (Dao-AILab algorithm, no custom kernels).

    Algebraically rearranges quintic NS so the iterative work stays on the small
    square Gram matrix, with optional intermediate restarts for stability.
    Square matrices fall back to standard Newton-Schulz.
    """
    schedule = _as_coeff_schedule(ns_coefficients, ns_steps)
    reset_set = {int(i) for i in reset_iterations}
    original_dtype = grad.dtype
    X, original_shape = _flatten_matrix_batch(grad)

    # Strictly rectangular only — same policy as Dao-AILab/gram-newton-schulz.
    if X.size(-2) == X.size(-1):
        out = batched_newton_schulz(
            X,
            ns_coefficients=schedule,
            ns_steps=len(schedule),
            eps=eps,
            compute_dtype=torch.bfloat16 if compute_dtype == torch.float16 else compute_dtype,
        )
        return out.to(original_dtype).reshape(original_shape)

    if not schedule:
        return X.to(original_dtype).reshape(original_shape)

    tall_skinny = X.size(-2) > X.size(-1)
    # Match upstream package numerics: compute Frobenius norm in fp32 without
    # materializing a full [B, M, K] fp32 copy, then divide directly into compute_dtype.
    norm = torch.linalg.vector_norm(X, dtype=torch.float32, dim=(-2, -1), keepdim=True).add_(eps)
    X_work = torch.empty(X.shape, dtype=compute_dtype, device=X.device)
    torch.div(X, norm, out=X_work)
    X = X_work

    batch, _, _ = X.shape
    d = X.size(-1) if tall_skinny else X.size(-2)
    R = torch.empty((batch, d, d), dtype=compute_dtype, device=X.device)
    if tall_skinny:
        torch.bmm(X.mT, X, out=R)
    else:
        torch.bmm(X, X.mT, out=R)

    last_step = len(schedule) - 1
    need_rz = any((i + 1) not in reset_set for i in range(last_step))
    need_z_buf = any(i > 0 and i not in reset_set for i in range(len(schedule)))
    need_q_alt = any(
        i > 0 and i not in reset_set and i < last_step and (i + 1) not in reset_set for i in range(len(schedule))
    )

    # Preallocate reusable Gram and restart/output buffers once so the iteration loop
    # performs zero [B, d, d] allocations, keeps every bmm/baddbmm output strictly disjoint
    # from its inputs, and never constructs a [B, d, d] identity tensor.
    X_scratch = torch.empty_like(X)
    Q = torch.empty_like(R)
    Q_alt = torch.empty_like(R) if need_q_alt else None
    Z = torch.empty_like(R) if need_z_buf else None
    RZ = torch.empty_like(R) if need_rz else None

    for i, (a, b, c) in enumerate(schedule):
        need_next_r = i < last_step and (i + 1) not in reset_set
        if i in reset_set and i != 0:
            if tall_skinny:
                torch.bmm(X, Q, out=X_scratch)
                X, X_scratch = X_scratch, X
                torch.bmm(X.mT, X, out=R)
            else:
                torch.bmm(Q, X, out=X_scratch)
                X, X_scratch = X_scratch, X
                torch.bmm(X, X.mT, out=R)
            # Compute Z_i in Q, advance R using Z_i, then add a*I to Q's diagonal in-place.
            torch.baddbmm(R, R, R, beta=b, alpha=c, out=Q)
            if need_next_r:
                assert RZ is not None
                torch.baddbmm(R, R, Q, beta=a, alpha=1.0, out=RZ)
                torch.baddbmm(RZ, Q, RZ, beta=a, alpha=1.0, out=R)
            Q.diagonal(dim1=-2, dim2=-1).add_(a)
            continue

        if i == 0:
            # Compute Z_0 in Q (no separate Z or eye needed), advance R, then add a*I in-place.
            torch.baddbmm(R, R, R, beta=b, alpha=c, out=Q)
            if need_next_r:
                assert RZ is not None
                torch.baddbmm(R, R, Q, beta=a, alpha=1.0, out=RZ)
                torch.baddbmm(RZ, Q, RZ, beta=a, alpha=1.0, out=R)
            Q.diagonal(dim1=-2, dim2=-1).add_(a)
            continue

        assert Z is not None
        torch.baddbmm(R, R, R, beta=b, alpha=c, out=Z)
        if need_next_r and Q_alt is not None:
            torch.baddbmm(Q, Q, Z, beta=a, alpha=1.0, out=Q_alt)
            Q, Q_alt = Q_alt, Q
            assert RZ is not None
            torch.baddbmm(R, R, Z, beta=a, alpha=1.0, out=RZ)
            torch.baddbmm(RZ, Z, RZ, beta=a, alpha=1.0, out=R)
        else:
            # R is no longer needed after Z was computed, so reuse R as the disjoint output for Q.
            torch.baddbmm(Q, Q, Z, beta=a, alpha=1.0, out=R)
            Q, R = R, Q
            if need_next_r:
                assert RZ is not None
                torch.baddbmm(R, R, Z, beta=a, alpha=1.0, out=RZ)
                torch.baddbmm(RZ, Z, RZ, beta=a, alpha=1.0, out=R)

    assert X_scratch is not None
    if tall_skinny:
        torch.bmm(X, Q, out=X_scratch)
    else:
        torch.bmm(Q, X, out=X_scratch)
    out = X_scratch if compute_dtype == original_dtype else X_scratch.to(original_dtype)
    return out.reshape(original_shape)


_PACKAGE_GRAM_NS_CACHE: Dict[Tuple[Any, ...], Any] = {}


def _package_gram_newton_schulz(
    grad: Tensor,
    schedule: Tuple[Tuple[float, float, float], ...],
    eps: float,
    reset_iterations: Sequence[int],
    use_kernels: bool,
) -> Tensor:
    """Call Dao-AILab ``GramNewtonSchulz`` (optional quack/CuTeDSL kernels)."""
    try:
        from gram_newton_schulz import GramNewtonSchulz
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "muon_ns_implementation='gram_quack' requires the gram-newton-schulz "
            "package. Install with: "
            "`pip install gram-newton-schulz --no-build-isolation` "
            "(needs Hopper/Blackwell + quack-kernels)."
        ) from exc

    key = (schedule, float(eps), tuple(int(i) for i in reset_iterations), bool(use_kernels))
    ortho = _PACKAGE_GRAM_NS_CACHE.get(key)
    if ortho is None:
        ortho = GramNewtonSchulz(
            ns_epsilon=float(eps),
            ns_use_kernels=bool(use_kernels),
            ns_coefficients=[list(t) for t in schedule],
            gram_newton_schulz_reset_iterations=[int(i) for i in reset_iterations],
            # torch.compile is brittle across torch/CUDA combos; keep eager.
            compile_kwargs=None,
        )
        _PACKAGE_GRAM_NS_CACHE[key] = ortho
    return ortho(grad)


# Newton-Schulz backend selectors for DistributedMuon / run_newton_schulz.
NS_IMPLEMENTATIONS = ("std", "gram", "gram_quack")
_GRAM_QUACK_FALLBACK_WARNED = False


def _gram_quack_unavailable_reason(grad: Tensor) -> Optional[str]:
    if not IS_CUDA_AVAILABLE or grad.device.type != get_device_type():
        return f"{grad.device.type} tensors are unsupported; quack kernels require CUDA SM90 or newer"
    compute_capability = get_gpu_compute_capability(grad.device)
    if compute_capability < 90:
        major, minor = divmod(compute_capability, 10)
        return f"CUDA compute capability {major}.{minor} is unsupported; quack kernels require 9.0 or newer"
    return None


@torch.no_grad()
def run_newton_schulz(
    grad: Tensor,
    ns_coefficients: Sequence[Any] = DEFAULT_NS_COEFFICIENTS,
    ns_steps: int = DEFAULT_NS_STEPS,
    eps: float = EPS,
    ns_implementation: str = "gram_quack",
    gram_ns_reset_iterations: Sequence[int] = (2,),
    compute_dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Dispatch Newton-Schulz / Gram Newton-Schulz for a ``[..., M, K]`` update.

    ``ns_implementation``:
      - ``std``: torch Muon-compatible Newton-Schulz
      - ``gram``: pure-PyTorch Gram Newton-Schulz
      - ``gram_quack`` (default): quack CuTeDSL GEMM kernels (falls back to ``gram`` if unavailable)
    """
    if ns_implementation not in NS_IMPLEMENTATIONS:
        raise ValueError(f"Unknown ns_implementation={ns_implementation!r}; expected one of {NS_IMPLEMENTATIONS}")

    if ns_implementation == "std":
        schedule = _as_coeff_schedule(ns_coefficients, ns_steps)
        return batched_newton_schulz(
            grad,
            ns_coefficients=schedule,
            ns_steps=len(schedule),
            eps=eps,
            compute_dtype=torch.bfloat16 if compute_dtype is None else compute_dtype,
        )

    schedule = _as_coeff_schedule(ns_coefficients, ns_steps)
    if ns_implementation == "gram_quack":
        fallback_reason = _gram_quack_unavailable_reason(grad)
        if fallback_reason is None:
            try:
                return _package_gram_newton_schulz(
                    grad,
                    schedule=schedule,
                    eps=eps,
                    reset_iterations=gram_ns_reset_iterations,
                    use_kernels=True,
                )
            except ImportError as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
        global _GRAM_QUACK_FALLBACK_WARNED
        if not _GRAM_QUACK_FALLBACK_WARNED:
            _GRAM_QUACK_FALLBACK_WARNED = True
            logger.warning_rank0(
                "[Muon] ns_implementation=gram_quack requested but gram-newton-schulz/quack "
                f"is unavailable ({fallback_reason}). Falling back to pure-PyTorch gram path."
            )
    return batched_gram_newton_schulz(
        grad,
        ns_coefficients=schedule,
        ns_steps=len(schedule),
        eps=eps,
        compute_dtype=torch.float16 if compute_dtype is None else compute_dtype,
        reset_iterations=gram_ns_reset_iterations,
    )


def _is_adamw_by_name(name: str, extra_patterns: Sequence[str]) -> bool:
    lname = name.lower()
    for pat in _DEFAULT_ADAMW_NAME_PATTERNS:
        if pat in lname:
            return True
    for pat in extra_patterns:
        if pat and pat.lower() in lname:
            return True
    return False


def _is_muon_eligible_ndim(param: Tensor) -> bool:
    """Return True for dense linears and 3D MoE expert stacks."""
    return param.ndim in (2, 3)


def split_muon_adamw_params(
    model: "nn.Module",
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
    extra_adamw_name_patterns: Optional[Sequence[str]] = None,
) -> Tuple[List[Tensor], List[Tensor], List[str], List[str]]:
    """Split model parameters into Muon-eligible weights and AdamW fallback weights."""
    no_decay_modules = no_decay_modules or []
    no_decay_params = no_decay_params or []
    if isinstance(extra_adamw_name_patterns, (str, bytes)):
        raise ValueError(
            "extra_adamw_name_patterns must be a sequence of parameter name substrings, not a bare string."
        )
    extra_patterns = list(extra_adamw_name_patterns or ())
    if any(not isinstance(pat, str) for pat in extra_patterns):
        raise ValueError("extra_adamw_name_patterns entries must all be strings.")

    forced_adamw_fqns: set = set()
    for module_name, module in model.named_modules():
        cls_name = module.__class__.__name__
        is_embedding = isinstance(module, nn.Embedding)
        is_no_decay = cls_name in no_decay_modules
        if is_embedding or is_no_decay:
            for pname, _p in module.named_parameters(recurse=False):
                fqn = f"{module_name}.{pname}" if module_name else pname
                forced_adamw_fqns.add(fqn)

    muon_params: List[Tensor] = []
    adamw_params: List[Tensor] = []
    muon_names: List[str] = []
    adamw_names: List[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        muon_ok = _is_muon_eligible_ndim(param)
        forced_adamw = (
            (not muon_ok)
            or name in forced_adamw_fqns
            or _is_adamw_by_name(name, extra_patterns)
            or any(p and p.lower() in name.lower() for p in no_decay_params)
        )
        if forced_adamw:
            adamw_params.append(param)
            adamw_names.append(name)
        else:
            muon_params.append(param)
            muon_names.append(name)

    return muon_params, adamw_params, muon_names, adamw_names


def _positive_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _declared_ints(source: Any, attrs: Sequence[str]) -> List[int]:
    """Collect distinct positive ints for ``attrs`` from ``source``."""
    values: List[int] = []
    for attr in attrs:
        value = _positive_int(getattr(source, attr, None))
        if value is not None and value not in values:
            values.append(value)
    return values


def _head_layout_tiers(module: "nn.Module") -> List[Tuple[List[int], List[int]]]:
    """``(head counts, per-head dims)`` to try, module attrs before config attrs.

    A sub-module can disagree with the shared config -- a DSA indexer declares a
    smaller ``n_heads``/``head_dim`` pair than the attention it sits in -- so its
    own attributes are tried alone before the merged module+config tier, where
    two different head counts can fit the same row total.
    """
    counts = _declared_ints(module, _HEAD_COUNT_ATTRS)
    strides = _declared_ints(module, _HEAD_STRIDE_ATTRS)
    tiers = [(counts, strides)]
    config = getattr(module, "config", None)
    if config is not None:
        tiers.append(
            (
                counts + [v for v in _declared_ints(config, _HEAD_COUNT_ATTRS) if v not in counts],
                strides + [v for v in _declared_ints(config, _HEAD_STRIDE_ATTRS) if v not in strides],
            )
        )
    return tiers


def _selects(entry: str, child_path: str) -> bool:
    """Whether a ``muon_head_split_modules`` entry selects the module at ``child_path``.

    An entry is a leaf module name or any dotted path suffix, so ``q_b_proj``,
    ``self_attn.q_b_proj`` and ``compressor.indexer.q_b_proj`` all address the
    DeepSeek-V4 projections they name. Segments are matched whole: ``q_b_proj``
    never selects a module called ``xq_b_proj``.
    """
    return child_path == entry or child_path.endswith(f".{entry}")


def _stacked_head_counts(rows: int, tiers: Sequence[Tuple[Sequence[int], Sequence[int]]]) -> List[int]:
    """Head counts consistent with ``rows == heads * per_head_dim``.

    Both factors must be *declared*, since ``rows // head_dim`` would split at
    arbitrary offsets whenever ``head_dim`` is not the row stride (DeepSeek V3
    reports the rope part only). Returns every match of the last tier tried, so
    the caller can refuse to guess when a layout stays ambiguous.
    """
    matches: List[int] = []
    for counts, strides in tiers:
        matches = sorted({heads for heads in counts for stride in strides if rows == heads * stride})
        if len(matches) == 1:
            break
    return matches


def _discriminating_suffix(path: str, other: str) -> Optional[str]:
    """Shortest dotted suffix of ``path`` that does not also select ``other``.

    This is what turns a rejected entry into one a user can paste back into the
    config. ``None`` when no suffix works, which happens only when ``path`` is a
    direct child of the traversal root: every suffix of it is then a suffix of the
    nested ``other`` as well.
    """
    parts = path.split(".")
    for depth in range(1, len(parts) + 1):
        candidate = ".".join(parts[-depth:])
        if not _selects(candidate, other):
            return candidate
    return None


def _encloses(outer_path: str, inner_path: str) -> bool:
    """Whether the module holding ``outer_path`` contains the one holding ``inner_path``.

    Compared on the *parent* paths, which is where the nesting lives: DeepSeek-V4's
    two ``q_b_proj`` sit at ``self_attn`` and ``self_attn.compressor.indexer``, so
    neither selected path is a prefix of the other while one attention plainly
    encloses the other.
    """
    outer_parent, inner_parent = outer_path.rpartition(".")[0], inner_path.rpartition(".")[0]
    if outer_parent == inner_parent:
        return False
    return not outer_parent or inner_parent.startswith(f"{outer_parent}.")


def _reject_ambiguous_nesting(sites: Dict[str, Tuple[int, bool]], entries: Sequence[str]) -> None:
    """Refuse a single entry that selects two projections nested inside one another.

    DeepSeek-V4 names the MLA's up-projection ``q_b_proj`` and the DSA indexer's --
    which sits *inside* that MLA, under the compressor -- ``q_b_proj`` as well, so one
    such entry cannot say which was meant, and either reading silently decides the
    update math. The check is per *pair of sites*, not per entry: an entry stays legal
    only while every nested pair is addressed by entries specific to each side, so
    supplementing a bare entry (``[q_b_proj, self_attn.q_b_proj]``) is refused just
    like the bare entry alone, and only qualifying both is accepted.

    ``sites`` maps a selected module path to ``(head count, whether it splits)``. A
    pair where neither side splits is left to the ordinary skip warnings.

    Sibling matches are a different case and stay allowed: Qwen2.5-Omni's text and
    audio towers both name a ``q_proj``, neither encloses the other, and splitting
    both is the plain reading of ``[q_proj]``.
    """
    paths = sorted(sites)
    nested = [
        (outer, inner, entry)
        for outer in paths
        for inner in paths
        if _encloses(outer, inner) and (sites[outer][1] or sites[inner][1])
        for entry in [next((e for e in entries if _selects(e, outer) and _selects(e, inner)), None)]
        if entry is not None
    ]
    if not nested:
        return

    outer, inner, entry = nested[0]
    repeats = f" The same collision repeats in {len(nested) - 1} other module(s)." if len(nested) > 1 else ""
    outer_suffix, inner_suffix = _discriminating_suffix(outer, inner), _discriminating_suffix(inner, outer)
    if outer_suffix is None:
        fix = (
            f"No dotted suffix selects {outer} without also selecting the nested one, because it is a "
            f"direct child of the model passed in; select {inner_suffix!r} if the nested projection is "
            "what you meant."
        )
    else:
        fix = f"Replace it with {outer_suffix!r} or {inner_suffix!r} -- list both to split both."
    raise ValueError(
        f"muon_head_split_modules entry {entry!r} is ambiguous: it selects {outer} "
        f"({sites[outer][0]} heads) and {inner} ({sites[inner][0]} heads), and the second sits inside "
        f"the module holding the first, so the name cannot say which one was meant. {fix}{repeats}"
    )


def infer_head_block_counts(
    model: "nn.Module",
    head_group_size: int,
    module_names: Sequence[str],
) -> Dict[str, int]:
    """Map parameter FQN to the number of row blocks for head-split Muon.

    A weight is eligible when it lives in a module selected by ``module_names`` --
    a leaf name, or any dotted path suffix such as ``self_attn.q_b_proj`` -- whose
    parent declares both a head count and a per-head dim. ``head_group_size`` is
    the number of heads per block.

    An entry that selects two *nested* projections raises rather than picking one;
    see ``_reject_ambiguous_nesting``.

    Returns only params that end up with >1 block; anything whose head layout
    cannot be pinned down, or whose head count is not divisible by
    ``head_group_size``, is skipped with a warning and stays on full-matrix Muon.
    """
    if head_group_size < 1:
        return {}
    if not module_names:
        raise ValueError(
            "Head-split Muon needs an explicit list of attention projection module names "
            "(head_group_size >= 1 with an empty module_names)."
        )

    entries = tuple(dict.fromkeys(module_names))
    blocks: Dict[str, int] = {}
    # Selected module path -> (head count, whether it splits), for the nesting check.
    # Populated for every resolved site, so a pair stays visible when one side
    # collapses to a single block under this ``head_group_size``.
    sites: Dict[str, Tuple[int, bool]] = {}
    warned: set = set()

    def _warn_once(key: Tuple[Any, ...], message: str) -> None:
        if key not in warned:
            warned.add(key)
            logger.warning_rank0(f"[Muon] {message}")

    for module_name, module in model.named_modules():
        tiers = _head_layout_tiers(module)
        head_counts, strides = tiers[-1]
        for child_name, child in module.named_children():
            child_path = f"{module_name}.{child_name}" if module_name else child_name
            if not any(_selects(entry, child_path) for entry in entries):
                continue
            for param_name, param in child.named_parameters(recurse=False):
                if param.ndim != 2 or not param.requires_grad:
                    continue
                fqn = f"{child_path}.{param_name}"
                if not head_counts or not strides:
                    _warn_once(
                        (module.__class__.__name__, child_name, "undeclared"),
                        f"head split skipped for {fqn}: {module.__class__.__name__} declares no head "
                        "count / per-head dim, so row blocks cannot be validated against head boundaries.",
                    )
                    continue
                rows = int(param.shape[0])
                matches = _stacked_head_counts(rows, tiers)
                if len(matches) != 1:
                    _warn_once(
                        (child_name, rows, tuple(head_counts), tuple(strides)),
                        f"head split skipped for {fqn}: {rows} rows do not match exactly one "
                        f"(head count x per-head dim) product, with head counts {head_counts} and "
                        f"per-head dims {strides}.",
                    )
                    continue
                num_heads = matches[0]
                divisible = num_heads % head_group_size == 0
                if not divisible:
                    _warn_once(
                        (child_name, num_heads, head_group_size, "group"),
                        f"head split skipped for {fqn}: {num_heads} heads are not divisible by "
                        f"head_group_size={head_group_size}.",
                    )
                num_blocks = num_heads // head_group_size if divisible else 1
                sites[child_path] = (num_heads, num_blocks > 1)
                if num_blocks > 1:
                    blocks[fqn] = num_blocks

    _reject_ambiguous_nesting(sites, entries)
    return blocks


_KIND_LOCAL = "local"
_KIND_FSDP_GATHER_2D = "fsdp_gather_2d"
_KIND_MOE_LOCAL_3D = "moe_local_3d"
_KIND_MOE_GATHER_3D = "moe_gather_3d"

#: Experts per Newton-Schulz call on a 3D local-expert stack; dim 0 is a pure
#: batch dim, so a positive value bounds the workspace at ``value * min(M, K)**2``.
#: ``-1`` (default) disables chunking: one call, fastest, largest workspace.
_MOE_LOCAL_3D_NS_CHUNK_DISABLED = -1
_DEFAULT_MOE_LOCAL_3D_NS_MAX_EXPERTS = _MOE_LOCAL_3D_NS_CHUNK_DISABLED


def _expert_ns_chunk_sizes(num_experts: int, max_experts: int = _DEFAULT_MOE_LOCAL_3D_NS_MAX_EXPERTS) -> List[int]:
    """Balanced Newton-Schulz chunk sizes for one 3D local-expert pass.

    Uses as few calls as ``max_experts`` allows and keeps sizes within one of each
    other, so the remainder never becomes a single-expert call. An empty stack (a
    non-owner rank's FSDP shard) returns no sizes rather than dividing by zero.
    ``max_experts <= 0`` disables chunking and yields one whole-stack call.
    """
    if num_experts <= 0:
        return []
    if max_experts <= 0 or num_experts <= max_experts:
        return [num_experts]
    calls = -(-num_experts // max_experts)
    base, remainder = divmod(num_experts, calls)
    return [base + 1] * remainder + [base] * (calls - remainder)


def _chunked_newton_schulz(
    local: Tensor,
    ns: "Callable[[Tensor], Tensor]",
    max_experts: int = _DEFAULT_MOE_LOCAL_3D_NS_MAX_EXPERTS,
) -> Tensor:
    """Run ``ns`` over a 3D expert stack in balanced chunks of at most ``max_experts``.

    Disabled by default: one whole-stack call is fastest because it amortizes the
    per-call fp32 normalize/cast and ``bmm`` launches over every expert. Enable it
    only when that stack's NS workspace would otherwise OOM; it costs a few
    percent of step time.

    When enabled, the result is written into one preallocated stack chunk by
    chunk; collecting outputs in a list and ``torch.cat``-ing them would hold a
    second full stack at peak.

    An empty stack (a non-owner rank's shard) returns without calling ``ns``.
    """
    sizes = _expert_ns_chunk_sizes(local.shape[0], max_experts)
    if not sizes:
        return ns(local)
    if len(sizes) == 1:
        return ns(local)
    out = torch.empty_like(local)
    start = 0
    for size in sizes:
        end = start + size
        # In-place: the chunk's ortho lands directly in ``out``, so only one chunk
        # of workspace is live on top of the result the caller needs anyway.
        out[start:end] = ns(local[start:end])
        start = end
    return out


def _shard_dims(p: DTensor) -> List[int]:
    """Return the list of tensor dims along which ``p`` is sharded."""
    return [pl.dim for pl in p.placements if isinstance(pl, Shard)]


def _classify_param(p: Tensor) -> str:
    """Return one of ``_KIND_*`` describing how Muon should treat ``p``."""
    if not isinstance(p, DTensor):
        return _KIND_LOCAL

    shard_dims = _shard_dims(p)
    if not shard_dims:
        return _KIND_LOCAL

    if p.ndim == 2:
        return _KIND_FSDP_GATHER_2D

    if p.ndim == 3:
        if all(d == 0 for d in shard_dims):
            return _KIND_MOE_LOCAL_3D
        return _KIND_MOE_GATHER_3D

    raise ValueError(
        f"DistributedMuon got an unexpected param rank {p.ndim} "
        f"(shape={tuple(p.shape)}). Only 2D and 3D params are supported."
    )


def _full_grad(grad: Tensor) -> Tensor:
    """Return a replicated tensor, all-gathering DTensor gradients if needed."""
    if isinstance(grad, DTensor):
        return grad.full_tensor()
    return grad


def _wrap_full_as_dtensor_like(full: Tensor, ref: Tensor) -> Tensor:
    """Wrap ``full`` as a DTensor with ``ref``'s placements."""
    if not isinstance(ref, DTensor):
        return full

    mesh = ref.device_mesh
    replicated = DTensor.from_local(
        full,
        device_mesh=mesh,
        placements=[Replicate()] * mesh.ndim,
        run_check=False,
    )
    return replicated.redistribute(device_mesh=mesh, placements=ref.placements)


@lru_cache(maxsize=None)
def _shard_submesh(mesh: Any, placements: Tuple[Any, ...]) -> Optional[Any]:
    """Mesh-topology half of :func:`_fsdp_all2all_submesh`, keyed by layout.

    Resolving the submesh takes ~90us and depends only on the mesh and the
    placement tuple, both fixed for the run, so the answer is cached instead of
    recomputed for every Muon parameter on every step.
    """
    shard_dims = [i for i, pl in enumerate(placements) if isinstance(pl, Shard)]
    if len(shard_dims) != 1:
        return None
    mesh_dim = shard_dims[0]
    if placements[mesh_dim].dim != 0:
        return None
    # Only replicas may sit on the remaining dims. A Partial() there carries a
    # pending reduction, which skipping the collective would silently drop.
    if any(i != mesh_dim and not isinstance(pl, Replicate) for i, pl in enumerate(placements)):
        return None

    if mesh.size(mesh_dim) <= 1:
        return None
    if mesh.ndim == 1:
        return mesh

    dim_names = mesh.mesh_dim_names
    if not dim_names:
        return None
    # Slice the parameter's own mesh, not the root: the sharded dim is a
    # first-class name here even when it is a flattened dim upstream, which
    # avoids both APIs torch deprecates for the root-slicing path.
    return mesh[dim_names[mesh_dim]]


def _fsdp_all2all_submesh(p: DTensor) -> Optional[Any]:
    """Return the 1D mesh the owner-based all-to-all path should run on.

    ``p`` qualifies when it carries exactly one ``Shard(0)`` placement -- the
    FSDP2 row sharding. Under HSDP the parameter mesh additionally has one or
    more ``Replicate()`` dims (e.g. ``(dp_replicate, dp_shard_sp)``). Those
    dims hold identical values on every replica once the backward pass has
    all-reduced the gradients, so they need no collective here: slice the
    sharded dim out of the parameter's mesh and let each replica reassemble the
    same rows on its own. That is the work split ``full_tensor()`` already
    performed, minus the redundant gather.

    Returns ``None`` for layouts the path cannot express (``Shard(d>0)``,
    several shard dims, a non-``Replicate()`` dim such as ``Partial()``,
    unnamed multi-dim meshes), which then fall back to the generic
    ``full_tensor()`` path. Empty tail-rank shards stay eligible, so a first
    dimension smaller than the mesh is fine.
    """
    return _shard_submesh(p.device_mesh, tuple(p.placements))


def _fsdp_all2all_bucket_key(update: DTensor, mesh: Any) -> Tuple[Any, torch.dtype]:
    """Group all-to-all updates by shard submesh and local communication dtype."""
    return mesh, update.to_local().dtype


def _shard_row_sizes(full_rows: int, world: int) -> List[int]:
    """Per-rank row counts matching DTensor's ``Shard(0)`` even split."""
    shard_rows = -(-full_rows // world)
    sizes = []
    remaining = full_rows
    for _ in range(world):
        take = min(shard_rows, max(remaining, 0))
        sizes.append(take)
        remaining -= take
    return sizes


class DistributedMuon(HostStateMixin, Optimizer):
    """Muon optimizer that handles dense and 3D-MoE FSDP2-sharded DTensors.

    Matches :class:`torch.optim.Muon` for 2D params and extends to batched
    Newton-Schulz for 3D MoE expert stacks. Communication is added only where
    the NS iteration needs to see the full ``[..., M, K]`` matrix.

    With ``state_offload`` the single momentum buffer per parameter lives in host
    memory and is streamed through the device in budget-sized batches
    (``HostStateMixin``); the batch's host-to-device copies overlap the earlier
    parameters' orthogonalization.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: Tuple[float, float, float] = DEFAULT_NS_COEFFICIENTS,
        eps: float = EPS,
        ns_steps: int = DEFAULT_NS_STEPS,
        adjust_lr_fn: Optional[str] = None,
        ns_implementation: str = "gram_quack",
        gram_ns_reset_iterations: Sequence[int] = (2,),
        head_blocks: int = 1,
        expert_ns_max_experts: int = _DEFAULT_MOE_LOCAL_3D_NS_MAX_EXPERTS,
        state_offload: bool = False,
        state_offload_pin_memory: bool = True,
        state_offload_device_memory_fraction: float = 0.8,
    ) -> None:
        if not _MUON_AVAILABLE:
            raise RuntimeError(
                f"DistributedMuon requires torch>=2.9 (torch.optim.Muon). Found torch=={torch.__version__}."
            )
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= float(lr):
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= float(momentum):
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= float(weight_decay):
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in ("original", "match_rms_adamw"):
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        if ns_implementation not in NS_IMPLEMENTATIONS:
            raise ValueError(f"ns_implementation must be one of {NS_IMPLEMENTATIONS}, got {ns_implementation!r}")
        if int(head_blocks) < 1:
            raise ValueError(f"head_blocks must be >= 1 but is: {head_blocks}")
        if int(expert_ns_max_experts) < -1:
            raise ValueError(
                f"expert_ns_max_experts must be >= -1 (-1 disables chunking) but is: {expert_ns_max_experts}"
            )

        # Muon keeps exactly one state tensor per parameter (``momentum_buffer``).
        # ``state_offload`` keeps those buffers in host memory and streams a
        # budget-sized batch of them through the device, so a batch's copies
        # overlap the earlier parameters' orthogonalization instead of one
        # synchronous round trip per parameter.
        self.state_offload = bool(state_offload)
        if self.state_offload:
            fraction = float(state_offload_device_memory_fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError(f"state_offload_device_memory_fraction must be in (0, 1], got {fraction}")
            # One state tensor per parameter keeps the swap budget at 1x the
            # parameter bytes (no step counter, no second moment).
            self._state_keys = ("momentum_buffer",)
            self._setup_host_state(device_memory_fraction=fraction, pin_memory=bool(state_offload_pin_memory))

        defaults: Dict[str, Any] = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
            "ns_implementation": ns_implementation,
            "gram_ns_reset_iterations": tuple(int(i) for i in gram_ns_reset_iterations),
        }
        # A constructor-level switch, deliberately not in ``param_groups``: keeping
        # it out of the optimizer state dict is what lets a resume neither
        # KeyError on it nor restore the checkpoint's value over this run's.
        self._expert_ns_max_experts = int(expert_ns_max_experts)
        # Only carried when splitting is on: as a default it would add a
        # ``param_groups.<fqn>.head_blocks`` entry to every flattened optimizer
        # state dict, which checkpoints written before this option lack.
        if int(head_blocks) != 1:
            defaults["head_blocks"] = int(head_blocks)
        super().__init__(params, defaults)

        for group in self.param_groups:
            self._validate_group(group)
        if self.state_offload:
            self._init_states()

    @staticmethod
    def _validate_group(group: Dict[str, Any]) -> None:
        """Reject param layouts Muon cannot orthogonalize, at build time."""
        head_blocks = int(group.get("head_blocks", 1))
        if head_blocks < 1:
            raise ValueError(f"head_blocks must be >= 1 but is: {head_blocks}")
        for p in group["params"]:
            if not _is_muon_eligible_ndim(p):
                raise ValueError(
                    "DistributedMuon supports only 2D and 3D parameters; "
                    f"got param with shape {tuple(p.size())}. Route 1D/4D+ "
                    "params (biases, norms, conv weights) to AdamW via "
                    "split_muon_adamw_params."
                )
            if head_blocks > 1:
                if p.ndim != 2:
                    raise ValueError(
                        "head_blocks > 1 only applies to 2D head-stacked attention "
                        f"projections; got a {p.ndim}D param with shape {tuple(p.size())}."
                    )
                if p.shape[0] % head_blocks != 0:
                    raise ValueError(
                        f"head_blocks={head_blocks} does not evenly divide the "
                        f"{p.shape[0]} rows of a param with shape {tuple(p.size())}."
                    )

    def add_param_group(self, param_group: Dict[str, Any]) -> None:  # type: ignore[override]
        super().add_param_group(param_group)
        self._validate_group(self.param_groups[-1])
        if self.state_offload:
            self._init_states()

    def state_dict(self) -> Dict[str, Any]:  # type: ignore[override]
        """Export optimizer state with host-resident momentum bound directly on CPU."""
        if self.state_offload:
            self._bind_host_states()
        return super().state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:  # type: ignore[override]
        """Restore optimizer state while keeping this run's head-split scope.

        ``head_blocks`` describes how a matrix is sliced for orthogonalization,
        not resumable state. Torch restores every param-group option from the
        checkpoint, so without this a DCP resume (which rebuilds groups from the
        live optimizer and then delegates here) would silently drop back to
        full-matrix updates.
        """
        # ``None`` where the group carries no ``head_blocks`` at all, so an unsplit
        # run does not gain the key (and its state dict keys) on resume.
        configured = [group.get("head_blocks") for group in self.param_groups]
        if self.state_offload:
            self._load_host_state_dict(state_dict)
        else:
            super().load_state_dict(state_dict)
        restored = [group.get("head_blocks") for group in self.param_groups]
        for group, blocks in zip(self.param_groups, configured):
            if blocks is None:
                group.pop("head_blocks", None)
            else:
                group["head_blocks"] = blocks
        if restored != configured:
            logger.warning_rank0(
                f"[Muon] checkpoint head_blocks={[1 if b is None else b for b in restored]} disagrees "
                f"with the configured {[1 if b is None else b for b in configured]}; "
                "keeping the configured value."
            )
        # Legacy checkpoints written while Muon carried a BF16 cast compensation
        # buffer: drop the key so the optimizer state matches the current
        # parameter set.
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if not state:
                    self.state.pop(p, None)
                    continue
                state.pop("compensation", None)
                if not state:
                    self.state.pop(p, None)

    def _acquire_momentum(self, p: Tensor) -> Tensor:
        """Wait for the host-to-device copy and return the device shell to update."""
        self._wait_swapped_in(p)
        # ``state[p]["momentum_buffer"]`` is bound to the host buffer for
        # checkpointing; compute always reads the pristine device shell.
        return self._device_shells[p]["momentum_buffer"]

    def _on_state_created(self, p: Tensor) -> None:
        """Bind the freshly allocated host buffer in ``state`` immediately.

        Zero device bytes live in ``state`` between steps, ``_init_optim_state``
        sees populated state and never triggers a dummy ``step()``, and DCP's
        ``_unflatten_optim_state_dict`` finds ``"momentum_buffer"`` during resume.
        Binding here (once per parameter) keeps that contract without re-wrapping
        every parameter on every step.
        """
        self._bind_param_host_state(p)

    def _release_momentum(self, p: Tensor) -> None:
        """Queue the device-to-host copy on the out stream; the batch drains it."""
        self._swap_out_param_on_out_stream(p)

    def _flush_bucket(
        self,
        entries: List[Tuple[Tensor, Tensor]],
        mesh: Any,
        ns_kwargs: Dict[str, Any],
        *,
        lr: float,
        weight_decay: float,
        adjust_lr_fn: Optional[str],
        release_state: bool,
    ) -> None:
        """Flush one all-to-all bucket, then release its parameters' state when held.

        The local flush clears ``entries``, so the parameters are captured
        first. Only ``nesterov=False`` holds the momentum buffer until flush
        (its bucketed ``update`` aliases the momentum buffer itself); with
        ``nesterov=True`` the buffer was already queued for swap-out right
        after ``grad.lerp(buf, momentum)``.
        """
        params = [p for p, _update in entries] if release_state else ()
        self._flush_fsdp_all2all_chunk(
            entries,
            mesh,
            ns_kwargs,
            lr=lr,
            weight_decay=weight_decay,
            adjust_lr_fn=adjust_lr_fn,
        )
        for p in params:
            self._release_momentum(p)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coefficients = tuple(group["ns_coefficients"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            ns_implementation = str(group.get("ns_implementation", "gram_quack"))
            gram_ns_reset_iterations = tuple(group.get("gram_ns_reset_iterations", (2,)))
            head_blocks = int(group.get("head_blocks", 1))
            expert_ns_max_experts = self._expert_ns_max_experts
            # Scope settings travel inside ns_kwargs so the all-to-all owner path
            # reads them from one dict.
            ns_kwargs = {
                "ns_coefficients": ns_coefficients,
                "ns_steps": ns_steps,
                "eps": eps,
                "ns_implementation": ns_implementation,
                "gram_ns_reset_iterations": gram_ns_reset_iterations,
                "head_blocks": head_blocks,
                "expert_ns_max_experts": expert_ns_max_experts,
            }

            # Keep at most one owner-assignment chunk live per mesh/dtype. This
            # bounds temporary updates and orthogonalized shards by world size
            # instead of retaining the entire optimizer group.
            a2a_buckets: Dict[Tuple[Any, torch.dtype], List[Tuple[Tensor, Tensor]]] = {}

            active = [p for p in group["params"] if p.grad is not None]
            for p in active:
                if torch.is_complex(p):
                    raise RuntimeError("DistributedMuon does not support complex parameters")
                if p.grad.is_sparse:
                    raise RuntimeError("DistributedMuon does not support sparse gradients")

            batches: Iterable[List[Tensor]]
            if self.state_offload:
                # A parameter frozen at construction has no host state yet
                # (``_init_states`` only allocates for ``requires_grad``), and
                # ``_swap_in_batch`` indexes ``_host_states`` directly, so create
                # it on the first step that sees a gradient -- as stock optimizers
                # do.
                for p in active:
                    self._ensure_param_state(p)
                batches = self._swap_batches(active)
            else:
                batches = (active,)

            release_on_flush = self.state_offload and not nesterov
            for batch in batches:
                for p in batch:
                    grad = p.grad

                    if self.state_offload:
                        buf = self._acquire_momentum(p)
                        buf.lerp_(grad, 1 - momentum)
                        if nesterov:
                            update = grad.lerp(buf, momentum)
                            # ``grad.lerp`` produces a fresh tensor, so ``buf`` is
                            # never read again in this step: queue D2H now so it
                            # overlaps orthogonalization / all-to-all and frees at
                            # the batch boundary even for pending buckets.
                            self._release_momentum(p)
                        else:
                            update = buf
                    else:
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        buf = state["momentum_buffer"]
                        buf.lerp_(grad, 1 - momentum)
                        update = grad.lerp(buf, momentum) if nesterov else buf

                    kind = _classify_param(p)
                    submesh = (
                        _fsdp_all2all_submesh(update)
                        if kind == _KIND_FSDP_GATHER_2D and isinstance(update, DTensor)
                        else None
                    )
                    if submesh is not None:
                        key = _fsdp_all2all_bucket_key(update, submesh)
                        entries = a2a_buckets.setdefault(key, [])
                        entries.append((p, update))
                        if len(entries) == submesh.size(0):
                            self._flush_bucket(
                                entries,
                                submesh,
                                ns_kwargs,
                                lr=lr,
                                weight_decay=weight_decay,
                                adjust_lr_fn=adjust_lr_fn,
                                release_state=release_on_flush,
                            )
                    else:
                        ortho = self._compute_ortho(update, kind, **ns_kwargs)
                        del update
                        self._apply_ortho(
                            p,
                            ortho,
                            is_local_shard=False,
                            lr=lr,
                            weight_decay=weight_decay,
                            adjust_lr_fn=adjust_lr_fn,
                            head_blocks=head_blocks,
                        )
                        del ortho
                        if release_on_flush:
                            # ``nesterov=False`` aliases ``buf`` as ``update``, so
                            # its state can only be released after orthogonalization.
                            self._release_momentum(p)
                if self.state_offload:
                    self._release_pending_storages()

            for (mesh, _local_dtype), entries in a2a_buckets.items():
                self._flush_bucket(
                    entries,
                    mesh,
                    ns_kwargs,
                    lr=lr,
                    weight_decay=weight_decay,
                    adjust_lr_fn=adjust_lr_fn,
                    release_state=release_on_flush,
                )
            if self.state_offload:
                # Every bucket has flushed by now, so the group's state can be
                # freed even when it ended on a partial bucket.
                self._release_pending_storages()

        return loss

    def _flush_fsdp_all2all_chunk(
        self,
        entries: List[Tuple[Tensor, Tensor]],
        mesh: Any,
        ns_kwargs: Dict[str, Any],
        *,
        lr: float,
        weight_decay: float,
        adjust_lr_fn: Optional[str],
    ) -> None:
        if not entries:
            return

        updates = [update for _p, update in entries]
        local_orthos = self._ortho_fsdp_group_all2all(updates, mesh, ns_kwargs)
        params = [p for p, _update in entries]
        entries.clear()
        del updates
        for p, local_ortho in zip(params, local_orthos):
            self._apply_ortho(
                p,
                local_ortho,
                is_local_shard=True,
                lr=lr,
                weight_decay=weight_decay,
                adjust_lr_fn=adjust_lr_fn,
                head_blocks=int(ns_kwargs.get("head_blocks", 1)),
            )
        del local_orthos

    @staticmethod
    def _apply_ortho(
        p: Tensor,
        ortho: Tensor,
        *,
        is_local_shard: bool,
        lr: float,
        weight_decay: float,
        adjust_lr_fn: Optional[str],
        head_blocks: int = 1,
    ) -> None:
        lr_shape = p.shape[-2:] if p.ndim >= 2 else p.shape
        if head_blocks > 1:
            # Scale by the block shape NS actually saw, not the full matrix.
            lr_shape = (lr_shape[0] // head_blocks, lr_shape[1])
        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, lr_shape)

        if weight_decay != 0.0:
            p.mul_(1 - lr * weight_decay)

        if isinstance(p, DTensor):
            target_dtype = p.to_local().dtype
            if is_local_shard:
                update_dt = DTensor.from_local(
                    ortho.to(dtype=target_dtype),
                    device_mesh=p.device_mesh,
                    placements=p.placements,
                    shape=p.shape,
                    stride=p.stride(),
                    run_check=False,
                )
            elif isinstance(ortho, DTensor):
                update_dt = ortho.to(dtype=target_dtype)
            else:
                update_dt = _wrap_full_as_dtensor_like(ortho.to(dtype=target_dtype), p)
        else:
            update_dt = ortho.to(dtype=p.dtype)

        p.add_(update_dt, alpha=-adjusted_lr)

    def _ortho_fsdp_group_all2all(
        self,
        updates: List["DTensor"],
        mesh: Any,
        ns_kwargs: Dict[str, Any],
    ) -> List[Tensor]:
        """Orthogonalize evenly-sharded 2D ``Shard(0)`` updates via all-to-all.

        Instead of all-gathering every parameter to every rank and running
        Newton-Schulz redundantly on all of them, params are processed in
        chunks of ``world`` and each rank becomes the sole *owner* of one param
        in the chunk. A single balanced ``all_to_all`` reassembles the owner's
        full ``[M, K]`` matrix (each rank contributes its row shard); the owner
        runs NS once; a reverse ``all_to_all`` scatters the row shards back.
        This keeps the same math while cutting redundant compute by ``world``
        and removing the redistribute round-trip.

        Invariant: every rank must call this with the same ``updates`` list
        length and ordering (guaranteed by the shared ``param_groups`` order and
        the requirement that each Muon param has a gradient on all ranks). The
        all-to-all pairing is position-based, so a rank-divergent bucket would
        deadlock — the same constraint the previous all-gather path relied on.

        ``mesh`` is the 1D shard submesh from :func:`_fsdp_all2all_submesh`,
        which under HSDP is narrower than ``update.device_mesh``.

        The caller must pass at most ``world`` updates with one common dtype.
        Trailing shapes may differ.

        Returns one local-shard (``[m_local, K]``) tensor per input update, in
        input order.
        """
        world = mesh.size(0)
        if len(updates) > world:
            raise ValueError(f"Expected at most {world} all-to-all updates, got {len(updates)}")

        my_idx = int(mesh.get_coordinate()[0])
        group = mesh.get_group(0)
        device = updates[0].to_local().device
        pad_dtype = updates[0].to_local().dtype  # stable across ranks for empty padding slots

        results: List[Optional[Tensor]] = [None] * len(updates)

        for base in range(0, len(updates), world):
            owned_pos = base + my_idx  # global index of the param this rank owns
            owned_update = updates[owned_pos] if owned_pos < len(updates) else None

            # Forward all_to_all: rank ``r`` sends its row shard of param
            # ``base + j`` to owner rank ``j``; owner ``j`` gathers all ``world``
            # row shards of its owned param ``base + j``.
            send_list: List[Tensor] = []
            recv_list: List[Tensor] = []
            if owned_update is not None:
                owned_k = int(owned_update.shape[1])
                owned_dtype = owned_update.to_local().dtype
                owned_rows = _shard_row_sizes(int(owned_update.shape[0]), world)
            else:
                owned_k = 0
                owned_dtype = pad_dtype
                owned_rows = [0] * world

            for j in range(world):
                pos = base + j
                if pos < len(updates):
                    send_list.append(updates[pos].to_local().contiguous())
                else:
                    send_list.append(torch.empty(0, 0, device=device, dtype=pad_dtype))
                recv_list.append(torch.empty(owned_rows[j], owned_k, device=device, dtype=owned_dtype))

            dist.all_to_all(recv_list, send_list, group=group)
            del send_list

            if owned_update is not None:
                full_grad = torch.cat(recv_list, dim=0)
                del recv_list
                full_ortho = self._compute_ortho(full_grad, _KIND_LOCAL, **ns_kwargs)
                del full_grad
                scatter_send = [c.contiguous() for c in torch.split(full_ortho, owned_rows, dim=0)]
                del full_ortho
            else:
                del recv_list
                scatter_send = [torch.empty(0, 0, device=device, dtype=pad_dtype) for _ in range(world)]

            # Reverse all_to_all: owner ``j`` returns each rank ``i`` its row
            # shard of param ``base + j``.
            back_recv: List[Tensor] = []
            for j in range(world):
                pos = base + j
                if pos < len(updates):
                    param = updates[pos]
                    rows = _shard_row_sizes(int(param.shape[0]), world)[my_idx]
                    back_recv.append(
                        torch.empty(rows, int(param.shape[1]), device=device, dtype=param.to_local().dtype)
                    )
                else:
                    back_recv.append(torch.empty(0, 0, device=device, dtype=pad_dtype))

            dist.all_to_all(back_recv, scatter_send, group=group)
            del scatter_send

            for j in range(world):
                pos = base + j
                if pos < len(updates):
                    results[pos] = back_recv[j]

        assert all(r is not None for r in results)
        return results  # type: ignore[return-value]

    @staticmethod
    def _compute_ortho(
        update: Tensor,
        kind: str,
        ns_coefficients: Tuple[float, float, float],
        ns_steps: int,
        eps: float,
        ns_implementation: str = "gram_quack",
        gram_ns_reset_iterations: Sequence[int] = (2,),
        head_blocks: int = 1,
        expert_ns_max_experts: int = _DEFAULT_MOE_LOCAL_3D_NS_MAX_EXPERTS,
    ) -> Tensor:
        """Run Newton-Schulz on ``update`` according to its layout kind."""

        def _ns(x: Tensor) -> Tensor:
            batched = _split_row_blocks(x, head_blocks) if head_blocks > 1 else x
            ortho = run_newton_schulz(
                batched,
                ns_coefficients=ns_coefficients,
                ns_steps=ns_steps,
                eps=eps,
                ns_implementation=ns_implementation,
                gram_ns_reset_iterations=gram_ns_reset_iterations,
            )
            return ortho.reshape(x.shape) if head_blocks > 1 else ortho

        if kind == _KIND_LOCAL:
            return _ns(update)

        if kind == _KIND_FSDP_GATHER_2D:
            return _ns(_full_grad(update))

        if kind == _KIND_MOE_LOCAL_3D:
            assert isinstance(update, DTensor)
            local = update._local_tensor
            local_ortho = _chunked_newton_schulz(local, _ns, expert_ns_max_experts)
            return DTensor.from_local(
                local_ortho,
                device_mesh=update.device_mesh,
                placements=update.placements,
                run_check=False,
            )

        if kind == _KIND_MOE_GATHER_3D:
            return _ns(_full_grad(update))

        raise ValueError(f"Unknown DistributedMuon kind: {kind!r}")
