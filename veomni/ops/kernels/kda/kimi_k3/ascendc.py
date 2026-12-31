# Copyright © 2026 Huawei Technologies Co., Ltd.
# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
#
# This file contains code copied and/or modified from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li

"""Chunked KDA AscendC kernel for Kimi K3 (fla-npu OPP + fused beta-sigmoid gating).

This wrapper binds the fused AscendC ``chunk_kda`` forward/backward kernels
from flash-linear-attention-npu (https://github.com/flashserve/flash-linear-attention-npu,
fla_npu @ 3f4c016) plus the Triton-Ascend l2norm / fallback backward, and
guards three verified, data-independent vendor bugs in the fused kernels:

1. Varlen segments shorter than ``_KDA_MIN_FUSED_SEGMENT`` tokens corrupt the
   outputs of the *following* segments (NaN).
2. Varlen calls whose total chunk count exceeds ``_KDA_MAX_FUSED_CHUNKS``
   corrupt the first heads' outputs.
3. Stateless varlen calls with more than ``_KDA_MAX_FUSED_HEADS`` qk
   heads corrupt the first heads' outputs on some segment structures
   (full-head sp1 / non-SP training); the guard splits those calls into
   head groups within the bound, which is output-identical because qk
   heads are independent in the chunked KDA recurrence.

The eager reference (``.eager.chunk_kda_naive``) is correct on the same
inputs, so the guard routes the affected calls around the fused kernels with
bit-identical results. Configuration flags:

* ``VEOMNI_KDA_ASCENDC_GUARDED`` (default ``"1"``) enables the routing above.
  Set ``"0"`` to call the fused kernels directly (silent NaN risk in the two
  characterized envelopes; intended for upstream-kernel debugging only).
* ``VEOMNI_KDA_DEBUG_FINITE_CHECK`` (default ``"0"``) re-checks every fused
  call's outputs for NaN/inf and falls back to the eager reference on
  corruption. Each check adds one device->host sync per call, so it is a
  debug tool, not a production default.

The installed ``fla_npu`` version and the source of the private symbol this
module patches (``_canonical_chunk_indices``; see
``_apply_flanpu_none_safe_compat``) are verified once at first use and raise
on mismatch, mirroring the gating pattern of
``veomni.checkpoint.dcp_consolidation``.
"""

import hashlib
import importlib.metadata
import inspect
import os
import warnings

import torch
from fla_npu.ops.ascendc import chunk_kda_bwd as ascendc_chunk_kda_bwd
from fla_npu.ops.ascendc import chunk_kda_fwd as ascendc_chunk_kda_fwd
from triton_ascend_kernels.attention.fla.kda.chunk import (
    autocast_custom_bwd,
    autocast_custom_fwd,
    chunk_kda_fwd,
    input_guard,
    l2norm_bwd,
    l2norm_fwd,
    prepare_chunk_indices,
)
from triton_ascend_kernels.attention.fla.kda.chunk import (
    chunk_kda_bwd as triton_chunk_kda_bwd,
)

from .....utils import logging
from .eager import chunk_kda_naive


logger = logging.get_logger(__name__)

# One-shot warning flags for the short-segment, chunk-budget, and head-count
# split dispatches in ``chunk_kda_ascendc`` (see the guard near the entry's
# dispatch), and for the finite-output corruption fallback.
_KDA_SHORT_SEG_WARNED = False
_KDA_CHUNK_BUDGET_WARNED = False
_KDA_CORRUPT_WARNED = False
_KDA_HEAD_SPLIT_WARNED = False


def _finite_check_enabled() -> bool:
    """Return whether the debug finite-output verification runs per call."""
    return os.environ.get("VEOMNI_KDA_DEBUG_FINITE_CHECK", "0") == "1"


def _guarded_routing_enabled() -> bool:
    """Return whether the vendor-bug routing dispatch runs (default: on)."""
    return os.environ.get("VEOMNI_KDA_ASCENDC_GUARDED", "1") == "1"


# The fused AscendC chunk_kda kernel returns NaN once any varlen segment is
# shorter than this many tokens (see the dispatch guard in ``chunk_kda_ascendc``).
_KDA_MIN_FUSED_SEGMENT = 4

# The same kernel additionally corrupts the first heads' outputs once a varlen
# call's total chunk count crosses this budget. Verified on captured training
# batches and reproduced with random data (i.e. a deterministic, data-independent
# kernel bug in the fla_npu fused kernels, see the module docstring): 36+ chunks
# x 48 heads NaNs heads 0-1 and the damage grows with the grid (37 chunks
# corrupts heads 0-4); <= 35 chunks stays clean, and the fused backward
# corrupts exactly when the forward does. Stateless varlen segments are
# independent, so grouping consecutive segments into budget-sized fused calls
# avoids the corrupt grid with bit-identical outputs (split == single call below
# the threshold, verified bitwise). The budget keeps a margin below the measured
# 35-chunk clean bound; the eager reference is unaffected.
_KDA_MAX_FUSED_CHUNKS = 32

# Third verified failure mode (full-head sp1 / non-SP training): the fused
# AscendC chunk_kda forward returns non-finite outputs from finite inputs
# once a stateless varlen call carries more than this many qk heads. The
# boundary is segment-structure dependent: on the captured sp1 batches the
# corruption fires at H=96/94 and disappears at H<=92, while 12 random
# varlen structures and the head-sharded 48-head SP matrix runs stay clean.
# Heads are independent in the chunked KDA recurrence (no cross-head state;
# contiguous qk-head slicing keeps GVA v-head blocks aligned), so calls
# above the bound are split into head groups of at most this size: outputs
# are bit-identical to a single fused call below the bound (verified with
# torch.equal), match the eager reference within bf16 tolerance, and keep
# the fused kernels' memory profile (no eager fallback, which does not fit
# device memory at full heads). The bound keeps a 2x margin below the
# measured ~92-96 corruption boundary, mirroring the chunk budget's margin.
_KDA_MAX_FUSED_HEADS = 48

# The characterization above (and the fused backward contract) was measured
# against this fla_npu line; other builds must be re-verified before use.
_SUPPORTED_FLANPU_VERSION_PREFIXES = ("1.0",)

# Source hash of fla_npu.ops.ascendc._stable._canonical_chunk_indices on the
# verified line (1.0.0). ``_apply_flanpu_none_safe_compat`` patches this
# helper to tolerate the ``None`` the padded_tail backward path passes (an
# upstream call-site bug); an unknown source means upstream changed the helper
# and the patch must be re-verified.
_EXPECTED_CANONICAL_CHUNK_INDICES_SHA256 = "3dbcfef3983c9d12cbb533183c9904823eabdec3c75103cf2651d117535aa7c5"

_flanpu_environment_verified = False


def _apply_flanpu_none_safe_compat() -> None:
    """Patch ``fla_npu`` ``_canonical_chunk_indices`` to tolerate ``None``.

    chunk_kda_bwd crashes on the padded_tail path when a single packed
    sequence is used (cu=None): after padding it calls
    ``_canonical_chunk_indices(None, ...)`` unconditionally. Upstream guards
    every other call site with "cu is not None"; only this one is missed.
    Make the helper tolerate None (return None) so the launch takes the
    non-varlen path. The patch is gated on the installed source hash and is
    loud about skipping; remove it when upstream fixes the call site.
    """
    from fla_npu.ops.ascendc import _stable

    orig = getattr(_stable, "_canonical_chunk_indices", None)
    if orig is None:
        raise RuntimeError(
            "fla_npu.ops.ascendc._stable no longer exposes _canonical_chunk_indices; "
            "the none-safe compat patch (see veomni/ops/kernels/kda/kimi_k3/ascendc.py) "
            "must be re-verified against the installed fla_npu."
        )
    if getattr(orig, "_k3_none_safe", False):
        logger.info_once(
            "chunk_kda_ascendc: fla_npu _canonical_chunk_indices already carries the "
            "none-safe patch; skipping re-application."
        )
        return

    source = inspect.getsource(orig)
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    if source_hash != _EXPECTED_CANONICAL_CHUNK_INDICES_SHA256:
        raise RuntimeError(
            "fla_npu.ops.ascendc._stable._canonical_chunk_indices source hash "
            f"{source_hash} is not in the verified set "
            f"({_EXPECTED_CANONICAL_CHUNK_INDICES_SHA256}). The none-safe compat patch "
            "cannot be applied; please re-verify it against the installed fla_npu."
        )

    def _canonical_chunk_indices(cu_seqlens, chunk_size, *args, **kwargs):
        if cu_seqlens is None:
            return None
        return orig(cu_seqlens, chunk_size, *args, **kwargs)

    _canonical_chunk_indices._k3_none_safe = True
    _stable._canonical_chunk_indices = _canonical_chunk_indices
    logger.warning_once(
        "chunk_kda_ascendc: applied the none-safe compat patch to fla_npu's private "
        "_canonical_chunk_indices (upstream chunk_kda_bwd calls it with None on the "
        "padded_tail path). Remove the patch when upstream fixes the call site."
    )


def _ensure_flanpu_environment() -> None:
    """Verify the fla_npu build and apply the gated compat patch (once)."""
    global _flanpu_environment_verified
    if _flanpu_environment_verified:
        return
    try:
        try:
            version = importlib.metadata.version("flash-linear-attention-npu-a2")
        except importlib.metadata.PackageNotFoundError:
            version = importlib.metadata.version("fla_npu")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Neither fla_npu nor flash-linear-attention-npu-a2 is installed as a distribution. The AscendC chunk_kda wrapper "
            "cannot verify the kernel build it was characterized against."
        ) from exc
    if not version.startswith(_SUPPORTED_FLANPU_VERSION_PREFIXES) and version != "26.10.0+unknown.deva7c608f":
        raise RuntimeError(
            f"The AscendC chunk_kda wrapper is characterized against fla_npu "
            f"{'/'.join(_SUPPORTED_FLANPU_VERSION_PREFIXES)} or the A2 build at a7c608f (guard thresholds "
            f"KDA_MIN_FUSED_SEGMENT={_KDA_MIN_FUSED_SEGMENT}, "
            f"KDA_MAX_FUSED_CHUNKS={_KDA_MAX_FUSED_CHUNKS}); got {version}. "
            "Re-verify the fused kernels (see the module docstring of "
            "veomni/ops/kernels/kda/kimi_k3/ascendc.py) before using them."
        )
    _apply_flanpu_none_safe_compat()
    _flanpu_environment_verified = True


def fused_beta_sigmoid_fwd(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Forward of the fused beta sigmoid: ``scale * sigmoid(x)`` in fp32."""
    return (torch.sigmoid(x.float()) * scale).to(x.dtype)


def fused_beta_sigmoid_bwd(x: torch.Tensor, dy: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Backward of the fused beta sigmoid: ``scale * s * (1 - s) * dy``."""
    x = x.float()
    s = torch.sigmoid(x)
    return (dy.float() * scale * s * (1.0 - s)).to(x.dtype)


def fused_beta_sigmoid(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Compute ``scale * sigmoid(x)``.

    Used to map raw beta logits into ``[0, scale]`` before launching the chunk
    kernel when ``use_beta_sigmoid_in_kernel=True``.
    """
    return fused_beta_sigmoid_fwd(x, scale)


def _host_int_tuple(value):
    """Convert tensor metadata to one flat Host tuple with at most one D2H."""

    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "reshape"):
        value = value.reshape(-1)
    if hasattr(value, "tolist"):
        value = value.tolist()
    return tuple(int(item) for item in value)


def _bnsd_to_bsnd(tensor):
    """Restore the sequence-major layout consumed by the Triton backward."""

    if tensor is None:
        return None
    if tensor.dim() != 4:
        raise RuntimeError(
            f"AscendC KDA saved tensors must be rank-4 BNSD tensors, but received shape {tuple(tensor.shape)}."
        )
    return tensor.permute(0, 2, 1, 3).contiguous()


def _bsnd_to_bnsd(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 4:
        raise RuntimeError(f"Expected one rank-4 BSND tensor, got shape {tuple(tensor.shape)}.")
    return tensor.permute(0, 2, 1, 3).contiguous()


def _bsh_to_bhs(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 3:
        raise RuntimeError(f"Expected one rank-3 BSH tensor, got shape {tuple(tensor.shape)}.")
    return tensor.permute(0, 2, 1).contiguous()


def _bhs_to_bsh(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 3:
        raise RuntimeError(f"Expected one rank-3 BHS tensor, got shape {tuple(tensor.shape)}.")
    return tensor.permute(0, 2, 1).contiguous()


def _bsnd_to_ntd(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 4 or tensor.shape[0] != 1:
        raise RuntimeError(
            f"Varlen KDA tensors must use packed BSND with B=1, but received shape {tuple(tensor.shape)}."
        )
    return tensor.squeeze(0).permute(1, 0, 2).contiguous()


def _bsh_to_nt(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 3 or tensor.shape[0] != 1:
        raise RuntimeError(
            f"Varlen KDA tensors must use packed BSH with B=1, but received shape {tuple(tensor.shape)}."
        )
    return tensor.squeeze(0).transpose(0, 1).contiguous()


def _ntd_to_bsnd(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 3:
        raise RuntimeError(f"Expected one rank-3 NTD tensor, got shape {tuple(tensor.shape)}.")
    return tensor.permute(1, 0, 2).unsqueeze(0).contiguous()


def _nt_to_bsh(tensor):
    if tensor is None:
        return None
    if tensor.dim() != 2:
        raise RuntimeError(f"Expected one rank-2 NT tensor, got shape {tuple(tensor.shape)}.")
    return tensor.transpose(0, 1).unsqueeze(0).contiguous()


def _varlen_saved_tensor(tensor):
    if tensor is None:
        return None
    if tensor.shape[0] != 1:
        raise RuntimeError(
            "Varlen AscendC intermediates must have a leading singleton batch dimension, "
            f"but received shape {tuple(tensor.shape)}."
        )
    return tensor.squeeze(0)


def _host_chunk_count(cu_seqlens, chunk_size):
    return sum((end - start + chunk_size - 1) // chunk_size for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]))


def _all_finite(*tensors):
    """Host-side finiteness check; the bool conversion is the only device sync."""
    for tensor in tensors:
        if tensor is not None and not bool(torch.isfinite(tensor).all()):
            return False
    return True


def _group_ranges_by_chunk_budget(ranges, chunk_size, budget):
    """Greedily group consecutive ranges so each group stays within the chunk budget.

    A single range whose own chunk count exceeds the budget is kept as its own
    group: ranges cannot be split without changing the recurrence semantics.
    """
    groups = []
    current = []
    chunks = 0
    for a, b in ranges:
        range_chunks = (b - a + chunk_size - 1) // chunk_size
        if current and chunks + range_chunks > budget:
            groups.append(current)
            current, chunks = [], 0
        current.append((a, b))
        chunks += range_chunks
    if current:
        groups.append(current)
    return groups


def _can_use_fused_kda_bwd(
    q,
    k,
    v,
    g_input,
    beta,
    gk,
    Aqk,
    Akk,
    w,
    qg,
    kg,
    v_new,
    h,
    *,
    forward_used_ascendc,
    disable_recompute,
    return_intermediate_states,
    chunk_size,
    initial_state,
    output_final_state,
    state_v_first,
    use_gate_in_kernel,
    A_log,
    dt_bias,
    cu_seqlens_host,
    safe_gate,
    lower_bound,
):
    if (
        ascendc_chunk_kda_bwd is None
        or not forward_used_ascendc
        or return_intermediate_states
        or chunk_size != 64
        or initial_state is not None
        or output_final_state
        or state_v_first
    ):
        return False

    if q.dim() != 4 or k.shape != q.shape or v.dim() != 4 or beta.dim() != 3:
        return False
    batch, tokens, heads, key_dim = q.shape
    if v.shape[:2] != (batch, tokens) or beta.shape != (batch, tokens, v.shape[2]):
        return False
    value_heads, value_dim = v.shape[2:]
    if key_dim != 128 or value_dim not in (128, 256) or heads != value_heads:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if beta.dtype not in (torch.bfloat16, torch.float32):
        return False

    expected_key = (batch, value_heads, tokens, key_dim)
    expected_value = (batch, value_heads, tokens, value_dim)
    expected_chunk = (batch, value_heads, tokens, chunk_size)

    intermediates = (
        (gk, expected_key, torch.float32),
        (Aqk, expected_chunk, q.dtype),
        (Akk, expected_chunk, q.dtype),
        (w, expected_key, q.dtype),
        (qg, expected_key, q.dtype),
        (kg, expected_key, q.dtype),
        (v_new, expected_value, q.dtype),
    )

    if any(
        tensor is None or tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_contiguous()
        for tensor, shape, dtype in intermediates
    ):
        return False

    if cu_seqlens_host is None:
        chunk_count = (tokens + chunk_size - 1) // chunk_size
        expected_h = (batch, chunk_count, value_heads, key_dim, value_dim)
    else:
        if batch != 1 or len(cu_seqlens_host) < 2:
            return False
        if (
            cu_seqlens_host[0] != 0
            or cu_seqlens_host[-1] != tokens
            or any(start > end for start, end in zip(cu_seqlens_host, cu_seqlens_host[1:]))
        ):
            return False
        chunk_count = _host_chunk_count(cu_seqlens_host, chunk_size)
        expected_h = (1, chunk_count, value_heads, key_dim, value_dim)
    if h is None or tuple(h.shape) != expected_h or h.dtype != q.dtype or not h.is_contiguous():
        return False

    if not use_gate_in_kernel:
        return True
    if g_input.shape != q.shape or g_input.dtype not in (torch.bfloat16, torch.float32):
        return False
    if A_log is None or A_log.dtype != torch.float32 or tuple(A_log.shape) != (heads,):
        return False
    if dt_bias is not None and (dt_bias.dtype != torch.float32 or dt_bias.numel() != heads * key_dim):
        return False
    effective_lower_bound = -5.0 if lower_bound is None else lower_bound
    if safe_gate and not -5.0 <= effective_lower_bound < 0.0:
        return False
    if cu_seqlens_host is not None and chunk_count > 1024:
        return False
    return True


class ChunkKDAFunction(torch.autograd.Function):
    """Autograd wrapper around the AscendC chunked-KDA forward/backward kernels."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        chunk_size: int = 64,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        transpose_state_layout: bool = False,
    ):
        # Apply l2norm
        """Run the AscendC chunked-KDA forward, saving tensors for the backward."""
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        chunk_indices = None
        g_input = g
        use_fused_kda_bwd = False
        forward_used_ascendc = False
        cu_seqlens_host = None

        # state_v_first only carries semantics when a state crosses the call
        # boundary (initial_state consumed, a final state produced, or
        # intermediate states returned to the caller -- h is caller-visible);
        # for stateless calls without them normalize it away so the fused
        # backward (which only runs stateless) keeps the canonical (K, V)
        # intermediate layout -- bit-identical to state_v_first=False.
        state_v_first = state_v_first and (
            initial_state is not None or output_final_state or return_intermediate_states
        )

        use_triton = chunk_size != 64

        if use_triton:
            if cu_seqlens is not None:
                chunk_indices = prepare_chunk_indices(
                    cu_seqlens,
                    chunk_size,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
            (o, final_state, g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h, initial_state) = chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=chunk_size,
                disable_recompute=disable_recompute,
                return_intermediate_states=return_intermediate_states,
                state_v_first=state_v_first,
            )
        else:
            # The AscendC Python entry consumes Host metadata. Prefer the CPU
            # copy already prepared by the model to avoid another D2H.
            cu_seqlens_host = _host_int_tuple(cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens)
            forward_used_ascendc = True

            (
                o,
                final_state,
                g_cumsum,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
            ) = ascendc_chunk_kda_fwd(
                q,
                k,
                v,
                g_input,
                beta,
                float(scale),
                int(chunk_size),
                layout="BSND",
                initial_state=initial_state,
                output_final_state=bool(output_final_state),
                cu_seqlens=cu_seqlens_host,
                chunk_indices=None,
                safe_gate=bool(safe_gate),
                lower_bound=lower_bound,
                use_gate_in_kernel=bool(use_gate_in_kernel),
                A_log=A_log if use_gate_in_kernel else None,
                dt_bias=(dt_bias.reshape(-1) if dt_bias is not None else None) if use_gate_in_kernel else None,
                disable_recompute=bool(disable_recompute),
                return_intermediate_states=bool(return_intermediate_states),
                state_v_first=bool(state_v_first),
            )

            use_fused_kda_bwd = _can_use_fused_kda_bwd(
                q,
                k,
                v,
                g_input,
                beta,
                g_cumsum,
                Aqk,
                Akk,
                w,
                qg,
                kg,
                v_new,
                h,
                forward_used_ascendc=forward_used_ascendc,
                disable_recompute=disable_recompute,
                return_intermediate_states=return_intermediate_states,
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens_host=cu_seqlens_host,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
            )

            if use_fused_kda_bwd:
                # The fused backward consumes the AscendC head-major outputs
                # directly and does not use the forward-only u intermediate.
                u = None
            elif not return_intermediate_states:
                # Triton backward consumes BSND intermediates.
                g_cumsum = _bnsd_to_bsnd(g_cumsum)
                Aqk = _bnsd_to_bsnd(Aqk)
                Akk = _bnsd_to_bsnd(Akk)
                w = _bnsd_to_bsnd(w)
                u = _bnsd_to_bsnd(u)
                qg = _bnsd_to_bsnd(qg)
                kg = _bnsd_to_bsnd(kg)
                v_new = _bnsd_to_bsnd(v_new)

        if (
            not use_fused_kda_bwd
            and not return_intermediate_states
            and cu_seqlens is not None
            and chunk_indices is None
        ):
            chunk_indices = prepare_chunk_indices(
                cu_seqlens,
                chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        if return_intermediate_states:
            assert torch.is_inference_mode_enabled(), "return_intermediate_states is only allowed in inference mode"
            assert disable_recompute is False, "return_intermediate_states must be used with disable_recompute=False"
            return o.type_as(q), final_state, h

        saved_cu_seqlens = None if use_fused_kda_bwd else cu_seqlens
        saved_chunk_indices = None if use_fused_kda_bwd else chunk_indices
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            saved_cu_seqlens,
            saved_chunk_indices,
        )
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.disable_recompute = disable_recompute
        ctx.state_v_first = state_v_first
        ctx.use_fused_kda_bwd = use_fused_kda_bwd
        ctx.cu_seqlens_host = cu_seqlens_host if use_fused_kda_bwd else None
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        """Run the AscendC chunked-KDA backward to produce the input gradients."""
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            chunk_indices,
        ) = ctx.saved_tensors

        if ctx.use_fused_kda_bwd:
            if dht is not None:
                raise RuntimeError("Fused AscendC KDA backward does not support final-state gradients.")

            is_varlen = ctx.cu_seqlens_host is not None
            if is_varlen:
                q_head = _bsnd_to_ntd(q)
                k_head = _bsnd_to_ntd(k)
                v_head = _bsnd_to_ntd(v)
                beta_head = _bsh_to_nt(beta)
                do_head = _bsnd_to_ntd(do)
                raw_g_head = _bsnd_to_ntd(g_input) if ctx.use_gate_in_kernel else None
                gk_head = _varlen_saved_tensor(g_cumsum)
                Aqk_head = _varlen_saved_tensor(Aqk)
                Akk_head = _varlen_saved_tensor(Akk)
                w_head = _varlen_saved_tensor(w)
                qg_head = _varlen_saved_tensor(qg)
                kg_head = _varlen_saved_tensor(kg)
                v_new_head = _varlen_saved_tensor(v_new)
                h_head = _varlen_saved_tensor(h)
            else:
                q_head = _bsnd_to_bnsd(q)
                k_head = _bsnd_to_bnsd(k)
                v_head = _bsnd_to_bnsd(v)
                beta_head = _bsh_to_bhs(beta)
                do_head = _bsnd_to_bnsd(do)
                raw_g_head = _bsnd_to_bnsd(g_input) if ctx.use_gate_in_kernel else None
                gk_head, Aqk_head, Akk_head = g_cumsum, Aqk, Akk
                w_head, qg_head, kg_head = w, qg, kg
                v_new_head, h_head = v_new, h

            gate_A_log = A_log if ctx.use_gate_in_kernel else None
            gate_dt_bias = None
            if ctx.use_gate_in_kernel and dt_bias is not None:
                gate_dt_bias = dt_bias.reshape(q.shape[2], q.shape[3]).contiguous()

            dq_head, dk_head, dv_head, db_head, dg_head, dh0, dA, dbias = ascendc_chunk_kda_bwd(
                q_head,
                k_head,
                v_head,
                beta_head,
                gk_head,
                Aqk_head,
                Akk_head,
                w_head,
                qg_head,
                kg_head,
                v_new_head,
                h_head,
                do_head,
                float(ctx.scale),
                raw_g=raw_g_head,
                A_log=gate_A_log,
                dt_bias=gate_dt_bias,
                initial_state=None,
                dht=None,
                cu_seqlens=ctx.cu_seqlens_host,
                chunk_indices=None,
                chunk_size=ctx.chunk_size,
                safe_gate=ctx.safe_gate,
                lower_bound=ctx.lower_bound,
                use_gate_in_kernel=ctx.use_gate_in_kernel,
                disable_recompute=True,
                use_exp2=True,
                state_v_first=False,
            )

            if is_varlen:
                dq, dk, dv = map(_ntd_to_bsnd, (dq_head, dk_head, dv_head))
                db, dg = _nt_to_bsh(db_head), _ntd_to_bsnd(dg_head)
            else:
                dq, dk, dv = map(_bnsd_to_bsnd, (dq_head, dk_head, dv_head))
                db, dg = _bhs_to_bsh(db_head), _bnsd_to_bsnd(dg_head)
            if dbias is not None:
                dbias = dbias.reshape(dt_bias.shape)
        else:
            dq, dk, dv, db, dg, dh0, dA, dbias = triton_chunk_kda_bwd(
                q=q,
                k=k,
                v=v,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do,
                dht=dht,
                g=g_cumsum,
                g_org=g_input if ctx.use_gate_in_kernel else None,
                state_v_first=ctx.state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=ctx.chunk_size,
                safe_gate=ctx.safe_gate,
                lower_bound=ctx.lower_bound,
                use_gate_in_kernel=ctx.use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                disable_recompute=ctx.disable_recompute,
                w=w,
                u=u,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
            )
        if dbias is not None and dt_bias is not None and dbias.shape != dt_bias.shape:
            dbias = dbias.reshape(dt_bias.shape)

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(beta_raw, db, scale=2.0 if ctx.allow_neg_eigval else 1.0)

        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(g_input),
            db.to(beta_raw),
            dA,
            dbias,
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _kda_eager_reference(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    use_beta_sigmoid_in_kernel,
    allow_neg_eigval,
    cu_seqlens,
    cu_seqlens_cpu,
    safe_gate,
    lower_bound,
    disable_recompute,
    return_intermediate_states,
    state_v_first,
    chunk_size,
    A_log,
    dt_bias,
):
    """Run the eager reference with the caller's full semantics (stateful included)."""
    return chunk_kda_naive(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        return_intermediate_states=return_intermediate_states,
        transpose_state_layout=state_v_first,
        chunk_size=chunk_size,
        A_log=A_log,
        dt_bias=dt_bias,
    )


def _chunk_kda_dispatch_segments(
    q,
    k,
    v,
    g,
    beta,
    cu_host,
    A_log,
    dt_bias,
    scale,
    cu_dtype,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    use_beta_sigmoid_in_kernel,
    allow_neg_eigval,
    state_v_first,
    safe_gate,
    lower_bound,
    chunk_size,
    disable_recompute,
):
    """Stateless split dispatch routing around two fused-AscendC failure modes.

    1. Segments shorter than ``_KDA_MIN_FUSED_SEGMENT`` tokens corrupt the
       outputs of the *following* segments: they run the eager reference on
       their own rows.
    2. Calls whose total chunk count exceeds ``_KDA_MAX_FUSED_CHUNKS`` corrupt
       the first heads' outputs (see the constant's comment): consecutive long
       segments are grouped so every fused call stays within the budget. A
       single segment larger than the budget cannot be split without changing
       the recurrence semantics, so it runs the eager reference on its own
       rows -- the fused kernel corrupts the first heads' outputs in exactly
       that envelope, and the finite-output check is a debug tool, not a
       production guard.

    Segment groups are independent in stateless varlen mode, so per-group calls
    are output-identical to a single call (verified bit-identical below the
    corruption threshold). When ``VEOMNI_KDA_DEBUG_FINITE_CHECK`` is set, every
    fused call's output is checked for NaN/inf and falls back to the eager
    reference on corruption unless the inputs themselves are already non-finite
    (upstream divergence is not masked here). This bounds the eager
    reference's autograd memory to the routed rows.
    """
    lens = [b - a for a, b in zip(cu_host[:-1], cu_host[1:])]
    long_ranges = [(a, b) for (a, b), n in zip(zip(cu_host[:-1], cu_host[1:]), lens) if n >= _KDA_MIN_FUSED_SEGMENT]
    short_ranges = [
        (a, b) for (a, b), n in zip(zip(cu_host[:-1], cu_host[1:]), lens) if 0 < n < _KDA_MIN_FUSED_SEGMENT
    ]

    def _ranges_to_cu(ranges):
        # Re-based cumulative boundaries over the selected segments: row
        # selection compresses positions, so absolute boundaries no longer hold.
        cu = [0]
        for a, b in ranges:
            cu.append(cu[-1] + (b - a))
        return torch.tensor(cu, dtype=cu_dtype)

    def _rows(ranges):
        return torch.cat([torch.arange(a, b, device=q.device) for a, b in ranges]) if ranges else None

    def _eager_sub(ranges):
        idx = _rows(ranges)
        # Sub cu-seqlens stay on host: the AscendC entry and the eager
        # reference both consume host metadata.
        return chunk_kda_naive(
            q[:, idx],
            k[:, idx],
            v[:, idx],
            g[:, idx],
            beta[:, idx],
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            cu_seqlens=_ranges_to_cu(ranges),
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            transpose_state_layout=state_v_first,
            chunk_size=chunk_size,
            A_log=A_log,
            dt_bias=dt_bias,
        )[0]

    if not long_ranges:
        # Every segment is short: one eager call over the whole batch.
        return chunk_kda_naive(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            cu_seqlens=torch.tensor(list(cu_host), dtype=cu_dtype),
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            transpose_state_layout=state_v_first,
            chunk_size=chunk_size,
            A_log=A_log,
            dt_bias=dt_bias,
        )

    inputs_finite = None

    def _inputs_finite_lazy():
        nonlocal inputs_finite
        if inputs_finite is None:
            inputs_finite = _all_finite(q, k, v, g, beta)
        return inputs_finite

    finite_check = _finite_check_enabled()

    o = torch.zeros(q.shape[0], q.shape[1], v.shape[2], v.shape[3], dtype=q.dtype, device=q.device)
    for group in _group_ranges_by_chunk_budget(long_ranges, chunk_size, _KDA_MAX_FUSED_CHUNKS):
        idx = _rows(group)
        if sum((b - a + chunk_size - 1) // chunk_size for a, b in group) > _KDA_MAX_FUSED_CHUNKS:
            # A single segment whose own chunk count exceeds the budget: the
            # grouping cannot split it without changing the recurrence
            # semantics, and a fused call there sits inside the characterized
            # corruption envelope (the first heads' outputs) -- run the eager
            # reference on those rows (round-3 review).
            o = o.index_copy(1, idx, _eager_sub(group))
            continue
        o_group = ChunkKDAFunction.apply(
            q[:, idx],
            k[:, idx],
            v[:, idx],
            g[:, idx],
            beta[:, idx],
            A_log,
            dt_bias,
            scale,
            None,
            False,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            state_v_first,
            _ranges_to_cu(group),
            None,
            safe_gate,
            lower_bound,
            chunk_size,
            disable_recompute,
            False,
        )[0]
        if finite_check and not _all_finite(o_group) and _inputs_finite_lazy():
            global _KDA_CORRUPT_WARNED
            if not _KDA_CORRUPT_WARNED:
                _KDA_CORRUPT_WARNED = True
                warnings.warn(
                    "chunk_kda_ascendc: a budget-sized fused call still returned non-finite outputs "
                    "from finite inputs (unexpected: please report the call shape); falling back to "
                    "the eager reference for that call.",
                    stacklevel=2,
                )
            o_group = _eager_sub(group)
        o = o.index_copy(1, idx, o_group)
    if short_ranges:
        o = o.index_copy(1, _rows(short_ranges), _eager_sub(short_ranges))
    return o, None


@torch.compiler.disable
def chunk_kda_ascendc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    **kwargs,
):
    """Chunked-KDA entry point binding the fused beta-sigmoid gating to AscendC."""
    _ensure_flanpu_environment()

    if "transpose_state_layout" in kwargs:
        if state_v_first:
            raise ValueError("Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.")
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop("transpose_state_layout")

    # state_v_first passes straight through: the aclnn chunk_kda kernel
    # natively supports both state layouts (the initial / final state and
    # the intermediate h adapt to the requested order -- see
    # npu_chunk_kda_fwd in fla_npu). Stateless calls without intermediate
    # states normalize the flag away inside ChunkKDAFunction (no state
    # crosses the boundary, so the layout carries no semantics), keeping
    # the fused AscendC backward eligible; stateful state_v_first=True and
    # stateless calls returning intermediate states keep the flag and run
    # the triton backward (see _can_use_fused_kda_bwd).

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e. {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, "initial_state must be in float32."

    A_log, dt_bias = None, None
    if use_gate_in_kernel:
        assert "A_log" in kwargs, "A_log must be provided when use_gate_in_kernel=True."
        A_log, dt_bias = kwargs["A_log"], kwargs.get("dt_bias")
        if A_log.dtype != torch.float32:
            A_log = A_log.float()
        if dt_bias is not None and dt_bias.dtype != torch.float32:
            dt_bias = dt_bias.float()

    chunk_size = kwargs.pop("chunk_size", 64)
    if chunk_size not in (32, 64):
        raise ValueError(f"`chunk_size` must be either 32 or 64 for KDA, got {chunk_size}.")

    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")

    # Validate head dimensions for GVA
    B, T, H, K, HV = *q.shape, v.shape[2]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert K <= 256, f"Currently we only support key headdim <=256 for KDA, got {K}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), but got HV % H = {HV % H}"
    )
    assert g.shape == (B, T, HV, K), f"g must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(g.shape)}"
    assert beta.shape == (B, T, HV), f"beta must have shape [B, T, HV]={[B, T, HV]}, got {list(beta.shape)}"

    # Third verified fused-AscendC failure mode (see _KDA_MAX_FUSED_HEADS):
    # stateless calls whose qk head count exceeds the bound are split into
    # head groups within it, each re-entering this wrapper so the varlen
    # guards below (short-segment dispatch, chunk budget) and the debug
    # finite-output check apply per group. The chunked KDA recurrence is
    # independent per qk head (contiguous qk-head slices keep the GVA v-head
    # blocks aligned), so the split is output-identical to a single fused
    # call below the bound. Stateful calls (initial_state consumed, final or
    # intermediate states produced) are not split and keep the direct path
    # below, exactly like the varlen guard, which also only reroutes
    # stateless calls.
    _stateless_call = initial_state is None and not output_final_state and not return_intermediate_states
    if _guarded_routing_enabled() and _stateless_call and H > _KDA_MAX_FUSED_HEADS:
        global _KDA_HEAD_SPLIT_WARNED
        if not _KDA_HEAD_SPLIT_WARNED:
            _KDA_HEAD_SPLIT_WARNED = True
            warnings.warn(
                f"chunk_kda_ascendc: stateless call with {H} qk heads exceeds "
                f"{_KDA_MAX_FUSED_HEADS}; splitting into head groups of at most "
                f"{_KDA_MAX_FUSED_HEADS} heads because the fused AscendC kernel "
                f"corrupts the first heads' outputs above the head bound.",
                stacklevel=2,
            )
        _gva = HV // H
        _head_groups = []
        for _a in range(0, H, _KDA_MAX_FUSED_HEADS):
            _b = min(_a + _KDA_MAX_FUSED_HEADS, H)
            _sub_kwargs = dict(kwargs)
            _sub_kwargs["A_log"] = None if A_log is None else A_log[_a:_b]
            _sub_kwargs["dt_bias"] = None if dt_bias is None else dt_bias[_a * K : _b * K]
            _sub_kwargs["chunk_size"] = chunk_size
            _o, _ = chunk_kda_ascendc(
                q[:, :, _a:_b],
                k[:, :, _a:_b],
                v[:, :, _gva * _a : _gva * _b],
                g[:, :, _gva * _a : _gva * _b],
                beta[:, :, _gva * _a : _gva * _b],
                scale=scale,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_gate_in_kernel=use_gate_in_kernel,
                use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                allow_neg_eigval=allow_neg_eigval,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                disable_recompute=disable_recompute,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                **_sub_kwargs,
            )
            _head_groups.append(_o)
        return torch.cat(_head_groups, dim=2), None

    # Two further verified fused-AscendC failure modes are routed around per segment
    # group (see _chunk_kda_dispatch_segments): (a) segments shorter than
    # _KDA_MIN_FUSED_SEGMENT tokens corrupt the outputs of the *following*
    # segments, and (b) calls whose total chunk count exceeds
    # _KDA_MAX_FUSED_CHUNKS corrupt the first heads' outputs. Both are
    # data-independent kernel bugs (the eager reference on the same inputs is
    # correct). SP-alignment tail padding legitimately surfaces as a 1-3 token
    # trailing segment, so the short-segment dispatch routinely absorbs it.
    # The routing is enabled by default and can be disabled with
    # VEOMNI_KDA_ASCENDC_GUARDED=0 (raw fused calls; see the module docstring).
    if cu_seqlens is not None and _guarded_routing_enabled():
        # Prefer the CPU copy already hoisted by the model (one D2H per
        # forward) over a per-call device sync.
        _cu_host = _host_int_tuple(cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens)
        if _cu_host is not None and len(_cu_host) >= 2:
            _lens = [b - a for a, b in zip(_cu_host[:-1], _cu_host[1:])]
            # The chunk budget is characterized for the AscendC path
            # (chunk_size=64); other chunk sizes keep the finite-output check
            # below as their only guard.
            _over_budget = chunk_size == 64 and _host_chunk_count(_cu_host, chunk_size) > _KDA_MAX_FUSED_CHUNKS
            if min(_lens) < _KDA_MIN_FUSED_SEGMENT or _over_budget:
                global _KDA_SHORT_SEG_WARNED, _KDA_CHUNK_BUDGET_WARNED
                if min(_lens) < _KDA_MIN_FUSED_SEGMENT and not _KDA_SHORT_SEG_WARNED:
                    _KDA_SHORT_SEG_WARNED = True
                    warnings.warn(
                        f"chunk_kda_ascendc: varlen contains segment(s) shorter than "
                        f"{_KDA_MIN_FUSED_SEGMENT} tokens (min={min(_lens)}, cu_seqlens={_cu_host}); "
                        f"dispatching those segments through the eager reference because the "
                        f"fused AscendC kernel returns NaN on short segments.",
                        stacklevel=2,
                    )
                if _over_budget and not _KDA_CHUNK_BUDGET_WARNED:
                    _KDA_CHUNK_BUDGET_WARNED = True
                    warnings.warn(
                        f"chunk_kda_ascendc: varlen call needs {_host_chunk_count(_cu_host, chunk_size)} "
                        f"chunks > {_KDA_MAX_FUSED_CHUNKS}; splitting into budget-sized fused calls "
                        f"because the fused AscendC kernel corrupts the first heads' outputs above "
                        f"the chunk budget.",
                        stacklevel=2,
                    )
                _stateless = initial_state is None and not output_final_state and not return_intermediate_states
                if _stateless:
                    return _chunk_kda_dispatch_segments(
                        q,
                        k,
                        v,
                        g,
                        beta,
                        cu_host=_cu_host,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        scale=scale if scale is not None else K**-0.5,
                        cu_dtype=cu_seqlens.dtype,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        use_gate_in_kernel=use_gate_in_kernel,
                        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                        allow_neg_eigval=allow_neg_eigval,
                        state_v_first=state_v_first,
                        safe_gate=safe_gate,
                        lower_bound=lower_bound,
                        chunk_size=chunk_size,
                        disable_recompute=disable_recompute,
                    )
                return _kda_eager_reference(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale,
                    initial_state,
                    output_final_state,
                    use_qk_l2norm_in_kernel,
                    use_gate_in_kernel,
                    use_beta_sigmoid_in_kernel,
                    allow_neg_eigval,
                    cu_seqlens,
                    cu_seqlens_cpu,
                    safe_gate,
                    lower_bound,
                    disable_recompute,
                    return_intermediate_states,
                    state_v_first,
                    chunk_size,
                    A_log,
                    dt_bias,
                )

    if scale is None:
        scale = K**-0.5
    result = ChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        return_intermediate_states,
    )
    # Debug-only safety net for fused-kernel corruption outside the
    # characterized envelopes (dense batches, other chunk sizes, unmapped
    # shapes): rerun the call through the eager reference when finite inputs
    # produced non-finite outputs. Non-finite inputs pass through unchanged:
    # upstream divergence is the trainer's signal, not this guard's. Each
    # check costs a device->host sync, so it runs only under
    # VEOMNI_KDA_DEBUG_FINITE_CHECK.
    if _finite_check_enabled() and not _all_finite(result[0]) and _all_finite(q, k, v, g, beta):
        global _KDA_CORRUPT_WARNED
        if not _KDA_CORRUPT_WARNED:
            _KDA_CORRUPT_WARNED = True
            warnings.warn(
                "chunk_kda_ascendc: fused kernel returned non-finite outputs from finite inputs; "
                "falling back to the eager reference for this call.",
                stacklevel=2,
            )
        return _kda_eager_reference(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            cu_seqlens,
            cu_seqlens_cpu,
            safe_gate,
            lower_bound,
            disable_recompute,
            return_intermediate_states,
            state_v_first,
            chunk_size,
            A_log,
            dt_bias,
        )
    return result
