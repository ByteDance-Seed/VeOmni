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

"""standard cross-entropy chunked impl."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .....registry import SavedState
from . import eager as _eager
from .eager import _grad_and_value, _Meta, _needs_input_grad
from .npu import can_use_fused_ce, fused_linear_ce


# Channel-loss capture is opt-in and scoped by the trainer. Keeping this state
# in the op preserves standalone use without importing the trainer package.
_CAPTURE: ContextVar[dict[str, Any] | None] = ContextVar("chunk_loss_capture", default=None)


def _append_per_token_loss(per_token_loss: Tensor, chunk_labels: Tensor, token_chunks: list[Tensor]) -> None:
    """Append detached per-token CE for one chunk to the active channel-loss observer."""
    with torch.no_grad():
        token_chunks.append(per_token_loss.detach().reshape_as(chunk_labels))


def _record_per_token_losses(per_token_loss: Tensor, chunk_labels: Tensor, token_chunks: list[Tensor] | None) -> None:
    """Record detached per-token CE for the active channel-loss observer, isolating errors."""
    capture = _CAPTURE.get()
    if capture is None or capture.get("error") is not None or token_chunks is None:
        return
    try:
        _append_per_token_loss(per_token_loss, chunk_labels, token_chunks)
    except Exception as error:
        capture["error"] = f"{type(error).__name__}: {error}"
        token_chunks.clear()


def _ce_loss_func(
    hidden_states: Tensor,
    weight: Tensor,
    labels: Tensor,
    num_items_in_batch: int | Tensor,
    ignore_index: int,
    logits_bias: Tensor | None = None,
    logits_bias_weight: Tensor | None = None,
    observe: Callable[[Tensor, Tensor], None] | None = None,
) -> Tensor:
    """Per-chunk projection and CE, optionally recording detached token losses."""
    labels_flat = labels.reshape(-1)
    hidden_flat = hidden_states.reshape(-1, hidden_states.size(-1))
    if (
        logits_bias is None
        and logits_bias_weight is None
        and observe is None
        and can_use_fused_ce(hidden_flat, weight, labels_flat)
    ):
        return fused_linear_ce(hidden_flat, weight, labels_flat, num_items_in_batch, ignore_index)
    logits = F.linear(hidden_flat, weight).float()
    if logits_bias is not None:
        bias_flat = logits_bias.reshape(-1, logits_bias.size(-1))
        if logits_bias_weight is not None:
            logits = logits + F.linear(bias_flat, logits_bias_weight).float()
        else:
            logits = logits + bias_flat.float()
    loss = _eager.cross_entropy_from_logits(
        logits, labels_flat, ignore_index=ignore_index, num_items_in_batch=num_items_in_batch
    )
    if observe is not None:
        observe(logits, labels)
    return loss


def _compute_inv_denom(denom: int | Tensor, device: torch.device) -> float | Tensor:
    if isinstance(denom, Tensor):
        d = denom.to(dtype=torch.float32, device=device)
        safe_d = torch.where(d == 0, torch.ones_like(d), d)
        return torch.where(d == 0, torch.ones_like(d), 1.0 / safe_d)
    return 1.0 if denom == 0 else 1.0 / denom


def _analytical_ce_flat(
    hidden_flat: Tensor,
    weight: Tensor,
    labels_flat: Tensor,
    inv_denom: float | Tensor,
    ignore_index: int,
    bias_flat: Tensor | None,
    logits_bias_weight: Tensor | None,
    *,
    logits_buf: Tensor,
    fp32_buf: Tensor,
    dlogits_buf: Tensor,
    grad_hidden_flat: Tensor | None,
    grad_weight: Tensor | None,
    grad_bias_flat: Tensor | None,
    grad_bias_weight: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Compute chunk CE loss and per-token loss in-place using reusable scratch buffers."""
    n = hidden_flat.size(0)
    logits_f = fp32_buf[:n]
    torch.mm(hidden_flat, weight.t(), out=logits_buf[:n])
    if hidden_flat.dtype != torch.float32:
        logits_f.copy_(logits_buf[:n])

    if bias_flat is not None:
        if logits_bias_weight is not None:
            bias_proj = F.linear(bias_flat, logits_bias_weight)
            logits_f.add_(bias_proj if bias_proj.dtype == torch.float32 else bias_proj.float())
            del bias_proj
        else:
            logits_f.add_(bias_flat if bias_flat.dtype == torch.float32 else bias_flat.float())

    valid_mask = labels_flat != ignore_index
    safe_labels = labels_flat.masked_fill(~valid_mask, 0)
    target_idx = safe_labels.unsqueeze(-1)
    target_logit = logits_f.gather(dim=-1, index=target_idx)

    row_max = logits_f.max(dim=-1, keepdim=True).values
    logits_f.sub_(row_max).exp_()
    sum_exp = logits_f.sum(dim=-1, keepdim=True)
    lse = row_max + sum_exp.log()
    per_token_loss = (lse - target_logit).squeeze(-1).masked_fill(~valid_mask, 0.0)
    chunk_loss = per_token_loss.sum() * inv_denom

    need_grads = (
        grad_hidden_flat is not None
        or grad_weight is not None
        or grad_bias_flat is not None
        or grad_bias_weight is not None
    )
    if need_grads:
        # Reuse logits_f in-place as dlogits = inv_denom * (softmax(logits) - one_hot(label)).
        token_scale = valid_mask.to(dtype=torch.float32) * inv_denom
        row_scale = token_scale / sum_exp.squeeze(-1)
        logits_f.mul_(row_scale.unsqueeze(-1))
        logits_f.scatter_add_(dim=-1, index=target_idx, src=-token_scale.unsqueeze(-1))

        if hidden_flat.dtype == torch.float32:
            dlogits_lin = logits_f
        else:
            dlogits_lin = dlogits_buf[:n]
            dlogits_lin.copy_(logits_f)

        if grad_hidden_flat is not None:
            torch.mm(dlogits_lin, weight, out=grad_hidden_flat)
        if grad_weight is not None:
            grad_weight.addmm_(dlogits_lin.t(), hidden_flat)

        if bias_flat is not None:
            if logits_bias_weight is None:
                if grad_bias_flat is not None:
                    grad_bias_flat.copy_(
                        logits_f if grad_bias_flat.dtype == torch.float32 else logits_f.to(grad_bias_flat.dtype)
                    )
            else:
                dlogits_b = (
                    logits_f if logits_bias_weight.dtype == torch.float32 else logits_f.to(logits_bias_weight.dtype)
                )
                if grad_bias_flat is not None:
                    torch.mm(dlogits_b, logits_bias_weight, out=grad_bias_flat)
                if grad_bias_weight is not None:
                    grad_bias_weight.addmm_(dlogits_b.t(), bias_flat)

    return chunk_loss, per_token_loss


def forward(
    hidden: Tensor,
    labels: Tensor,
    weight: Tensor,
    logits_bias: Tensor | None = None,
    logits_bias_weight: Tensor | None = None,
    *,
    ignore_index: int = -100,
    num_items_in_batch: int | Tensor | None = None,
    chunk_size: int = 1024,
    grad_enabled: bool | None = None,
) -> tuple[Tensor, SavedState]:
    """Chunked fused linear + CE. ``weight`` must be present.

    Split the sequence, run analytical fused linear + CE backward in-place per
    chunk (falling back to native fused CE on supported NPU inputs when no bias
    or channel-loss observer is active), and accumulate directly into output
    gradient buffers without materializing full ``[T, V]`` logits or per-chunk
    ``[V, H]`` weight-gradient temporaries.
    """
    if weight.numel() == 0:
        raise RuntimeError("chunk_loss requires a nonempty ``weight`` (fused-linear path)")
    if logits_bias_weight is not None and logits_bias is None:
        raise ValueError("logits_bias_weight requires logits_bias to be provided.")
    if logits_bias is not None:
        if logits_bias.shape[:-1] != hidden.shape[:-1]:
            raise ValueError(
                f"logits_bias rows {tuple(logits_bias.shape[:-1])} do not match hidden_states rows "
                f"{tuple(hidden.shape[:-1])}."
            )
        if logits_bias_weight is not None:
            if logits_bias_weight.ndim != 2 or logits_bias_weight.shape != (weight.shape[0], logits_bias.shape[-1]):
                raise ValueError(
                    f"logits_bias_weight shape {tuple(logits_bias_weight.shape)} must match "
                    f"(vocab_size={weight.shape[0]}, rank={logits_bias.shape[-1]})."
                )
        elif logits_bias.shape[-1] != weight.shape[0]:
            raise ValueError(
                f"logits_bias last dim {logits_bias.shape[-1]} does not match vocab_size {weight.shape[0]}."
            )

    compute_grads = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    hidden_needs_grad = _needs_input_grad(hidden, compute_grads)
    weight_needs_grad = _needs_input_grad(weight, compute_grads)
    bias_needs_grad = logits_bias is not None and _needs_input_grad(logits_bias, compute_grads)
    bias_weight_needs_grad = logits_bias_weight is not None and _needs_input_grad(logits_bias_weight, compute_grads)
    hidden_token_count = hidden.shape[:-1].numel()
    label_token_count = labels.numel()
    if hidden_token_count != label_token_count:
        raise ValueError(f"token count {hidden_token_count} != labels {label_token_count}")
    if hidden.numel() == 0 or label_token_count == 0:
        loss = hidden.sum() * 0 if hidden.numel() else torch.zeros((), device=hidden.device, dtype=torch.float32)
        saved_tensors: tuple[Tensor, ...] = (
            torch.zeros_like(hidden) if hidden_needs_grad else hidden.new_empty(0),
            torch.zeros_like(weight) if weight_needs_grad else weight.new_empty(0),
            *((torch.zeros_like(logits_bias),) if bias_needs_grad and logits_bias is not None else ()),
            *(
                (torch.zeros_like(logits_bias_weight),)
                if bias_weight_needs_grad and logits_bias_weight is not None
                else ()
            ),
        )
        return loss, SavedState(
            saved_tensors,
            _Meta(True, hidden_needs_grad, weight_needs_grad, bias_needs_grad, bias_weight_needs_grad),
        )

    denom: int | Tensor
    if num_items_in_batch is None:
        denom = (labels != ignore_index).sum().clamp(min=1)
    else:
        denom = num_items_in_batch

    split_dim = 1 if hidden.ndim >= 3 else 0
    hidden_chunks = hidden.split(chunk_size, dim=split_dim)
    label_chunks = labels.split(chunk_size, dim=split_dim)
    bias_chunks = (
        logits_bias.split(chunk_size, dim=split_dim) if logits_bias is not None else (None,) * len(hidden_chunks)
    )
    # ContextVar.get cannot be traced by Dynamo. A compiled op therefore uses
    # the unchanged training path; the trainer can recompute detached metrics.
    capture = None if torch.compiler.is_compiling() else _CAPTURE.get()
    token_chunks = [] if capture is not None else None

    def finish_capture() -> None:
        if capture is not None and capture.get("error") is None:
            if "per_token" in capture:
                capture["error"] = "multiple chunk-loss observations in one causal-loss call"
                capture.pop("per_token", None)
                return
            try:
                cat_dim = split_dim if token_chunks[0].ndim == labels.ndim else 0  # type: ignore[index]
                capture["per_token"] = torch.cat(token_chunks, dim=cat_dim).reshape(labels.shape).detach()  # type: ignore[arg-type]
            except Exception as error:
                capture["error"] = f"{type(error).__name__}: {error}"

    need_any_grad = hidden_needs_grad or weight_needs_grad or bias_needs_grad or bias_weight_needs_grad
    use_npu_fused = (
        logits_bias is None
        and logits_bias_weight is None
        and capture is None
        and hidden.is_contiguous()
        and labels.is_contiguous()
        and can_use_fused_ce(hidden.view(-1, hidden.size(-1)), weight, labels.view(-1))
    )

    accumulated_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    if not need_any_grad or use_npu_fused:

        def observe(logits: Tensor, chunk_labels: Tensor) -> None:
            if capture is None or capture.get("error") is not None or token_chunks is None:
                return
            try:
                per_token = F.cross_entropy(
                    logits.detach(), chunk_labels.reshape(-1), ignore_index=ignore_index, reduction="none"
                )
                _append_per_token_loss(per_token, chunk_labels, token_chunks)
            except Exception as error:
                capture["error"] = f"{type(error).__name__}: {error}"
                token_chunks.clear()

        observe_chunk = observe if capture is not None else None
        if not need_any_grad:
            for hidden_chunk, label_chunk, bias_chunk in zip(hidden_chunks, label_chunks, bias_chunks, strict=True):
                chunk_loss = _ce_loss_func(
                    hidden_chunk,
                    weight,
                    label_chunk,
                    denom,
                    ignore_index,
                    bias_chunk,
                    logits_bias_weight,
                    observe_chunk,
                )
                accumulated_loss = accumulated_loss + chunk_loss
            finish_capture()
            return accumulated_loss, SavedState(
                (hidden.new_empty(0), weight.new_empty(0)),
                _Meta(True, False, False, False, False),
            )

        argnums = tuple(
            idx
            for idx, flag in (
                (0, hidden_needs_grad),
                (1, weight_needs_grad),
                (5, bias_needs_grad),
                (6, bias_weight_needs_grad),
            )
            if flag
        )
        grad_hidden = torch.empty_like(hidden) if hidden_needs_grad else None
        grad_weight = torch.zeros_like(weight) if weight_needs_grad else None
        grad_bias = torch.empty_like(logits_bias) if bias_needs_grad and logits_bias is not None else None
        grad_bias_weight = (
            torch.zeros_like(logits_bias_weight) if bias_weight_needs_grad and logits_bias_weight is not None else None
        )
        grad_hidden_chunks = (
            grad_hidden.split(chunk_size, dim=split_dim) if grad_hidden is not None else (None,) * len(hidden_chunks)
        )
        grad_bias_chunks = (
            grad_bias.split(chunk_size, dim=split_dim) if grad_bias is not None else (None,) * len(hidden_chunks)
        )
        for hidden_chunk, label_chunk, bias_chunk, grad_hidden_chunk, grad_bias_chunk in zip(
            hidden_chunks, label_chunks, bias_chunks, grad_hidden_chunks, grad_bias_chunks, strict=True
        ):
            grads, chunk_loss = _grad_and_value(
                _ce_loss_func,
                argnums,
                hidden_chunk,
                weight,
                label_chunk,
                denom,
                ignore_index,
                bias_chunk,
                logits_bias_weight,
                observe_chunk,
            )
            accumulated_loss = accumulated_loss + chunk_loss
            grad_iter = iter(grads)
            if hidden_needs_grad and grad_hidden_chunk is not None:
                grad_hidden_chunk.copy_(next(grad_iter))
            if weight_needs_grad and grad_weight is not None:
                grad_weight.add_(next(grad_iter))
            if bias_needs_grad and grad_bias_chunk is not None:
                grad_bias_chunk.copy_(next(grad_iter))
            if bias_weight_needs_grad and grad_bias_weight is not None:
                grad_bias_weight.add_(next(grad_iter))

        finish_capture()
        saved_tensors = (
            grad_hidden if grad_hidden is not None else hidden.new_empty(0),
            grad_weight if grad_weight is not None else weight.new_empty(0),
            *((grad_bias,) if bias_needs_grad and grad_bias is not None else ()),
            *((grad_bias_weight,) if bias_weight_needs_grad and grad_bias_weight is not None else ()),
        )
        return accumulated_loss, SavedState(
            saved_tensors,
            _Meta(True, hidden_needs_grad, weight_needs_grad, bias_needs_grad, bias_weight_needs_grad),
        )

    inv_denom = _compute_inv_denom(denom, hidden.device)
    grad_hidden = torch.empty_like(hidden) if hidden_needs_grad else None
    grad_weight = torch.zeros_like(weight) if weight_needs_grad else None
    grad_bias = torch.empty_like(logits_bias) if bias_needs_grad and logits_bias is not None else None
    grad_bias_weight = (
        torch.zeros_like(logits_bias_weight) if bias_weight_needs_grad and logits_bias_weight is not None else None
    )

    # When `hidden` is contiguous, chunk along the flattened token dimension so every
    # GEMM runs at full `chunk_size` rows with zero copies of `hidden` or `grad_hidden`
    # (halving weight and grad_weight memory traffic vs splitting [B, S, H] along dim 1).
    # Non-contiguous inputs slice along `split_dim` and per-batch rows without cloning `hidden`.
    vocab_size = weight.size(0)
    if hidden.is_contiguous():
        hidden_flat = hidden.view(-1, hidden.size(-1))
        labels_flat = labels.reshape(-1)
        bias_flat = logits_bias.reshape(-1, logits_bias.size(-1)) if logits_bias is not None else None
        grad_hidden_flat = grad_hidden.view(-1, hidden.size(-1)) if grad_hidden is not None else None
        grad_bias_flat = grad_bias.view(-1, grad_bias.size(-1)) if grad_bias is not None else None

        flat_hidden_chunks = hidden_flat.split(chunk_size, dim=0)
        flat_label_chunks = labels_flat.split(chunk_size, dim=0)
        flat_bias_chunks = (
            bias_flat.split(chunk_size, dim=0) if bias_flat is not None else (None,) * len(flat_hidden_chunks)
        )
        flat_gh_chunks = (
            grad_hidden_flat.split(chunk_size, dim=0)
            if grad_hidden_flat is not None
            else (None,) * len(flat_hidden_chunks)
        )
        flat_gb_chunks = (
            grad_bias_flat.split(chunk_size, dim=0)
            if grad_bias_flat is not None
            else (None,) * len(flat_hidden_chunks)
        )

        max_rows = max(hc.size(0) for hc in flat_hidden_chunks)
        fp32_buf = torch.empty((max_rows, vocab_size), dtype=torch.float32, device=hidden.device)
        logits_buf = fp32_buf if hidden.dtype == torch.float32 else torch.empty_like(fp32_buf, dtype=hidden.dtype)
        dlogits_buf = (
            fp32_buf
            if hidden.dtype == torch.float32
            else (
                torch.empty_like(fp32_buf, dtype=hidden.dtype)
                if hidden_needs_grad or weight_needs_grad
                else logits_buf
            )
        )

        for hc, lc, bc, ghc, gbc in zip(
            flat_hidden_chunks, flat_label_chunks, flat_bias_chunks, flat_gh_chunks, flat_gb_chunks, strict=True
        ):
            chunk_loss, per_token_loss = _analytical_ce_flat(
                hc,
                weight,
                lc,
                inv_denom,
                ignore_index,
                bc,
                logits_bias_weight,
                logits_buf=logits_buf,
                fp32_buf=fp32_buf,
                dlogits_buf=dlogits_buf,
                grad_hidden_flat=ghc,
                grad_weight=grad_weight,
                grad_bias_flat=gbc,
                grad_bias_weight=grad_bias_weight,
            )
            accumulated_loss = accumulated_loss + chunk_loss
            if token_chunks is not None:
                _record_per_token_losses(per_token_loss, lc, token_chunks)
    else:
        grad_hidden_chunks = (
            grad_hidden.split(chunk_size, dim=split_dim) if grad_hidden is not None else (None,) * len(hidden_chunks)
        )
        grad_bias_chunks = (
            grad_bias.split(chunk_size, dim=split_dim) if grad_bias is not None else (None,) * len(hidden_chunks)
        )
        hidden_dim = hidden.size(-1)
        max_rows = (
            max(hc[bi].size(0) for hc in hidden_chunks for bi in range(hc.size(0)))
            if (split_dim == 1 and hidden.ndim == 3)
            else max(hc.numel() // hidden_dim for hc in hidden_chunks)
        )
        fp32_buf = torch.empty((max_rows, vocab_size), dtype=torch.float32, device=hidden.device)
        logits_buf = fp32_buf if hidden.dtype == torch.float32 else torch.empty_like(fp32_buf, dtype=hidden.dtype)
        dlogits_buf = (
            fp32_buf
            if hidden.dtype == torch.float32
            else (
                torch.empty_like(fp32_buf, dtype=hidden.dtype)
                if hidden_needs_grad or weight_needs_grad
                else logits_buf
            )
        )

        for hc, lc, bc, ghc, gbc in zip(
            hidden_chunks, label_chunks, bias_chunks, grad_hidden_chunks, grad_bias_chunks, strict=True
        ):
            if split_dim == 1 and hc.ndim == 3:
                batch_losses: list[Tensor] = []
                batch_per_token: list[Tensor] = []
                for bi in range(hc.size(0)):
                    b_slice = bc[bi] if bc is not None else None
                    gb_slice = gbc[bi] if gbc is not None else None
                    loss_b, pt_b = _analytical_ce_flat(
                        hc[bi],
                        weight,
                        lc[bi],
                        inv_denom,
                        ignore_index,
                        b_slice.reshape(-1, b_slice.size(-1)) if b_slice is not None else None,
                        logits_bias_weight,
                        logits_buf=logits_buf,
                        fp32_buf=fp32_buf,
                        dlogits_buf=dlogits_buf,
                        grad_hidden_flat=ghc[bi] if ghc is not None else None,
                        grad_weight=grad_weight,
                        grad_bias_flat=gb_slice.reshape(-1, gb_slice.size(-1)) if gb_slice is not None else None,
                        grad_bias_weight=grad_bias_weight,
                    )
                    batch_losses.append(loss_b)
                    batch_per_token.append(pt_b)
                accumulated_loss = accumulated_loss + torch.stack(batch_losses).sum()
                if token_chunks is not None:
                    _record_per_token_losses(torch.stack(batch_per_token, dim=0), lc, token_chunks)
            else:
                loss_c, pt_c = _analytical_ce_flat(
                    hc.reshape(-1, hidden_dim),
                    weight,
                    lc.reshape(-1),
                    inv_denom,
                    ignore_index,
                    bc.reshape(-1, bc.size(-1)) if bc is not None else None,
                    logits_bias_weight,
                    logits_buf=logits_buf,
                    fp32_buf=fp32_buf,
                    dlogits_buf=dlogits_buf,
                    grad_hidden_flat=ghc.reshape(-1, hidden_dim) if ghc is not None else None,
                    grad_weight=grad_weight,
                    grad_bias_flat=gbc.reshape(-1, gbc.size(-1)) if gbc is not None else None,
                    grad_bias_weight=grad_bias_weight,
                )
                accumulated_loss = accumulated_loss + loss_c
                if token_chunks is not None:
                    _record_per_token_losses(pt_c, lc, token_chunks)

    del fp32_buf, logits_buf, dlogits_buf
    finish_capture()
    saved_tensors = (
        grad_hidden if grad_hidden is not None else hidden.new_empty(0),
        grad_weight if grad_weight is not None else weight.new_empty(0),
        *((grad_bias,) if bias_needs_grad and grad_bias is not None else ()),
        *((grad_bias_weight,) if bias_weight_needs_grad and grad_bias_weight is not None else ()),
    )
    return accumulated_loss, SavedState(
        saved_tensors,
        _Meta(True, hidden_needs_grad, weight_needs_grad, bias_needs_grad, bias_weight_needs_grad),
    )


def backward(
    grad_output: Tensor, saved: SavedState
) -> tuple[Tensor | None, None, Tensor | None, Tensor | None, Tensor | None]:
    """Return ``(grad_hidden, None, grad_weight, grad_logits_bias, grad_logits_bias_weight)``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    grad_hidden, grad_weight, *rest = saved.tensors
    rest_iter = iter(rest)
    grad_bias = next(rest_iter) * grad_output if meta.bias_needs_grad else None
    grad_bias_weight = next(rest_iter) * grad_output if meta.bias_weight_needs_grad else None
    return (
        grad_hidden * grad_output if meta.hidden_needs_grad else None,
        None,
        grad_weight * grad_output if meta.weight_needs_grad else None,
        grad_bias,
        grad_bias_weight,
    )
