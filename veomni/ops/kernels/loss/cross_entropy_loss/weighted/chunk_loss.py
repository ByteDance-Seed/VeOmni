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

"""Per-token weighted cross-entropy chunked fused linear + CE implementation."""

from __future__ import annotations

import torch
from torch import Tensor

from .....registry import SavedState
from ..standard.eager import _needs_input_grad
from .eager import _Meta, flatten_weighted_tokens


def _compute_inv_num_samples(num_samples: int | Tensor | None, device: torch.device) -> float | Tensor | None:
    if num_samples is None:
        return None
    if isinstance(num_samples, Tensor):
        d = num_samples.to(dtype=torch.float32, device=device)
        safe_d = torch.where(d <= 0, torch.ones_like(d), d)
        return torch.where(d <= 0, torch.ones_like(d), 1.0 / safe_d)
    return 1.0 if num_samples <= 0 else 1.0 / num_samples


def _analytical_weighted_ce_chunk(
    hidden_flat: Tensor,
    weight: Tensor,
    labels_flat: Tensor,
    weight_chunk: Tensor,
    inv_num_samples: float | Tensor | None,
    ignore_index: int,
    softcapping: float | None,
    *,
    logits_buf: Tensor,
    fp32_buf: Tensor,
    tanh_buf: Tensor | None,
    dlogits_buf: Tensor,
    grad_hidden_chunk: Tensor | None,
    grad_weight: Tensor | None,
) -> Tensor:
    """Compute chunk weighted CE loss and analytical gradients in-place using reusable scratch buffers."""
    n = hidden_flat.size(0)
    torch.mm(hidden_flat, weight.t(), out=logits_buf[:n])
    if hidden_flat.dtype != torch.float32:
        fp32_buf[:n].copy_(logits_buf[:n])
        logits_f = fp32_buf[:n]
    else:
        logits_f = logits_buf[:n]

    tanh_val: Tensor | None = None
    if softcapping is not None:
        if tanh_buf is not None:
            tanh_val = tanh_buf[:n]
            if hidden_flat.dtype == torch.float32:
                logits_f = fp32_buf[:n]
                logits_f.copy_(logits_buf[:n])
            torch.div(logits_f, softcapping, out=tanh_val)
            tanh_val.tanh_()
            logits_f.copy_(tanh_val).mul_(softcapping)
        else:
            tanh_val = torch.tanh(logits_f / softcapping)
            logits_f = tanh_val * softcapping

    valid_mask = labels_flat != ignore_index
    safe_labels = labels_flat.masked_fill(~valid_mask, 0)
    target_idx = safe_labels.unsqueeze(-1)
    target_logit = logits_f.gather(dim=-1, index=target_idx)

    row_max = logits_f.max(dim=-1, keepdim=True).values
    logits_f.sub_(row_max).exp_()
    sum_exp = logits_f.sum(dim=-1, keepdim=True)
    per_token_loss = (row_max + sum_exp.log() - target_logit).squeeze(-1).masked_fill(~valid_mask, 0.0)
    weights_f = weight_chunk.to(dtype=torch.float32, device=logits_f.device).masked_fill(~valid_mask, 0.0)
    chunk_loss = (per_token_loss * weights_f).sum()
    if inv_num_samples is not None:
        chunk_loss = chunk_loss * inv_num_samples

    if grad_hidden_chunk is not None or grad_weight is not None:
        token_scale = weights_f * inv_num_samples if inv_num_samples is not None else weights_f
        row_scale = token_scale / sum_exp.squeeze(-1)
        logits_f.mul_(row_scale.unsqueeze(-1))
        logits_f.scatter_add_(dim=-1, index=target_idx, src=-token_scale.unsqueeze(-1))
        if tanh_val is not None:
            # d/dz [s * tanh(z / s)] = 1 - tanh^2(z / s).
            tanh_val.mul_(tanh_val).neg_().add_(1.0)
            logits_f.mul_(tanh_val)

        if hidden_flat.dtype == torch.float32:
            dlogits_lin = logits_f
        else:
            dlogits_lin = dlogits_buf[:n]
            dlogits_lin.copy_(logits_f)

        if grad_hidden_chunk is not None:
            torch.mm(dlogits_lin, weight, out=grad_hidden_chunk)
        if grad_weight is not None:
            if grad_weight.dtype == dlogits_lin.dtype:
                grad_weight.addmm_(dlogits_lin.t(), hidden_flat)
            else:
                grad_weight.add_(torch.mm(dlogits_lin.t(), hidden_flat))

    return chunk_loss


def forward(
    hidden: Tensor,
    labels: Tensor,
    weight: Tensor,
    loss_weight: Tensor,
    *,
    ignore_index: int = -100,
    softcapping: float | None = None,
    num_samples: int | Tensor | None = None,
    chunk_size: int = 1024,
    grad_enabled: bool | None = None,
) -> tuple[Tensor, SavedState]:
    """Chunked fused linear + per-token weighted CE. ``weight`` must be present.

    Flattens leading token axes, splits into slices of ``chunk_size`` tokens,
    computes analytical fused linear + optional ``softcapping`` + weighted CE
    forward and backward in-place per chunk, and accumulates parameter
    gradients without materializing full ``[T, V]`` logits.
    """
    if weight.numel() == 0:
        raise RuntimeError("chunk_loss requires a nonempty ``weight`` (fused-linear path)")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    compute_grads = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    hidden_needs_grad = _needs_input_grad(hidden, compute_grads)
    weight_needs_grad = _needs_input_grad(weight, compute_grads)

    hidden_flat, labels_flat, weight_flat = flatten_weighted_tokens(hidden, labels, loss_weight)
    if hidden_flat.numel() == 0 or labels_flat.numel() == 0:
        loss = (
            hidden_flat.float().sum() * 0.0
            if hidden_flat.numel()
            else torch.zeros((), device=hidden.device, dtype=torch.float32)
        )
        return loss, SavedState(
            (
                torch.zeros_like(hidden) if hidden_needs_grad else hidden.new_empty(0),
                torch.zeros_like(weight) if weight_needs_grad else weight.new_empty(0),
            ),
            _Meta(True, hidden_needs_grad, weight_needs_grad),
        )

    hidden_chunks = hidden_flat.split(chunk_size, dim=0)
    label_chunks = labels_flat.split(chunk_size, dim=0)
    weight_chunks = weight_flat.split(chunk_size, dim=0)
    inv_num_samples = _compute_inv_num_samples(num_samples, hidden.device)

    max_rows = max(hc.size(0) for hc in hidden_chunks)
    vocab_size = weight.size(0)
    need_grads = hidden_needs_grad or weight_needs_grad
    accumulated_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)

    # Allocate reusable per-chunk scratch buffers once so chunks avoid repeated
    # large [C, V] allocations while bounding peak transient memory.
    logits_buf = torch.empty((max_rows, vocab_size), dtype=hidden.dtype, device=hidden.device)
    fp32_buf = (
        logits_buf
        if hidden.dtype == torch.float32 and softcapping is None
        else torch.empty((max_rows, vocab_size), dtype=torch.float32, device=hidden.device)
    )
    tanh_buf = (
        torch.empty((max_rows, vocab_size), dtype=torch.float32, device=hidden.device)
        if softcapping is not None
        else None
    )
    dlogits_buf = (
        logits_buf if hidden.dtype == torch.float32 else (torch.empty_like(logits_buf) if need_grads else logits_buf)
    )

    if not need_grads:
        for hidden_chunk, label_chunk, weight_chunk in zip(hidden_chunks, label_chunks, weight_chunks, strict=True):
            accumulated_loss = accumulated_loss + _analytical_weighted_ce_chunk(
                hidden_chunk,
                weight,
                label_chunk,
                weight_chunk,
                inv_num_samples,
                ignore_index,
                softcapping,
                logits_buf=logits_buf,
                fp32_buf=fp32_buf,
                tanh_buf=tanh_buf,
                dlogits_buf=dlogits_buf,
                grad_hidden_chunk=None,
                grad_weight=None,
            )
        del logits_buf, fp32_buf, tanh_buf, dlogits_buf
        return accumulated_loss, SavedState(
            (hidden.new_empty(0), weight.new_empty(0)),
            _Meta(True, False, False),
        )

    grad_hidden_flat = torch.empty_like(hidden_flat) if hidden_needs_grad else None
    grad_weight_dtype = torch.float32 if weight.dtype in (torch.float16, torch.bfloat16) else weight.dtype
    grad_weight = (
        torch.zeros(weight.shape, dtype=grad_weight_dtype, device=weight.device) if weight_needs_grad else None
    )
    grad_hidden_chunks = (
        grad_hidden_flat.split(chunk_size, dim=0) if grad_hidden_flat is not None else (None,) * len(hidden_chunks)
    )

    for hidden_chunk, label_chunk, weight_chunk, grad_hidden_chunk in zip(
        hidden_chunks, label_chunks, weight_chunks, grad_hidden_chunks, strict=True
    ):
        accumulated_loss = accumulated_loss + _analytical_weighted_ce_chunk(
            hidden_chunk,
            weight,
            label_chunk,
            weight_chunk,
            inv_num_samples,
            ignore_index,
            softcapping,
            logits_buf=logits_buf,
            fp32_buf=fp32_buf,
            tanh_buf=tanh_buf,
            dlogits_buf=dlogits_buf,
            grad_hidden_chunk=grad_hidden_chunk,
            grad_weight=grad_weight,
        )

    del logits_buf, fp32_buf, tanh_buf, dlogits_buf
    grad_hidden = grad_hidden_flat.view_as(hidden) if grad_hidden_flat is not None else hidden.new_empty(0)
    return accumulated_loss, SavedState(
        (
            grad_hidden,
            grad_weight.to(weight.dtype) if grad_weight is not None else weight.new_empty(0),
        ),
        _Meta(True, hidden_needs_grad, weight_needs_grad),
    )


def backward(grad_output: Tensor, saved: SavedState) -> tuple[Tensor | None, None, Tensor | None, None]:
    """Return ``(grad_hidden, None, grad_weight, None)``."""
    meta = saved.metadata
    assert isinstance(meta, _Meta)
    grad_hidden, grad_weight = saved.tensors
    return (
        grad_hidden * grad_output if meta.hidden_needs_grad else None,
        None,
        grad_weight * grad_output if meta.weight_needs_grad else None,
        None,
    )
