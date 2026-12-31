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

"""Modeling helpers around token-level ``cross_entropy_loss``.

Shift, caller-selected reduction, and the log-probs / distill side paths
live here. The registry row is only ``(hidden, labels, weight, *,
ignore_index, num_items_in_batch)``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor, nn

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import reduce_sequence_parallel_loss
from veomni.ops import VeomniOp
from veomni.utils.model_outputs import FusedLinearAuxOutput

from .chunk_logprobs import chunk_logprobs_function
from .chunk_topk_distill import chunk_topk_distill_function


def pop_loss_weights(kwargs: dict[str, Any]) -> Tensor | None:
    """Remove SFT weights after rejecting unsupported router auxiliary loss."""
    loss_weights = kwargs.pop("loss_weights", None)
    if loss_weights is not None and kwargs.get("output_router_logits", False):
        raise ValueError("loss_weights cannot be combined with router auxiliary loss")
    return loss_weights


def _default_op() -> VeomniOp:
    """Return the default eager token-level cross-entropy op."""
    return VeomniOp("cross_entropy_loss", "standard", "eager")


@lru_cache(maxsize=1)
def _chunk_loss_op() -> VeomniOp:
    """Return the chunked token-level cross-entropy op."""
    return VeomniOp("cross_entropy_loss", "standard", "chunk_loss")


def _select_hidden_weight(
    logits: Tensor | None,
    hidden_states: Tensor | None,
    weights: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return ``(hidden, weight, out_logits)``.

    Hidden+weight is the fused path. ``out_logits`` is the flattened caller
    logits when those were passed, otherwise ``None``.
    """
    if hidden_states is not None and weights is not None:
        out_logits = logits.float() if logits is not None else None
        return hidden_states, weights, out_logits
    if logits is not None:
        logits = logits.float()
        return logits, logits.new_empty(0), logits
    raise ValueError("Provide hidden_states and weights, or logits.")


def _select_causal_target(
    labels: Tensor | None,
    shift_labels: Tensor | None,
    *,
    ignore_index: int,
    sp_enabled: bool,
) -> Tensor:
    """Return the token targets the CE op should consume.

    A provided ``shift_labels`` always wins, including when SP is on.
    SeedOmni V2 BAGEL builds segment-aware pre-shifted targets that a
    single causal shift cannot reconstruct. When ``shift_labels`` is
    missing, non-SP applies the ordinary causal shift and SP uses
    collator-prepared ``labels``.
    """
    if shift_labels is not None:
        return shift_labels
    if labels is None:
        raise ValueError("labels or shift_labels must be provided.")
    if not sp_enabled:
        padded = nn.functional.pad(labels, (0, 1), value=ignore_index)
        return padded[..., 1:].contiguous()
    return labels


def _maybe_reduce_loss(
    loss: Tensor,
    target: Tensor,
    *,
    ignore_index: int,
    sp_enabled: bool,
    loss_reduction_group: Any,
    loss_weights: Tensor | None = None,
) -> Tensor:
    """Reduce on an explicit group, or on the default SP group when SP is on.

    Valid-token count comes from the final target, not the raw labels.
    An explicit group is not tied to the SP switch.
    """
    if loss_reduction_group is None and not sp_enabled:
        return loss
    num_valid_tokens = (
        (target != ignore_index).sum() if loss_weights is None else (loss_weights * (target != ignore_index)).sum()
    )
    return reduce_sequence_parallel_loss(loss, num_valid_tokens, group=loss_reduction_group)


def ForCausalLMLoss(
    logits: Tensor | None = None,
    labels: Tensor | None = None,
    vocab_size: int | None = None,
    num_items_in_batch: int | None = None,
    ignore_index: int = -100,
    shift_labels: Tensor | None = None,
    *,
    op: Callable | None = None,
    loss_reduction_group: Any = None,
    **kwargs,
) -> tuple[Tensor | None, Tensor | None, FusedLinearAuxOutput | None]:
    """Causal LM helper: choose target, flatten, token CE, optional reduce.

    ``op`` is a token-level ``cross_entropy_loss`` handle. A provided
    ``shift_labels`` is the final target. ``loss_reduction_group`` stays here
    and must not reach the op.
    """
    del vocab_size
    hidden_states = kwargs.pop("hidden_states", None)
    weights = kwargs.pop("weights", None)
    return_log_probs = kwargs.pop("return_log_probs", False)
    temperature = kwargs.pop("temperature", 1.0)
    teacher_topk_ids = kwargs.pop("teacher_topk_ids", None)
    teacher_topk_log_probs = kwargs.pop("teacher_topk_log_probs", None)
    log_prob_min_clamp = kwargs.pop("log_prob_min_clamp", None)
    chunk_size = kwargs.pop("chunk_size", 1024)
    logits_bias = kwargs.pop("logits_bias", None)
    logits_bias_weight = kwargs.pop("logits_bias_weight", None)
    loss_weights = kwargs.pop("loss_weights", None)

    if hidden_states is None and logits is None:
        raise ValueError("hidden_states or logits must be provided.")
    if logits_bias_weight is not None and logits_bias is None:
        raise ValueError("logits_bias_weight requires logits_bias to be provided.")

    if return_log_probs:
        if logits_bias is not None:
            raise NotImplementedError("logits_bias is supported by the chunk_loss loss path, not return_log_probs.")
        if loss_weights is not None:
            raise ValueError("Weighted loss is not supported with log-prob outputs")
        if hidden_states is None:
            raise ValueError("return_log_probs=True requires hidden_states (fused-linear path).")
        if weights is None:
            raise ValueError("return_log_probs=True requires weights (lm_head weight).")
        if (teacher_topk_ids is None) != (teacher_topk_log_probs is None):
            raise ValueError(
                "teacher_topk_ids and teacher_topk_log_probs must be provided together for "
                "the top-k distillation path."
            )
        if teacher_topk_ids is not None:
            log_probs, entropy, distill, student_mass, teacher_mass = chunk_topk_distill_function(
                hidden_states,
                weights,
                labels,
                teacher_topk_ids,
                teacher_topk_log_probs,
                chunk_size=chunk_size,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
                temperature=temperature,
                log_prob_min_clamp=log_prob_min_clamp,
            )
            return (
                None,
                None,
                FusedLinearAuxOutput(
                    log_probs=log_probs,
                    entropy=entropy,
                    distillation_losses=distill,
                    student_mass=student_mass,
                    teacher_mass=teacher_mass,
                ),
            )
        log_probs, entropy = chunk_logprobs_function(
            hidden_states,
            weights,
            labels,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            shift_labels=shift_labels,
            temperature=temperature,
        )
        return None, None, FusedLinearAuxOutput(log_probs=log_probs, entropy=entropy)

    if logits_bias is not None:
        if hidden_states is None or weights is None:
            raise NotImplementedError("logits_bias is only supported on the fused hidden_states + weights path.")
        if logits_bias.shape[:-1] != hidden_states.shape[:-1]:
            raise ValueError(
                f"logits_bias rows {tuple(logits_bias.shape[:-1])} do not match hidden_states rows "
                f"{tuple(hidden_states.shape[:-1])}."
            )
        if logits_bias_weight is not None:
            if logits_bias_weight.ndim != 2 or logits_bias_weight.shape != (weights.shape[0], logits_bias.shape[-1]):
                raise ValueError(
                    f"logits_bias_weight shape {tuple(logits_bias_weight.shape)} must match "
                    f"(vocab_size={weights.shape[0]}, rank={logits_bias.shape[-1]})."
                )
        elif logits_bias.shape[-1] != weights.shape[0]:
            raise ValueError(
                f"logits_bias last dim {logits_bias.shape[-1]} does not match vocab_size {weights.shape[0]}."
            )
        logits_bias = logits_bias.reshape(-1, logits_bias.size(-1))
        token_op = _chunk_loss_op() if op is None else op
        if getattr(token_op, "impl", None) not in ("chunk_loss", "eager"):
            raise NotImplementedError(
                "logits_bias is only supported by cross_entropy_loss_implementation in ('chunk_loss', 'eager') "
                "on the fused hidden_states + weights path."
            )
    else:
        token_op = op if op is not None else _default_op()

    device = logits.device if logits is not None else hidden_states.device
    sp_enabled = get_parallel_state().sp_enabled
    target = _select_causal_target(labels, shift_labels, ignore_index=ignore_index, sp_enabled=sp_enabled)

    if loss_weights is not None:
        if num_items_in_batch is not None:
            raise ValueError("loss_weights cannot be combined with num_items_in_batch")
        if shift_labels is not None:
            raise ValueError("Weighted loss is not supported with log-prob or explicitly shifted labels")
        if labels is None or loss_weights.shape != labels.shape:
            raise ValueError("loss_weights must match labels")
        if not sp_enabled:
            loss_weights = nn.functional.pad(loss_weights, (0, 1), value=0)[..., 1:].contiguous()
        loss_weights = loss_weights.reshape(-1).to(device=device, dtype=torch.float32)

    target = target.reshape(-1)
    if hidden_states is not None:
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
    if logits is not None:
        logits = logits.reshape(-1, logits.size(-1))
    target = target.to(device)

    hidden, weight, out_logits = _select_hidden_weight(logits, hidden_states, weights)
    token_kwargs: dict[str, Any] = {}
    if getattr(token_op, "impl", None) == "chunk_loss":
        token_kwargs["chunk_size"] = chunk_size
        if loss_weights is not None:
            token_kwargs["loss_weights"] = loss_weights
    elif loss_weights is not None:
        raise ValueError("Weighted loss currently requires chunk_loss")
    if logits_bias is not None:
        token_kwargs["logits_bias"] = logits_bias
    if logits_bias_weight is not None:
        token_kwargs["logits_bias_weight"] = logits_bias_weight
    loss = token_op(
        hidden,
        target,
        weight,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        **token_kwargs,
    )
    loss = _maybe_reduce_loss(
        loss,
        target,
        ignore_index=ignore_index,
        sp_enabled=sp_enabled,
        loss_reduction_group=loss_reduction_group,
        loss_weights=loss_weights,
    )
    return loss, out_logits, None


def ForSequenceClassificationLoss(
    logits: Tensor | None = None,
    labels: Tensor | None = None,
    num_labels: int | None = None,
    num_items_in_batch: int | None = None,
    ignore_index: int = -100,
    *,
    op: Callable | None = None,
    **kwargs,
) -> tuple[Tensor, Tensor | None, None]:
    """Seq-cls helper: flatten, token CE, SP reduce. No label shift."""
    hidden_states = kwargs.pop("hidden_states", None)
    weights = kwargs.pop("weights", None)
    kwargs.pop("return_log_probs", None)
    kwargs.pop("temperature", None)
    kwargs.pop("teacher_topk_ids", None)
    kwargs.pop("teacher_topk_log_probs", None)
    kwargs.pop("log_prob_min_clamp", None)
    kwargs.pop("chunk_size", None)

    if hidden_states is None and logits is None:
        raise ValueError("Either hidden_states or logits must be provided.")
    if labels is None:
        raise ValueError("labels must be provided for sequence classification loss.")
    if num_labels is None:
        raise ValueError("num_labels must be provided.")

    token_op = op if op is not None else _default_op()
    device = logits.device if logits is not None else hidden_states.device
    target = labels.view(-1)
    if hidden_states is not None:
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
    if logits is not None:
        logits = logits.float().view(-1, num_labels)
    target = target.to(device)

    hidden, weight, out_logits = _select_hidden_weight(logits, hidden_states, weights)
    loss = token_op(
        hidden,
        target,
        weight,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
    )
    if get_parallel_state().sp_enabled:
        num_valid_tokens = (target != ignore_index).sum()
        loss = reduce_sequence_parallel_loss(loss, num_valid_tokens)
    return loss, out_logits, None
