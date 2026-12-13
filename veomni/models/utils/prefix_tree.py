# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Reusable prefix-tree forward path for standard decoder-only causal LMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from veomni.data.prefix_tree import IGNORE_INDEX, PrefixTreePlan, resolve_prefix_tree_plan


@dataclass
class PrefixTreeForwardResult:
    """Outputs produced by the shared prefix-tree causal-LM forward path."""

    loss: torch.Tensor | None
    logits: torch.Tensor | None
    fused_linear_aux: Any
    outputs: Any


def _attention_backend(config: Any) -> str:
    ops_config = getattr(config, "ops_config", None)
    backend = getattr(ops_config, "attn_implementation", None) if ops_config is not None else None
    return backend or getattr(config, "_attn_implementation", "eager")


def _validate_attention_mask(
    attention_mask: torch.Tensor | None,
    plan: PrefixTreePlan,
    kwargs: dict[str, Any],
) -> None:
    if attention_mask is None:
        return
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        raise ValueError(
            f"Prefix-tree training accepts only an all-ones 2D padding mask; got {type(attention_mask).__name__}."
        )
    mask_all_ones = kwargs.get("attention_mask_is_all_ones")
    if mask_all_ones is None:
        if attention_mask.device.type != "cpu":
            raise ValueError(
                "Prefix-tree training requires attention_mask_is_all_ones metadata for "
                "device-resident masks; build the batch through the collator."
            )
        mask_all_ones = bool(attention_mask[..., : plan.total_length].all())
    if not mask_all_ones:
        raise ValueError("Prefix-tree training cannot merge tokens hidden by an in-sequence attention mask.")


def _pad_sequence(tensor: torch.Tensor, original_length: int) -> torch.Tensor:
    pad = original_length - tensor.shape[-1]
    return torch.nn.functional.pad(tensor, (0, pad)) if pad > 0 else tensor


def _pad_hidden_states(tensor: torch.Tensor, original_length: int) -> torch.Tensor:
    pad = original_length - tensor.shape[1]
    return torch.nn.functional.pad(tensor, (0, 0, 0, pad)) if pad > 0 else tensor


def run_standard_prefix_tree_forward(
    model: Any,
    *,
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    past_key_values: Any,
    inputs_embeds: torch.Tensor | None,
    labels: torch.Tensor | None,
    use_cache: bool | None,
    cache_position: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    prefix_tree: PrefixTreePlan | dict | None,
    kwargs: dict[str, Any],
) -> PrefixTreeForwardResult | None:
    """Run the shared prefix-tree path, or return ``None`` when no plan is set."""
    plan = resolve_prefix_tree_plan(prefix_tree)
    if plan is None:
        return None

    config = model.config
    backbone = model.model
    resolved_use_cache = getattr(config, "use_cache", False) if use_cache is None else use_cache
    if past_key_values is not None or resolved_use_cache:
        raise ValueError("Prefix-tree training does not support KV cache / past_key_values.")
    if getattr(backbone, "has_sliding_layers", False):
        raise NotImplementedError("Prefix-tree training does not support sliding-attention layers yet.")
    if kwargs.get("teacher_topk_ids") is not None:
        raise NotImplementedError("Prefix-tree training does not support top-k distillation yet.")
    if kwargs.get("logits_bias") is not None:
        raise NotImplementedError("Prefix-tree training does not support logits_bias yet.")
    if kwargs.get("mtp_labels") is not None:
        raise NotImplementedError("Prefix-tree training does not support MTP yet.")
    if isinstance(logits_to_keep, int):
        if logits_to_keep > 0:
            raise ValueError("Prefix-tree training does not support logits_to_keep.")
    elif logits_to_keep is not None:
        raise ValueError("Prefix-tree training does not support logits_to_keep.")
    if inputs_embeds is not None:
        raise NotImplementedError(
            "Prefix-tree training does not support caller-supplied inputs_embeds; pass input_ids instead."
        )
    if input_ids is None:
        raise ValueError("Prefix-tree training requires input_ids.")

    original_length = input_ids.shape[-1]
    if original_length != plan.total_length:
        input_ids = input_ids[..., : plan.total_length]
    compact_embeds = backbone.embed_tokens(input_ids)
    plan = plan.to(compact_embeds.device)
    compact_embeds = plan.compact(compact_embeds, dim=1)

    if position_ids is None:
        if plan.position_ids.shape[0] != 1:
            raise ValueError(
                "Prefix-tree training needs explicit position_ids when the plan carries "
                f"{plan.position_ids.shape[0]} position axes."
            )
        position_ids = plan.position_ids
    else:
        position_ids = plan.compact(position_ids, dim=-1)

    _validate_attention_mask(attention_mask, plan, kwargs)
    tree_mask = plan.attention_mask(
        device=compact_embeds.device,
        backend=_attention_backend(config),
    )
    for packed_key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"):
        kwargs.pop(packed_key, None)

    prefix_shift_labels = None
    if labels is not None:
        prefix_shift_labels = kwargs.pop("shift_labels", None)
        if labels.shape[-1] != plan.total_length:
            labels = labels[..., : plan.total_length]
            if prefix_shift_labels is not None:
                prefix_shift_labels = prefix_shift_labels[..., : plan.total_length]

    outputs = backbone(
        input_ids=None,
        attention_mask=tree_mask,
        position_ids=position_ids,
        past_key_values=None,
        inputs_embeds=compact_embeds,
        use_cache=False,
        cache_position=cache_position,
        **kwargs,
    )
    hidden_states = outputs.last_hidden_state

    loss = None
    logits = None
    fused_linear_aux = None
    if labels is None:
        hidden_states = _pad_hidden_states(plan.expand(hidden_states), original_length)
        logits = model.lm_head(hidden_states)
    elif kwargs.get("return_log_probs", False):
        shift_labels = prefix_shift_labels
        if shift_labels is None:
            shift_labels = torch.nn.functional.pad(labels, (0, 1), value=IGNORE_INDEX)[..., 1:].contiguous()
        lm_rows, lm_labels, lm_inverse = plan.lm_rows(shift_labels)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        if num_items_in_batch is None:
            num_items_in_batch = (shift_labels != IGNORE_INDEX).sum()
        loss, logits, fused_linear_aux = model.loss_function(
            logits=None,
            labels=None,
            vocab_size=config.vocab_size,
            hidden_states=hidden_states.index_select(1, lm_rows),
            weights=model.lm_head.weight,
            shift_labels=lm_labels[None],
            num_items_in_batch=num_items_in_batch,
            **kwargs,
        )
        if fused_linear_aux is not None:
            log_probs = getattr(fused_linear_aux, "log_probs", None)
            if log_probs is not None:
                fused_linear_aux.log_probs = _pad_sequence(
                    log_probs.reshape(-1).index_select(0, lm_inverse)[None], original_length
                )
            entropy = getattr(fused_linear_aux, "entropy", None)
            if entropy is not None:
                fused_linear_aux.entropy = _pad_sequence(
                    entropy.reshape(-1).index_select(0, lm_inverse)[None], original_length
                )
            if loss is None and log_probs is not None:
                valid = shift_labels.reshape(-1) != IGNORE_INDEX
                flat_log_probs = fused_linear_aux.log_probs.reshape(-1)[: valid.numel()]
                denominator = torch.as_tensor(
                    num_items_in_batch, device=flat_log_probs.device, dtype=flat_log_probs.dtype
                ).clamp_min(1)
                loss = -(flat_log_probs * valid.to(flat_log_probs.dtype)).sum() / denominator
    else:
        loss, logits, fused_linear_aux = model.loss_function(
            logits=None,
            labels=labels,
            vocab_size=config.vocab_size,
            hidden_states=plan.expand(hidden_states),
            weights=model.lm_head.weight,
            shift_labels=prefix_shift_labels,
            **kwargs,
        )

    return PrefixTreeForwardResult(
        loss=loss,
        logits=logits,
        fused_linear_aux=fused_linear_aux,
        outputs=outputs,
    )
