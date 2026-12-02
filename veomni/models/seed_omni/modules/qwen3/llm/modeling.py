"""Qwen3 AR backbone (no wte / lm_head)."""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.transformers.qwen3.modeling_qwen3 import Qwen3Model
from veomni.utils.seqlen_pos_transform_utils import (
    coalesce_tail_padding_cu_seqlens,
    prepare_fa_kwargs_from_position_ids,
    valid_seqlens_from_cu_seqlens,
)
from veomni.utils.tensor_utils import unflatten

from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.llm_packing import (
    SimpleArGenerationMixin,
    item_token_len,
    pack_llm_conversations_for_forward,
    scatter_llm_hidden_states,
)
from ...base.sp_shard import (
    gather_sp_sharded_groups,
    modality_groups,
    pack_sp_sharded_conversations_for_forward,
    sp_varlen_row,
    split_sp_sharded_tensor,
)
from ...module_modeling_base import PretrainedOmniModule
from .configuration import Qwen3LlmConfig


class Qwen3LlmHooks(TrainingModuleMixin):
    """Packed-carrier training hooks shared by the dense and MoE Qwen3 backbones.

    Both backbones hold a ``language_model`` that takes packed ``inputs_embeds``
    and return ``hidden_states``, so the conversation walk, the SP slicing and
    the scatter back onto the carrier are identical. The MoE backbone inherits
    this mixin instead of duplicating it; only its ``forward`` and the
    Expert-Parallel plan differ.
    """

    config: "Qwen3LlmConfig"
    device: torch.device
    training: bool
    _conversation_carrier: Optional[list[list[ConversationItem]]]
    _pack_inputs_embeds_shape: Optional[torch.Tensor]
    _sp_own_len: Optional[int]

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ps = get_parallel_state()
        if ps.sp_size > 1 and ps.skip_sp_gather_between_modules:
            packed = pack_sp_sharded_conversations_for_forward(conversation_list, self.device)
            if packed is not None:
                local_embeds, attention_mask, position_ids, inputs_embeds_shape, sample_seqlens = packed
                if self.training and ps.fsdp_enabled:
                    local_embeds = _fold_fsdp_dummy_anchors(local_embeds, conversation_list)
                self._conversation_carrier = conversation_list
                self._pack_inputs_embeds_shape = inputs_embeds_shape
                self._sp_own_len = int(inputs_embeds_shape.sum().item())
                self.metric_meter_set_seqlens("forward", sample_seqlens)
                mask, pids, (cu_q, cu_k, max_q, max_k) = sp_varlen_row(
                    position_ids,
                    attention_mask,
                    self._sp_own_len,
                    pos_dim=1,
                    group=ps.sp_group,
                    sample_seqlens=sample_seqlens,
                )
                return dict(
                    inputs_embeds=local_embeds,
                    attention_mask=mask,
                    position_ids=pids,
                    cu_seq_lens_q=cu_q,
                    cu_seq_lens_k=cu_k,
                    max_length_q=max_q,
                    max_length_k=max_k,
                )
            gather_sp_sharded_groups(modality_groups(conversation_list), ps.sp_group, meta_list_keys=("deepstack",))

        inputs_embeds, attention_mask, position_ids, inputs_embeds_shape = pack_llm_conversations_for_forward(
            conversation_list, self.device
        )

        if self.training and get_parallel_state().fsdp_enabled:
            inputs_embeds = _fold_fsdp_dummy_anchors(inputs_embeds, conversation_list)

        self._conversation_carrier = conversation_list
        self._pack_inputs_embeds_shape = inputs_embeds_shape

        # Metering: this rank's OWN per-sample lengths, from the packed
        # ``position_ids``. ``OmniEnvironMeter`` sums tokens+FLOPs over the DP group
        # only, so each rank reports just its own data — NOT the module_sp peers a
        # per-module SP forward redistributes (that would over-count by ~module_sp).
        # This keeps tokens/FLOPs identical to the non-SP run for both SP-disabled
        # and per-module SP.
        (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(
            position_ids
        )
        self.metric_meter_set_seqlens(
            "forward", [int(s) for s in valid_seqlens_from_cu_seqlens(cu_seq_lens_q).tolist()]
        )

        if get_parallel_state().sp_size > 1:
            # SP input-slice: slice the (replicated) packed sample to this rank's
            # Ulysses shard (+ per-shard ``cu_seqlens``). The dataloader replicates
            # each shard across the SP group, so ``inputs_embeds`` / ``attention_mask``
            # / ``position_ids`` are the SAME on every rank. Pad them to a multiple of
            # ``sp_size``, rebuild FA varlen ``cu_seqlens`` over the padded sample (the
            # attention all-to-all reconstructs the full sequence before the kernel, so
            # mask/lengths stay full), then hand this rank only its ``1/sp_size`` chunk
            # (the full-sample ``cu_seqlens`` above are for metering / the non-SP path
            # only). ``forward_post`` all-gathers the shards back.
            group = get_parallel_state().sp_group
            self._sp_own_len = inputs_embeds.size(1)
            embeds = sp_pad(inputs_embeds, dim=1, pad_value=0)
            mask = sp_pad(attention_mask, dim=1, pad_value=1)
            pids = sp_pad(position_ids, dim=1, pad_value=0)
            tail_padding_length = pids.size(1) - self._sp_own_len
            (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(pids)
            if tail_padding_length > 0:
                cu_q = coalesce_tail_padding_cu_seqlens(cu_q, tail_padding_length)
                cu_k = cu_q
                seqlens = cu_q[1:] - cu_q[:-1]
                max_q = int(seqlens.max().item()) if seqlens.numel() else 0
                max_k = max_q
            embeds = slice_input_tensor(embeds, dim=1, padding=False, group=group)
            pids = slice_input_tensor(pids, dim=1, padding=False, group=group)
            return dict(
                inputs_embeds=embeds,
                attention_mask=mask,
                position_ids=pids,
                cu_seq_lens_q=cu_q,
                cu_seq_lens_k=cu_k,
                max_length_q=max_q,
                max_length_k=max_k,
            )
        return dict(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            **kwargs,
        )

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> Dict[str, Any]:
        hidden_states = outputs.get("hidden_states")
        ps = get_parallel_state()
        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        # The switch governs this boundary, not the path ``forward_pre`` took: a
        # batch that had to gather its modalities still hands a shard on, because
        # the consumer is the one that decides whether it wants full spans. Lengths
        # come from ``meta`` — the output is a window, so its row count cannot tell
        # the segments apart.
        item_lengths = (
            [item_token_len(item) for sample in conversation for item in sample if not item.is_dummy]
            if ps.sp_size > 1 and ps.skip_sp_gather_between_modules
            else None
        )
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None

        if ps.sp_size > 1:
            if item_lengths is not None:
                self._sp_own_len = None
                if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
                    hidden_states = hidden_states.squeeze(0)
                scatter_llm_hidden_states(
                    conversation,
                    split_sp_sharded_tensor(hidden_states, item_lengths, ps.sp_rank, ps.sp_size),
                )
                return {"conversation_list": conversation}
            # SP output-gather: all-gather Ulysses shards back to the full sequence
            # (autograd-aware; backward sums grads across the SP group), then strip
            # the SP pad tail so the packed length matches its carrier below.
            hidden_states = gather_outputs(hidden_states, gather_dim=1, group=ps.sp_group)
            hidden_states = hidden_states.narrow(1, 0, self._sp_own_len)
            self._sp_own_len = None

        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        scatter_llm_hidden_states(conversation, unflatten(hidden_states, pack_shape))
        return {"conversation_list": conversation}


class Qwen3Llm(Qwen3LlmHooks, BaseMixin, MetricMeterMixin, SimpleArGenerationMixin, PretrainedOmniModule):
    """Qwen3 backbone (no wte, no lm_head).

    Multi-modal inputs are already embedded by the sibling text encoder and live
    on the ``conversation_list`` items.  :meth:`pre_forward` concatenates every
    non-dummy item's ``value`` in order into one packed bs=1 sequence.

    ``generate()`` / inference-state reset come from :class:`SimpleArGenerationMixin`
    — shared verbatim with the Qwen3-MoE backbone (:class:`~...qwen3_moe.llm.modeling.Qwen3MoeLlm`).

    Training-graph hooks (:meth:`pre_forward` / :meth:`post_forward`), the SP
    slicing they need, and this module's FLOP meter live on the same class: the
    graph runtime only ever addresses one object per module, and an unused hook
    is simply never invoked.
    """

    config_class = Qwen3LlmConfig
    # Hidden states are a plain per-item concatenation of the carrier, so
    # ``forward_post`` can write this rank's slice back item by item.
    supports_sp_sharded_handoff = True
    base_model_prefix = "qwen3_llm"
    main_input_name = "inputs_embeds"
    _no_split_modules = Qwen3Model._no_split_modules
    supports_gradient_checkpointing = Qwen3Model.supports_gradient_checkpointing
    _supports_flash_attn = Qwen3Model._supports_flash_attn
    _supports_sdpa = Qwen3Model._supports_sdpa
    _supports_flex_attn = Qwen3Model._supports_flex_attn
    _supports_attention_backend = Qwen3Model._supports_attention_backend

    def __init__(self, config: Qwen3LlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = Qwen3Model._from_config(self.config.text_config)
        self.language_model.set_input_embeddings(nn.Identity())
        self._past_key_values: Any = None
        self._conversation_carrier: Optional[list[list[ConversationItem]]] = None
        self._pack_inputs_embeds_shape: Optional[torch.Tensor] = None
        # Active sample's pre-pad packed length. Under SP the output-gather hook
        # (``forward_sp_post``) narrows the all-gathered (padded) output back to it.
        self._sp_own_len: Optional[int] = None
        self.post_init()

    def freeze_model(self) -> None:
        """Freeze the whole backbone when ``config.freeze`` (bootstrap setups)."""
        if getattr(self.config, "freeze", False):
            self.language_model.requires_grad_(False)

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )
        return {
            "hidden_states": outputs.last_hidden_state,
            "past_key_values": outputs.past_key_values,
        }

    def estimate_flops(self, seqlens: List[int]) -> float:
        # Transformer layers only: this backbone owns no wte / lm_head (those
        # live in the text_encoder module), so we do NOT add a vocab projection.
        # fwd+bwd ⇒ 6x for the linear params, 12x for the quadratic attention.
        cfg = self.config.text_config
        hidden = cfg.hidden_size
        num_layers = cfg.num_hidden_layers
        num_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        head_dim = getattr(cfg, "head_dim", hidden // num_heads)

        # SwiGLU MLP (gate/up/down) + attention projections (q, k, v, o).
        mlp_n = hidden * cfg.intermediate_size * 3
        attn_linear_n = hidden * (num_heads * head_dim * 2 + num_kv_heads * head_dim * 2)
        dense_n = (mlp_n + attn_linear_n) * num_layers

        tokens = sum(seqlens)
        seqlen_sq = sum(s * s for s in seqlens)
        dense_flops = 6 * dense_n * tokens
        attn_flops = 12 * seqlen_sq * head_dim * num_heads * num_layers
        return (dense_flops + attn_flops) / 1e12


def _fold_fsdp_dummy_anchors(
    inputs_embeds: torch.Tensor,
    conversations: list[list[ConversationItem]],
) -> torch.Tensor:
    for sample in conversations:
        for part in sample:
            if not part.is_dummy:
                continue
            if not isinstance(part.value, torch.Tensor):
                continue
            # ``sum``, not ``mean``: a zero-row dummy slice is NaN under ``mean``.
            fake = part.value.sum().to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) * 0.0
            inputs_embeds = inputs_embeds + fake
    return inputs_embeds


__all__ = ["Qwen3Llm"]
