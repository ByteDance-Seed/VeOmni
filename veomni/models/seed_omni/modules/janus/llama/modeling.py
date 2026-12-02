"""Janus LLaMA backbone (no wte / lm_head).

``JanusLlama(InferenceMixin, PretrainedOmniModule)`` — patched
``LlamaModel`` with ``embed_tokens = Identity``; ``inputs_embeds`` come from
the text-encoder node.  The conversation carrier and FSDP dummy anchors are
handled in ``accelerated.py``.

Multi-modal embedding concatenation
-----------------------------------
:meth:`pre_forward` concatenates each sample's embedded conversation items
into one packed sequence (``bs=1``), builds per-sample ``position_ids``
(``range(0, len)`` per sample), and precomputes Flash-Attention varlen
kwargs (``cu_seq_lens_*`` / ``max_length_*``) for the patched LLaMA
backbone.  :meth:`post_forward` unpacks ``hidden_states`` back to
right-padded ``(B, T, D)`` for the decode heads.

Sequence parallelism
--------------------
``forward`` is SP-unaware — it computes on whatever (already-sliced) sequence
it is handed. SP is driven OUTSIDE the model (classic single-pass Ulysses): when
``sp_size > 1`` the accelerated ``TrainingMixin``'s ``forward_pre`` hook slices
the (replicated) concatenated sample to this rank's ``1/sp_size`` shard (rebuilding
the varlen ``cu_seqlens``), ``forward`` runs once (its attention all-to-alls
over the SP group internally), and the ``forward_post`` hook all-gathers the
shards back to the full sequence on every rank (both in ``accelerated.py``,
each gated on ``sp_size > 1``). The rest of ``forward_post`` (the unpack /
scatter) then runs SP-agnostically on the full data.

Connection outputs
------------------
``hidden_states``  — final LLaMA hidden states ``(B, T, D)``.  CE / sampling
                     live in the head modules.
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad
from veomni.models.transformers.llama.modeling_llama import LlamaModel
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
from ...base.llm_packing import pack_llm_conversations_for_forward, scatter_llm_hidden_states
from ...module_modeling_base import PretrainedOmniModule
from .configuration import JanusLlamaConfig


class InferenceMixin:
    """FSM ``generate`` (with classifier-free guidance) — HF ``GenerationMixin`` analog.

    Listed *before* :class:`~...module_modeling_base.PretrainedOmniModule` in
    :class:`JanusLlama`'s bases: ``PretrainedOmniModule`` ships no-op
    ``reset_local_inference_state`` / ``reset_global_inference_state`` defaults
    (kept as a safety net for modules that don't need real inference state),
    and MRO resolves left-to-right — put second, those no-ops would shadow the
    real implementations below.
    """

    def reset_local_inference_state(self) -> None:
        self._cfg_active = False
        self._uncond_past_key_values = None

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()
        self._past_key_values = None

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if get_parallel_state().sp_size > 1:
            raise ValueError(
                "JanusLlama.generate feeds the full prompt to the backbone, which conflicts with "
                "Ulysses sequence parallelism (attention expects this rank's shard); run inference "
                "with sp_size=1."
            )
        if self._past_key_values is None:
            inputs_embeds, attention_mask, position_ids, _ = pack_llm_conversations_for_forward(
                [conversation_list], self.device
            )
            (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(
                position_ids
            )

            outputs = self.forward(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=self._past_key_values,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
                use_cache=True,
            )
            self._past_key_values = outputs["past_key_values"]

            hidden_states = outputs["hidden_states"]
            conversation_list.append(
                ConversationItem(
                    type="output",
                    value=self._tail_hidden_from_forward(hidden_states),
                    role="assistant",
                )
            )
            return {"conversation_list": conversation_list}
        # The tail row carries the embedding of the last token, whatever its type:
        # an ``output`` row holds a token the model just sampled (or the hidden
        # state priming the cache), and a ``text`` row holds the ``<boi>`` embed
        # that opens an image span. Both are consumed the same way -- one token's
        # embedding, re-fed through the backbone -- so the type is not a contract
        # here. ``value[-1:]`` is the only thing read.
        tail_part = conversation_list[-1]
        if tail_part.value is None:
            raise ValueError(
                f"JanusLlama.generate expects the conversation tail to hold embeddings; got type={tail_part.type!r}."
            )

        cfg_uncond_inputs_embeds = tail_part.meta.pop("cfg_uncond_inputs_embeds", None)
        if cfg_uncond_inputs_embeds is not None and not self._cfg_active:
            uncond = cfg_uncond_inputs_embeds.to(self.device)
            if uncond.dim() == 2:
                uncond = uncond.unsqueeze(0)
            uncond_out = self.forward(
                inputs_embeds=uncond,
                attention_mask=None,
                past_key_values=None,
                use_cache=True,
            )
            self._uncond_past_key_values = uncond_out["past_key_values"]
            self._cfg_active = True
        elif tail_part.meta.get("collapse_cfg", False):
            self._uncond_past_key_values = None
            self._cfg_active = False

        inputs_embeds: torch.Tensor = tail_part.value[-1:].to(self.device)
        inputs_embeds = inputs_embeds.unsqueeze(0)

        if self._cfg_active:
            cond_out = self.forward(
                inputs_embeds=inputs_embeds,
                attention_mask=None,
                past_key_values=self._past_key_values,
                use_cache=True,
            )
            uncond_out = self.forward(
                inputs_embeds=inputs_embeds,
                attention_mask=None,
                past_key_values=self._uncond_past_key_values,
                use_cache=True,
            )
            self._past_key_values = cond_out["past_key_values"]
            self._uncond_past_key_values = uncond_out["past_key_values"]
            hidden_states = torch.cat([cond_out["hidden_states"], uncond_out["hidden_states"]], dim=0)
        else:
            outputs = self.forward(
                inputs_embeds=inputs_embeds,
                attention_mask=None,
                past_key_values=self._past_key_values,
                use_cache=True,
            )
            self._past_key_values = outputs["past_key_values"]
            hidden_states = outputs["hidden_states"]

        conversation_list.append(
            ConversationItem(
                type="output",
                value=self._tail_hidden_from_forward(hidden_states),
                role="assistant",
            )
        )
        return {"conversation_list": conversation_list}

    @staticmethod
    def _tail_hidden_from_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the last-token hidden state as ``[B, 1, H]`` for VQVAE sampling."""
        if hidden_states.dim() == 3:
            return hidden_states[:, -1:, :].contiguous()
        if hidden_states.dim() == 2:
            return hidden_states.unsqueeze(1).contiguous()
        raise TypeError(f"Unexpected hidden_states shape: {tuple(hidden_states.shape)}")


class JanusLlama(BaseMixin, TrainingModuleMixin, MetricMeterMixin, InferenceMixin, PretrainedOmniModule):
    """LLaMA backbone (no wte, no lm_head).

    Multi-modal inputs are already embedded by the sibling encoder modules
    (text wte / SigLIP / VQVAE) and live on the ``conversation_list`` items.
    :meth:`pre_forward` simply **concatenates** every non-dummy item's
    ``value`` in order into one packed bs=1 sequence — there is no
    ``masked_scatter`` and no placeholder-token mask.  ``inputs_embeds`` is
    required; this module never falls back to an ``embed_tokens`` lookup.
    """

    config_class = JanusLlamaConfig
    base_model_prefix = "janus_llama"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["LlamaDecoderLayer"]
    # Inner ``language_model`` is VeOmni's patched ``LlamaModel`` (fused ops + SP).
    supports_gradient_checkpointing = True
    # The backbone runs through VeOmni's patched attention, which takes the
    # selected backend explicitly; HF gates each spelling on these flags.
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True

    def __init__(self, config: JanusLlamaConfig):
        super().__init__(config)
        self.config = config
        self.language_model = LlamaModel._from_config(self.config.text_config)
        # Drop the embed_tokens parameters — owned by sibling TextEncoder.
        self.language_model.set_input_embeddings(nn.Identity())

        self._cfg_active: bool = False
        self._past_key_values: Any = None
        self._uncond_past_key_values: Any = None
        self.post_init()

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


class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks — depends on :class:`JanusLlama` modeling APIs."""

    config: JanusLlamaConfig
    device: torch.device
    training: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Optional[list[list[ConversationItem]]] = None
        self._pack_inputs_embeds_shape: Optional[torch.Tensor] = None
        # Active sample's pre-pad packed length. Under SP the output-gather hook
        # (``forward_sp_post``) narrows the all-gathered (padded) output back to it.
        self._sp_own_len: Optional[int] = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        inputs_embeds, attention_mask, position_ids, inputs_embeds_shape = pack_llm_conversations_for_forward(
            conversation_list, self.device
        )

        if self.training and get_parallel_state().fsdp_enabled:
            inputs_embeds = _fold_fsdp_dummy_anchors(inputs_embeds, conversation_list)

        self._conversation_carrier = conversation_list
        self._pack_inputs_embeds_shape = inputs_embeds_shape

        # Metering: this rank's OWN per-sample lengths, from the packed
        # ``position_ids``. ``OmniEnvironMeter`` sums tokens+FLOPs over the DP group
        # only, so each rank must report just its own data — NOT the module_sp peers
        # a per-module SP forward redistributes (that would over-count by
        # ~module_sp). This keeps tokens/FLOPs identical to the non-SP run for both
        # SP-disabled and per-module SP.
        (cu_seq_lens_q, cu_seq_lens_k), (max_length_q, max_length_k) = prepare_fa_kwargs_from_position_ids(
            position_ids
        )
        self.metric_meter_set_seqlens(
            # Metering runs before SP padding, so this sample has no pad tail to
            # exclude; passing 0 keeps a legitimate one-token final sample from
            # being dropped as presumed padding.
            "forward",
            [int(s) for s in valid_seqlens_from_cu_seqlens(cu_seq_lens_q, tail_padding_length=0).tolist()],
        )

        if get_parallel_state().sp_size > 1:
            # SP input-slice: slice the (replicated) packed sample to this rank's
            # Ulysses shard (+ per-shard ``cu_seqlens``). The dataloader replicates
            # each shard across the SP group, so ``inputs_embeds`` / ``attention_mask``
            # / ``position_ids`` are the SAME on every rank. Pad them to a multiple of
            # ``sp_size``, rebuild FA varlen ``cu_seqlens`` over the padded sample,
            # then hand this rank only its ``1/sp_size`` chunk (the full-sample
            # ``cu_seqlens`` above are for metering / the non-SP path only).
            # ``forward_post`` all-gathers the shards back.
            group = get_parallel_state().sp_group
            self._sp_own_len = inputs_embeds.size(1)
            embeds = sp_pad(inputs_embeds, dim=1, pad_value=0)
            mask = sp_pad(attention_mask, dim=1, pad_value=1)
            pids = sp_pad(position_ids, dim=1, pad_value=0)
            (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(pids)
            # Zero-padded ``position_ids`` make each padding token its own
            # single-token segment; coalesce them into one tail block, which is
            # what the collator and the Qwen3 SP path do. Ascend's
            # ``npu_fusion_attention`` can fault on the uncoalesced form.
            tail_padding_length = pids.size(1) - self._sp_own_len
            cu_q = coalesce_tail_padding_cu_seqlens(cu_q, tail_padding_length=tail_padding_length)
            cu_k = coalesce_tail_padding_cu_seqlens(cu_k, tail_padding_length=tail_padding_length)
            if tail_padding_length > 0:
                # ``max_length_*`` came from the pre-coalesce segments and can
                # exceed the padded length the kernel is handed once the tail is
                # folded; recompute it from the coalesced lengths. Without this a
                # packed sample whose longest segment sits in the padding raises
                # ``cu_seqlens must run from 0 to <sliced len>``.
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

        if get_parallel_state().sp_size > 1:
            # SP output-gather: all-gather Ulysses shards back to the full sequence
            # (autograd-aware; backward sums grads across the SP group), then strip
            # the SP pad tail so the packed length matches its carrier below.
            hidden_states = gather_outputs(hidden_states, gather_dim=1, group=get_parallel_state().sp_group)
            hidden_states = hidden_states.narrow(1, 0, self._sp_own_len)

        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None

        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states.squeeze(0)
        scatter_llm_hidden_states(conversation, unflatten(hidden_states, pack_shape))
        return {"conversation_list": conversation}


class MeterMixin(MetricMeterMixin):
    """Per-module training meter for the Janus LLaMA backbone (transformer layers only)."""

    config: JanusLlamaConfig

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
            fake = part.value.mean().to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) * 0.0
            inputs_embeds = inputs_embeds + fake
    return inputs_embeds


__all__ = ["InferenceMixin", "JanusLlama"]
