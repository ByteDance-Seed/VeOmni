"""DuplexOmni Thinker backbone — top-hidden trace capture + cross-tick live KV-Cache."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ....utils.conversation import ConversationItem
from ...qwen3omni.llm.modeling import (
    THINKER_EMBED,
    THINKER_HIDDEN,
    Qwen3OmniLlm,
    pack_qwen3omni_conversations_for_forward,
)
from ..carrier import is_thinker_input
from .configuration import DuplexOmniLlmConfig


class DuplexOmniLlm(Qwen3OmniLlm):
    """DuplexOmni Thinker MoE backbone.

    Two key extensions over :class:`Qwen3OmniLlm`:

    1. **Top-hidden trace capture (Training & Inference)**:
       When ``config.use_top_hidden=True`` (DuplexOmni default), the backbone
       captures ``(inputs_embeds.detach(), last_hidden_state.detach())`` — the
       final post-RMSNorm Thinker hidden state matching upstream
       ``Qwen3OmniE2EModel`` and vLLM's ``sample_hidden_states`` — without
       paying memory to retain all intermediate layer hidden states. Works
       identically under Ulysses SP (``sp_size > 1``), ``skip_sp_gather_between_modules``,
       FSDP2, MoE EP, and gradient checkpointing.
    2. **Cross-tick persistent live KV-Cache (Tick-Driven Inference)**:
       Maintains ``self._past_key_values``, ``self._next_position``, and
       ``self._prefilled_item_count`` across 480 ms ticks so each new tick
       prefills ONLY its newly appended user slice + ``<|im_start|>assistant\\n``
       prompt into the live cache — zero full-history recomputation!
       :meth:`flush_thinker_states` flushes the training-aligned current
       assistant slice ``(thinker_embed, thinker_top_hidden)`` matching upstream
       ``server_thinker.py`` (``text_embeds[:-1]`` paired with ``reply_hidden[1:]``).
    """

    config_class = DuplexOmniLlmConfig

    def __init__(self, config: DuplexOmniLlmConfig):
        super().__init__(config)
        self._prefilled_item_count: int = 0
        self._tick_prefill_done: bool = False
        # Per-tick assistant conditioning buffers (only for the current tick's assistant turn).
        self._tick_assistant_embeds: List[torch.Tensor] = []
        self._tick_assistant_hiddens: List[torch.Tensor] = []
        self._pending_input_embeds: Optional[torch.Tensor] = None

    def reset_global_inference_state(self) -> None:
        super().reset_global_inference_state()
        self._prefilled_item_count = 0
        self._tick_prefill_done = False
        self._tick_assistant_embeds = []
        self._tick_assistant_hiddens = []

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        # Keep `_past_key_values`, `_next_position`, and `_prefilled_item_count` LIVE!
        self._tick_prefill_done = False
        self._tick_assistant_embeds = []
        self._tick_assistant_hiddens = []

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # When `use_top_hidden=True`, we do not need the interior layer stack;
        # `outputs["hidden_states"]` is already the post-RMSNorm top hidden state.
        need_all_hidden = output_hidden_states and not self.config.use_top_hidden
        out = super().forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=need_all_hidden,
            **kwargs,
        )
        if self.config.collect_thinker_states and self.config.use_top_hidden:
            # Attach detached input embeddings and post-RMSNorm top hidden state
            # so `forward_post` scatters/gathers them identically under SP & FSDP2.
            out["_duplex_input_embeds"] = inputs_embeds.detach()
            out["_duplex_top_hidden"] = out["hidden_states"].detach()
        return out

    def _thinker_traces(self, outputs: Dict[str, Any]) -> tuple:
        if not self.config.collect_thinker_states:
            return ()
        if self.config.use_top_hidden:
            embed_trace = outputs.pop("_duplex_input_embeds", None)
            top_hidden = outputs.pop("_duplex_top_hidden", None)
            if embed_trace is None or top_hidden is None:
                raise RuntimeError(
                    "duplexomni_llm: collect_thinker_states=True and use_top_hidden=True, but "
                    "`_duplex_input_embeds` / `_duplex_top_hidden` were not produced by forward()."
                )
            return (embed_trace, top_hidden)
        return super()._thinker_traces(outputs)

    def _advance_position_ids(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Offset packed 3D TMRoPE positions by ``self._next_position`` for incremental ticks."""
        if self._next_position == 0.0:
            return position_ids
        return position_ids + self._next_position

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del generation_kwargs, kwargs
        if not conversation_list:
            raise ValueError("duplexomni_llm: empty conversation_list in generate()")

        collect = self.config.collect_thinker_states

        if not self._tick_prefill_done:
            # Incremental prefill: pack ONLY the thinker-input items appended since the
            # previous tick (excluding transient `output` rows such as Talker RVQ codes).
            new_slice_items = [
                item
                for item in conversation_list[self._prefilled_item_count :]
                if is_thinker_input(item) and item.type != "output"
            ]
            if not new_slice_items:
                raise RuntimeError("duplexomni_llm: no newly appended items to prefill for this tick.")

            packed = pack_qwen3omni_conversations_for_forward(
                [new_slice_items],
                self.device,
                self._spatial_merge_size,
                self.config.position_id_per_seconds,
            )
            position_ids = self._advance_position_ids(packed["position_ids"])

            # Only pass varlen cu_seq_lens when starting from an empty KV-Cache;
            # on incremental ticks with a live KV-Cache, query length < key length,
            # so standard causal cached attention is used.
            extra_kwargs: Dict[str, Any] = {}
            if self._past_key_values is None:
                extra_kwargs.update(
                    cu_seq_lens_q=packed["cu_seq_lens"],
                    cu_seq_lens_k=packed["cu_seq_lens"],
                    max_length_q=packed["max_length"],
                    max_length_k=packed["max_length"],
                )

            outputs = self.forward(
                inputs_embeds=packed["inputs_embeds"],
                attention_mask=None,
                position_ids=position_ids,
                visual_pos_masks=packed["visual_pos_masks"],
                deepstack_visual_embeds=packed["deepstack_visual_embeds"],
                past_key_values=self._past_key_values,
                use_cache=True,
                output_hidden_states=collect and not self.config.use_top_hidden,
                **extra_kwargs,
            )

            self._past_key_values = outputs["past_key_values"]
            self._next_position = float(position_ids.max().item()) + 1.0
            self._tick_prefill_done = True
            self._tick_assistant_embeds = []
            self._tick_assistant_hiddens = []

            if collect:
                # Extract the trailing `<|im_start|>assistant\n` prefix from the prefilled chunk.
                # Its length is the token length of the final `role="assistant"` prompt item.
                prefix_len = 0
                for item in reversed(new_slice_items):
                    if is_thinker_input(item) and item.role == "assistant":
                        prefix_len += int(item.value.shape[0])
                    else:
                        break
                if prefix_len > 0:
                    prefill_embeds = packed["inputs_embeds"][:, -prefix_len:, :].detach()
                    prefill_hidden = (
                        outputs["hidden_states"][:, -prefix_len:, :].detach()
                        if self.config.use_top_hidden
                        else outputs["all_hidden_states"][self.config.accept_hidden_layer][:, -prefix_len:, :].detach()
                    )
                    self._tick_assistant_embeds.append(prefill_embeds)
                    self._tick_assistant_hiddens.append(prefill_hidden)

            # Record prefill cursor BEFORE appending the transient `output` item.
            self._prefilled_item_count = len(conversation_list)
            conversation_list.append(
                ConversationItem(
                    type="output",
                    value=self._tail_hidden_from_forward(outputs["hidden_states"]),
                    role="assistant",
                )
            )
            return {"conversation_list": conversation_list}

        # Autoregressive decode step inside the current tick.
        tail_part = conversation_list[-1]
        assert tail_part.type == "output"
        inputs_embeds = tail_part.value[-1:].to(self.device).unsqueeze(0)
        position_ids = torch.full((3, 1, 1), self._next_position, dtype=torch.float, device=self.device)
        outputs = self.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            position_ids=position_ids,
            past_key_values=self._past_key_values,
            use_cache=True,
            output_hidden_states=collect and not self.config.use_top_hidden,
        )
        if collect:
            step_hidden = (
                outputs["hidden_states"].detach()
                if self.config.use_top_hidden
                else outputs["all_hidden_states"][self.config.accept_hidden_layer].detach()
            )
            self._tick_assistant_embeds.append(inputs_embeds.detach())
            self._tick_assistant_hiddens.append(step_hidden)

        self._past_key_values = outputs["past_key_values"]
        self._next_position += 1.0
        conversation_list.append(
            ConversationItem(
                type="output",
                value=self._tail_hidden_from_forward(outputs["hidden_states"]),
                role="assistant",
            )
        )
        return {"conversation_list": conversation_list}

    def flush_thinker_states(
        self, conversation_list: Optional[List[ConversationItem]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        """Flush the current tick's training-aligned assistant `(thinker_embed, thinker_hidden)`.

        Matches upstream ``_build_talker_assistant_scaffold`` (``assist[:-1]``):
        * Prefill recorded the ``<|im_start|>assistant\\n`` prefix embeds & hiddens.
        * Each subsequent AR decode step recorded the previously sampled token's
          embed & post-RMSNorm top hidden state.
        * The final stop token (``<|im_end|>``) was sampled by ``text_encoder``
          and NOT fed back into the LLM, so the concatenated buffer is already
          ``[start, end - 1)`` (omitting the final token) — exactly matching
          upstream training and ``server_thinker._training_aligned_top_hidden_and_embed``!
        """
        del kwargs
        if not self.config.collect_thinker_states:
            raise RuntimeError("duplexomni_llm: flush_thinker_states ran with collect_thinker_states=False.")
        if not self._tick_assistant_embeds or not self._tick_assistant_hiddens:
            raise RuntimeError("duplexomni_llm: flush_thinker_states found no cached assistant states for this tick.")
        thinker_embed = torch.cat(self._tick_assistant_embeds, dim=1)
        thinker_hidden = torch.cat(self._tick_assistant_hiddens, dim=1)

        # Advance `_prefilled_item_count` past already-prefilled assistant items,
        # stopping BEFORE any un-fed closing token (`_duplex_unprefilled_closing`)
        # so the next tick's incremental prefill feeds that closing token into the
        # live Thinker KV-Cache (exact equivalence with full-history recomputation).
        if conversation_list is not None:
            cursor = len(conversation_list)
            while cursor > 0 and conversation_list[cursor - 1].meta.get("_duplex_unprefilled_closing"):
                cursor -= 1
            self._prefilled_item_count = cursor

        # Reset ONLY per-tick buffers; keep `_past_key_values` and `_next_position` LIVE!
        self._tick_prefill_done = False
        self._tick_assistant_embeds = []
        self._tick_assistant_hiddens = []
        return {"thinker_embed": thinker_embed, "thinker_hidden": thinker_hidden}


__all__ = ["DuplexOmniLlm", "THINKER_EMBED", "THINKER_HIDDEN"]
