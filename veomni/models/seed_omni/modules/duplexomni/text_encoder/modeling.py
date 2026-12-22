"""DuplexOmni ``TextEncoder`` — time-sliced ChatML templating + incremental tick AR."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ......data.seed_omni.utils.duplex_time_slice import parse_assistant_slice_content
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import post_forward, pre_forward
from ....utils.conversation import ConversationItem, maybe_merge_outputs
from ...qwen3omni.text_encoder.modeling import (
    SIGNAL_TEXT_DONE,
    TALKER_PROMPT,
    Qwen3OmniTextEncoder,
    talker_prompt_segments,
    talker_supervised_mask,
)
from ..carrier import (
    DUPLEX_CONTROL_SIGNALS_KEY,
    DUPLEX_ENCODED_FLAG,
    PromptSegment,
    extract_assistant_total_count,
    is_thinker_input,
)
from .chat_template import DuplexOmniChatTemplate
from .configuration import DuplexOmniTextEncoderConfig
from .processing import DuplexOmniTextEncoderPreprocessor


class DuplexOmniTextEncoder(Qwen3OmniTextEncoder):
    """DuplexOmni thinker text encoder.

    * **Training**: inherits ``Qwen3OmniTextEncoder``'s exact encode/decode +
      Ulysses SP + FSDP2 hooks, adding ``assistant_total_count`` to
      ``talker_prompt`` so truncation-safe assistant-turn alignment matches
      upstream ``Qwen3OmniE2EModel``.
    * **Tick-Driven Inference**: supports multi-tick live KV-cache streaming.
      On each new tick, :meth:`_encode_incremental_tick` tokenizes/embeds ONLY
      the newly appended unencoded items (never re-encoding history), runs AR
      token generation until ``<|im_end|>`` / EOS, parses structured duplex
      control signals (``[THINK]``, ``[WAIT]``, ``[STOP]``) into
      ``ctx[DUPLEX_CONTROL_SIGNALS_KEY]``, and seals the assistant turn cleanly
      for the next tick.
    """

    config_class = DuplexOmniTextEncoderConfig
    preprocessor_class = DuplexOmniTextEncoderPreprocessor

    def __init__(self, config: DuplexOmniTextEncoderConfig):
        super().__init__(config)
        self._tick_prompt_input_ids: Optional[torch.Tensor] = None
        self._tick_prompt_segments: List[PromptSegment] = []
        self._tick_prompt_supervised: Optional[torch.Tensor] = None
        self._tick_encoded: bool = False
        self._tick_generated_token_ids: List[int] = []
        self._tick_prefix_token_ids: Optional[torch.Tensor] = None
        self._assistant_total_counts: Optional[list[Optional[int]]] = None

    def reset_global_inference_state(self) -> None:
        super().reset_global_inference_state()
        self._tick_prompt_input_ids = None
        self._tick_prompt_segments = []
        self._tick_prompt_supervised = None
        self._tick_encoded = False
        self._tick_generated_token_ids = []
        self._tick_prefix_token_ids = None

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._tick_encoded = False
        self._tick_generated_token_ids = []
        self._tick_prefix_token_ids = None

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = DuplexOmniChatTemplate(
            tokenizer, add_speech_system_prompt=self.config.add_speech_system_prompt
        )

    def talker_prompt_payload(
        self,
        input_ids: torch.Tensor,
        segments: List[PromptSegment],
        supervised: torch.Tensor,
        tts_embeds: Optional[torch.Tensor] = None,
        *,
        assistant_total_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload = super().talker_prompt_payload(input_ids, segments, supervised, tts_embeds=tts_embeds)
        if assistant_total_count is not None:
            payload["assistant_total_count"] = int(assistant_total_count)
        return payload

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: Optional[list[list[ConversationItem]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if self.config.publish_talker_prompt:
            self._assistant_total_counts = [
                extract_assistant_total_count(sample) for sample in (conversation_list or [])
            ]
        return super().encode_pre(conversation_list, **kwargs)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> Dict[str, Any]:
        counts = self._assistant_total_counts
        self._assistant_total_counts = None
        result = super().encode_post(**outputs)
        if counts is not None:
            for sample, count in zip(result["conversation_list"], counts, strict=True):
                if count is None:
                    continue
                for item in sample:
                    if TALKER_PROMPT in item.meta:
                        item.meta[TALKER_PROMPT]["assistant_total_count"] = int(count)
                        break
        return result

    def _encode_incremental_tick(self, conversation_list: List[ConversationItem]) -> Dict[str, Any]:
        """Tokenize (if raw str) and embed ONLY newly appended unencoded items for this tick."""
        new_items = [
            item
            for item in conversation_list
            if is_thinker_input(item) and item.type != "output" and not item.meta.get(DUPLEX_ENCODED_FLAG)
        ]
        # Tokenize any raw string text items (e.g., appended by tick driver).
        for item in new_items:
            if item.type == "text" and isinstance(item.value, str):
                tok = self._chat_template.tokenizer(item.value, add_special_tokens=False)
                ids = torch.tensor(tok["input_ids"], dtype=torch.long)
                item.value = ids
                item.meta["_omni_token_len"] = int(ids.numel())

        # Record token-level view for this tick before embedding replaces token ids.
        tick_ids = self._chat_template.pack_talker_input_ids(new_items)
        tick_segments = talker_prompt_segments(new_items)
        tick_supervised = talker_supervised_mask(new_items)

        # Remember the trailing `<|im_start|>assistant\n` token ids for assistant-slice alignment.
        im_start_id = self._chat_template.im_start_token_id
        im_start_hits = torch.nonzero(tick_ids == im_start_id, as_tuple=False).reshape(-1)
        if im_start_hits.numel() > 0:
            last_start = int(im_start_hits[-1].item())
            self._tick_prefix_token_ids = tick_ids[last_start:].clone()
        else:
            self._tick_prefix_token_ids = tick_ids.clone()

        self._tick_prompt_input_ids = tick_ids
        self._tick_prompt_segments = tick_segments
        self._tick_prompt_supervised = tick_supervised

        # Embed only newly appended text items.
        text_items = [item for item in new_items if item.type == "text"]
        if text_items:
            token_chunks = [item.value.reshape(-1) for item in text_items]
            lengths = [int(t.numel()) for t in token_chunks]
            flat_ids = torch.cat(token_chunks, dim=0).to(self.device)
            embeds = self.encode(flat_ids)["inputs_embeds"]
            for item, chunk in zip(text_items, torch.split(embeds, lengths, dim=0), strict=True):
                item.value = chunk
                item.meta[DUPLEX_ENCODED_FLAG] = True

        self._prompt_encoded = True
        self._tick_encoded = True
        self._text_token_cache = []
        self._tick_generated_token_ids = []
        return {"conversation_list": conversation_list}

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if not conversation_list:
            raise ValueError("duplexomni_text_encoder: empty conversation_list in generate()")

        if not self._tick_encoded:
            return self._encode_incremental_tick(conversation_list)

        tail = conversation_list[-1]
        if tail.type == "output":
            outputs: Dict[str, Any] = {"conversation_list": conversation_list}
            hidden_states = tail.value
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
            sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
            output_token_id = self._sample_token(hidden_states, **sampling)
            self._text_token_cache.append(output_token_id)
            self._tick_generated_token_ids.append(output_token_id)
            input_ids = self._token_id_tensor(output_token_id)
            inputs_embeds = self.encode(input_ids)["inputs_embeds"]

            tail.value = inputs_embeds

            max_tick_tokens = (generation_kwargs or {}).get("max_tick_tokens")
            hit_stop = output_token_id in (self._chat_template.eos_token_id, self._chat_template.im_end_token_id)
            hit_budget = max_tick_tokens is not None and len(self._tick_generated_token_ids) >= int(max_tick_tokens)

            if hit_stop or hit_budget:
                # Decode generated reply (excluding trailing stop token) and parse duplex controls.
                gen_ids = list(self._tick_generated_token_ids)
                if gen_ids and gen_ids[-1] in (self._chat_template.eos_token_id, self._chat_template.im_end_token_id):
                    text_ids = gen_ids[:-1]
                else:
                    text_ids = gen_ids
                decoded_text = self._chat_template.tokenizer.decode(text_ids) if text_ids else ""
                signals = parse_assistant_slice_content(decoded_text)

                # Separate the already-prefilled assistant output row (if any) from the
                # final un-fed token (`tail`) so `DuplexOmniLlm`'s next-tick incremental
                # prefill feeds `tail` into the live Thinker KV-Cache (exact equivalence
                # with full-history recomputation!).
                if len(conversation_list) >= 2 and conversation_list[-2].type == "output":
                    conversation_list[-2].type = "text"
                    conversation_list[-2].role = "assistant"
                    conversation_list[-2].meta[DUPLEX_ENCODED_FLAG] = True

                tail.type = "text"
                tail.role = "assistant"
                tail.meta[DUPLEX_ENCODED_FLAG] = True
                tail.meta["_duplex_unprefilled_closing"] = True

                outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
                outputs[DUPLEX_CONTROL_SIGNALS_KEY] = signals
                outputs["generated"] = {
                    "type": "text",
                    "value": decoded_text,
                    "meta": {"duplex_control_signals": signals, "token_ids": gen_ids},
                }
                self._text_token_cache = []
            else:
                maybe_merge_outputs(conversation_list)
            return outputs

        raise ValueError(f"duplexomni_text_encoder: invalid conversation tail type: {tail.type!r}")

    def flush_talker_prompt(self, **kwargs: Any) -> Dict[str, Any]:
        """Hand the Talker the current tick's token view and reset per-tick text state."""
        del kwargs
        chat_template = self._chat_template
        if chat_template is None:
            raise RuntimeError("duplexomni_text_encoder: tokenizer must be attached before flush_talker_prompt.")
        if self._tick_prompt_input_ids is None:
            raise RuntimeError("duplexomni_text_encoder: flush_talker_prompt ran before tick prompt encoding.")

        payload = self.talker_prompt_payload(
            self._tick_prompt_input_ids,
            self._tick_prompt_segments,
            self._tick_prompt_supervised,
        )
        payload["tick_prefix_token_ids"] = self._tick_prefix_token_ids
        payload["tick_generated_token_ids"] = list(self._tick_generated_token_ids)

        # Ready for the next tick while preserving global session state.
        self._tick_encoded = False
        self._tick_prompt_input_ids = None
        self._tick_prompt_segments = []
        self._tick_prompt_supervised = None
        self._tick_generated_token_ids = []
        self._tick_prefix_token_ids = None
        return {"talker_prompt": payload}


__all__ = ["DuplexOmniTextEncoder", "SIGNAL_TEXT_DONE"]
