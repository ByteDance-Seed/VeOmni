from typing import Any, Dict, List, Optional

import torch

from veomni.distributed.parallel_state import get_parallel_state
from veomni.distributed.sequence_parallel import gather_outputs, slice_input_tensor, sp_pad

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import post_forward, pre_forward
from ....utils.conversation import ConversationItem, maybe_merge_outputs
from ...text_encoder.modeling import TextEncoder
from ..packing import (
    PACKED_FEATURES,
    ensure_packed_batch_dim,
    shift_packed_labels,
)
from .chat_template import Qwen3VLChatTemplate
from .configuration import Qwen3VLTextEncoderConfig
from .processing import Qwen3VLTextEncoderPreprocessor


SIGNAL_TEXT_DONE = "text_done"


class Qwen3VLTextEncoder(TextEncoder):
    """Qwen3-VL ``TextEncoder`` — ChatML templating + tokenize + wte / lm_head.

    Image / video items (already carrying merged vision embeds from
    ``qwen3vl_vision``) pass through ``encode`` untouched: they keep their
    ``(N, D)`` value, get wrapped by ``<|vision_start|>`` / ``<|vision_end|>``
    text rows, and the backbone splices them in by segment order. Only ``text``
    rows are tokenized and embedded here. The ChatML ``generate`` FSM
    (autoregression keyed on eos / ``<|im_end|>``) is Qwen3-VL-specific; the
    conversation and packed training hooks plus the SP slicing they need come
    from the shared text-encoder base and this class.
    """

    config_class = Qwen3VLTextEncoderConfig
    preprocessor_class = Qwen3VLTextEncoderPreprocessor

    def __init__(self, config: Qwen3VLTextEncoderConfig):
        super().__init__(config)
        self._pack_sp_own_len: Optional[int] = None

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._chat_template = Qwen3VLChatTemplate(tokenizer)

    def generate(
        self,
        conversation_list: Optional[List[ConversationItem]] = None,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        tail = conversation_list[-1]
        if not self._prompt_encoded:
            # First step: the request was already templated + tokenized by the
            # inference CPU preprocessor (run before the FSM), so just embed + scatter.
            return self._encode_prompt(conversation_list)

        if tail.type == "output":
            outputs: Dict[str, Any] = {"conversation_list": conversation_list}
            hidden_states = tail.value
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
            sampling = self._extract_sampling_kwargs(generation_kwargs, 1.0, 1.0, {})
            output_token_id = self._sample_token(hidden_states, **sampling)
            self._text_token_cache.append(output_token_id)
            input_ids = self._token_id_tensor(output_token_id)
            inputs_embeds = self.encode(input_ids)["inputs_embeds"]

            tail.value = inputs_embeds
            maybe_merge_outputs(conversation_list)

            if output_token_id in (self._chat_template.eos_token_id, self._chat_template.im_end_token_id):
                outputs[FSM_SIGNAL_KEY] = SIGNAL_TEXT_DONE
                outputs["generated"] = self._flush_text_generated(conversation_list)
            return outputs

        raise ValueError(f"Invalid conversation tail type: {tail.type}")

    @pre_forward("pack_encode")
    def pack_encode_pre(
        self,
        packed_input_ids: Optional[torch.Tensor] = None,
        packed_cu_seqlens: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if packed_input_ids is None:
            raise ValueError("Qwen3-VL text encoder pack_encode: packed_input_ids is required.")
        input_ids = packed_input_ids.reshape(-1).to(device=self.device, non_blocking=True)
        # Metering: per-sample packed lengths from the collator's `cu_seqlens`, so
        # this module reports the same sample count as the backbone — the meter
        # pairs the two when deciding which module's lengths drive multi-source
        # accounting. Stashed BEFORE the SP slice below.
        if packed_cu_seqlens is not None:
            cu = packed_cu_seqlens.reshape(-1)
            lengths = [int(s) for s in (cu[1:] - cu[:-1]).tolist()]
        else:
            lengths = [int(input_ids.numel())]
        self.metric_meter_set_seqlens("pack_encode", lengths)
        if get_parallel_state().sp_size > 1:
            self._pack_sp_own_len = int(input_ids.size(0))
            input_ids = sp_pad(input_ids, dim=0, pad_value=0)
            input_ids = slice_input_tensor(input_ids, dim=0, padding=False, group=get_parallel_state().sp_group)
        return {"input_ids": input_ids}

    def pack_encode(self, input_ids: torch.Tensor, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        out = self.encode(input_ids=input_ids)
        embeds = out["inputs_embeds"]
        return {PACKED_FEATURES: ensure_packed_batch_dim(embeds)}

    @post_forward("pack_encode")
    def pack_encode_post(self, packed_features: torch.Tensor, **outputs: Any) -> Dict[str, Any]:
        del outputs
        if get_parallel_state().sp_size > 1:
            packed_features = gather_outputs(packed_features, gather_dim=1, group=get_parallel_state().sp_group)
            packed_features = packed_features.narrow(1, 0, self._pack_sp_own_len)
        packed_features = ensure_packed_batch_dim(packed_features)
        return {PACKED_FEATURES: packed_features}

    @pre_forward("pack_decode")
    def pack_decode_pre(
        self,
        packed_hidden: Optional[torch.Tensor] = None,
        packed_labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        if packed_hidden is None or packed_labels is None:
            raise ValueError("Qwen3-VL text encoder pack_decode: packed_hidden and packed_labels are required.")
        hidden = ensure_packed_batch_dim(packed_hidden)
        if hidden.dim() == 3 and hidden.size(0) == 1:
            hidden = hidden.squeeze(0)
        labels = packed_labels.reshape(-1) if packed_labels.dim() > 1 else packed_labels
        shift_labels = shift_packed_labels(labels.unsqueeze(0)).reshape(-1)
        shift_labels = shift_labels.to(device=hidden.device, non_blocking=True)
        return {"hidden_states": hidden, "shift_labels": shift_labels}

    def pack_decode(
        self,
        hidden_states: torch.Tensor,
        shift_labels: torch.Tensor,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        return self.decode(hidden_states=hidden_states, shift_labels=shift_labels, return_logits=False)

    @post_forward("pack_decode")
    def pack_decode_post(
        self,
        loss: torch.Tensor,
        logits: torch.Tensor | None = None,
        loss_tokens: torch.Tensor | None = None,
        **outputs: Any,
    ) -> Dict[str, Any]:
        del logits, outputs
        if loss is not None:
            result: Dict[str, Any] = {"_loss": loss}
            if loss_tokens is not None:
                result["_loss_tokens"] = loss_tokens
            return result
        return {}


__all__ = ["Qwen3VLTextEncoder", "SIGNAL_TEXT_DONE"]
