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

"""Training hooks for :class:`LladaTextEncoder` (packing + per-micro-batch dLLM sample-mean loss)."""

from __future__ import annotations

from typing import Any

import torch

from .......data.data_collator import add_flash_attention_kwargs_from_position_ids
from .......distributed.parallel_state import get_parallel_state
from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ..loss_utils import count_supervised_samples, dllm_micro_batch_mean_loss
from ..modeling import LladaTextEncoder


class TrainingMixin(TrainingModuleMixin):
    """Embed ``type == "text"`` items on ``encode`` and reduce masked CE on ``decode``.

    Shared across pure-text backbones (``llada_llm``, ``llada_moe_llm``) and
    multimodal backbones (``llada_v_llm``): ``encode_post`` writes each text
    item's ``inputs_embeds`` back onto its ``ConversationItem`` (so multimodal
    LLMs can interleave text and non-text embeddings in conversation order) and
    also publishes packed text tensors for pure-text backbones.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._packed_meta: dict[str, Any] = {}
        self._text_item_spans: list[tuple[Any, int]] = []
        self._pending_aux: tuple[torch.Tensor | None, float] = (None, 0.0)
        self._micro_batch_num_samples: int = 1

    @pre_forward("encode")
    def encode_pre(self, conversation_list: list[Any] = None, **kwargs: Any) -> dict[str, Any]:
        """Gather all ``type == "text"`` items' ``input_ids`` into one batched embed call."""
        del kwargs
        state = get_parallel_state()
        if state.sp_enabled:
            raise NotImplementedError(
                "LladaTextEncoder does not implement sequence parallelism yet: `encode_pre` hands the whole "
                f"packed row to every rank, so the loss would be wrong with sp_size={state.sp_size}. Run with "
                "`ulysses_size: 1` and `cp_size: 1`, or slice the batch in `encode_pre` first."
            )
        if conversation_list is None:
            self._packed_meta = {}
            self._text_item_spans = []
            self._micro_batch_num_samples = 1
            return {}

        device = self.embed_tokens.weight.device
        self._micro_batch_num_samples = self._count_conversation_samples(conversation_list)

        input_ids: list[torch.Tensor] = []
        attention_mask: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        loss_weight: list[torch.Tensor] = []
        position_ids: list[torch.Tensor] = []
        item_spans: list[tuple[Any, int]] = []

        for sample in conversation_list:
            sample_text_items = [
                item
                for item in sample
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "value", None), dict)
                and "input_ids" in item.value
            ]
            if not sample_text_items:
                raise ValueError(
                    "LladaTextEncoder: no processed text item in this sample. The module's preprocessor "
                    "must run before the forward; check that `data_type: seedomni` and `processing.py` are wired."
                )
            sample_len = 0
            for item in sample_text_items:
                r = item.value
                ids = r["input_ids"].to(device=device, dtype=torch.long).reshape(-1)
                n = int(ids.numel())
                input_ids.append(ids)
                attention_mask.append(r["attention_mask"].to(device=device, dtype=torch.long).reshape(-1))
                labels.append(r["labels"].to(device=device, dtype=torch.long).reshape(-1))
                loss_weight.append(r["loss_weight"].to(device=device, dtype=torch.float32).reshape(-1))
                item_spans.append((item, n))
                sample_len += n
            position_ids.append(torch.arange(sample_len, device=device, dtype=torch.long))

        packed: dict[str, Any] = {
            "attention_mask": torch.cat(attention_mask).unsqueeze(0),
            "labels": torch.cat(labels).unsqueeze(0),
            "loss_weight": torch.cat(loss_weight).unsqueeze(0),
            "position_ids": torch.cat(position_ids).unsqueeze(0),
        }
        add_flash_attention_kwargs_from_position_ids(packed)
        self._packed_meta = packed
        self._text_item_spans = item_spans
        return {"input_ids": torch.cat(input_ids).unsqueeze(0)}

    @post_forward("encode")
    def encode_post(self, inputs_embeds: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Write each text item's embeddings onto the carrier and publish packed text tensors."""
        del kwargs
        meta = self._packed_meta
        spans = self._text_item_spans
        self._packed_meta = {}
        self._text_item_spans = []
        if spans:
            flat = inputs_embeds.squeeze(0) if inputs_embeds.dim() == 3 else inputs_embeds
            offset = 0
            for item, length in spans:
                item.value = {**item.value, "inputs_embeds": flat[offset : offset + length]}
                offset += length
        return {"inputs_embeds": inputs_embeds, **meta}

    @pre_forward("decode")
    def decode_pre(
        self,
        hidden_states: torch.Tensor = None,
        labels: torch.LongTensor = None,
        loss_weight: torch.Tensor = None,
        aux_loss: torch.Tensor | None = None,
        router_aux_loss_coef: float = 0.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Hand the backbone's hidden states and packed targets to :meth:`decode`."""
        del kwargs
        self._pending_aux = (aux_loss, float(router_aux_loss_coef or 0.0))
        return {
            "hidden_states": hidden_states,
            "labels": labels,
            "loss_weight": loss_weight,
        }

    @post_forward("decode")
    def decode_post(self, loss: torch.Tensor | None = None, **kwargs: Any) -> dict[str, Any]:
        """Return per-micro-batch sample-mean masked CE (plus any MoE aux loss)."""
        del kwargs
        aux_loss, aux_coef = self._pending_aux
        self._pending_aux = (None, 0.0)
        if not isinstance(loss, torch.Tensor):
            return {}
        num_samples = self._micro_batch_num_samples
        loss = dllm_micro_batch_mean_loss(loss, num_samples)
        if isinstance(aux_loss, torch.Tensor):
            loss = loss + aux_coef * aux_loss.to(loss.device)
        return {
            "_loss": loss,
            "_loss_tokens": torch.tensor(num_samples, dtype=torch.long, device=loss.device),
        }

    @staticmethod
    def _count_conversation_samples(conversation_list: list[Any]) -> int:
        count = 0
        for sample in conversation_list:
            text_values = [
                item.value
                for item in sample
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "value", None), dict)
                and "loss_weight" in item.value
            ]
            if not text_values:
                continue
            if len(text_values) == 1:
                count += count_supervised_samples(text_values[0])
            else:
                merged: dict[str, Any] = {
                    "loss_weight": torch.cat([v["loss_weight"].reshape(-1) for v in text_values]),
                }
                if all("answer_mask" in v for v in text_values):
                    merged["answer_mask"] = torch.cat([v["answer_mask"].reshape(-1) for v in text_values])
                count += count_supervised_samples(merged)
        return count


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaTextEncoderAccelerated(VeOmniMixin, LladaTextEncoder):
    pass


__all__ = ["LladaTextEncoderAccelerated", "TrainingMixin", "VeOmniMixin"]
