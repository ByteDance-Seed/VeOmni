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

"""LLaDA-V bidirectional transformer backbone (no vision tower, no wte, no lm_head).

Owns merging ``type == "text"`` embeddings from ``llada_text_encoder`` with
``type == "image"`` embeddings from ``llada_v_vision`` in conversation order for
both training (via :class:`LladaVLlmAccelerated`) and inference (via
:meth:`LladaVLlm.generate`).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ...llada.llm.modeling import LLaDAModel
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaVLlmConfig


class LladaVLlm(PretrainedOmniModule):
    """LLaDA-V transformer stack receiving text embeddings and projected image features.

    Built with ``embed_tokens = nn.Identity()``: ``llada_v_vision`` encodes
    ``type == "image"`` items, ``llada_text_encoder`` handles ``type == "text"``
    items + LM head + denoising FSM, and this node merges both modalities'
    embeddings in conversation order before running the bidirectional
    transformer layers.
    """

    config_class = LladaVLlmConfig
    base_model_prefix = "llada_v_llm"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["LLaDADecoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: LladaVLlmConfig):
        super().__init__(config)
        self.config = config
        self.language_model = LLaDAModel._from_config(
            self.config.text_config,
            attn_implementation=self.config._attn_implementation,
        )
        self.language_model.set_input_embeddings(nn.Identity())
        self._infer_segments: list[tuple[str, Any]] | None = None
        self.post_init()

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._infer_segments = None

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.language_model.requires_grad_(False)

    def forward(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        image_embeds: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        vision_dummy_anchor: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if inputs_embeds is not None:
            if image_embeds is not None and image_mask is not None and bool(image_mask.any()):
                mask = image_mask.bool()
                inputs_embeds = inputs_embeds.masked_scatter(
                    mask.unsqueeze(-1).expand_as(inputs_embeds),
                    image_embeds.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
                )
            if vision_dummy_anchor is not None:
                inputs_embeds = inputs_embeds + vision_dummy_anchor.to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
        varlen_kwargs = {
            k: kwargs[k] for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k") if k in kwargs
        }
        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            **varlen_kwargs,
        )
        return {"hidden_states": outputs.last_hidden_state}

    @staticmethod
    def _extract_infer_segments(conversation_list: Any) -> list[tuple[str, Any]]:
        """Record ordered ``("text", token_len)`` / ``("image", tensor)`` segments from the carrier."""
        items = conversation_list or []
        samples = items if (items and isinstance(items[0], (list, tuple))) else ([items] if items else [])
        if not samples:
            return []
        segments: list[tuple[str, Any]] = []
        has_image = False
        for item in samples[0]:
            item_type = getattr(item, "type", None)
            if item_type == "text":
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    segments.append(("text", int(value["input_ids"].numel())))
            elif item_type == "image" and not getattr(item, "is_dummy", False):
                value = getattr(item, "value", None)
                if isinstance(value, torch.Tensor) and value.dim() == 2 and value.numel():
                    segments.append(("image", value.detach()))
                    has_image = True
        return segments if has_image else []

    def generate(
        self,
        inputs_embeds: torch.FloatTensor | None = None,
        conversation_list: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Splice cached image embeddings into ``inputs_embeds``, run transformer, return text+gen states."""
        del kwargs
        if inputs_embeds is None:
            return {}
        embeds = inputs_embeds.to(self.device)
        if embeds.dim() == 2:
            embeds = embeds.unsqueeze(0)

        if self._infer_segments is None and conversation_list is not None:
            self._infer_segments = self._extract_infer_segments(conversation_list)

        segments = self._infer_segments or []
        if not segments:
            attention_mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
            outputs = self.language_model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
            return {"llada_hidden_states": outputs.last_hidden_state}

        cursor = 0
        merged_offset = 0
        merged_parts: list[torch.Tensor] = []
        keep_slices: list[tuple[int, int]] = []
        for kind, payload in segments:
            if kind == "text":
                merged_parts.append(embeds[:, cursor : cursor + payload, :])
                keep_slices.append((merged_offset, merged_offset + payload))
                cursor += payload
                merged_offset += payload
            else:
                img = payload.to(device=embeds.device, dtype=embeds.dtype).unsqueeze(0)
                merged_parts.append(img)
                merged_offset += int(img.shape[1])

        if cursor < embeds.shape[1]:
            rem = int(embeds.shape[1]) - cursor
            merged_parts.append(embeds[:, cursor:, :])
            keep_slices.append((merged_offset, merged_offset + rem))

        merged_embeds = torch.cat(merged_parts, dim=1)
        attention_mask = torch.ones(merged_embeds.shape[:2], dtype=torch.long, device=merged_embeds.device)
        outputs = self.language_model(
            inputs_embeds=merged_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state
        text_hidden = torch.cat([hidden[:, s:e, :] for s, e in keep_slices], dim=1)
        return {"llada_hidden_states": text_hidden}


__all__ = ["LladaVLlm"]
