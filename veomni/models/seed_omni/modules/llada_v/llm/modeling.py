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
both training (via :meth:`LladaVLlm.forward_pre`) and inference (via
:meth:`LladaVLlm.generate`).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ......utils.constants import IGNORE_INDEX
from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ...llada.llm.modeling import _BACKBONE_KEYS, LladaMaskingMixin, LLaDAModel
from ...llada.text_encoder.modeling import TrainingMixin as _LladaTextEncoderTrainingMixin
from ...llada.text_encoder.modeling import add_packed_varlen_kwargs
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaVLlmConfig


class TrainingMixin(LladaMaskingMixin, TrainingModuleMixin):
    """Apply dLLM masking and merge text and vision embeddings in conversation order for :class:`LladaVLlm`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._merged_targets: dict[str, Any] = {}

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[Any] | None = None,
        _vision_dummy_anchor: torch.Tensor | None = None,
        mask_embed: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if conversation_list is None:
            self._merged_targets = {}
            batch = {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}
            for key in ("image_embeds", "image_mask", "vision_dummy_anchor"):
                if key in kwargs:
                    batch[key] = kwargs[key]
            if _vision_dummy_anchor is not None and "vision_dummy_anchor" not in batch:
                batch["vision_dummy_anchor"] = _vision_dummy_anchor
            return batch

        embed_parts: list[torch.Tensor] = []
        attn_parts: list[torch.Tensor] = []
        label_parts: list[torch.Tensor] = []
        weight_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        sample_lengths: list[int] = []

        # Infer target device/dtype from the first text embedding segment.
        device: torch.device | None = None
        embed_dtype: torch.dtype | None = None
        for sample in conversation_list:
            for item in sample:
                if getattr(item, "type", None) == "text" and isinstance(getattr(item, "value", None), dict):
                    emb = item.value.get("inputs_embeds")
                    if isinstance(emb, torch.Tensor):
                        device = emb.device
                        embed_dtype = emb.dtype
                        break
            if device is not None:
                break

        if device is None:
            for sample in conversation_list:
                sample_text_items = [
                    item
                    for item in sample
                    if getattr(item, "type", None) == "text"
                    and isinstance(getattr(item, "value", None), dict)
                    and "input_ids" in item.value
                ]
                self._mask_sample_text_items(sample_text_items, mask_embed)
            self._merged_targets = {}
            batch = {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}
            if _vision_dummy_anchor is not None:
                batch["vision_dummy_anchor"] = _vision_dummy_anchor
            return batch

        has_image = False
        for sample in conversation_list:
            sample_text_items = [
                item
                for item in sample
                if getattr(item, "type", None) == "text"
                and isinstance(getattr(item, "value", None), dict)
                and "inputs_embeds" in item.value
            ]
            self._mask_sample_text_items(sample_text_items, mask_embed)
            sample_len = 0
            for item in sample:
                item_type = getattr(item, "type", None)
                if item_type == "text":
                    value = getattr(item, "value", None)
                    if not isinstance(value, dict) or "inputs_embeds" not in value:
                        continue
                    emb = value["inputs_embeds"].to(device=device, dtype=embed_dtype)
                    if emb.dim() == 3:
                        emb = emb.squeeze(0)
                    n = int(emb.shape[0])
                    embed_parts.append(emb)
                    attn_parts.append(value["attention_mask"].to(device=device, dtype=torch.long).reshape(-1))
                    label_parts.append(value["labels"].to(device=device, dtype=torch.long).reshape(-1))
                    weight_parts.append(value["loss_weight"].to(device=device, dtype=torch.float32).reshape(-1))
                    sample_len += n
                elif item_type == "image" and not getattr(item, "is_dummy", False):
                    img = getattr(item, "value", None)
                    if isinstance(img, torch.Tensor) and img.dim() == 2 and img.numel():
                        img = img.to(device=device, dtype=embed_dtype)
                        m = int(img.shape[0])
                        embed_parts.append(img)
                        attn_parts.append(torch.ones(m, device=device, dtype=torch.long))
                        label_parts.append(torch.full((m,), IGNORE_INDEX, device=device, dtype=torch.long))
                        weight_parts.append(torch.zeros(m, device=device, dtype=torch.float32))
                        sample_len += m
                        has_image = True
            if sample_len > 0:
                pos_parts.append(torch.arange(sample_len, device=device, dtype=torch.long))
                sample_lengths.append(sample_len)

        batch: dict[str, Any] = {
            "inputs_embeds": torch.cat(embed_parts, dim=0).unsqueeze(0),
            "attention_mask": torch.cat(attn_parts, dim=0).unsqueeze(0),
            "position_ids": torch.cat(pos_parts, dim=0).unsqueeze(0),
        }
        add_packed_varlen_kwargs(batch, sample_lengths, device)
        if not has_image and _vision_dummy_anchor is not None:
            batch["vision_dummy_anchor"] = _vision_dummy_anchor.to(device=device)

        self._merged_targets = {
            "labels": torch.cat(label_parts, dim=0).unsqueeze(0),
            "loss_weight": torch.cat(weight_parts, dim=0).unsqueeze(0),
            "num_samples": _LladaTextEncoderTrainingMixin._count_conversation_samples(conversation_list),
        }
        return batch

    @post_forward("forward")
    def forward_post(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Publish merged ``labels`` and ``loss_weight`` aligned to ``hidden_states`` for ``decode``."""
        del kwargs
        targets = self._merged_targets
        self._merged_targets = {}
        return {"hidden_states": hidden_states, **targets}


class LladaVLlm(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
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
            if image_embeds is not None and image_mask is not None:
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
            outputs = self.forward(inputs_embeds=embeds, attention_mask=attention_mask)
            return {"llada_hidden_states": outputs["hidden_states"]}

        cursor = 0
        merged_offset = 0
        embed_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []
        image_parts: list[torch.Tensor] = []
        keep_slices: list[tuple[int, int]] = []
        for kind, payload in segments:
            if kind == "text":
                chunk = embeds[:, cursor : cursor + payload, :]
                embed_parts.append(chunk)
                mask_parts.append(torch.zeros((1, payload), dtype=torch.bool, device=embeds.device))
                keep_slices.append((merged_offset, merged_offset + payload))
                cursor += payload
                merged_offset += payload
            else:
                img = payload.to(device=embeds.device, dtype=embeds.dtype)
                n_img = int(img.shape[0])
                embed_parts.append(embeds.new_zeros((1, n_img, embeds.shape[-1])))
                mask_parts.append(torch.ones((1, n_img), dtype=torch.bool, device=embeds.device))
                image_parts.append(img)
                merged_offset += n_img

        if cursor < embeds.shape[1]:
            rem = int(embeds.shape[1]) - cursor
            embed_parts.append(embeds[:, cursor:, :])
            mask_parts.append(torch.zeros((1, rem), dtype=torch.bool, device=embeds.device))
            keep_slices.append((merged_offset, merged_offset + rem))

        full_embeds = torch.cat(embed_parts, dim=1)
        image_mask = torch.cat(mask_parts, dim=1)
        image_embeds = torch.cat(image_parts, dim=0) if image_parts else None
        attention_mask = torch.ones(full_embeds.shape[:2], dtype=torch.long, device=full_embeds.device)
        outputs = self.forward(
            inputs_embeds=full_embeds,
            attention_mask=attention_mask,
            image_embeds=image_embeds,
            image_mask=image_mask,
        )
        hidden = outputs["hidden_states"]
        text_hidden = torch.cat([hidden[:, s:e, :] for s, e in keep_slices], dim=1)
        return {"llada_hidden_states": text_hidden}


__all__ = ["LladaVLlm"]
