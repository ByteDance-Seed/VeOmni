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

"""Training hooks for :class:`LladaVLlm`.

Because ``llada_v_vision`` and ``llada_text_encoder.encode`` are sibling
sources in the training DAG, ``llada_v_llm.forward_pre`` runs after **both**
have completed: it walks ``conversation_list`` in conversation order, merging
``type == "text"`` items' embeddings/targets from ``llada_text_encoder`` with
``type == "image"`` items' embeddings from ``llada_v_vision`` (pairing image
rows with ``IGNORE_INDEX`` labels and zero loss weight) into a single packed
varlen sequence.
"""

from __future__ import annotations

from typing import Any

import torch

from .......data.data_collator import add_flash_attention_kwargs_from_position_ids
from .......utils.constants import IGNORE_INDEX
from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....llada.llm.accelerated.accelerated import _BACKBONE_KEYS
from ..modeling import LladaVLlm


class TrainingMixin(TrainingModuleMixin):
    """Merge text and vision embeddings in conversation order for :class:`LladaVLlm`."""

    emits_loss: bool = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._merged_targets: dict[str, torch.Tensor] = {}

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[Any] | None = None,
        _vision_dummy_anchor: torch.Tensor | None = None,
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
            self._merged_targets = {}
            batch = {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}
            if _vision_dummy_anchor is not None:
                batch["vision_dummy_anchor"] = _vision_dummy_anchor
            return batch

        has_image = False
        for sample in conversation_list:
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

        batch: dict[str, Any] = {
            "inputs_embeds": torch.cat(embed_parts, dim=0).unsqueeze(0),
            "attention_mask": torch.cat(attn_parts, dim=0).unsqueeze(0),
            "position_ids": torch.cat(pos_parts, dim=0).unsqueeze(0),
        }
        add_flash_attention_kwargs_from_position_ids(batch)
        if not has_image and _vision_dummy_anchor is not None:
            batch["vision_dummy_anchor"] = _vision_dummy_anchor.to(device=device)

        self._merged_targets = {
            "labels": torch.cat(label_parts, dim=0).unsqueeze(0),
            "loss_weight": torch.cat(weight_parts, dim=0).unsqueeze(0),
        }
        return batch

    @post_forward("forward")
    def forward_post(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        """Publish merged ``labels`` and ``loss_weight`` aligned to ``hidden_states`` for ``decode``."""
        del kwargs
        targets = self._merged_targets
        self._merged_targets = {}
        return {"hidden_states": hidden_states, **targets}


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaVLlmAccelerated(VeOmniMixin, LladaVLlm):
    pass


__all__ = ["LladaVLlmAccelerated", "TrainingMixin", "VeOmniMixin"]
