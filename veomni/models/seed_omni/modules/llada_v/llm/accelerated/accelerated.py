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

Because ``llada_v_vision`` and ``llada_v_text_encoder.encode`` are sibling
sources in the training DAG, ``llada_v_llm.forward_pre`` runs after **both**
have completed: it forwards the packed text embeddings + varlen kwargs from
``llada_v_text_encoder.encode`` and gathers ``image_embeds`` / ``image_mask``
(or ``_vision_dummy_anchor`` on image-free batches) written by
``llada_v_vision`` onto ``conversation_list``.
"""

from __future__ import annotations

from typing import Any

import torch

from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ....llada.llm.accelerated.accelerated import _BACKBONE_KEYS
from ..modeling import LladaVLlm


class TrainingMixin(TrainingModuleMixin):
    """Gather packed embeddings and upstream vision features for :class:`LladaVLlm`."""

    emits_loss: bool = False

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        batch = {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}
        inputs_embeds = batch.get("inputs_embeds")
        if inputs_embeds is None:
            return batch

        if conversation_list is None:
            for key in ("image_embeds", "image_mask", "vision_dummy_anchor"):
                if key in kwargs:
                    batch[key] = kwargs[key]
            return batch

        device = inputs_embeds.device
        embed_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []
        for sample in conversation_list:
            for item in sample:
                value = getattr(item, "value", None)
                if not isinstance(value, dict) or "input_ids" not in value:
                    continue
                embs = value.get("image_embeds")
                if embs is not None:
                    embed_chunks.append(embs.to(device=device))
                mask = value.get("image_mask")
                if mask is not None:
                    mask_chunks.append(mask.to(device=device, dtype=torch.bool))
                else:
                    span = int(value["input_ids"].numel())
                    mask_chunks.append(torch.zeros(span, dtype=torch.bool, device=device))
                break

        if embed_chunks:
            batch["image_embeds"] = torch.cat(embed_chunks, dim=0)
            batch["image_mask"] = torch.cat(mask_chunks, dim=0).unsqueeze(0)
            if batch["image_mask"].shape != inputs_embeds.shape[:2]:
                raise ValueError(
                    "LladaVLlm: the packed `image_mask` does not cover the packed row "
                    f"({tuple(batch['image_mask'].shape)} vs {tuple(inputs_embeds.shape[:2])}). "
                    "Every sample must emit an `image_mask`, including the image-free ones."
                )
        elif kwargs.get("_vision_dummy_anchor") is not None:
            batch["vision_dummy_anchor"] = kwargs["_vision_dummy_anchor"].to(device=device)
        return batch


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaVLlmAccelerated(VeOmniMixin, LladaVLlm):
    pass


__all__ = ["LladaVLlmAccelerated", "TrainingMixin", "VeOmniMixin"]
