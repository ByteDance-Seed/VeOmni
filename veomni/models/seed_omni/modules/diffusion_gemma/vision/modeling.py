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

"""DiffusionGemma vision tower + multimodal projector as a SeedOmni module."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from transformers import AutoModel

from .....transformers.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaMultimodalEmbedder
from ...module_modeling_base import PretrainedOmniModule
from .configuration import DiffusionGemmaVisionConfig


class DiffusionGemmaVision(PretrainedOmniModule):
    """Owns ``vision_tower`` and ``embed_vision`` for DiffusionGemma.

    When ``config.vision_config is None`` (text-only checkpoints), allocates no
    parameters and passes embeddings through untouched. When ``pixel_values``
    are present, encodes and projects them into language-model space and
    scatters them into ``encoder_inputs_embeds`` at ``image_mask`` so both the
    self-conditioning pass and the main pass receive the merged prompt
    embeddings.
    """

    config_class = DiffusionGemmaVisionConfig
    base_model_prefix = "diffusion_gemma_vision"
    _no_split_modules = ["Gemma4VisionEncoderLayer"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: DiffusionGemmaVisionConfig):
        super().__init__(config)
        self.config = config
        if config.vision_config is not None:
            self.vision_tower = AutoModel.from_config(config.vision_config)
            text_stub = SimpleNamespace(hidden_size=config.text_hidden_size)
            self.embed_vision = DiffusionGemmaMultimodalEmbedder(config.vision_config, text_stub)
        else:
            self.vision_tower = None
            self.embed_vision = None
        self.post_init()

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.requires_grad_(False)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_position_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        if self.vision_tower is None or self.embed_vision is None:
            raise ValueError(
                "DiffusionGemmaVision was built with `vision_config=None` and cannot encode `pixel_values`."
            )
        tower_kwargs: dict[str, Any] = {"pixel_values": pixel_values}
        if image_position_ids is not None:
            tower_kwargs["pixel_position_ids"] = image_position_ids
        vision_outputs = self.vision_tower(**tower_kwargs)
        last_hidden_state = vision_outputs.last_hidden_state
        projection_dtype = self.embed_vision.embedding_projection.weight.dtype
        return self.embed_vision(inputs_embeds=last_hidden_state.to(projection_dtype))

    def _encode_and_scatter(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
    ) -> dict[str, Any]:
        if pixel_values is None or self.vision_tower is None:
            return {}
        image_features = self.get_image_features(
            pixel_values=pixel_values,
            image_position_ids=image_position_ids,
        )
        if encoder_inputs_embeds is None:
            return {"image_embeds": image_features}
        if image_mask is None:
            raise ValueError(
                "DiffusionGemmaVision requires `image_mask` when scattering into `encoder_inputs_embeds`."
            )
        image_features = image_features.to(device=encoder_inputs_embeds.device, dtype=encoder_inputs_embeds.dtype)
        expanded_mask = image_mask.to(encoder_inputs_embeds.device).unsqueeze(-1).expand_as(encoder_inputs_embeds)
        if encoder_inputs_embeds[expanded_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens={int(image_mask.sum())}, "
                f"features={image_features.shape}."
            )
        merged = encoder_inputs_embeds.masked_scatter(expanded_mask, image_features)
        return {"encoder_inputs_embeds": merged}

    def forward(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        return self._encode_and_scatter(
            encoder_inputs_embeds=encoder_inputs_embeds,
            pixel_values=pixel_values,
            image_position_ids=image_position_ids,
            image_mask=image_mask,
        )

    def generate(
        self,
        encoder_inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if pixel_values is None or self.vision_tower is None:
            return {}
        target_device = self.embed_vision.embedding_projection.weight.device
        return self._encode_and_scatter(
            encoder_inputs_embeds=encoder_inputs_embeds,
            pixel_values=pixel_values.to(target_device),
            image_position_ids=(
                image_position_ids.to(target_device) if isinstance(image_position_ids, torch.Tensor) else None
            ),
            image_mask=image_mask,
        )


__all__ = ["DiffusionGemmaVision"]
