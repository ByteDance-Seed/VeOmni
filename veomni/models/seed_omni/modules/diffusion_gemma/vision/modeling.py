# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2026 the HuggingFace Team. All rights reserved.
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
import torch.nn as nn
from transformers import AutoModel
from transformers.configuration_utils import PreTrainedConfig

from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ...module_modeling_base import PretrainedOmniModule
from ..llm.modeling import DiffusionGemmaRMSNorm
from .configuration import DiffusionGemmaVisionConfig


_VISION_KEYS = ("pixel_values", "image_position_ids")


class DiffusionGemmaMultimodalEmbedder(nn.Module):
    """Projects multimodal soft tokens into DiffusionGemma language-model hidden space."""

    def __init__(self, multimodal_config: PreTrainedConfig, text_config: Any):
        super().__init__()
        self.multimodal_hidden_size = getattr(multimodal_config, "output_proj_dims", multimodal_config.hidden_size)
        self.eps = multimodal_config.rms_norm_eps
        self.text_hidden_size = text_config.hidden_size
        self.embedding_projection = nn.Linear(self.multimodal_hidden_size, self.text_hidden_size, bias=False)
        self.embedding_pre_projection_norm = DiffusionGemmaRMSNorm(
            self.multimodal_hidden_size, eps=self.eps, with_scale=False
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        return self.embedding_projection(self.embedding_pre_projection_norm(inputs_embeds))


class TrainingMixin(TrainingModuleMixin):
    """Forward vision inputs only; this module emits no ``_loss``."""

    @pre_forward("forward")
    def forward_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _VISION_KEYS if k in kwargs}


class DiffusionGemmaVision(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
    """Owns ``vision_tower`` and ``embed_vision`` for DiffusionGemma."""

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

    def save_pretrained(
        self, save_directory: Any, *args: Any, save_module_weights: bool = True, **kwargs: Any
    ) -> None:
        if not any(True for _ in self.parameters()):
            save_module_weights = False
        super().save_pretrained(save_directory, *args, save_module_weights=save_module_weights, **kwargs)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_position_ids: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        if self.vision_tower is None or self.embed_vision is None:
            raise ValueError(
                "DiffusionGemmaVision was built with `vision_config=None` and cannot encode `pixel_values`."
            )
        projection_dtype = self.embed_vision.embedding_projection.weight.dtype
        if pixel_values.is_floating_point() and pixel_values.dtype != projection_dtype:
            pixel_values = pixel_values.to(dtype=projection_dtype)
        tower_kwargs: dict[str, Any] = {"pixel_values": pixel_values}
        if image_position_ids is not None:
            tower_kwargs["pixel_position_ids"] = image_position_ids
        vision_outputs = self.vision_tower(**tower_kwargs)
        last_hidden_state = vision_outputs.last_hidden_state
        return self.embed_vision(inputs_embeds=last_hidden_state.to(projection_dtype))

    def forward(
        self,
        pixel_values: torch.FloatTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if pixel_values is None or self.vision_tower is None:
            return {}
        return {
            "image_embeds": self.get_image_features(
                pixel_values=pixel_values,
                image_position_ids=image_position_ids,
            )
        }

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.FloatTensor | None = None,
        image_position_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if pixel_values is None or self.vision_tower is None:
            return {}
        target_device = self.embed_vision.embedding_projection.weight.device
        return {
            "image_embeds": self.get_image_features(
                pixel_values=pixel_values.to(target_device),
                image_position_ids=(
                    image_position_ids.to(target_device) if isinstance(image_position_ids, torch.Tensor) else None
                ),
            )
        }


__all__ = ["DiffusionGemmaMultimodalEmbedder", "DiffusionGemmaVision"]
