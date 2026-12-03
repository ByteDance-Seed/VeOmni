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

"""Config for :class:`DiffusionGemmaLlm`."""

from __future__ import annotations

from typing import Any

from .....transformers.diffusion_gemma.configuration_diffusion_gemma import DiffusionGemmaConfig
from ...module_configuration_base import OmniModuleConfig


_FORWARDED_BACKBONE_KEYS = (
    "canvas_length",
    "canvas_batching",
    "self_conditioning_prob",
    "encoder_ar_loss",
    "mask_prompt_ar_loss",
    "mask_other_tail_eos",
    "freeze_router",
    "tie_word_embeddings",
)


class DiffusionGemmaLlmConfig(OmniModuleConfig):
    """Top-level config for the shared encoder/decoder DiffusionGemma transformer backbone.

    Holds the nested ``backbone_config`` (:class:`DiffusionGemmaConfig` with
    ``vision_config=None`` so the vision tower lives solely in
    ``diffusion_gemma_vision``). Top-level launcher overrides like
    ``canvas_batching`` or ``canvas_length`` are forwarded onto
    ``self.backbone_config`` so a single ``model.model_config`` block in YAML
    configures both ``diffusion_gemma_text_encoder`` and ``diffusion_gemma_llm``.
    """

    model_type = "diffusion_gemma_llm"
    sub_configs = {"backbone_config": DiffusionGemmaConfig}

    def __init__(
        self,
        backbone_config: dict[str, Any] | DiffusionGemmaConfig | None = None,
        freeze: bool = False,
        **kwargs: Any,
    ):
        forwarded: dict[str, Any] = {}
        for key in _FORWARDED_BACKBONE_KEYS:
            if key in kwargs:
                forwarded[key] = kwargs.pop(key)

        if isinstance(backbone_config, DiffusionGemmaConfig):
            cfg_dict = backbone_config.to_dict()
        else:
            cfg_dict = dict(backbone_config or {})

        cfg_dict["vision_config"] = None
        cfg_dict.update(forwarded)
        self.backbone_config = DiffusionGemmaConfig(**cfg_dict)
        self.freeze = bool(freeze)
        # Exposed at top level so `parallel_plan.retie_encoder_to_decoder` reads the
        # exact same sharing flag without reaching into `backbone_config`.
        self.tie_word_embeddings = bool(self.backbone_config.tie_word_embeddings)
        self.canvas_length = int(self.backbone_config.canvas_length)
        self.canvas_batching = self.backbone_config.canvas_batching
        super().__init__(tie_word_embeddings=self.tie_word_embeddings, **kwargs)


__all__ = ["DiffusionGemmaLlmConfig"]
