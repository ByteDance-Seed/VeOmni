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

"""Config for :class:`DiffusionGemmaVision`."""

from __future__ import annotations

from typing import Any

from transformers import CONFIG_MAPPING, PretrainedConfig

from ...module_configuration_base import OmniModuleConfig


class DiffusionGemmaVisionConfig(OmniModuleConfig):
    """Top-level config for the DiffusionGemma vision tower + multimodal projector.

    ``vision_config`` may be ``None`` for text-only checkpoints, in which case
    :class:`DiffusionGemmaVision` allocates no parameters and acts as a no-op
    node in the graph.
    """

    model_type = "diffusion_gemma_vision"

    def __init__(
        self,
        vision_config: dict[str, Any] | PretrainedConfig | None = None,
        text_hidden_size: int = 3840,
        freeze: bool = False,
        **kwargs: Any,
    ):
        if isinstance(vision_config, dict):
            vision_type = vision_config.get("model_type")
            if vision_type and vision_type in CONFIG_MAPPING:
                self.vision_config: PretrainedConfig | None = CONFIG_MAPPING[vision_type](**vision_config)
            else:
                self.vision_config = PretrainedConfig(**vision_config)
        else:
            self.vision_config = vision_config
        self.text_hidden_size = int(text_hidden_size)
        self.freeze = freeze
        super().__init__(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        if isinstance(self.vision_config, PretrainedConfig):
            out["vision_config"] = self.vision_config.to_dict()
        return out


__all__ = ["DiffusionGemmaVisionConfig"]
