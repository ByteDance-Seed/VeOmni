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

"""Config for :class:`LladaVLlm` and its nested :class:`LLaDAVConfig`."""

from __future__ import annotations

from typing import Any

from huggingface_hub.dataclasses import strict
from transformers import PreTrainedConfig, SiglipVisionConfig

from ...llada.llm.configuration import LLaDAConfig
from ...module_configuration_base import OmniModuleConfig


_SIGLIP_SO400M_VISION = {
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_attention_heads": 16,
    "num_hidden_layers": 26,
    "image_size": 384,
    "patch_size": 14,
    "vision_use_head": False,
}


@strict
class LLaDAVConfig(LLaDAConfig):
    """LLaDA text config plus the SigLIP tower and ``mlp2x_gelu`` projector width."""

    model_type = "llada_v"
    sub_configs = {"vision_config": SiglipVisionConfig}

    vision_config: dict | PreTrainedConfig | None = None
    mm_hidden_size: int | None = None
    mm_vision_select_layer: int = -1

    def __post_init__(self, **kwargs):
        if self.vision_config is None:
            self.vision_config = SiglipVisionConfig(**_SIGLIP_SO400M_VISION)
        elif isinstance(self.vision_config, dict):
            self.vision_config = SiglipVisionConfig(**self.vision_config)
        if self.mm_hidden_size is None:
            self.mm_hidden_size = self.vision_config.hidden_size
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        super().validate_architecture()
        if self.mm_hidden_size != self.vision_config.hidden_size:
            raise ValueError(
                f"`mm_hidden_size` ({self.mm_hidden_size}) must equal the vision tower width "
                f"({self.vision_config.hidden_size}): the projector reads the tower's patch features."
            )

    @property
    def image_seq_len(self) -> int:
        side = self.vision_config.image_size // self.vision_config.patch_size
        return side * (side + 1)


class LladaVLlmConfig(OmniModuleConfig):
    """Top-level config for the LLaDA-V mask-predictor backbone (no vision tower, no wte, no lm_head)."""

    model_type = "llada_v_llm"
    sub_configs = {"text_config": LLaDAVConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | LLaDAVConfig | None = None,
        freeze: bool = False,
        mask_eps: float = 1e-3,
        mask_seed: int = 0,
        **kwargs: Any,
    ):
        if isinstance(text_config, LLaDAVConfig):
            self.text_config = text_config
        else:
            self.text_config = self.sub_configs["text_config"](**(text_config or {}))
        self.freeze = freeze
        self.mask_eps = float(mask_eps)
        self.mask_seed = int(mask_seed)
        super().__init__(**kwargs)


__all__ = ["LLaDAVConfig", "LladaVLlmConfig"]
