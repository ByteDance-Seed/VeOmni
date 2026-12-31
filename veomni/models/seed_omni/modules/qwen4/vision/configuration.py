# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Config for :class:`Qwen4VisionEncoder`."""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers import Qwen4MoeVisionConfig

from ...module_configuration_base import OmniModuleConfig


class Qwen4VisionEncoderConfig(OmniModuleConfig):
    """Top-level SeedOmni config for the Qwen4 vision tower (ViT + patch merger)."""

    model_type = "qwen4_vision"
    sub_configs = {"vision_config": Qwen4MoeVisionConfig}

    def __init__(
        self,
        vision_config: Optional[Dict[str, Any]] = None,
        out_hidden_size: Optional[int] = None,
        freeze: bool = False,
        **kwargs: Any,
    ):
        if isinstance(vision_config, Qwen4MoeVisionConfig):
            self.vision_config = vision_config
        elif vision_config:
            self.vision_config = Qwen4MoeVisionConfig(**vision_config)
        else:
            self.vision_config = Qwen4MoeVisionConfig()

        if out_hidden_size is not None:
            self.vision_config.out_hidden_size = out_hidden_size
        self.out_hidden_size = out_hidden_size
        self.freeze = freeze
        super().__init__(**kwargs)
