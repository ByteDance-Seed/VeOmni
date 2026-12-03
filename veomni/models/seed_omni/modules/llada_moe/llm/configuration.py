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

"""Config for :class:`LladaMoeLlm`."""

from __future__ import annotations

from typing import Any

from .....transformers.llada_moe.configuration_llada_moe import LLaDAMoEConfig
from ...module_configuration_base import OmniModuleConfig


class LladaMoeLlmConfig(OmniModuleConfig):
    """Top-level config for the sparse LLaDA-MoE mask-predictor backbone (no wte, no lm_head)."""

    model_type = "llada_moe_llm"
    sub_configs = {"text_config": LLaDAMoEConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | LLaDAMoEConfig | None = None,
        freeze: bool = False,
        **kwargs: Any,
    ):
        if isinstance(text_config, LLaDAMoEConfig):
            self.text_config = text_config
        else:
            self.text_config = self.sub_configs["text_config"](**(text_config or {}))
        self.freeze = freeze
        super().__init__(**kwargs)


__all__ = ["LladaMoeLlmConfig"]
