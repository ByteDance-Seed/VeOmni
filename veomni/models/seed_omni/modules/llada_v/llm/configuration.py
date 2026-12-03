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

"""Config for :class:`LladaVLlm`."""

from __future__ import annotations

from typing import Any

from .....transformers.llada_v.configuration_llada_v import LLaDAVConfig
from ...module_configuration_base import OmniModuleConfig


class LladaVLlmConfig(OmniModuleConfig):
    """Top-level config for the LLaDA-V mask-predictor backbone (no vision tower, no wte, no lm_head)."""

    model_type = "llada_v_llm"
    sub_configs = {"text_config": LLaDAVConfig}

    def __init__(
        self,
        text_config: dict[str, Any] | LLaDAVConfig | None = None,
        freeze: bool = False,
        **kwargs: Any,
    ):
        if isinstance(text_config, LLaDAVConfig):
            self.text_config = text_config
        else:
            self.text_config = self.sub_configs["text_config"](**(text_config or {}))
        self.freeze = freeze
        super().__init__(**kwargs)


__all__ = ["LladaVLlmConfig"]
