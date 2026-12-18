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

"""Config for :class:`Qwen4LLM` (40-layer hybrid GDN + QSA + MoE + mHC backbone)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from ...module_configuration_base import OmniModuleConfig


def normalize_qwen4_text_config_dict(text_config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an upstream ``qwen4_moe_text`` / ``qwen4_exp_text`` dict into ``Qwen4ExpTextConfig`` kwargs."""
    cfg = dict(text_config)
    cfg["model_type"] = "qwen4_exp_text"
    # Fields specific to upstream Qwen4-35B-A3B MTP metadata or older configs not declared on Qwen4ExpTextConfig.
    for extra in ("mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        cfg.pop(extra, None)
    return cfg


class Qwen4LLMConfig(OmniModuleConfig):
    """Top-level SeedOmni config for the Qwen4 language backbone (without embed_tokens/lm_head/PLE tables)."""

    model_type = "qwen4_llm"
    sub_configs = {"text_config": Qwen4ExpTextConfig}

    def __init__(
        self,
        text_config: Optional[Dict[str, Any]] = None,
        spatial_merge_size: int = 2,
        freeze: bool = False,
        return_pre_mixer_hidden_states: bool = False,
        **kwargs: Any,
    ):
        if isinstance(text_config, Qwen4ExpTextConfig):
            self.text_config = text_config
        elif text_config:
            self.text_config = Qwen4ExpTextConfig(**normalize_qwen4_text_config_dict(text_config))
        else:
            self.text_config = Qwen4ExpTextConfig(eos_token_id=248044)

        self.spatial_merge_size = int(spatial_merge_size)
        self.freeze = bool(freeze)
        self.return_pre_mixer_hidden_states = bool(return_pre_mixer_hidden_states)
        super().__init__(**kwargs)
