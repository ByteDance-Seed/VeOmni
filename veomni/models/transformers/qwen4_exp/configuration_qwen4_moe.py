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

"""Qwen4 MoE checkpoint schemas for the pinned Transformers release."""

from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)

from veomni.models.configuration_base import VeOmniPretrainedConfig


class Qwen4MoeTextConfig(VeOmniPretrainedConfig, Qwen4ExpTextConfig):
    """Qwen4 MoE uses the Qwen4-Exp text schema with different QSA defaults."""

    model_type = "qwen4_moe_text"

    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4


class Qwen4MoeVisionConfig(VeOmniPretrainedConfig, Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"

    out_hidden_size: int = 2048


class Qwen4MoeConfig(VeOmniPretrainedConfig, Qwen4ExpConfig):
    model_type = "qwen4_moe"
    head_dtype: str | None = None
    sub_configs_defaults = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }
