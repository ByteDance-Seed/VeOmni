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

from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("qwen4_moe")
def register_qwen4_moe_config():
    from .configuration_qwen4_moe import Qwen4MoeConfig

    return Qwen4MoeConfig


@MODELING_REGISTRY.register("qwen4_exp")
def register_qwen4_exp_modeling(architecture: str):
    """Register the Qwen4-Exp VLM SFT implementation."""
    if architecture != "Qwen4ExpForConditionalGeneration":
        raise NotImplementedError(
            "The initial Qwen4-Exp integration supports only Qwen4ExpForConditionalGeneration for VLM SFT."
        )

    from .modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

    return Qwen4ExpForConditionalGeneration


@MODELING_REGISTRY.register("qwen4_moe")
def register_qwen4_moe_modeling(architecture: str):
    """Register the Qwen4 MoE conditional-generation checkpoint for SFT."""
    if architecture != "Qwen4MoeForConditionalGeneration":
        raise NotImplementedError("Qwen4 MoE SFT requires Qwen4MoeForConditionalGeneration.")

    from .modeling_qwen4_exp import Qwen4MoeForConditionalGeneration

    return Qwen4MoeForConditionalGeneration


@MODELING_REGISTRY.register("qwen4_exp_text")
@MODELING_REGISTRY.register("qwen4_moe_text")
def register_qwen4_exp_text_modeling(architecture: str):
    """Reject the standalone text model, which is outside the initial VLM SFT scope."""
    raise NotImplementedError("Qwen4-Exp and Qwen4 MoE require the conditional-generation checkpoint for VLM SFT.")
