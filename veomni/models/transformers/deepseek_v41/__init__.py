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

"""Monolithic transformers registration for DeepSeek-V4.1."""

from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODEL_PROCESSOR_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("deepseek_v41")
def register_deepseek_v41_config():
    from .configuration_deepseek_v41 import DeepseekV41Config

    return DeepseekV41Config


@MODEL_PROCESSOR_REGISTRY.register("DeepseekV41Processor")
def register_deepseek_v41_processor():
    from .processing_deepseek_v41 import DeepseekV41Processor

    return DeepseekV41Processor


@MODELING_REGISTRY.register("deepseek_v41")
def register_deepseek_v41_modeling(architecture: str):
    from .checkpoint_tensor_converter import (
        convert_deepseek_v41_fqn_to_index_mapping,
        create_deepseek_v41_checkpoint_tensor_converter,
    )
    from .modeling_deepseek_v41 import DeepseekV41ForCausalLM, DeepseekV41Model

    for model_cls in (DeepseekV41ForCausalLM, DeepseekV41Model):
        model_cls._create_checkpoint_tensor_converter = staticmethod(create_deepseek_v41_checkpoint_tensor_converter)
        model_cls._convert_fqn_to_index_mapping = staticmethod(convert_deepseek_v41_fqn_to_index_mapping)

    if "ForCausalLM" in architecture:
        return DeepseekV41ForCausalLM
    if "Model" in architecture:
        return DeepseekV41Model
    return DeepseekV41ForCausalLM


__all__ = [
    "register_deepseek_v41_config",
    "register_deepseek_v41_modeling",
    "register_deepseek_v41_processor",
]
