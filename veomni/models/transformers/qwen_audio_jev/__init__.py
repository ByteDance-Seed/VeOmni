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

"""Qwen-Audio-3.1-Jev modeling that calls local ``VeomniOp`` handles."""

from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY


@MODEL_CONFIG_REGISTRY.register("qwen_audio_jev")
def register_qwen_audio_jev_config():
    from .configuration_qwen_audio_jev import QwenAudioJevConfig

    return QwenAudioJevConfig


@MODELING_REGISTRY.register("qwen_audio_jev")
def register_qwen_audio_jev_modeling(_architecture: str | None):
    from .modeling_qwen_audio_jev import QwenAudioJevForAudioDecision

    return QwenAudioJevForAudioDecision
