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

"""LLaDA-MoE SeedOmni module (``llada_moe_llm``; reuses ``llada_text_encoder``)."""

from .. import (
    OMNI_ACCELERATED_MODEL_REGISTRY,
    OMNI_CONFIG_REGISTRY,
    OMNI_MODEL_REGISTRY,
)
from . import hf_layout  # noqa: F401 - register LLADA_MOE_HF_LAYOUT at import time


@OMNI_CONFIG_REGISTRY.register("llada_moe_llm")
def _register_llada_moe_llm_config():
    from .llm.configuration import LladaMoeLlmConfig

    return LladaMoeLlmConfig


@OMNI_MODEL_REGISTRY.register("llada_moe_llm")
def _register_llada_moe_llm_model():
    from .llm.modeling import LladaMoeLlm

    return LladaMoeLlm


@OMNI_ACCELERATED_MODEL_REGISTRY.register("llada_moe_llm")
def _register_llada_moe_llm_accelerated():
    from .llm.accelerated import LladaMoeLlmAccelerated

    return LladaMoeLlmAccelerated
