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

"""LLaDA-V SeedOmni modules (``llada_v_vision`` + ``llada_v_text_encoder`` + ``llada_v_llm``)."""

from .. import (
    OMNI_ACCELERATED_MODEL_REGISTRY,
    OMNI_CONFIG_REGISTRY,
    OMNI_MODEL_REGISTRY,
    OMNI_PROCESSOR_REGISTRY,
)


@OMNI_CONFIG_REGISTRY.register("llada_v_text_encoder")
def _register_llada_v_text_encoder_config():
    from .text_encoder.configuration import LladaVTextEncoderConfig

    return LladaVTextEncoderConfig


@OMNI_MODEL_REGISTRY.register("llada_v_text_encoder")
def _register_llada_v_text_encoder_model():
    from .text_encoder.modeling import LladaVTextEncoder

    return LladaVTextEncoder


@OMNI_ACCELERATED_MODEL_REGISTRY.register("llada_v_text_encoder")
def _register_llada_v_text_encoder_accelerated():
    from .text_encoder.accelerated import LladaVTextEncoderAccelerated

    return LladaVTextEncoderAccelerated


@OMNI_PROCESSOR_REGISTRY.register("llada_v_text_encoder")
def _register_llada_v_text_encoder_processor():
    from .text_encoder.processing import LladaVTextEncoderPreprocessor

    return LladaVTextEncoderPreprocessor


@OMNI_CONFIG_REGISTRY.register("llada_v_llm")
def _register_llada_v_llm_config():
    from .llm.configuration import LladaVLlmConfig

    return LladaVLlmConfig


@OMNI_MODEL_REGISTRY.register("llada_v_llm")
def _register_llada_v_llm_model():
    from .llm.modeling import LladaVLlm

    return LladaVLlm


@OMNI_ACCELERATED_MODEL_REGISTRY.register("llada_v_llm")
def _register_llada_v_llm_accelerated():
    from .llm.accelerated import LladaVLlmAccelerated

    return LladaVLlmAccelerated


from . import (
    hf_layout,  # noqa: F401, E402
    vision,  # noqa: F401, E402
)
