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

"""Register all five Qwen4 SeedOmni modules, HF layout, and offline converter."""

from .. import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY, OMNI_PROCESSOR_REGISTRY
from . import convert_model, hf_layout  # noqa: F401  (side-effect registration)


@OMNI_CONFIG_REGISTRY.register("qwen4_vision")
def _qwen4_vision_config():
    from .vision.configuration import Qwen4VisionEncoderConfig

    return Qwen4VisionEncoderConfig


@OMNI_MODEL_REGISTRY.register("qwen4_vision")
def _qwen4_vision_model():
    from .vision.modeling import Qwen4VisionEncoder

    return Qwen4VisionEncoder


@OMNI_PROCESSOR_REGISTRY.register("qwen4_vision")
def _qwen4_vision_processor():
    from .vision.processing import Qwen4VisionPreprocessor

    return Qwen4VisionPreprocessor


@OMNI_CONFIG_REGISTRY.register("qwen4_text_encoder")
def _qwen4_text_encoder_config():
    from .text_encoder.configuration import Qwen4TextEncoderConfig

    return Qwen4TextEncoderConfig


@OMNI_MODEL_REGISTRY.register("qwen4_text_encoder")
def _qwen4_text_encoder_model():
    from .text_encoder.modeling import Qwen4TextEncoder

    return Qwen4TextEncoder


@OMNI_PROCESSOR_REGISTRY.register("qwen4_text_encoder")
def _qwen4_text_encoder_processor():
    from .text_encoder.processing import Qwen4TextEncoderPreprocessor

    return Qwen4TextEncoderPreprocessor


@OMNI_CONFIG_REGISTRY.register("qwen4_ple")
def _qwen4_ple_config():
    from .ple.configuration import Qwen4PLEConfig

    return Qwen4PLEConfig


@OMNI_MODEL_REGISTRY.register("qwen4_ple")
def _qwen4_ple_model():
    from .ple.modeling import Qwen4PLEModule

    return Qwen4PLEModule


@OMNI_CONFIG_REGISTRY.register("qwen4_llm")
def _qwen4_llm_config():
    from .llm.configuration import Qwen4LLMConfig

    return Qwen4LLMConfig


@OMNI_MODEL_REGISTRY.register("qwen4_llm")
def _qwen4_llm_model():
    from .llm.modeling import Qwen4LLM

    return Qwen4LLM


@OMNI_CONFIG_REGISTRY.register("qwen4_mtp")
def _qwen4_mtp_config():
    from .mtp.configuration import Qwen4MTPConfig

    return Qwen4MTPConfig


@OMNI_MODEL_REGISTRY.register("qwen4_mtp")
def _qwen4_mtp_model():
    from .mtp.modeling import Qwen4MTP

    return Qwen4MTP
