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

"""DiffusionGemma SeedOmni modules (``diffusion_gemma_vision`` + ``diffusion_gemma_text_encoder`` + ``diffusion_gemma_llm``)."""

from .. import (
    OMNI_ACCELERATED_MODEL_REGISTRY,
    OMNI_CONFIG_REGISTRY,
    OMNI_MODEL_REGISTRY,
    OMNI_PROCESSOR_REGISTRY,
)
from . import hf_layout  # noqa: F401 - register DIFFUSION_GEMMA_HF_LAYOUT at import time


@OMNI_CONFIG_REGISTRY.register("diffusion_gemma_vision")
def _register_diffusion_gemma_vision_config():
    from .vision.configuration import DiffusionGemmaVisionConfig

    return DiffusionGemmaVisionConfig


@OMNI_MODEL_REGISTRY.register("diffusion_gemma_vision")
def _register_diffusion_gemma_vision_model():
    from .vision.modeling import DiffusionGemmaVision

    return DiffusionGemmaVision


@OMNI_ACCELERATED_MODEL_REGISTRY.register("diffusion_gemma_vision")
def _register_diffusion_gemma_vision_accelerated():
    from .vision.accelerated import DiffusionGemmaVisionAccelerated

    return DiffusionGemmaVisionAccelerated


@OMNI_CONFIG_REGISTRY.register("diffusion_gemma_text_encoder")
def _register_diffusion_gemma_text_encoder_config():
    from .text_encoder.configuration import DiffusionGemmaTextEncoderConfig

    return DiffusionGemmaTextEncoderConfig


@OMNI_MODEL_REGISTRY.register("diffusion_gemma_text_encoder")
def _register_diffusion_gemma_text_encoder_model():
    from .text_encoder.modeling import DiffusionGemmaTextEncoder

    return DiffusionGemmaTextEncoder


@OMNI_ACCELERATED_MODEL_REGISTRY.register("diffusion_gemma_text_encoder")
def _register_diffusion_gemma_text_encoder_accelerated():
    from .text_encoder.accelerated import DiffusionGemmaTextEncoderAccelerated

    return DiffusionGemmaTextEncoderAccelerated


@OMNI_PROCESSOR_REGISTRY.register("diffusion_gemma_text_encoder")
def _register_diffusion_gemma_text_encoder_processor():
    from .text_encoder.processing import DiffusionGemmaTextEncoderPreprocessor

    return DiffusionGemmaTextEncoderPreprocessor


@OMNI_CONFIG_REGISTRY.register("diffusion_gemma_llm")
def _register_diffusion_gemma_llm_config():
    from .llm.configuration import DiffusionGemmaLlmConfig

    return DiffusionGemmaLlmConfig


@OMNI_MODEL_REGISTRY.register("diffusion_gemma_llm")
def _register_diffusion_gemma_llm_model():
    from .llm.modeling import DiffusionGemmaLlm

    return DiffusionGemmaLlm


@OMNI_ACCELERATED_MODEL_REGISTRY.register("diffusion_gemma_llm")
def _register_diffusion_gemma_llm_accelerated():
    from .llm.accelerated import DiffusionGemmaLlmAccelerated

    return DiffusionGemmaLlmAccelerated
