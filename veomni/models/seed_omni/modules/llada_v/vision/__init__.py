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

"""LLaDA-V's SigLIP tower as its own SeedOmni module.

Split out of the mask predictor so the tower gets its own parallel plan and its
own attention backend. ``model_type`` is ``llada_v_vision``, disjoint from the
vendored ``veomni.models.transformers.llada_v`` entries.
"""

from ... import (
    OMNI_ACCELERATED_MODEL_REGISTRY,
    OMNI_CONFIG_REGISTRY,
    OMNI_MODEL_REGISTRY,
    OMNI_PROCESSOR_REGISTRY,
)


@OMNI_CONFIG_REGISTRY.register("llada_v_vision")
def register_llada_v_vision_config():
    from .configuration import LladaVVisionConfig

    return LladaVVisionConfig


@OMNI_MODEL_REGISTRY.register("llada_v_vision")
def register_llada_v_vision_modeling():
    from .modeling import LladaVVision

    return LladaVVision


@OMNI_ACCELERATED_MODEL_REGISTRY.register("llada_v_vision")
def register_llada_v_vision_accelerated_model():
    from .accelerated import LladaVVisionAccelerated

    return LladaVVisionAccelerated


@OMNI_PROCESSOR_REGISTRY.register("llada_v_vision")
def register_llada_v_vision_processor():
    from .processing import LladaVVisionPreprocessor

    return LladaVVisionPreprocessor


__all__ = []
