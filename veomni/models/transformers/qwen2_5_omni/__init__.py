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

"""Qwen2.5-Omni modeling that calls local ``VeomniOp`` handles."""

from typing import Dict, Optional

import torch.nn as nn

from veomni.models.checkpoint.weights import rename_checkpoint_keys
from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODEL_PROCESSOR_REGISTRY, MODELING_REGISTRY


def convert_qwen2_5_omni_fqn_to_index_mapping(
    fqn_to_index_mapping: Dict[str, int], model: Optional[nn.Module] = None
) -> Dict[str, int]:
    """Apply the model's ``_checkpoint_conversion_mapping`` to exported index keys.

    transformers 5.23.0 inserted `*ThinkerModel`, so a released checkpoint's index
    still spells the towers as `thinker.audio_tower.*` / `thinker.visual.*` and
    the backbone as `thinker.model.layers.*`. The load path remaps those through
    `_checkpoint_conversion_mapping`; the export path has to do the same, because
    `save_safetensor_utils` filters the index against the live `state_dict` and
    only logs whatever it drops.

    Qwen2.5-Omni has no fused expert parameters, so this is the rename alone.
    """
    return rename_checkpoint_keys(fqn_to_index_mapping, model)


@MODEL_CONFIG_REGISTRY.register("qwen2_5_omni")
def register_qwen2_5_omni_config():
    from .configuration_qwen2_5_omni import Qwen2_5OmniConfig

    return Qwen2_5OmniConfig


def _get_qwen2_5_omni_modeling_classes():
    from .modeling_qwen2_5_omni import (
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniThinkerForConditionalGeneration,
        Qwen2_5OmniThinkerTextModel,
    )

    # transformers 5.23.0 inserted `*ThinkerModel`, renaming the towers and the
    # text backbone. `_checkpoint_conversion_mapping` handles the load direction;
    # the export direction needs the same rename or `save_safetensor_utils`
    # silently drops every stale index key. Wired here, not in the registering
    # function, so every registry entry point returns a class that has it.
    for model_cls in (
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniThinkerForConditionalGeneration,
        Qwen2_5OmniThinkerTextModel,
    ):
        model_cls._convert_fqn_to_index_mapping = staticmethod(convert_qwen2_5_omni_fqn_to_index_mapping)

    return (
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniThinkerForConditionalGeneration,
        Qwen2_5OmniThinkerTextModel,
    )


@MODELING_REGISTRY.register("qwen2_5_omni")
def register_qwen2_5_omni_modeling(architecture: str | None):
    top_cls, thinker_cls, text_cls = _get_qwen2_5_omni_modeling_classes()
    architecture = architecture or ""

    if "ThinkerTextModel" in architecture:
        return text_cls
    if "TalkerForConditionalGeneration" in architecture:
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
            Qwen2_5OmniTalkerForConditionalGeneration,
        )

        return Qwen2_5OmniTalkerForConditionalGeneration
    if "TalkerModel" in architecture:
        from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniTalkerModel

        return Qwen2_5OmniTalkerModel
    if "ThinkerForConditionalGeneration" in architecture:
        return thinker_cls
    return top_cls


@MODELING_REGISTRY.register("qwen2_5_omni_thinker")
def register_qwen2_5_omni_thinker_modeling(_architecture: str | None):
    _, thinker_cls, _ = _get_qwen2_5_omni_modeling_classes()
    return thinker_cls


@MODELING_REGISTRY.register("qwen2_5_omni_text")
def register_qwen2_5_omni_text_modeling(_architecture: str | None):
    _, _, text_cls = _get_qwen2_5_omni_modeling_classes()
    return text_cls


@MODEL_PROCESSOR_REGISTRY.register("Qwen2_5OmniProcessor")
def register_qwen2_5_omni_processor():
    from .processing_qwen2_5_omni import Qwen2_5OmniProcessor

    return Qwen2_5OmniProcessor
