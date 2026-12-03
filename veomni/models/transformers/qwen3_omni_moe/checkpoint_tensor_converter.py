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

"""
Runtime checkpoint tensor converter for Qwen3-Omni-MoE (thinker) models.

HuggingFace's own loader would convert the on-disk per-expert keys into the
fused modeling layout via `conversion_mapping.py` (the `qwen2_moe` recipe:
`MergeModulelist(dim=0) + Concatenate(dim=1)`). VeOmni's loader reads
safetensors directly and never invokes that recipe, so we reproduce it here.

    HF on-disk layout (per-expert split). The `model.layers.` spelling below is
    what a pre-5.23 release ships; a 5.23+ export spells it
    `thinker.model.language_model.layers.`. `_convert_fqn_to_index_mapping`
    renames the older form before this pattern runs, so both reach here:
        thinker.model.layers.{i}.mlp.experts.{j}.gate_proj.weight  [I, H]
        thinker.model.layers.{i}.mlp.experts.{j}.up_proj.weight    [I, H]
        thinker.model.layers.{i}.mlp.experts.{j}.down_proj.weight  [H, I]

    Target v5 modeling layout (fused):
        thinker.model.language_model.layers.{i}.mlp.experts.gate_up_proj  [E, 2*I, H]
        thinker.model.language_model.layers.{i}.mlp.experts.down_proj     [E, H, I]

VeOmni's training save path can emit the v5 fused layout directly (e.g.
`save_pretrained(save_original_format=False)`). Those keys do not match the
per-expert regex here, so `maybe_convert_checkpoint_tensor` passes them
through untouched — the fused shape already equals the modeling layout, so
dispatch copies them into place.

The talker tower (`talker.model.layers.{i}.mlp.experts.*`) uses the same
per-expert convention and the regex matches it too, but VeOmni builds the
model with `has_talker=False` and sizes this converter from the thinker
config. Talker keys therefore end up unexpected: `extra_parallel_stream_load`
skips them unread, while the whole-tensor loaders stack and then drop them.
"""

from typing import Dict, Optional

import torch.nn as nn

from ..._moe_per_expert_converter import PerExpertFusedCheckpointTensorConverter
from ...checkpoint.moe_map import (
    PER_EXPERT_SPLIT_TO_FUSED_PATTERN,
    convert_per_expert_fqn_mapping_to_fused,
)
from ...checkpoint.weights import rename_checkpoint_keys


class Qwen3OmniMoeCheckpointTensorConverter(PerExpertFusedCheckpointTensorConverter):
    """Per-expert -> fused converter for Qwen3-Omni-MoE thinker experts."""

    model_name = "Qwen3OmniMoe"


def create_qwen3_omni_moe_checkpoint_tensor_converter(model):
    """Factory registered on model classes via `_create_checkpoint_tensor_converter`.

    Resolves the text config from whichever top-level config is attached to the
    model:
    - ``Qwen3OmniMoeConfig`` (top) → ``config.thinker_config.text_config``
    - ``Qwen3OmniMoeThinkerConfig`` → ``config.text_config``
    - ``Qwen3OmniMoeThinkerTextConfig`` (the inner text submodel) → ``config``
    """
    config = model.config
    thinker_config = getattr(config, "thinker_config", config)
    text_config = getattr(thinker_config, "text_config", thinker_config)
    return Qwen3OmniMoeCheckpointTensorConverter(num_experts=text_config.num_experts)


def convert_qwen3_omni_moe_fqn_to_index_mapping(
    fqn_to_index_mapping: Dict[str, int], model: Optional[nn.Module] = None
) -> Dict[str, int]:
    """Align HF safetensors index keys with the live parameter names.

    Two independent rewrites, in order:

    1. The 5.23.0 `*ThinkerModel` insertion renamed the towers and the text
       backbone, so a released index still uses `thinker.audio_tower.*`,
       `thinker.visual.*` and `thinker.model.layers.*`. The load path applies
       `_checkpoint_conversion_mapping` for this; the export path must apply the
       same rename, or `save_safetensor_utils` filters every stale key out and
       writes a near-empty checkpoint (it only logs the drop). Reading the
       mapping off ``model`` keeps one source of truth for both directions.
    2. Per-expert tensors are fused into the single 3-D parameter the model holds.

    Order matters: the expert-fusion patterns are anchored on `...layers.*`, so
    the module-tree rename has to land first.
    """
    renamed = rename_checkpoint_keys(fqn_to_index_mapping, model)
    return convert_per_expert_fqn_mapping_to_fused(renamed, PER_EXPERT_SPLIT_TO_FUSED_PATTERN)
