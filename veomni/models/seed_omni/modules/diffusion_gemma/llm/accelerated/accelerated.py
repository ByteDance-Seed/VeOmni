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

"""Training hooks and Expert Parallel plan for :class:`DiffusionGemmaLlm`."""

from __future__ import annotations

from typing import Any

from torch.distributed._tensor import Shard

from .......distributed.parallel_plan import ParallelPlan
from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ..modeling import DiffusionGemmaLlm


_SELF_COND_KEYS = (
    "encoder_inputs_embeds",
    "decoder_inputs_embeds",
    "image_embeds",
    "image_mask",
    "attention_mask",
    "position_ids",
    "mm_token_type_ids",
    "decoder_attention_mask",
    "decoder_position_ids",
    "pack_samples",
    "self_conditioning_active",
    "self_conditioning_batch_invariant",
)

_FORWARD_KEYS = (
    "encoder_inputs_embeds",
    "decoder_inputs_embeds",
    "image_embeds",
    "image_mask",
    "attention_mask",
    "position_ids",
    "mm_token_type_ids",
    "decoder_attention_mask",
    "decoder_position_ids",
    "self_conditioning_embeddings",
    "self_conditioning_mask",
    "pack_samples",
)


class TrainingMixin(TrainingModuleMixin):
    """Filter inputs for ``self_cond`` and ``forward`` and declare DiffusionGemma's EP plan."""

    emits_loss: bool = False

    @pre_forward("self_cond")
    def self_cond_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _SELF_COND_KEYS if k in kwargs}

    @pre_forward("forward")
    def forward_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _FORWARD_KEYS if k in kwargs}

    def get_parallel_plan(self) -> ParallelPlan:
        """Shard the single shared expert weight stack along the expert axis — no retie needed."""
        return ParallelPlan(
            extra_parallel_plan={
                "ep": {
                    "decoder.layers.*.experts.gate_up_proj": Shard(0),
                    "decoder.layers.*.experts.down_proj": Shard(0),
                }
            },
        )


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class DiffusionGemmaLlmAccelerated(VeOmniMixin, DiffusionGemmaLlm):
    pass


__all__ = ["DiffusionGemmaLlmAccelerated", "TrainingMixin", "VeOmniMixin"]
