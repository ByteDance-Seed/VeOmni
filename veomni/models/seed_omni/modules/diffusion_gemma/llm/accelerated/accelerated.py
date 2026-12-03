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

from .......models.transformers.diffusion_gemma.parallel_plan import get_parallel_plan as _dg_parallel_plan
from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ..modeling import DiffusionGemmaLlm


_SELF_COND_KEYS = (
    "encoder_inputs_embeds",
    "decoder_inputs_embeds",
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

    def get_parallel_plan(self):
        return _dg_parallel_plan()


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class DiffusionGemmaLlmAccelerated(VeOmniMixin, DiffusionGemmaLlm):
    pass


__all__ = ["DiffusionGemmaLlmAccelerated", "TrainingMixin", "VeOmniMixin"]
