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

"""Training hooks for :class:`DiffusionGemmaVision`."""

from __future__ import annotations

from typing import Any

from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ..modeling import DiffusionGemmaVision


_VISION_KEYS = ("encoder_inputs_embeds", "pixel_values", "image_position_ids", "image_mask")


class TrainingMixin(TrainingModuleMixin):
    """Forward vision inputs only; this module emits no ``_loss``."""

    emits_loss: bool = False

    @pre_forward("forward")
    def forward_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _VISION_KEYS if k in kwargs}


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class DiffusionGemmaVisionAccelerated(VeOmniMixin, DiffusionGemmaVision):
    pass


__all__ = ["DiffusionGemmaVisionAccelerated", "TrainingMixin", "VeOmniMixin"]
