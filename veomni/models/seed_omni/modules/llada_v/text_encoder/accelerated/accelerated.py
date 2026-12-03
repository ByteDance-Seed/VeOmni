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

"""Training hooks for :class:`LladaVTextEncoder`."""

from __future__ import annotations

from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from ....llada.text_encoder.accelerated.accelerated import TrainingMixin as LladaTextTrainingMixin
from ..modeling import LladaVTextEncoder


class TrainingMixin(LladaTextTrainingMixin):
    """Identical text packing and global sample-mean normalization to :class:`LladaTextEncoder`."""


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaVTextEncoderAccelerated(VeOmniMixin, LladaVTextEncoder):
    pass


__all__ = ["LladaVTextEncoderAccelerated", "TrainingMixin", "VeOmniMixin"]
