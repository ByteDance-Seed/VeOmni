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

"""Training hooks and Expert Parallel plan for :class:`LladaMoeLlm`."""

from __future__ import annotations

from typing import Any

from torch.distributed._tensor import Shard

from .......distributed.parallel_plan import ParallelPlan
from .....mixins.base_mixin import BaseMixin
from .....mixins.inference_module_mixin import InferenceModuleMixin
from .....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ....llada.llm.accelerated.accelerated import _BACKBONE_KEYS
from ..modeling import LladaMoeLlm


class TrainingMixin(TrainingModuleMixin):
    """Forward packed backbone inputs and declare the ``ep`` sharding plan."""

    emits_loss: bool = False

    @pre_forward("forward")
    def forward_pre(self, **kwargs: Any) -> dict[str, Any]:
        return {k: kwargs[k] for k in _BACKBONE_KEYS if k in kwargs}

    def get_parallel_plan(self) -> ParallelPlan:
        """Shard fused expert weights over the ``ep`` group."""
        ep_plan = {
            "language_model.layers.*.mlp.experts.gate_up_proj": Shard(0),
            "language_model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


class VeOmniMixin(BaseMixin, TrainingMixin, InferenceModuleMixin):
    pass


class LladaMoeLlmAccelerated(VeOmniMixin, LladaMoeLlm):
    pass


__all__ = ["LladaMoeLlmAccelerated", "TrainingMixin", "VeOmniMixin"]
