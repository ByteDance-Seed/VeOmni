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

from typing import Any

import torch
import torch.nn as nn

from ....mixins.base_mixin import BaseMixin
from ....mixins.inference_module_mixin import InferenceModuleMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, pre_forward
from ...module_modeling_base import PretrainedOmniModule
from .configuration import FakeModuleAConfig


class TrainingMixin(TrainingModuleMixin):
    """Turn a collated batch into the ``hidden`` the chain carries.

    The module has no preprocessor, so the batch reaches it as the collator
    left it: one ``conversation_list`` per sample. One ``hidden`` row per sample
    is all the chain needs to produce a loss that backpropagates through both
    modules.
    """

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[Any] | None = None,
        hidden: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if hidden is None:
            # No carrier (a plain chain with a pre-built ``hidden``) is a valid
            # graph input: this module only synthesises one when it is absent.
            weight = self.proj.weight
            batch = len(conversation_list) if conversation_list is not None else 1
            hidden = torch.ones(batch, self.config.hidden_size, device=weight.device, dtype=weight.dtype)
        return {"hidden": hidden}


class FakeModuleA(TrainingMixin, BaseMixin, InferenceModuleMixin, PretrainedOmniModule):
    """Identity-sized linear map: ``hidden → hidden``. No preprocessor / conversation."""

    config_class = FakeModuleAConfig
    base_model_prefix = "fake_module_a"
    supports_gradient_checkpointing = False
    _no_split_modules = ["FakeModuleA"]

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # This fixture module only projects hidden states and executes no attention.
        return attn_implementation

    def __init__(self, config: FakeModuleAConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.ones_(module.weight)

    def forward(self, hidden=None, **kwargs: Any) -> dict[str, Any]:
        outputs = dict(kwargs)
        if hidden is not None:
            outputs["hidden"] = self.proj(hidden)
        return outputs
