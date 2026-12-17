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

"""Model boundary for opting native HF configs into VeOmni without global patches."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from .configuration_base import as_veomni_config, get_veomni_config_class


def _resolve_fsdp_offload_device(module: nn.Module) -> torch.device | None:
    """Return the FSDP2 compute device when ``module`` uses ``CPUOffloadPolicy``.

    Under FSDP2 ``CPUOffloadPolicy``, parameters stay on CPU while buffers and
    forward/backward compute run on the accelerator. ``PreTrainedModel.device``
    reads ``next(self.parameters()).device``, which reports ``cpu`` in that setup.
    """
    offload_device = getattr(module, "_fsdp_cpu_offload_device", None)
    if offload_device is not None:
        return offload_device

    from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule
    from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

    for sub in module.modules():
        if not isinstance(sub, FSDPModule):
            continue
        state = _get_module_fsdp_state(sub)
        group = state._fsdp_param_group if state is not None else None
        if group is not None and isinstance(group.offload_policy, CPUOffloadPolicy):
            return group.device
    return None


class VeOmniPreTrainedModel(PreTrainedModel):
    """Adapt model-owned configs, retaining HF's model initialization behavior."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.config_class is not None:
            cls.config_class = get_veomni_config_class(cls.config_class)

    def __init__(self, config, *args, **kwargs):
        super().__init__(as_veomni_config(config), *args, **kwargs)

    @property
    def device(self) -> torch.device:
        param_device = super().device
        if param_device.type == "cpu":
            offload_device = _resolve_fsdp_offload_device(self)
            if offload_device is not None:
                return offload_device
        return param_device
