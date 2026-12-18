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


def set_fsdp_cpu_offload_device(model: nn.Module, device: torch.device | str | None) -> None:
    """Record the FSDP2 compute device on every ``VeOmniPreTrainedModel`` under ``model``.

    Under FSDP2 ``CPUOffloadPolicy``, parameters stay on CPU while buffers and
    forward/backward compute run on the accelerator. ``PreTrainedModel.device``
    reads ``next(self.parameters()).device``, which reports ``cpu`` in that setup.
    Wrappers (both VeOmni's ``parallelize_model_fsdp2`` and external FSDP2
    integrations) call this once after wrapping with ``CPUOffloadPolicy`` so both
    the wrapped root and any unwrapped nested ``VeOmniPreTrainedModel`` report
    the compute device. Pass ``None`` to clear the recorded device.
    """
    resolved = torch.device(device) if device is not None else None
    for sub in model.modules():
        if isinstance(sub, VeOmniPreTrainedModel):
            sub._fsdp_cpu_offload_device = resolved


class VeOmniPreTrainedModel(PreTrainedModel):
    """Adapt model-owned configs, retaining HF's model initialization behavior."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.config_class is not None:
            cls.config_class = get_veomni_config_class(cls.config_class)

    def __init__(self, config, *args, **kwargs):
        super().__init__(as_veomni_config(config), *args, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        # transformers>=5.27 defaults ``use_kernels=True`` whenever ``kernels``
        # is installed, downloading Hub kernels on every ``from_pretrained`` call
        # and bypassing VeOmni's own ``VeomniOp`` dispatch. Default it off unless
        # the caller explicitly opts in.
        if kwargs.get("use_kernels") is None:
            kwargs["use_kernels"] = False
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

    @property
    def device(self) -> torch.device:
        param_device = super().device
        if param_device.type == "cpu":
            offload_device = getattr(self, "_fsdp_cpu_offload_device", None)
            if offload_device is not None:
                return offload_device
        return param_device
