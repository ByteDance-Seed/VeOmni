# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Unit tests for ``VeOmniPreTrainedModel`` base behavior."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, OffloadPolicy
from transformers import PretrainedConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.checkpoint.weights import init_empty_weights
from veomni.models.modeling_base import VeOmniPreTrainedModel


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _DummyConfig(PretrainedConfig):
    model_type = "veomni_dummy_base_test"

    def __init__(self, **kwargs):
        kwargs.setdefault("attn_implementation", "eager")
        super().__init__(**kwargs)


class _DummyModel(VeOmniPreTrainedModel):
    config_class = _DummyConfig

    def __init__(self, config: _DummyConfig):
        super().__init__(config)
        self.proj = nn.Linear(4, 4, bias=False)
        self.register_buffer("table", torch.zeros(4), persistent=False)


def _make_fake_fsdp_block(policy: OffloadPolicy, device: torch.device) -> nn.Module:
    block = nn.Linear(4, 4, bias=False)
    block.__class__ = type("FSDPLinear", (FSDPModule, nn.Linear), {})
    block._fake_state = SimpleNamespace(
        _fsdp_param_group=SimpleNamespace(offload_policy=policy, device=device),
    )
    return block


def test_device_cpu_and_meta_defaults():
    mod = _DummyModel(_DummyConfig())
    assert mod.device == torch.device("cpu")

    with init_empty_weights():
        empty_mod = _DummyModel(_DummyConfig())
    assert empty_mod.device.type == "meta"

    with torch.device("meta"):
        meta_mod = _DummyModel(_DummyConfig())
    assert meta_mod.device.type == "meta"


def test_device_uses_recorded_fsdp_cpu_offload_device_only_when_params_on_cpu():
    fake_dev = torch.device("privateuseone", 0)
    mod = _DummyModel(_DummyConfig())
    mod._fsdp_cpu_offload_device = fake_dev
    assert mod.device == fake_dev

    with torch.device("meta"):
        meta_mod = _DummyModel(_DummyConfig())
    meta_mod._fsdp_cpu_offload_device = fake_dev
    assert meta_mod.device.type == "meta"


def test_device_falls_back_to_fsdp_state_cpu_offload_policy(monkeypatch):
    fake_dev = torch.device("privateuseone", 1)
    mod = _DummyModel(_DummyConfig())
    mod.proj = _make_fake_fsdp_block(CPUOffloadPolicy(), fake_dev)

    monkeypatch.setattr(
        "torch.distributed.fsdp._fully_shard._fsdp_state._get_module_fsdp_state",
        lambda m: getattr(m, "_fake_state", None),
    )
    assert mod.device == fake_dev


def test_device_ignores_non_cpu_offload_fsdp_state(monkeypatch):
    fake_dev = torch.device("privateuseone", 1)
    mod = _DummyModel(_DummyConfig())
    mod.proj = _make_fake_fsdp_block(OffloadPolicy(), fake_dev)

    monkeypatch.setattr(
        "torch.distributed.fsdp._fully_shard._fsdp_state._get_module_fsdp_state",
        lambda m: getattr(m, "_fake_state", None),
    )
    assert mod.device == torch.device("cpu")
