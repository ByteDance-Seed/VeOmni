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

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from transformers import PretrainedConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.checkpoint.weights import init_empty_weights
from veomni.models.modeling_base import VeOmniPreTrainedModel, set_fsdp_cpu_offload_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_ACCEL_LAUNCH = LaunchSpec(nproc=2)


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
        self.post_init()


class _NestedDummyModel(VeOmniPreTrainedModel):
    config_class = _DummyConfig

    def __init__(self, config: _DummyConfig):
        super().__init__(config)
        self.stem = nn.Linear(4, 4, bias=False)
        self.child = _DummyModel(config)
        self.post_init()


def test_device_cpu_and_meta_defaults():
    mod = _DummyModel(_DummyConfig())
    assert mod.device == torch.device("cpu")

    with init_empty_weights():
        empty_mod = _DummyModel(_DummyConfig())
    assert empty_mod.device.type == "meta"

    with torch.device("meta"):
        meta_mod = _DummyModel(_DummyConfig())
    assert meta_mod.device.type == "meta"


def test_set_fsdp_cpu_offload_device_propagates_to_nested_models_and_preserves_meta():
    fake_dev = torch.device("privateuseone", 0)
    mod = _NestedDummyModel(_DummyConfig())
    set_fsdp_cpu_offload_device(mod, fake_dev)
    assert mod.device == fake_dev
    assert mod.child.device == fake_dev

    set_fsdp_cpu_offload_device(mod, None)
    assert mod.device == torch.device("cpu")
    assert mod.child.device == torch.device("cpu")

    with torch.device("meta"):
        meta_mod = _NestedDummyModel(_DummyConfig())
    set_fsdp_cpu_offload_device(meta_mod, fake_dev)
    assert meta_mod.device.type == "meta"
    assert meta_mod.child.device.type == "meta"


def _fsdp2_cpu_offload_device_worker() -> None:
    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.utils.device import get_device_id, get_device_type

    world_size = dist.get_world_size()
    _init_parallel_state(dp_size=world_size, dp_shard_size=world_size, dp_mode="fsdp2")
    try:
        expected_device = torch.device(get_device_type(), get_device_id())

        # FSDP2 with CPUOffloadPolicy: params stay on CPU, buffers move to accelerator,
        # and both root and unwrapped nested child report the indexed compute device.
        with init_empty_weights():
            offload_model = _NestedDummyModel(_DummyConfig())
        offload_model = build_parallelize_model(
            offload_model,
            weights_path=None,
            init_device="meta",
            mixed_precision=MixedPrecisionConfig(enable=False),
            enable_gradient_checkpointing=False,
            enable_fsdp_offload=True,
            basic_modules=[],
        )
        assert isinstance(offload_model, FSDPModule)
        assert not isinstance(offload_model.child, FSDPModule)
        assert all(param.device.type == "cpu" for param in offload_model.parameters())
        assert offload_model.child.table.device == expected_device
        assert offload_model.device == expected_device
        assert offload_model.child.device == expected_device

        # Clearing and re-recording via the public helper updates both root and nested child.
        set_fsdp_cpu_offload_device(offload_model, None)
        assert offload_model.device == torch.device("cpu")
        assert offload_model.child.device == torch.device("cpu")
        set_fsdp_cpu_offload_device(offload_model, expected_device)
        assert offload_model.device == expected_device
        assert offload_model.child.device == expected_device

        # FSDP2 without CPU offload: params live on accelerator and no offload marker is set.
        with init_empty_weights():
            accel_model = _NestedDummyModel(_DummyConfig())
        accel_model = build_parallelize_model(
            accel_model,
            weights_path=None,
            init_device="meta",
            mixed_precision=MixedPrecisionConfig(enable=False),
            enable_gradient_checkpointing=False,
            enable_fsdp_offload=False,
            basic_modules=[],
        )
        assert all(param.device == expected_device for param in accel_model.parameters())
        assert getattr(accel_model, "_fsdp_cpu_offload_device", None) is None
        assert getattr(accel_model.child, "_fsdp_cpu_offload_device", None) is None
        assert accel_model.device == expected_device
        assert accel_model.child.device == expected_device
        dist.barrier()
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_ACCEL_LAUNCH)
def test_device_reports_accelerator_for_nested_models_under_fsdp2_cpu_offload():
    from tests.tools.launch_utils import torchrun
    from veomni.utils.device import get_device_type, get_torch_device

    if (
        get_device_type() == "cpu"
        or not get_torch_device().is_available()
        or get_torch_device().device_count() < _ACCEL_LAUNCH.nproc
    ):
        pytest.skip(f"Requires {_ACCEL_LAUNCH.nproc} accelerator devices for FSDP2 CPU offload test.")
    torchrun(_fsdp2_cpu_offload_device_worker, _ACCEL_LAUNCH.nproc)
