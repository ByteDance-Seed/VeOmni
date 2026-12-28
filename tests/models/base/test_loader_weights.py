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

"""models weight I/O: empty init and save/load.

Model-level ``weights_path`` loading (dense, merged MoE, VL, Omni) lives in
``tests/models/base/test_low_precision_oracle.py``. This file only covers the
tensor I/O primitives.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard

from veomni.models.checkpoint.weights import init_empty_weights, load_model_weights, save_model_weights


def test_init_empty_weights_puts_params_on_meta():
    with init_empty_weights():
        module = torch.nn.Linear(3, 3)
    assert module.weight.is_meta
    assert module.bias.is_meta


def test_save_and_load_roundtrip(tmp_path):
    src = torch.nn.Linear(4, 4, bias=True)
    with torch.no_grad():
        src.weight.fill_(1.5)
        src.bias.fill_(0.25)

    save_model_weights(str(tmp_path), src.state_dict(), global_rank=0, save_dtype="float32")

    dst = torch.nn.Linear(4, 4, bias=True)
    dst.config = SimpleNamespace()
    with torch.no_grad():
        dst.weight.zero_()
        dst.bias.zero_()
    load_model_weights(dst, str(tmp_path), init_device="cpu")

    assert torch.equal(dst.weight, src.weight)
    assert torch.equal(dst.bias, src.bias)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_dispatch_parameter_preserves_parameter_without_data_access(requires_grad):
    """Loading must retain parameter identity without constructing a .data alias."""
    from veomni.models.checkpoint.weights import _dispatch_parameter

    class NoDataParameter(nn.Parameter):
        @property
        def data(self):
            raise RuntimeError("Legacy .data access is invalid for pinned offloaded storage")

    model = nn.Module()
    model.register_parameter("weight", NoDataParameter(torch.zeros(3, 4), requires_grad=requires_grad))
    parameter = model.weight
    pointer = parameter.data_ptr()
    expected = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    _dispatch_parameter(model, "weight", expected)
    assert model.weight is parameter
    assert parameter.data_ptr() == pointer
    assert parameter.requires_grad == requires_grad
    assert parameter.dtype == torch.float32
    torch.testing.assert_close(parameter, expected.float(), rtol=0, atol=0)


def test_dispatch_parameter_dtensor_without_data_access(tmp_path, monkeypatch):
    """Keep native DTensor copy semantics and its existing FSDP-owned local shard."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    from veomni.models.checkpoint.weights import _dispatch_parameter

    if dist.is_initialized():
        pytest.skip("This CPU-only regression owns its isolated single-rank process group")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])
        placements = [Shard(0)]
        value = DTensor.from_local(torch.zeros(3, 4), mesh, placements)
        model = nn.Module()
        model.register_parameter("weight", nn.Parameter(value))
        parameter = model.weight
        pointer = parameter.to_local().data_ptr()
        expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)

        def reject_data(_):
            raise RuntimeError("Legacy DTensor .data access is invalid for pinned offloaded storage")

        with monkeypatch.context() as patch:
            patch.setattr(DTensor, "data", property(reject_data))
            _dispatch_parameter(model, "weight", expected, lambda t, m, p: DTensor.from_local(t, m, p))
        assert model.weight is parameter
        assert parameter.requires_grad
        assert parameter.to_local().data_ptr() == pointer
        assert parameter.device_mesh == mesh and parameter.placements == tuple(placements)
        torch.testing.assert_close(parameter.to_local(), expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()
