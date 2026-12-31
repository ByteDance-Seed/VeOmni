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

"""Single-accelerator integration tests for manual FSDP2/RL offloading helpers."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

from veomni.distributed.offloading import (
    load_gradients,
    load_model_to_gpu,
    load_optimizer,
    offload_gradients,
    offload_model_to_cpu,
    offload_optimizer,
)
from veomni.optim.muon import DistributedMuon
from veomni.optim.swap_adamw import SwapAdamW
from veomni.utils.device import FUSED_ADAMW_DEVICE_TYPES, get_device_id, get_device_type


pytestmark = pytest.mark.skipif(get_device_type() == "cpu", reason="accelerator backend required")


def _device() -> torch.device:
    return torch.device(get_device_type(), get_device_id())


class _TinyMLP(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


@pytest.mark.parametrize(
    ("fused", "foreach"),
    ((False, True), (True, False)),
    ids=("foreach", "fused"),
)
def test_model_grad_and_adamw_offload_roundtrip(fused: bool, foreach: bool):
    if fused and get_device_type() not in FUSED_ADAMW_DEVICE_TYPES:
        pytest.skip(f"fused AdamW not supported on {get_device_type()}")

    dev = _device()
    torch.manual_seed(7)
    model = _TinyMLP().to(dev)
    ref = _TinyMLP().to(dev)
    ref.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=fused, foreach=foreach)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, fused=fused, foreach=foreach)

    for step_idx in range(2):
        x = torch.randn(4, 16, device=dev)
        ref(x).sum().backward()
        ref_opt.step()
        ref_opt.zero_grad()

        model(x).sum().backward()
        offload_gradients(model)
        offload_model_to_cpu(model, empty_device_cache=False)
        offload_optimizer(opt)

        for p in model.parameters():
            assert p.device.type == "cpu"
            assert p.grad is None
        if step_idx > 0:
            for p in model.parameters():
                for v in opt.state[p].values():
                    if isinstance(v, torch.Tensor):
                        assert v.device.type == "cpu"

        load_model_to_gpu(model)
        load_gradients(model)
        load_optimizer(opt)

        for p in model.parameters():
            assert p.device == dev
            assert p.grad is not None and p.grad.device == dev
        if step_idx > 0:
            for p in model.parameters():
                step_t = opt.state[p]["step"]
                expected_step_type = dev.type if fused else "cpu"
                assert step_t.device.type == expected_step_type
                assert opt.state[p]["exp_avg"].device == dev
                assert opt.state[p]["exp_avg_sq"].device == dev

        opt.step()
        opt.zero_grad()

    for p, rp in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p.detach(), rp.detach(), atol=1e-5, rtol=1e-5)


@pytest.fixture(scope="module")
def single_rank_pg(tmp_path_factory):
    owns_pg = not dist.is_initialized()
    if owns_pg:
        store = dist.FileStore(str(tmp_path_factory.mktemp("verl_offload") / "store"), 1)
        dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        yield
    finally:
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_host_state_mixin_optimizers_offload_behavior(single_rank_pg):
    dev = _device()
    torch.manual_seed(11)

    # 1. SwapAdamW keeps host state intact and is skipped by offload/load_optimizer.
    swap_p = nn.Parameter(torch.randn(8, 8, device=dev))
    swap_opt = SwapAdamW([swap_p], lr=1e-2)
    swap_p.grad = torch.randn(8, 8, device=dev)
    swap_opt.step()
    host_ptr = swap_opt._host_states[swap_p]["exp_avg"].data_ptr()

    offload_optimizer(swap_opt)
    load_optimizer(swap_opt)
    assert swap_opt._host_states[swap_p]["exp_avg"].device.type == "cpu"
    assert swap_opt._host_states[swap_p]["exp_avg"].data_ptr() == host_ptr
    swap_p.grad = torch.randn(8, 8, device=dev)
    swap_opt.step()

    # 2. DistributedMuon(state_offload=True) is skipped with host state intact.
    muon_off_p = nn.Parameter(torch.randn(8, 8, device=dev))
    muon_off = DistributedMuon([muon_off_p], lr=1e-2, state_offload=True)
    muon_off_p.grad = torch.randn(8, 8, device=dev)
    muon_off.step()
    muon_host_ptr = muon_off._host_states[muon_off_p]["momentum_buffer"].data_ptr()

    offload_optimizer(muon_off)
    load_optimizer(muon_off)
    assert muon_off._host_states[muon_off_p]["momentum_buffer"].device.type == "cpu"
    assert muon_off._host_states[muon_off_p]["momentum_buffer"].data_ptr() == muon_host_ptr
    muon_off_p.grad = torch.randn(8, 8, device=dev)
    muon_off.step()

    # 3. DistributedMuon(state_offload=False) offloads to CPU and reloads to device normally.
    muon_res_p = nn.Parameter(torch.randn(8, 8, device=dev))
    muon_res = DistributedMuon([muon_res_p], lr=1e-2, state_offload=False)
    muon_res_p.grad = torch.randn(8, 8, device=dev)
    muon_res.step()
    assert muon_res.state[muon_res_p]["momentum_buffer"].device == dev

    offload_optimizer(muon_res)
    assert muon_res.state[muon_res_p]["momentum_buffer"].device.type == "cpu"
    load_optimizer(muon_res)
    assert muon_res.state[muon_res_p]["momentum_buffer"].device == dev
    muon_res_p.grad = torch.randn(8, 8, device=dev)
    muon_res.step()


def test_fsdp2_cpu_offload_policy_roundtrip(single_rank_pg):
    dev_type = get_device_type()
    dev = _device()
    mesh = init_device_mesh(dev_type, (1,))
    torch.manual_seed(19)
    model = _TinyMLP()
    policy = CPUOffloadPolicy()
    fully_shard(model.fc1, mesh=mesh, offload_policy=policy)
    fully_shard(model.fc2, mesh=mesh, offload_policy=policy)
    fully_shard(model, mesh=mesh, offload_policy=policy)
    model._fsdp_cpu_offload_enabled = True

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randn(4, 16, device=dev)
    model(x).sum().backward()

    offload_gradients(model)
    offload_model_to_cpu(model, empty_device_cache=False)
    offload_optimizer(opt)

    load_model_to_gpu(model)
    load_gradients(model)
    load_optimizer(opt, cpu_offload=True)

    opt.step()
    opt.zero_grad()

    # Verify CPU-offloaded optimizer states remained on CPU and next forward succeeds.
    for p in model.parameters():
        for v in opt.state[p].values():
            if isinstance(v, torch.Tensor):
                assert v.device.type == "cpu"
    out = model(torch.randn(4, 16, device=dev))
    assert out.shape == (4, 16)
