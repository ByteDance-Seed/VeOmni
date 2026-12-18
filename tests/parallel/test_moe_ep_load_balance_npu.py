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

import os

import pytest
import torch
import torch.distributed as dist

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools import torchrun
from veomni.distributed.moe.ep_load_balance import replicas as ep_load_balance
from veomni.distributed.parallel_state import _init_parallel_state, use_parallel_state
from veomni.ops.kernels.moe_experts.standard import npu
from veomni.utils.device import IS_NPU_AVAILABLE


_EP_LAUNCH = LaunchSpec(nproc=2)


@pytest.mark.launch_plan(provider=_EP_LAUNCH)
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires Ascend HCCL")
def test_npu_mixed_replica_layout_matches_off():
    torchrun(_check_mixed_layout, _EP_LAUNCH.nproc)


def _check_mixed_layout():
    parallel = _init_parallel_state(
        dp_size=2, dp_shard_size=2, device_type="npu", extra_parallel_sizes=(2,), name="npu_replica_test"
    )
    rank = dist.get_rank(parallel.ep_group)
    device = torch.device("npu", int(os.environ.get("LOCAL_RANK", "0")))
    rows = 4 if rank else 6
    ids = torch.zeros(rows, 1, dtype=torch.long, device=device)
    ids[-1] = 1
    tokens = torch.linspace(
        0.7 if rank else 0.1, 1.0 if rank else 0.6, rows, device=device, dtype=torch.bfloat16
    ).view(-1, 1)
    scores = torch.linspace(0.25, 1.0, rows, device=device, dtype=tokens.dtype).view(-1, 1)
    gate = tokens.new_tensor([5 if rank else 2, 1]).view(1, 2, 1)
    down = tokens.new_tensor([[[7 if rank else 3]]])
    balancer = ep_load_balance._Qwen3_5MoEEPLoadBalancer(
        parallel.ep_group, 2, 1, 0, buffer_pool=ep_load_balance.ReplicaBufferPool()
    )

    def run(controller):
        x, routing, w, d = (t.clone().requires_grad_() for t in (tokens, scores, gate, down))
        # Only the receiving rank takes the strided fallback. Both ranks must
        # still return the same messages to the expert owner.
        if controller and rank:
            w = w.detach().repeat_interleave(2, dim=1)[:, ::2].requires_grad_()
        y = npu.npu_fused_moe_forward(2, routing, ids, x, None, None, d, w, load_balancer=controller)
        y.float().sum().backward()
        return y, x.grad, routing.grad, w.grad, d.grad

    with use_parallel_state(parallel):
        expected = run(None)
        actual = run(balancer)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
