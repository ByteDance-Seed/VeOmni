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
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools import torchrun
from veomni.distributed.moe import moe_layer
from veomni.distributed.moe.ep_load_balance import replicas as ep_load_balance
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.ops.kernels.moe_experts.standard import npu
from veomni.utils.device import IS_NPU_AVAILABLE, get_torch_device


_EP_LAUNCH = LaunchSpec(nproc=2)


@pytest.fixture(scope="module")
def real_npu_ep_group():
    world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        yield None
        return
    if world_size != _EP_LAUNCH.nproc:
        pytest.skip("The native EP cases require two Ascend ranks.")
    get_torch_device().set_device(int(os.environ.get("LOCAL_RANK", "0")))
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("hccl")
    try:
        # Reuse the communicator across parameterized cases. Reinitializing an
        # HCCL default group against the same torchrun store can reuse stale keys.
        yield dist.group.WORLD
    finally:
        if owns_group:
            dist.destroy_process_group()
            clear_parallel_state()


def _run_npu_ep_case(group, worker, *args):
    if group is None:
        torchrun(worker, _EP_LAUNCH.nproc, *args)
    else:
        worker(*args)


@pytest.mark.launch_plan(provider=_EP_LAUNCH)
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Real singleton FSDP2 requires Ascend hardware")
@pytest.mark.parametrize("reduce_dtype", [torch.float32, torch.bfloat16])
def test_real_npu_singleton_fsdp_gradient_accumulation(real_npu_ep_group, reduce_dtype):
    _run_npu_ep_case(real_npu_ep_group, _singleton_fsdp_gradient_worker, reduce_dtype)


def _singleton_fsdp_gradient_worker(reduce_dtype):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from veomni.distributed.fsdp2.grad_scaling import configure_singleton_gradient_scaling

    device = torch.device("npu", int(os.environ.get("LOCAL_RANK", "0")))
    mesh = init_device_mesh("npu", (dist.get_world_size(), 1), mesh_dim_names=("ep", "efsdp"))["efsdp"]
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype)
    reference = nn.Sequential(*(nn.Linear(32, 32, device=device, dtype=torch.float32) for _ in range(2)))
    candidate = nn.Sequential(*(nn.Linear(32, 32, device=device, dtype=torch.float32) for _ in range(2)))
    candidate.load_state_dict(reference.state_dict())
    for native_layer, hooked_layer in zip(reference, candidate, strict=True):
        fully_shard(native_layer, mesh=mesh, mp_policy=policy)
        fully_shard(hooked_layer, mesh=mesh, mp_policy=policy)
        native_divide = (
            getattr(native_layer, "set_gradient_divide_factor", None) or native_layer.set_reduce_scatter_divide_factor
        )
        native_divide(8)
        assert configure_singleton_gradient_scaling(
            hooked_layer, mesh_size=1, reduce_dtype=reduce_dtype, gradient_divide_factor=8
        )
    fully_shard(reference, mesh=mesh, mp_policy=policy)
    fully_shard(candidate, mesh=mesh, mp_policy=policy)

    generator = torch.Generator().manual_seed(17 + dist.get_rank())
    for _ in range(2):
        inputs = torch.randn(4, 32, generator=generator).to(device=device, dtype=torch.bfloat16)
        reference_inputs = inputs.clone().requires_grad_()
        candidate_inputs = inputs.clone().requires_grad_()
        upstream = torch.randn(4, 32, generator=generator).to(device=device, dtype=torch.bfloat16)
        saved = upstream.clone()
        reference_output, candidate_output = reference(reference_inputs), candidate(candidate_inputs)
        torch.testing.assert_close(candidate_output, reference_output, rtol=0, atol=0)
        reference_output.backward(upstream)
        candidate_output.backward(upstream)
        get_torch_device().synchronize()
        for actual, expected in zip(candidate.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad.to_local(), expected.grad.to_local(), rtol=0, atol=0)
        torch.testing.assert_close(candidate_inputs.grad, reference_inputs.grad, rtol=0, atol=0)
        torch.testing.assert_close(upstream, saved, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=_EP_LAUNCH)
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Requires Ascend HCCL")
def test_npu_mixed_replica_layout_matches_off(real_npu_ep_group):
    _run_npu_ep_case(real_npu_ep_group, _check_mixed_layout)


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
        with patch.object(dist, "batch_isend_irecv", wraps=dist.batch_isend_irecv) as batch:
            y = npu.npu_fused_moe_forward(2, routing, ids, x, None, None, d, w, load_balancer=controller)
        if controller:
            # The forward sends the gate/up and down weights in separate batches.
            for call, weight in zip(batch.call_args_list, (w, d), strict=True):
                (op,) = call.args[0]
                assert op.group is parallel.ep_group and op.tensor.shape == weight.shape[1:]
                assert op.op is (dist.irecv if rank else dist.isend)
        y.float().sum().backward()
        return y, x.grad, routing.grad, w.grad, d.grad

    with use_parallel_state(parallel):
        expected = run(None)
        with patch.object(moe_layer, "_record_ep_balance") as record:
            actual = run(balancer)
        assert record.call_args.args[1].rank_loads_after == (5, 5)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)


@pytest.mark.launch_plan(provider=_EP_LAUNCH)
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Real split owner return requires Ascend hardware")
def test_real_npu_direct_owner_return_matches_buffered_prefixes(real_npu_ep_group):
    _run_npu_ep_case(real_npu_ep_group, _direct_owner_return_worker)


def _direct_owner_return_worker():
    real_npu_ep_group = dist.group.WORLD
    from veomni.ops.kernels.moe_experts.standard.npu_ep_memory import (
        _owner_token_counts,
        restore_owner_wgrad_inputs,
    )

    rank = dist.get_rank(real_npu_ep_group)
    device = torch.device("npu", int(os.environ.get("LOCAL_RANK", "0")))
    replicas = (
        ep_load_balance.ExpertReplica(0, 0, 0, 1, 0, 6, 2048),
        ep_load_balance.ExpertReplica(0, 0, 0, 1, 1, 7, 512),
        ep_load_balance.ExpertReplica(3, 1, 1, 0, 0, 2, 1024),
    )
    counts = torch.zeros(2, 4, dtype=torch.long)
    counts[rank, :2] = torch.tensor((512, 128) if rank == 0 else (768, 512))
    for replica in replicas:
        if replica.target_rank == rank:
            counts[rank, 2 + replica.target_slot] = replica.moved_tokens
    plan = SimpleNamespace(replicas=replicas, num_local_experts=2, tokens_per_local_physical_expert=counts)
    device_counts = _owner_token_counts(counts.sum(0), plan, rank).to(device)
    generator = torch.Generator().manual_seed(951 + rank)
    rows = int(counts.sum())
    tokens = torch.randn(rows, 2048, dtype=torch.bfloat16, generator=generator).to(device)
    grad = torch.randn(rows, 1024, dtype=torch.bfloat16, generator=generator).to(device)
    with torch.no_grad():
        reference = restore_owner_wgrad_inputs(tokens, grad, plan, real_npu_ep_group, device_counts)
        # Cover mixed layouts and a prefix inserted between two local runs.
        for direct_receiver in (rank == 0, True):
            direct = restore_owner_wgrad_inputs(
                tokens, grad, plan, real_npu_ep_group, device_counts, reuse_views=direct_receiver
            )
            get_torch_device().synchronize()
            assert all(torch.equal(a, b) for a, b in zip(reference, direct, strict=True))
            assert all(item.is_contiguous() for item in direct)
