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


def _alias_state():
    return _init_parallel_state(
        dp_size=2, dp_shard_size=2, device_type="npu", extra_parallel_sizes=(2,), name="npu_replica_test"
    )


@pytest.fixture(scope="module")
def alias_parallel_state(real_npu_ep_group):
    # A local pytest invocation spawns fresh workers that must initialize their own mesh.
    return _alias_state() if real_npu_ep_group is not None else None


@pytest.mark.launch_plan(provider=_EP_LAUNCH)
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Real NPU fused MoE balance requires torch_npu and Ascend hardware")
@pytest.mark.parametrize(
    "optimize_memory,mixed_routing,strided_replica_rank",
    [(False, False, False), (False, True, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_real_npu_two_rank_alias_forward_backward_and_owner_gradient(
    optimize_memory, mixed_routing, strided_replica_rank, alias_parallel_state
):
    _run_npu_ep_case(
        alias_parallel_state,
        _alias_forward_backward_worker,
        alias_parallel_state,
        optimize_memory,
        mixed_routing,
        strided_replica_rank,
    )


def _alias_forward_backward_worker(parallel, optimize_memory, mixed_routing, strided_replica_rank):
    from veomni.distributed.moe import moe_layer

    parallel = _alias_state() if parallel is None else parallel
    group = parallel.ep_group
    rank = dist.get_rank(group)
    device = torch.device("npu", int(os.environ.get("LOCAL_RANK", "0")))
    rows = 4 if rank else 6
    ids = torch.zeros(rows, 1, dtype=torch.long, device=device)
    if mixed_routing:
        ids[-1] = 1
    tokens = torch.linspace(0.7 if rank else 0.1, 1.0 if rank else 0.6, rows, device=device, dtype=torch.bfloat16)
    scores = torch.linspace(0.25, 1.0, rows, device=device, dtype=torch.bfloat16)
    gate = tokens.new_tensor([5 if rank else 2, 1]).view(1, 2, 1)
    down = tokens.new_tensor([[[7 if rank else 3]]])
    pool = ep_load_balance.ReplicaBufferPool() if optimize_memory else None
    balancer = ep_load_balance._Qwen3_5MoEEPLoadBalancer(group, 2, 1, 0, buffer_pool=pool)

    def run(controller):
        x, routing = tokens.view(-1, 1).clone(), scores.view(-1, 1).clone()
        w = gate.clone()
        if controller and strided_replica_rank and rank:
            w = w.repeat_interleave(2, dim=1)[:, ::2]
            assert not w.is_contiguous()
        params = [value.requires_grad_() for value in (x, routing, w, down.clone())]
        out = npu.npu_fused_moe_forward(2, routing, ids, x, None, None, params[-1], w, load_balancer=controller)
        assert torch.equal(routing.flatten(), scores)
        out.float().sum().backward()
        return (out, *(value.grad for value in params))

    with use_parallel_state(parallel):
        reference = run(None)
        with (
            patch.object(moe_layer, "_record_ep_balance") as record,
            patch.object(dist, "batch_isend_irecv", wraps=dist.batch_isend_irecv) as batch,
        ):
            actual = run(balancer)
        record.assert_called_once()
        plan = record.call_args.args[1]
        assert plan.rank_loads_after == (5, 5)
        assert [item.moved_tokens for item in plan.replicas] == [3 if mixed_routing else 5]
        assert (plan._host_routing is not None) == optimize_memory
        if optimize_memory:
            physical, logical = plan._host_routing
            assert torch.equal(logical, ids.cpu()) and torch.equal(physical, plan.selected_physical_experts.cpu())
            assert all(call.args[0][0].group is group for call in batch.call_args_list[:2])
            assert batch.call_count >= 2
        for value, expected in zip(actual, reference, strict=True):
            assert torch.isfinite(value).all()
            torch.testing.assert_close(value, expected, rtol=1e-3, atol=1e-4)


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


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Real NPU grouped matmul requires Ascend hardware")
@pytest.mark.parametrize(
    "in_dim,out_dim,backward", [(2048, 1024, False), (512, 2048, False), (1024, 2048, True), (2048, 512, True)]
)
@pytest.mark.parametrize("replicas", [1, 8])
def test_real_npu_mixed_segment_one_output_matches_fallback(in_dim, out_dim, backward, replicas):
    import torch_npu

    from veomni.ops.kernels.moe_experts.standard.npu import npu_group_gemm
    from veomni.ops.kernels.moe_experts.standard.npu_ep_memory import segmented_group_gemm

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    get_torch_device().set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    torch.manual_seed(761)
    local_counts = [0 if j % 11 == 0 else 400 + 5 * j for j in range(32)]
    replica_counts = [117] if replicas == 1 else [0, 700, 210, 0, 380, 0, 90, 1]
    shape = (in_dim, out_dim) if backward else (out_dim, in_dim)
    local = torch.randn(32, *shape, dtype=torch.bfloat16).to(device)
    replica = torch.randn(replicas, *shape, dtype=torch.bfloat16).to(device)
    if backward:
        local, replica = local.transpose(1, 2), replica.transpose(1, 2)
    tokens = torch.randn(sum(local_counts + replica_counts), in_dim, dtype=torch.bfloat16).to(device)
    counts = torch.tensor(local_counts + replica_counts, dtype=torch.long, device=device)
    local_tokens = sum(local_counts)
    with torch.no_grad():
        expected = torch.cat(
            (
                npu_group_gemm(tokens[:local_tokens], local.transpose(1, 2), counts[:32]),
                npu_group_gemm(tokens[local_tokens:], replica.transpose(1, 2), counts[32:]),
            )
        )
        with patch.object(torch_npu, "npu_grouped_matmul", wraps=torch_npu.npu_grouped_matmul) as calls:
            actual = segmented_group_gemm(tokens, local, replica, counts, local_tokens, npu_group_gemm)
            calls.assert_called_once()
            assert all(weight.ndim == 2 for weight in calls.call_args.args[1])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.stride() == expected.stride()
        assert torch_npu.get_npu_format(actual) == torch_npu.get_npu_format(expected)
