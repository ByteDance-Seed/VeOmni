"""Exercise EP route preservation, replica exchange and gradient ownership."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe import comm, ep_load_balance
from veomni.distributed.moe.ep_load_balance import buffer as ep_buffer
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, create_stream, get_device_type, get_torch_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _check_exchange(group, ids, skewed):
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    plan = ep_load_balance.build_ep_balance_plan(ids, 2 * size, group, 1)
    assert bool(plan.replicas) == skewed
    if skewed:
        assert max(plan.rank_loads_after) < max(plan.rank_loads_before)
    else:
        assert torch.equal(plan.selected_physical_experts, ids)

    # Send logical IDs through the actual physical splits. Each received row
    # must see its original expert, even on a different rank.
    physical = plan.selected_physical_experts.flatten()
    outgoing = ids.flatten()[physical.argsort(stable=True)]
    received = ids.new_empty(sum(plan.output_splits))
    dist.all_to_all_single(received, outgoing, list(plan.output_splits), list(plan.input_splits), group=group)
    # Use nonzero weights so an unfilled replica cannot look like expert zero.
    weight = torch.arange(2 * rank + 1, 2 * rank + 3, dtype=torch.float32, requires_grad=True)
    replicas = ep_load_balance.ExpertReplicaTransfer.start(weight, plan, group).wait()
    combined = ep_load_balance.cat_local_and_replica_weights(weight, replicas, plan, group)
    counts = plan.tokens_per_local_physical_expert
    rows = combined.repeat(size).repeat_interleave(counts.flatten())
    torch.testing.assert_close(rows, received.float() + 1, rtol=0, atol=0)
    assert len(rows) == plan.rank_loads_after[rank]

    # Each sender contributed the same histogram. All replica gradients
    # must return to the original owner exactly once.
    rows.sum().backward()
    expected = torch.bincount(ids.flatten(), minlength=2 * size).view(size, 2)[rank] * size
    torch.testing.assert_close(weight.grad, expected.float(), rtol=0, atol=0)


def _worker(rank, size, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size, timeout=timedelta(seconds=45))
    try:
        balanced = torch.arange(2 * size).view(-1, 2)
        skewed = torch.tensor([[0, 1], [0, 2], [1, 0], [0, 1]] * 4)
        _check_exchange(dist.group.WORLD, balanced, False)
        _check_exchange(dist.group.WORLD, skewed, True)
        # Exercise two-rank EP with non-contiguous global ranks in the same spawn.
        groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
        group = groups[rank % 2]
        _check_exchange(group, balanced[:2], False)
        _check_exchange(group, skewed, True)
    finally:
        dist.destroy_process_group()


_GLOO_LAUNCH = LaunchSpec(nproc=4, device="cpu")


@pytest.mark.launch_plan(provider=_GLOO_LAUNCH)
def test_replica_exchange_and_gradient_return(tmp_path):
    size = _GLOO_LAUNCH.nproc
    mp.spawn(_worker, args=(size, (tmp_path / "executor").as_uri()), nprocs=size)


@pytest.mark.parametrize("coalesces,expected", [(False, [[0, 1, 3], [2, 4]]), (True, [[0, 1, 2, 3, 4]])])
def test_hccl_repeated_peers_preserve_message_order(monkeypatch, coalesces, expected):
    tensor = SimpleNamespace(device=SimpleNamespace(type="npu"))
    send, recv = dist.isend, dist.irecv
    pairs = [(send, 1), (recv, 1), (send, 1), (send, 2), (recv, 1)]
    ops = [SimpleNamespace(op=op, peer=peer, tensor=tensor, index=i) for i, (op, peer) in enumerate(pairs)]
    batches = []

    def submit(batch):
        batches.append([op.index for op in batch])
        return batch

    monkeypatch.setattr(comm, "_npu_p2p_coalesces", lambda device: coalesces)
    monkeypatch.setattr(dist, "batch_isend_irecv", submit)
    comm.batch_ep_p2p(ops)
    assert batches == expected


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.parametrize("capacity", [0, 1])
def test_accelerator_multistream_reuse_and_eviction(capacity):
    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE):
        pytest.skip("Requires CUDA or NPU streams.")
    api = get_torch_device()
    reference = torch.empty(512, 512, device=get_device_type())
    pool = ep_buffer.ReplicaBufferPool(max_cached=capacity)
    lease = pool.acquire(reference, reference.shape)
    pointer = lease.tensor.data_ptr()
    lease.tensor.fill_(7)
    streams = [create_stream() for _ in range(2)]
    results = []
    current = api.current_stream()
    events = [ep_buffer.create_event() for _ in streams]
    with (
        patch.object(ep_buffer, "create_event", side_effect=events),
        patch.object(lease.tensor, "record_stream", wraps=lease.tensor.record_stream) as register,
    ):
        for stream in streams:
            stream.wait_stream(current)
            with api.stream(stream):
                results.append(lease.tensor.clone())
                lease.record_use()
        assert register.call_args_list == [call(stream) for stream in streams]
    del register  # Release the bound method's reference before testing eviction.
    lease.release()
    wait_event = type(current).wait_event
    with patch.object(type(current), "wait_event", autospec=True, side_effect=wait_event) as wait:
        replacement = pool.acquire(reference, reference.shape)
    if capacity:
        assert replacement.tensor.data_ptr() == pointer
        wait.assert_has_calls([call(current, event) for event in events], any_order=True)
    replacement.tensor.fill_(19)
    for stream, result in zip(streams, results, strict=True):
        stream.synchronize()
        torch.testing.assert_close(result, torch.full_like(reference, 7))


@pytest.mark.parametrize(
    ("ep_size", "num_local_experts", "max_replicas", "dtype"),
    [
        (8, 4, 2, torch.uint8),
        (16, 16, 4, torch.uint8),  # 256 experts on the uint8 upper boundary.
        (16, 20, 3, torch.int16),  # 320 experts across non-power-of-2 local experts.
        (16, 16, 4, torch.int32),
        (16, 16, 4, torch.int64),
    ],
    ids=["u8-32", "u8-256-boundary", "i16-320-nonpow2", "i32-256", "i64-256"],
)
def test_single_pass_rewrite_preserves_exact_order_and_avoids_nonzero(
    monkeypatch, ep_size, num_local_experts, max_replicas, dtype
):
    from veomni.distributed.moe.ep_load_balance.replicas import _build_ep_balance_plan_from_counts

    num_experts = ep_size * num_local_experts
    gen = torch.Generator().manual_seed(13)
    num_tokens = 2048
    hot_count = max(8, num_local_experts)
    hot = torch.randint(0, hot_count, (int(num_tokens * 0.8),), generator=gen)
    cold = torch.randint(0, num_experts, (num_tokens - hot.numel(),), generator=gen)
    selected = torch.cat([hot, cold])[torch.randperm(num_tokens, generator=gen)].to(dtype)

    counts = torch.zeros((ep_size, num_experts), dtype=torch.long)
    counts[0] = torch.bincount(selected.reshape(-1).to(torch.long), minlength=num_experts)
    local_hist = counts[0].clone()

    def _forbid_nonzero(*args, **kwargs):
        raise AssertionError("Single-pass alias rewrite must not call torch.nonzero per replica")

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(torch, "nonzero", _forbid_nonzero)
        plan = _build_ep_balance_plan_from_counts(
            selected,
            counts,
            num_experts=num_experts,
            ep_rank=0,
            max_replicas_per_rank=max_replicas,
            _local_histogram=local_hist,
        )
    assert plan.replicas
    assert plan.selected_physical_experts.shape == selected.shape
    assert plan.selected_physical_experts.dtype == torch.long

    # Independent naive reference verifies exact deterministic occurrence-order rewrite.
    stride = num_local_experts + max_replicas
    flat_logical = selected.reshape(-1).to(torch.long)
    expected_phys = (flat_logical // num_local_experts) * stride + (flat_logical % num_local_experts)
    remaining = counts[0].tolist()
    used = [0] * num_experts
    for replica in plan.replicas:
        moved = min(replica.moved_tokens, remaining[replica.source_expert])
        remaining[replica.source_expert] -= moved
        if moved == 0:
            continue
        positions = torch.nonzero(flat_logical == replica.source_expert, as_tuple=False).flatten()
        start = used[replica.source_expert]
        expected_phys[positions[start : start + moved]] = replica.alias_expert
        used[replica.source_expert] = start + moved

    assert torch.equal(plan.selected_physical_experts.reshape(-1), expected_phys)
    assert sum(plan.input_splits) == num_tokens
    assert plan.tokens_per_local_physical_expert.sum().item() == plan.rank_loads_after[0]
