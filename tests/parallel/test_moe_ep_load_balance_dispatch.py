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
