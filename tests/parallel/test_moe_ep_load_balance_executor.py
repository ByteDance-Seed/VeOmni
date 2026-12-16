"""Replica communication, ordered weight gradients and buffer lifetimes."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe import comm, ep_load_balance
from veomni.distributed.moe.ep_load_balance import buffer as ep_buffer
from veomni.distributed.moe.ep_load_balance import grad as ep_grad
from veomni.distributed.moe.ep_load_balance.replicas import (
    _build_ep_balance_plan_from_counts,
)
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    create_stream,
    get_device_type,
    get_torch_device,
    is_nvidia_cuda_device,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_CPU_2_RANKS = LaunchSpec(nproc=2, device="cpu")
_CPU_4_RANKS = LaunchSpec(nproc=4, device="cpu")


@pytest.mark.parametrize(
    ("device_type", "coalesces", "repeated", "rounds"),
    [
        ("npu", False, True, [[0, 1, 3], [2, 4], [5]]),
        ("npu", True, True, [[0, 1, 2, 3, 4, 5]]),
        ("npu", False, False, [[0, 1]]),
        ("cpu", False, True, [[0, 1, 2, 3, 4, 5]]),
    ],
)
def test_ep_p2p_batches_preserve_directed_message_order(monkeypatch, device_type, coalesces, repeated, rounds):
    out, incoming = dist.isend, dist.irecv
    pairs = [(out, 1), (incoming, 1)]
    if repeated:
        pairs += [(out, 1), (out, 2), (incoming, 1), (out, 1)]
    tensor = SimpleNamespace(device=SimpleNamespace(type=device_type))
    operations = [
        SimpleNamespace(op=op, peer=peer, tensor=tensor, index=index) for index, (op, peer) in enumerate(pairs)
    ]
    calls = []
    works = []

    def record_batch(batch):
        calls.append(batch)
        work = object()
        works.append(work)
        return [work]

    monkeypatch.setattr(comm, "_npu_p2p_coalesces", lambda device: coalesces)
    monkeypatch.setattr(dist, "batch_isend_irecv", record_batch)
    assert comm.batch_ep_p2p(operations) == works
    assert [[op.index for op in batch] for batch in calls] == rounds
    if len(rounds) == 1:
        assert calls[0] is operations


def _exchange(group):
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    weight = nn.Parameter(torch.full((1, 2, 3), float(dist.get_rank() + 1)).transpose(1, 2))
    for skew in (False, True):
        ids = torch.zeros(size, 1, dtype=torch.long) if skew else torch.arange(size).view(-1, 1)
        plan = ep_load_balance.build_ep_balance_plan(ids, size, group, 1)
        assert len(plan.replicas) == (size - 1 if skew else 0)
        transfer = ep_load_balance.ExpertReplicaTransfer.start(weight, plan, group)
        replica = transfer.wait()
        both = ep_load_balance.cat_local_and_replica_weights(weight, replica, plan, group)
        selected = both[int(skew and rank > 0)]
        source = dist.get_global_rank(group, 0) if skew else dist.get_rank()
        torch.testing.assert_close(selected, torch.full_like(selected, source + 1))
        (selected * (rank + 1)).sum().backward()
        expected = (sum(range(1, size + 1)) if rank == 0 else 0) if skew else rank + 1
        torch.testing.assert_close(weight.grad, torch.full_like(weight, expected))
        weight.grad = None


def _check_ordered_prefixes(rank):
    for total in (0, 63, 128, 131):
        counts = torch.zeros(4, 4, dtype=torch.long)
        counts[:, 0] = torch.tensor([total // 4 + int(r < total % 4) for r in range(4)])
        plan = _build_ep_balance_plan_from_counts(
            torch.zeros(int(counts[rank, 0]), 1, dtype=torch.long),
            counts,
            4,
            rank,
            1,
            token_granularity=32,
        )
        torch.manual_seed(73)
        full_a = torch.randn(total, 3).bfloat16()
        full_b = torch.randn(total, 5).bfloat16()
        if total == 128:
            full_a.zero_()
            full_b.fill_(1)
            full_a[0].fill_(2**60)
            full_a[32].fill_(1)
            full_a[96].fill_(-(2**60))
        sizes = plan.tokens_per_local_physical_expert.sum(0)
        pieces = [full_a[:0] for _ in sizes]
        other = [full_b[:0] for _ in sizes]
        cursor = 0
        for replica in plan.replicas:
            end = cursor + replica.moved_tokens
            if replica.target_rank == rank:
                pieces[1 + replica.target_slot] = full_a[cursor:end]
                other[1 + replica.target_slot] = full_b[cursor:end]
            cursor = end
        if rank == 0:
            pieces[0], other[0] = full_a[cursor:], full_b[cursor:]
        a, b = torch.cat(pieces), torch.cat(other)
        assert [len(v) for v in pieces] == sizes.tolist()
        c = torch.full((len(sizes), 3, 5), float("nan"))

        def reference(aa, bb, seed=None):
            acc = torch.zeros(3, 5) if seed is None else seed.clone()
            for start in range(0, len(aa), 32):
                acc.add_(aa[start : start + 32].float().T @ bb[start : start + 32].float())
            return acc

        def launcher(aa, bb, cc, ends, original_total, accumulate, *, group_indices=None):
            start = 0
            active = set(range(len(ends))) if group_indices is None else set(group_indices.tolist())
            for group, end in enumerate(ends.tolist()):
                if group in active:
                    cc[group].copy_(reference(aa[start:end], bb[start:end], cc[group] if accumulate else None))
                start = end

        run = ep_grad.make_ordered_weight_grad(plan, dist.group.WORLD, torch.device("cpu"), launcher=launcher)
        pending = run.start(a, b, c, sizes.cumsum(0), len(a), transpose_a=True)
        pending.wait()
        pending.wait()
        expected = reference(full_a, full_b) if rank == 0 else torch.zeros(3, 5)
        torch.testing.assert_close(c[0], expected, rtol=0, atol=0)


def _executor_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=45)
    )
    try:
        _exchange(dist.group.WORLD)
        if world_size == 4:
            _check_ordered_prefixes(rank)
            groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
            _exchange(groups[rank % 2])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(2, marks=pytest.mark.launch_plan(provider=_CPU_2_RANKS)),
        pytest.param(4, marks=pytest.mark.launch_plan(provider=_CPU_4_RANKS)),
    ],
)
def test_replica_exchange_and_gradient_return(tmp_path, world_size):
    mp.spawn(_executor_worker, args=(world_size, (tmp_path / "executor").as_uri()), nprocs=world_size)


def test_pool_refreshes_reused_storage_without_reusing_live_leases():
    pool = ep_buffer.ReplicaBufferPool()
    reference = torch.empty(2)
    first = pool.acquire(reference, (2, 3))
    first_tensor = first.tensor
    first_tensor.fill_(7)
    live = pool.acquire(reference, (2, 3))
    assert live.tensor.data_ptr() != first_tensor.data_ptr()
    first.record_use()
    first.release()
    first.release()
    with pytest.raises(RuntimeError, match="released"):
        first.record_use()
    with pytest.raises(RuntimeError, match="released"):
        _ = first.tensor
    recycled = pool.acquire(reference, (2, 3))
    assert recycled.tensor.data_ptr() == first_tensor.data_ptr()
    assert torch.equal(recycled.tensor, torch.zeros(2, 3))
    recycled.tensor.fill_(11)
    assert torch.equal(live.tensor, torch.zeros(2, 3))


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
    for stream, delay in zip(streams, [16, 2], strict=True):
        stream.wait_stream(api.current_stream())
        with api.stream(stream):
            work = torch.eye(512, device=reference.device)
            for _ in range(delay):
                work = work @ work
            results.append(lease.tensor.clone())
            lease.record_use()
    lease.release()
    replacement = pool.acquire(reference, reference.shape)
    if capacity:
        assert replacement.tensor.data_ptr() == pointer
    replacement.tensor.fill_(19)
    for stream, result in zip(streams, results, strict=True):
        stream.synchronize()
        torch.testing.assert_close(result, torch.full_like(reference, 7))


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.skipif(not is_nvidia_cuda_device(get_device_type()), reason="CUDA metadata synchronization regression")
@pytest.mark.parametrize("side_stream", [False, True])
def test_cuda_ordered_metadata_does_not_synchronize_the_current_stream(monkeypatch, side_stream):
    from veomni.ops.kernels.moe_experts.shared.group_gemm import group_gemm_weight_grad

    counts = [[128, 0, 0, 0], [128, 0, 0, 0]]
    plan = _build_ep_balance_plan_from_counts(
        torch.zeros(128, 1, dtype=torch.long), torch.tensor(counts), 4, 0, 1, token_granularity=32
    )
    assert plan.replicas
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    api = get_torch_device()
    device = torch.device(get_device_type())
    stream = api.Stream() if side_stream else api.current_stream()
    with api.stream(stream):
        # Initialize CUDA and profiler state outside the measured constructor.
        ep_grad.make_ordered_weight_grad(plan, None, device, launcher=group_gemm_weight_grad)
        api.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            with torch.profiler.record_function("ordered_ep_metadata"):
                ep_grad.make_ordered_weight_grad(plan, None, device, launcher=group_gemm_weight_grad)
            api.synchronize()
    events = profile.events()
    scope = next(event for event in events if event.name == "ordered_ep_metadata")
    synchronizations = [
        event
        for event in events
        if event.name == "cudaStreamSynchronize"
        and scope.time_range.start <= event.time_range.start < scope.time_range.end
        and event.thread == scope.thread
    ]
    assert not synchronizations, "Ordered metadata upload must not fence preceding GPU work on the host"
