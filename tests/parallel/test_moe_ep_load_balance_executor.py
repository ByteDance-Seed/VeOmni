"""Replica communication, ordered weight gradients and buffer lifetimes."""

import gc
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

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
    _merge_replica_weight_gradient_parts,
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


def _plan(
    *,
    ep_size: int,
    replicas: tuple[ep_load_balance.ExpertReplica, ...],
    max_replicas_per_rank: int = 1,
) -> ep_load_balance.EPBalancePlan:
    return ep_load_balance.EPBalancePlan(
        ep_size=ep_size,
        num_experts=ep_size,
        num_local_experts=1,
        max_replicas_per_rank=max_replicas_per_rank,
        selected_physical_experts=torch.empty(0, dtype=torch.long),
        input_splits=(0,) * ep_size,
        output_splits=(0,) * ep_size,
        tokens_per_local_physical_expert=torch.zeros((ep_size, 1 + max_replicas_per_rank), dtype=torch.long),
        replicas=replicas,
        rank_loads_before=(0,) * ep_size,
        rank_loads_after=(0,) * ep_size,
    )


def _replica(
    *,
    source_rank: int,
    target_rank: int,
    target_slot: int = 0,
    moved_tokens: int = 1,
) -> ep_load_balance.ExpertReplica:
    stride = 2
    return ep_load_balance.ExpertReplica(
        source_expert=source_rank,
        source_rank=source_rank,
        source_local_expert=0,
        target_rank=target_rank,
        target_slot=target_slot,
        alias_expert=target_rank * stride + 1 + target_slot,
        moved_tokens=moved_tokens,
    )


class _LocalExperts(nn.Module):
    def __init__(self, value: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(value)


def _exercise_two_rank_copy_and_gradient(rank: int, group: dist.ProcessGroup) -> None:
    selected_experts = torch.zeros((6 if rank == 0 else 4, 1), dtype=torch.long)
    plan = ep_load_balance.build_ep_balance_plan(selected_experts, 2, group, max_replicas_per_rank=1)
    assert plan.replicas == (_replica(source_rank=0, target_rank=1, moved_tokens=5),)
    experts = _LocalExperts(torch.tensor([[2.0, 3.0]]) if rank == 0 else torch.tensor([[5.0, 7.0]]))

    transfer = ep_load_balance.ExpertReplicaTransfer.start(experts.weight, plan, group)
    replica_weight = transfer.wait()

    assert transfer.wait() is replica_weight
    assert replica_weight.shape == (1, 2)
    assert replica_weight.dtype == experts.weight.dtype
    assert replica_weight.device == experts.weight.device
    assert torch.equal(replica_weight, torch.tensor([[0.0, 0.0]]) if rank == 0 else torch.tensor([[2.0, 3.0]]))
    assert not isinstance(replica_weight, nn.Parameter)
    assert [name for name, _ in experts.named_parameters()] == ["weight"]
    assert list(experts.state_dict()) == ["weight"]

    physical_weight = ep_load_balance.cat_local_and_replica_weights(experts.weight, replica_weight, plan, group)
    if rank == 1:
        alias_result = physical_weight[1].matmul(torch.tensor([10.0, 1.0]))
        assert alias_result.item() == 23.0
        loss = physical_weight[0].sum() * 2 + physical_weight[1].mul(torch.tensor([3.0, 4.0])).sum()
    else:
        loss = physical_weight[0].sum()
    loss.backward()

    expected_grad = torch.tensor([[4.0, 5.0]]) if rank == 0 else torch.tensor([[2.0, 2.0]])
    assert torch.equal(experts.weight.grad, expected_grad)

    dist.barrier(group=group)
    bidirectional_plan = _plan(
        ep_size=2,
        replicas=(
            _replica(source_rank=0, target_rank=1),
            _replica(source_rank=1, target_rank=0),
        ),
    )
    bidirectional_weight = nn.Parameter(torch.tensor([[7.0 + rank]]))
    bidirectional_replica = ep_load_balance.ExpertReplicaTransfer.start(
        bidirectional_weight, bidirectional_plan, group
    ).wait()
    assert bidirectional_replica.item() == 8.0 - rank
    bidirectional_combined = ep_load_balance.cat_local_and_replica_weights(
        bidirectional_weight, bidirectional_replica, bidirectional_plan, group
    )
    (bidirectional_combined[0] + bidirectional_combined[1] * (rank + 2)).backward()
    assert bidirectional_weight.grad.item() == 4.0 - rank


def _check_transposed_gradients(rank):
    plan = _plan(ep_size=2, replicas=(_replica(source_rank=0, target_rank=1),))
    for rows, columns in ((2, 2), (4, 2), (2, 3)):
        local_weight = nn.Parameter(torch.zeros(1, rows, columns))
        replica_weight = ep_load_balance.ExpertReplicaTransfer.start(local_weight, plan, dist.group.WORLD).wait()
        combined = ep_load_balance.cat_local_and_replica_weights(local_weight, replica_weight, plan, dist.group.WORLD)

        # NPU merged GEMM transposes expert weights before computing them.
        base = torch.arange(2 * rows * columns, dtype=torch.float32).reshape(2, columns, rows).transpose(1, 2)
        gradient = base + 100 * rank
        assert not gradient.is_contiguous()
        combined.backward(gradient)
        expected = (base[0] + base[1] + 100) if rank == 0 else base[0] + 100
        torch.testing.assert_close(local_weight.grad, expected.unsqueeze(0), rtol=0, atol=0)


def _check_empty_plan(rank):
    plan = _plan(ep_size=2, replicas=())
    local = nn.Parameter(torch.tensor([[float(rank + 1)]]))
    group = dist.group.WORLD
    with pytest.raises(ValueError, match="expert rows"):
        ep_load_balance.ExpertReplicaTransfer.start(torch.zeros(2, 1), plan, group)
    with pytest.raises(ValueError, match="process-group size"):
        ep_load_balance.ExpertReplicaTransfer.start(local, _plan(ep_size=3, replicas=()), group)
    with patch.object(dist, "isend") as send, patch.object(dist, "irecv") as recv:
        replica = ep_load_balance.ExpertReplicaTransfer.start(local, plan, group).wait()
        combined = ep_load_balance.cat_local_and_replica_weights(local, replica, plan, group)
        send.assert_not_called()
        recv.assert_not_called()
    assert not replica.count_nonzero()
    assert combined is local
    combined.sum().backward()
    assert torch.equal(local.grad, torch.ones_like(local))


def _check_pool_refresh(rank):
    pool = ep_buffer.ReplicaBufferPool()
    plan = _plan(ep_size=2, replicas=(_replica(source_rank=0, target_rank=1),))
    previous = None
    for step in range(2):
        weight = torch.full((1, 2, 3), float(10 + rank + step))
        transfer = ep_load_balance.ExpertReplicaTransfer.start(weight, plan, dist.group.WORLD, pool=pool)
        replica = transfer.wait()
        if previous is not None:
            assert replica.data_ptr() == previous.data_ptr()
        assert torch.equal(replica, torch.full_like(replica, float(10 + step) if rank else 0.0))
        local_grad = torch.arange(6.0).reshape(1, 3, 2).transpose(1, 2) + rank * 10
        replica_grad = torch.full((1, 3, 2), float(20 + rank)).transpose(1, 2)
        original = local_grad.clone()
        result = _merge_replica_weight_gradient_parts(local_grad, replica_grad, plan, dist.group.WORLD)
        assert torch.equal(result, original + 21 if rank == 0 else original)
        assert torch.equal(local_grad, original)
        assert result.dtype == local_grad.dtype
        transfer.record_stream_use()
        previous = replica
        del transfer
        gc.collect()


def _check_multiple_copies(rank):
    replicas = tuple(_replica(source_rank=0, target_rank=target) for target in range(1, 4))
    plan = _plan(ep_size=4, replicas=replicas)
    local_weight = nn.Parameter(torch.tensor([[10.0 + rank]]))
    replica_weight = ep_load_balance.ExpertReplicaTransfer.start(local_weight, plan, dist.group.WORLD).wait()

    expected_replica = 10.0 if rank else 0.0
    assert replica_weight.item() == expected_replica
    combined = ep_load_balance.cat_local_and_replica_weights(local_weight, replica_weight, plan, dist.group.WORLD)
    loss = combined[0].sum() if rank == 0 else combined[1].sum() * (rank + 1)
    loss.backward()

    expected_grad = 10.0 if rank == 0 else 0.0
    assert local_weight.grad.item() == expected_grad


def _check_noncontiguous_groups(rank):
    even_group = dist.new_group((0, 2), backend="gloo")
    odd_group = dist.new_group((1, 3), backend="gloo")
    ep_group = even_group if rank % 2 == 0 else odd_group
    ep_rank = dist.get_rank(ep_group)
    plan = _plan(ep_size=2, replicas=(_replica(source_rank=0, target_rank=1),))
    local_weight = nn.Parameter(torch.tensor([[100.0 + rank]]))

    replica_weight = ep_load_balance.ExpertReplicaTransfer.start(local_weight, plan, ep_group).wait()
    expected_replica = 0.0 if ep_rank == 0 else 100.0 + (rank - 2)
    assert replica_weight.item() == expected_replica

    combined = ep_load_balance.cat_local_and_replica_weights(local_weight, replica_weight, plan, ep_group)
    loss = combined[0].sum() if ep_rank == 0 else combined[1].sum() * (rank + 1)
    loss.backward()
    expected_grad = float(rank + 4) if ep_rank == 0 else 0.0
    assert local_weight.grad.item() == expected_grad
    dist.barrier()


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
        if total == 128:
            wrong_order = torch.tensor(-(2**60), dtype=torch.float32)
            for value in (2**60, 1, 0):
                wrong_order.add_(value)
            assert wrong_order.item() == 1 and not torch.count_nonzero(expected)


def _executor_worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=45)
    )
    try:
        if world_size == 2:
            _exercise_two_rank_copy_and_gradient(rank, dist.group.WORLD)
            _check_transposed_gradients(rank)
            _check_empty_plan(rank)
            _check_pool_refresh(rank)
        else:
            _check_multiple_copies(rank)
            _check_ordered_prefixes(rank)
            _check_noncontiguous_groups(rank)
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


@pytest.mark.parametrize("fail_dx", [False, True])
def test_pending_down_gradient_waits_after_dx_even_on_error(monkeypatch, fail_dx):
    pytest.importorskip("triton")
    from veomni.ops.kernels.moe_experts.shared import ep, group_gemm

    x, gate, down = torch.ones(4, 3), torch.ones(1, 4, 3), torch.ones(1, 3, 2)
    half = torch.ones(4, 2)
    ctx = SimpleNamespace(
        saved_tensors=(x, torch.tensor([4]), gate, down, half, half, None, None, None),
        swiglu_limit=None,
        activation="silu",
        swiglu_alpha=None,
        tile_prefix_total=None,
    )
    events = []

    def dgrad(*, a, b, **kwargs):
        if b is gate:
            events.append("dx")
            if fail_dx:
                raise RuntimeError("dX failed")
        return a @ b[0]

    def wgrad(**kwargs):
        events.append("gate")

    def start(**kwargs):
        events.append("down")
        return SimpleNamespace(wait=lambda: events.append("wait"))

    wgrad.start = start
    monkeypatch.setattr(group_gemm, "group_gemm_same_nk", dgrad)
    with pytest.raises(RuntimeError, match="dX failed") if fail_dx else nullcontext():
        ep.EPMergedFc1GroupGemm.backward(ctx, x, weight_needs_grad=(True, True), weight_grad_fn=wgrad)
    assert events == ["down", "dx", "wait"] + ([] if fail_dx else ["gate"])


def test_pending_handle_preserves_stage_failure():
    events = []

    class Work:
        def wait(self):
            events.append("wait")

    def stages():
        yield [Work()]
        raise RuntimeError("owner suffix launch failed")

    pending = ep_grad._PendingOrderedWeightGrad(stages())
    with pytest.raises(RuntimeError, match="owner suffix launch failed") as first:
        pending.wait()
    with pytest.raises(RuntimeError, match="owner suffix launch failed") as second:
        pending.wait()
    assert first.value is second.value
    assert events == ["wait"]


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


def test_pool_separates_shape_dtype_and_bounds_total_idle_storage():
    pool = ep_buffer.ReplicaBufferPool()
    leases = [
        pool.acquire(torch.empty(1, dtype=dtype), shape)
        for dtype, shape in ((torch.float32, (2,)), (torch.float64, (2,)), (torch.float32, (3,)))
    ]
    tensors = [lease.tensor for lease in leases]
    for lease in leases:
        lease.record_use()
        lease.release()
    borrowed = [pool.acquire(torch.empty_like(tensor), tensor.shape) for tensor in tensors]
    reused = sum(lease.tensor.data_ptr() == tensor.data_ptr() for lease, tensor in zip(borrowed, tensors))
    assert reused == 2
    for lease, tensor in zip(borrowed, tensors):
        assert lease.tensor.shape == tensor.shape
        assert lease.tensor.dtype == tensor.dtype


def test_unrecorded_lease_is_not_cached():
    pool = ep_buffer.ReplicaBufferPool()
    lease = pool.acquire(torch.empty(1), (4,))
    old_tensor = lease.tensor
    lease.release()
    assert pool.acquire(old_tensor, old_tensor.shape).tensor.data_ptr() != old_tensor.data_ptr()


@pytest.mark.parametrize("failure", [False, True])
def test_unfinished_or_failed_transfer_cannot_reenter_pool(failure):
    pool = ep_buffer.ReplicaBufferPool()
    lease = pool.acquire(torch.empty(1), (4,))
    old_tensor = lease.tensor

    class FailingWork:
        def wait(self):
            raise RuntimeError("transfer failed")

    transfer = ep_load_balance.ExpertReplicaTransfer(old_tensor, (FailingWork(),), (), lease=lease)
    with pytest.raises(RuntimeError, match="wait"):
        transfer.record_stream_use()
    if failure:
        with pytest.raises(RuntimeError, match="transfer failed"):
            transfer.wait()
    del transfer, lease
    gc.collect()
    assert pool.acquire(old_tensor, old_tensor.shape).tensor.data_ptr() != old_tensor.data_ptr()


class _GraphHeldReplica(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, transfer):
        ctx.transfer = transfer
        result = value * transfer.wait()
        transfer.record_stream_use()
        return result

    @staticmethod
    def backward(ctx, gradient):
        result = gradient * ctx.transfer.wait()
        ctx.transfer.record_stream_use()
        return result, None


def test_graph_owned_transfer_survives_retained_backward_and_refreshes_after_gc():
    pool = ep_buffer.ReplicaBufferPool()
    value = torch.ones(4, requires_grad=True)
    lease = pool.acquire(value, value.shape)
    old_tensor = lease.tensor
    old_tensor.fill_(3)
    transfer = ep_load_balance.ExpertReplicaTransfer(old_tensor, (), (), lease=lease)
    output = _GraphHeldReplica.apply(value, transfer)
    del transfer, lease
    output.sum().backward(retain_graph=True)
    assert torch.equal(value.grad, torch.full((4,), 3.0))
    other = pool.acquire(value, value.shape)
    other.tensor.fill_(19)
    assert other.tensor.data_ptr() != old_tensor.data_ptr()
    value.grad = None
    output.sum().backward(retain_graph=True)
    assert torch.equal(value.grad, torch.full((4,), 3.0))
    del output
    gc.collect()
    recycled = pool.acquire(value, value.shape)
    assert recycled.tensor.data_ptr() == old_tensor.data_ptr()
    assert torch.equal(recycled.tensor, torch.zeros(4))


def test_no_grad_transfer_recycles_on_gc_without_graph():
    pool = ep_buffer.ReplicaBufferPool()
    value = torch.ones(4)
    lease = pool.acquire(value, value.shape)
    old_tensor = lease.tensor
    old_tensor.fill_(5)
    transfer = ep_load_balance.ExpertReplicaTransfer(old_tensor, (), (), lease=lease)
    with torch.no_grad():
        result = _GraphHeldReplica.apply(value, transfer)
    del transfer, lease
    gc.collect()
    recycled = pool.acquire(value, value.shape)
    assert recycled.tensor.data_ptr() == old_tensor.data_ptr()
    assert torch.equal(result, torch.full((4,), 5.0))


def test_inference_forward_storage_can_be_reused_by_training():
    pool = ep_buffer.ReplicaBufferPool()
    with torch.inference_mode():
        lease = pool.acquire(torch.ones(4), (4,))
        pointer = lease.tensor.data_ptr()
        lease.record_use()
        lease.release()
    lease = pool.acquire(torch.ones(4), (4,))
    assert lease.tensor.data_ptr() == pointer
    lease.tensor.fill_(3)
    value = torch.ones(4, requires_grad=True)
    (value * lease.tensor).sum().backward()
    assert torch.equal(value.grad, torch.full((4,), 3.0))


@pytest.mark.launch_plan(provider=LaunchSpec())
def test_accelerator_pool_waits_for_every_stream_before_reuse(monkeypatch):
    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE):
        pytest.skip("Requires CUDA or NPU stream execution.")
    api = get_torch_device()
    reference = torch.empty(512 * 512, device=get_device_type())
    pool = ep_buffer.ReplicaBufferPool()
    streams = [create_stream() for _ in range(3)]
    previous = api.current_stream()
    for stream in streams:
        stream.wait_stream(previous)
    lease = pool.acquire(reference, reference.shape)
    pointer = lease.tensor.data_ptr()
    # Independent consumers on two streams: waiting for just the last event
    # cannot protect the first stream's read from the third stream's zero_.
    lease.tensor.fill_(7)
    for stream in streams[:2]:
        stream.wait_stream(api.current_stream())
    events = []
    create_event = ep_buffer.create_event

    def track_event():
        event = create_event()
        events.append(event)
        return event

    monkeypatch.setattr(ep_buffer, "create_event", track_event)
    results = []
    for index, stream in enumerate(streams[:2]):
        with api.stream(stream):
            delay = torch.ones((512, 512), device=reference.device)
            for _ in range(16 if index == 0 else 2):
                delay = delay @ delay
            results.append(lease.tensor.clone())
            lease.record_use()
    assert len(events) == 2
    lease.release()
    waited = []
    stream_type = type(streams[2])
    wait_event = stream_type.wait_event

    def track_wait(stream, event):
        waited.append(event)
        wait_event(stream, event)

    with api.stream(streams[2]):
        with monkeypatch.context() as monitor:
            monitor.setattr(stream_type, "wait_event", track_wait)
            replacement = pool.acquire(reference, reference.shape)
        assert sorted(map(id, waited)) == sorted(map(id, events))
        assert replacement.tensor.data_ptr() == pointer
        zeroed = replacement.tensor.clone()
        replacement.tensor.fill_(19)
        replacement.record_use()
        replacement.release()
    for stream in streams:
        stream.synchronize()
    assert torch.equal(zeroed, torch.zeros_like(reference))
    for result in results:
        assert torch.equal(result, torch.full_like(reference, 7))


@pytest.mark.launch_plan(provider=LaunchSpec())
def test_accelerator_eviction_preserves_allocator_stream_ownership(monkeypatch):
    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE):
        pytest.skip("Requires CUDA or NPU allocator stream execution.")
    api = get_torch_device()
    reference = torch.empty(512 * 512, device=get_device_type())
    pool = ep_buffer.ReplicaBufferPool(max_cached=0)
    allocation_stream, consumer_stream = create_stream(), create_stream()
    with api.stream(allocation_stream):
        lease = pool.acquire(reference, reference.shape)
        lease.tensor.fill_(7)
    consumer_stream.wait_stream(allocation_stream)
    registrations = []
    record_stream = torch.Tensor.record_stream
    tensor_id = id(lease.tensor)

    def record(tensor, stream):
        record_stream(tensor, stream)
        registrations.append((id(tensor), stream))

    with api.stream(consumer_stream):
        delay = torch.ones((512, 512), device=reference.device)
        for _ in range(16):
            delay = delay @ delay
        result = lease.tensor.clone()
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "record_stream", record)
            lease.record_use()
    assert registrations == [(tensor_id, consumer_stream)]
    lease.release()
    with api.stream(allocation_stream):
        # Repeated same-sized allocations pressure the freed storage's bin.
        for _ in range(16):
            torch.empty_like(reference).fill_(19)
    allocation_stream.synchronize()
    consumer_stream.synchronize()
    assert torch.equal(result, torch.full_like(reference, 7))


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
