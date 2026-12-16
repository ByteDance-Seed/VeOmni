"""EP planning, deterministic occurrence allocation and controller attachment."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe.ep_load_balance import replicas as ep_load_balance
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device, is_nvidia_cuda_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize(
    "row,world,slots,tile,move",
    [
        ([0, 0, 0, 0], 2, 1, 1, False),
        ([1, 1, 1, 1], 2, 1, 1, False),
        ([35, 0, 0, 0], 4, 1, 1, True),
        ([7, 6, 7, 6, 1, 0, 1, 0], 4, 2, 1, True),
        ([15, 15, 0, 0], 2, 1, 32, False),
        ([16, 4, 4, 4, 4, 4, 4, 4] + [3, 4] * 12, 4, 1, 32, True),
    ],
)
def test_routes_preserve_every_occurrence_and_match_receiver_counts(row, world, slots, tile, move):
    counts = torch.tensor([row] * world)
    local = len(row) // world
    stride = local + (slots if move else 0)
    logical = torch.arange(len(row), dtype=torch.int8).repeat_interleave(counts[0])
    rng = torch.Generator().manual_seed(73)
    inputs = [logical[torch.randperm(len(logical), generator=rng)].view(-1, 1) for _ in range(world)]

    def plan(rank):
        return ep_load_balance._build_ep_balance_plan_from_counts(
            inputs[rank], counts, len(row), rank, slots, token_granularity=tile
        )

    plans = [plan(rank) for rank in range(world)]
    first = plans[0]
    assert bool(first.replicas) == move
    owners = torch.full((world, stride), -1)
    owners[:, :local] = torch.arange(len(row)).view(world, local)
    for replica in first.replicas:
        assert owners.view(-1)[replica.alias_expert] == -1
        owners.view(-1)[replica.alias_expert] = replica.source_expert
        assert replica.moved_tokens > 0 and replica.moved_tokens % tile == 0
    sent = []
    for rank, actual in enumerate(plans):
        ids = actual.selected_physical_experts
        assert ids.dtype == torch.long and actual.replicas == first.replicas
        assert torch.equal(ids, plan(rank).selected_physical_experts)
        assert torch.equal(owners.view(-1)[ids], inputs[rank])
        histogram = torch.bincount(ids.flatten(), minlength=owners.numel()).view(world, stride)
        assert histogram.sum(1).tolist() == list(actual.input_splits)
        sent.append(histogram)

    received = torch.stack(sent)
    for rank, actual in enumerate(plans):
        assert torch.equal(received[:, rank], actual.tokens_per_local_physical_expert)
        assert received[:, rank].sum(1).tolist() == list(actual.output_splits)
    for replica in first.replicas:
        assert received[:, replica.target_rank, local + replica.target_slot].sum() == replica.moved_tokens
    assert list(first.rank_loads_after) == received.sum((0, 2)).tolist()
    before = sorted(first.rank_loads_before, reverse=True)
    after = sorted(first.rank_loads_after, reverse=True)
    assert after < before if move else after == before


def test_attachment_is_atomic_and_does_not_change_checkpoint_keys(monkeypatch):
    group = object()
    monkeypatch.setattr(ep_load_balance, "get_parallel_state", lambda: SimpleNamespace(ep_group=group))
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    model = nn.ModuleList([nn.Module(), nn.Module()])
    for layer, rows in zip(model, [2, 4], strict=True):
        layer._veomni_supports_ep_replicas = True
        layer.veomni_moe = SimpleNamespace(impl="fused_triton", kwargs={})
        layer.num_experts, layer.activation = 4, "silu"
        layer.gate_up_proj = nn.Parameter(torch.empty(rows, 8, 4))
        layer.down_proj = nn.Parameter(torch.empty(rows, 4, 4))
    with pytest.raises(ValueError, match="global/pre-FSDP"):
        ep_load_balance.attach_ep_load_balancers(model, 1)
    assert all(not hasattr(layer, "_veomni_ep_load_balancer") for layer in model)
    model[1].gate_up_proj = nn.Parameter(torch.empty(2, 8, 4))
    model[1].down_proj = nn.Parameter(torch.empty(2, 4, 4))
    keys = tuple(model.state_dict())
    assert ep_load_balance.attach_ep_load_balancers(model, 1, optimize_memory=True) == 2
    a, b = (layer._veomni_ep_load_balancer for layer in model)
    assert a.buffer_pool is not b.buffer_pool and a.optimize_memory and b.optimize_memory
    assert tuple(model.state_dict()) == keys


_ACCELERATOR_2_RANKS = LaunchSpec(nproc=2, device="accelerator")


def _cuda_plan_worker(rank, rendezvous):
    from veomni.distributed.moe.ep_load_balance import build_ep_balance_plan
    from veomni.distributed.moe.ep_load_balance.replicas import _build_ep_balance_plan_from_counts
    from veomni.ops.kernels.moe_experts.shared.group_gemm import weight_grad_tile_size

    device = torch.device(get_device_type(), rank)
    get_torch_device().set_device(device)
    dist.init_process_group(get_dist_comm_backend(), init_method=rendezvous, rank=rank, world_size=2)
    try:
        slots = torch.arange(3, device=device)
        for rows, hotspot in ((0, False), (128, False), (257, True)):
            positions = torch.arange(rows, device=device)[:, None]
            selected = slots.expand(rows, 3).contiguous() if hotspot else (positions + slots) % 16
            local = torch.bincount(selected.flatten(), minlength=16)
            counts = torch.empty(32, dtype=torch.long, device=device)
            dist.all_gather_into_tensor(counts, local)
            expected = _build_ep_balance_plan_from_counts(
                selected.cpu(),
                counts.reshape(2, 16).cpu(),
                16,
                rank,
                2,
                token_granularity=weight_grad_tile_size(),
            )
            actual = build_ep_balance_plan(selected, 16, dist.group.WORLD, 2)
            assert bool(actual.replicas) == hotspot
            assert actual.selected_physical_experts.device == selected.device
            torch.testing.assert_close(actual.selected_physical_experts.cpu(), expected.selected_physical_experts)
            torch.testing.assert_close(
                actual.tokens_per_local_physical_expert, expected.tokens_per_local_physical_expert
            )
            for field in ("replicas", "input_splits", "output_splits", "rank_loads_before", "rank_loads_after"):
                assert getattr(actual, field) == getattr(expected, field), field
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not is_nvidia_cuda_device(get_device_type()) or get_torch_device().device_count() < 2,
    reason="Requires two CUDA devices",
)
@pytest.mark.launch_plan(provider=_ACCELERATOR_2_RANKS)
def test_cuda_host_planning_matches_reference(tmp_path):
    mp.spawn(
        _cuda_plan_worker,
        args=(f"file://{tmp_path / 'cuda_host_plan'}",),
        nprocs=_ACCELERATOR_2_RANKS.nproc,
        join=True,
    )
