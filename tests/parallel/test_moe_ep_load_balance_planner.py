"""EP planning, deterministic occurrence allocation and controller attachment."""

import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe.ep_load_balance import replicas as ep_load_balance
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device, is_nvidia_cuda_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_CPU_2_RANKS = LaunchSpec(nproc=2, device="cpu")


attach_ep_load_balancers = ep_load_balance.attach_ep_load_balancers
build_ep_balance_plan = ep_load_balance.build_ep_balance_plan


def _selected_rows(counts: list[list[int]], seed: int = 0) -> list[torch.Tensor]:
    rows = []
    for rank, row in enumerate(counts):
        values = [expert for expert, count in enumerate(row) for _ in range(count)]
        random.Random(seed + rank).shuffle(values)
        rows.append(torch.tensor(values, dtype=torch.long).reshape(-1, 1))
    return rows


def _plans_from_counts(
    counts: list[list[int]], max_replicas_per_rank: int, seed: int = 0
) -> list[ep_load_balance.EPBalancePlan]:
    selected_rows = _selected_rows(counts, seed=seed)
    count_tensor = torch.tensor(counts, dtype=torch.long)
    return [
        ep_load_balance._build_ep_balance_plan_from_counts(
            selected_experts=selected,
            tokens_per_expert_by_rank=count_tensor,
            num_experts=count_tensor.shape[1],
            ep_rank=rank,
            max_replicas_per_rank=max_replicas_per_rank,
        )
        for rank, selected in enumerate(selected_rows)
    ]


def _assert_global_invariants(counts: list[list[int]], plans: list[ep_load_balance.EPBalancePlan]) -> None:
    reference = plans[0]
    ep_size = len(plans)
    total_tokens = sum(sum(row) for row in counts)

    assert all(plan.replicas == reference.replicas for plan in plans)
    assert all(plan.rank_loads_before == reference.rank_loads_before for plan in plans)
    assert all(plan.rank_loads_after == reference.rank_loads_after for plan in plans)
    assert sum(reference.rank_loads_before) == total_tokens
    assert sum(reference.rank_loads_after) == total_tokens
    assert tuple(sorted(reference.rank_loads_after, reverse=True)) <= tuple(
        sorted(reference.rank_loads_before, reverse=True)
    )

    for rank, plan in enumerate(plans):
        assert sum(plan.input_splits) == sum(counts[rank])
        assert sum(plan.output_splits) == plan.tokens_per_local_physical_expert.sum().item()
        assert tuple(plan.tokens_per_local_physical_expert.sum(dim=1).tolist()) == plan.output_splits
        assert plan.tokens_per_local_physical_expert.shape[0] == ep_size

    for sender in range(ep_size):
        for receiver in range(ep_size):
            assert plans[sender].input_splits[receiver] == plans[receiver].output_splits[sender]

    if reference.replicas:
        stride = reference.num_local_experts + reference.max_replicas_per_rank
        assert all(
            plan.selected_physical_experts.min().item() >= 0
            for plan in plans
            if plan.selected_physical_experts.numel()
        )
        assert all(
            plan.selected_physical_experts.max().item() < ep_size * stride
            for plan in plans
            if plan.selected_physical_experts.numel()
        )
        for replica in reference.replicas:
            alias_count = sum((plan.selected_physical_experts == replica.alias_expert).sum().item() for plan in plans)
            assert alias_count == replica.moved_tokens


def test_balanced_plan_is_a_true_logical_namespace_noop():
    counts = [[2, 0, 1, 1], [0, 2, 1, 1]]
    plans = _plans_from_counts(counts, max_replicas_per_rank=2)
    selected_rows = _selected_rows(counts)

    assert plans[0].replicas == ()
    assert plans[0].rank_loads_before == (4, 4)
    assert plans[0].rank_loads_after == (4, 4)
    assert plans[0].tokens_per_local_physical_expert.tolist() == [[2, 0], [0, 2]]
    assert all(torch.equal(plan.selected_physical_experts, selected_rows[rank]) for rank, plan in enumerate(plans))
    _assert_global_invariants(counts, plans)


def test_one_hot_expert_moves_exact_concrete_occurrences():
    counts = [[6, 0], [4, 0]]
    plans = _plans_from_counts(counts, max_replicas_per_rank=1)
    replica = plans[0].replicas[0]

    assert replica == ep_load_balance.ExpertReplica(
        source_expert=0,
        source_rank=0,
        source_local_expert=0,
        target_rank=1,
        target_slot=0,
        alias_expert=3,
        moved_tokens=5,
    )
    assert plans[0].rank_loads_before == (10, 0)
    assert plans[0].rank_loads_after == (5, 5)
    assert (plans[0].selected_physical_experts == replica.alias_expert).sum().item() == 5
    assert (plans[1].selected_physical_experts == replica.alias_expert).sum().item() == 0
    _assert_global_invariants(counts, plans)


def test_local_rewrite_uses_flattened_occurrence_order():
    selected = torch.tensor([[0, 1], [0, 0]], dtype=torch.long)
    counts = torch.tensor([[3, 1], [0, 0]], dtype=torch.long)

    original = selected.clone()
    plan = ep_load_balance._build_ep_balance_plan_from_counts(
        selected_experts=selected,
        tokens_per_expert_by_rank=counts,
        num_experts=2,
        ep_rank=0,
        max_replicas_per_rank=1,
    )

    alias = plan.replicas[0].alias_expert
    assert plan.replicas[0].moved_tokens == 1
    assert plan.selected_physical_experts.tolist() == [[alias, 2], [0, 0]]
    assert torch.equal(selected, original)


@pytest.mark.parametrize("logical_dtype", [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8])
def test_augmented_physical_ids_promote_narrow_logical_dtypes_to_long(logical_dtype):
    num_experts = 128
    counts = torch.zeros((2, num_experts), dtype=torch.long)
    counts[0, 0] = 2
    selected = torch.zeros((2, 1), dtype=logical_dtype)

    plan = ep_load_balance._build_ep_balance_plan_from_counts(
        selected_experts=selected,
        tokens_per_expert_by_rank=counts,
        num_experts=num_experts,
        ep_rank=0,
        max_replicas_per_rank=64,
    )

    assert plan.replicas[0].alias_expert == 192
    assert plan.selected_physical_experts.dtype == torch.long
    assert plan.selected_physical_experts.device == selected.device
    assert plan.selected_physical_experts.shape == selected.shape
    assert plan.selected_physical_experts.flatten().tolist() == [192, 0]


def test_balanced_noop_physical_ids_are_long_without_changing_shape_or_device():
    selected = torch.tensor([[0]], dtype=torch.int8)
    counts = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)

    plan = ep_load_balance._build_ep_balance_plan_from_counts(
        selected_experts=selected,
        tokens_per_expert_by_rank=counts,
        num_experts=2,
        ep_rank=0,
        max_replicas_per_rank=1,
    )

    assert plan.replicas == ()
    assert plan.selected_physical_experts.dtype == torch.long
    assert plan.selected_physical_experts.device == selected.device
    assert plan.selected_physical_experts.shape == selected.shape
    assert plan.selected_physical_experts.tolist() == [[0]]


def test_one_hot_expert_fans_out_across_multiple_replicas():
    counts = [[100, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    plans = _plans_from_counts(counts, max_replicas_per_rank=1)

    assert plans[0].rank_loads_after == (25, 25, 25, 25)
    assert [(r.target_rank, r.target_slot, r.moved_tokens) for r in plans[0].replicas] == [
        (1, 0, 25),
        (2, 0, 25),
        (3, 0, 25),
    ]
    assert len({r.target_rank for r in plans[0].replicas}) == 3
    assert all(r.target_rank != r.source_rank for r in plans[0].replicas)
    _assert_global_invariants(counts, plans)


def test_replica_slots_are_never_overcommitted():
    counts = [[100, 0, 0, 0], [0, 80, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    plans = _plans_from_counts(counts, max_replicas_per_rank=1)

    targets = [replica.target_rank for replica in plans[0].replicas]
    assert all(targets.count(rank) <= 1 for rank in range(4))
    assert all(replica.target_rank != replica.source_rank for replica in plans[0].replicas)
    _assert_global_invariants(counts, plans)


@pytest.mark.parametrize("hot_ranks", [2, 3])
def test_tied_hotspots_can_improve_before_the_global_spread_changes(hot_ranks):
    ep_size = 2 * hot_ranks
    counts = [[100 if expert < hot_ranks else 0 for expert in range(ep_size)]]
    counts += [[0] * ep_size for _ in range(ep_size - 1)]
    plans = _plans_from_counts(counts, max_replicas_per_rank=1)

    # The first move leaves both an untouched maximum and an untouched zero.
    # Rejecting it by max(load)-min(load) prevents all independent pairs moving.
    assert plans[0].rank_loads_after == (50,) * ep_size
    assert len(plans[0].replicas) == hot_ranks
    assert all(replica.moved_tokens == 50 for replica in plans[0].replicas)
    _assert_global_invariants(counts, plans)


def test_ties_choose_low_owner_expert_and_target_ids_deterministically():
    counts = [[6, 6, 0, 0, 0, 0], [0, 0, 6, 6, 0, 0], [0, 0, 0, 0, 0, 0]]
    first = _plans_from_counts(counts, max_replicas_per_rank=2)
    second = _plans_from_counts(counts, max_replicas_per_rank=2)

    assert [(r.source_expert, r.source_rank, r.target_rank, r.target_slot) for r in first[0].replicas[:2]] == [
        (0, 0, 2, 0),
        (2, 1, 0, 0),
    ]
    assert first[0].replicas == second[0].replicas
    assert torch.equal(first[0].selected_physical_experts, second[0].selected_physical_experts)
    _assert_global_invariants(counts, first)


def test_no_move_is_accepted_without_strict_load_profile_improvement():
    counts = [[1, 0], [0, 0]]
    plans = _plans_from_counts(counts, max_replicas_per_rank=1)

    assert plans[0].replicas == ()
    assert plans[0].rank_loads_after == (1, 0)
    _assert_global_invariants(counts, plans)


def test_randomized_plans_are_deterministic_and_conservative():
    rng = random.Random(20260818)
    for case in range(24):
        ep_size = rng.randint(2, 5)
        num_local_experts = rng.randint(1, 4)
        num_experts = ep_size * num_local_experts
        max_replicas = rng.randint(1, num_local_experts)
        counts = [[rng.randint(0, 12) for _ in range(num_experts)] for _ in range(ep_size)]

        plans = _plans_from_counts(counts, max_replicas, seed=case)
        repeated = _plans_from_counts(counts, max_replicas, seed=case)

        assert plans[0].replicas == repeated[0].replicas
        assert plans[0].rank_loads_after == repeated[0].rank_loads_after
        assert max(plans[0].rank_loads_after) - min(plans[0].rank_loads_after) <= max(
            plans[0].rank_loads_before
        ) - min(plans[0].rank_loads_before)
        for plan, again in zip(plans, repeated, strict=True):
            assert torch.equal(plan.selected_physical_experts, again.selected_physical_experts)
            assert torch.equal(
                plan.tokens_per_local_physical_expert,
                again.tokens_per_local_physical_expert,
            )
        _assert_global_invariants(counts, plans)


@pytest.mark.parametrize("ep_size,local_experts", [(2, 2), (4, 4), (8, 32)])
def test_bulk_replica_allocations_match_scalar_reference_without_mutating_counts(ep_size, local_experts):
    generator = torch.Generator().manual_seed(616)
    for _ in range(4):
        counts = torch.randint(0, 40, (ep_size, ep_size * local_experts), generator=generator)
        original = counts.clone()
        states, _, _, _ = ep_load_balance._plan_replicas(counts, ep_size, ep_size * local_experts, local_experts, 1)
        expected = counts.clone()
        expected_allocations = []
        for state in states:
            left = state.moved_tokens
            row = []
            for sender in range(ep_size):
                moved = min(left, int(expected[sender, state.source_expert]))
                expected[sender, state.source_expert] -= moved
                row.append(moved)
                left -= moved
            assert left == 0
            expected_allocations.append(tuple(row))
        actual, allocations = ep_load_balance._allocate_replica_rows(counts, states)
        assert torch.equal(counts, original)
        assert torch.equal(actual, expected)
        assert actual.dtype == counts.dtype
        assert allocations == expected_allocations


@pytest.mark.parametrize("loads", [(0, 0), (1, 0), (8, 8, 8, 8), (101, 100, 101, 100), (32,) * 8])
def test_integer_optimal_rank_loads_do_not_search_equivalent_replica_moves(monkeypatch, loads):
    ep_size, local_experts = len(loads), 4
    num_experts = ep_size * local_experts
    counts = torch.zeros(ep_size, num_experts, dtype=torch.long)
    # Experts can be highly skewed within a rank while physical rank loads
    # already attain the global integer lower bound.
    for owner, load in enumerate(loads):
        counts[0, owner * local_experts] = load

    def unexpected_waterfill(*args, **kwargs):
        pytest.fail("An integer-optimal rank profile must not search replica moves.")

    monkeypatch.setattr(ep_load_balance, "_waterfill_allocations", unexpected_waterfill)
    replicas, before, after, allocations = ep_load_balance._plan_replicas(
        counts, ep_size, num_experts, local_experts, 1
    )
    assert replicas == []
    assert before == after == list(loads)
    assert sum(sum(row.values()) for row in allocations) == sum(loads)


def _reference_plan_replicas(
    counts: torch.Tensor,
    ep_size: int,
    num_experts: int,
    num_local_experts: int,
    max_replicas_per_rank: int,
) -> tuple[list[ep_load_balance._ReplicaState], list[int], list[int], list[dict[int, int]]]:
    """Greedy full scan to check the heap planner against the same tie-breaking policy."""
    expert_totals = counts.sum(dim=0).tolist()
    rank_loads_before = [
        sum(expert_totals[rank * num_local_experts : (rank + 1) * num_local_experts]) for rank in range(ep_size)
    ]
    rank_loads = rank_loads_before.copy()
    expert_allocations = [{expert // num_local_experts: total} for expert, total in enumerate(expert_totals)]
    replica_states: list[ep_load_balance._ReplicaState] = []
    replica_indices_by_expert: list[list[int]] = [[] for _ in range(num_experts)]
    used_slots = [0] * ep_size

    while max(rank_loads) - min(rank_loads) > 1:
        candidate_experts = [e for e, row in enumerate(expert_allocations) if row.get(e // num_local_experts, 0)]
        candidate_experts.sort(
            key=lambda expert: (
                -rank_loads[expert // num_local_experts],
                -expert_allocations[expert].get(expert // num_local_experts, 0),
                expert // num_local_experts,
                expert,
            )
        )

        accepted = None
        current_profile = ep_load_balance._rank_load_profile(rank_loads)
        for expert in candidate_experts:
            owner = expert // num_local_experts
            existing_indices = replica_indices_by_expert[expert]
            existing_targets = {replica_states[index].target_rank for index in existing_indices}
            target_candidates = [
                rank
                for rank in range(ep_size)
                if rank != owner and rank not in existing_targets and used_slots[rank] < max_replicas_per_rank
            ]
            target_candidates.sort(key=lambda rank: (rank_loads[rank], rank))

            for target in target_candidates:
                locations = [owner, *(replica_states[index].target_rank for index in existing_indices), target]
                base_loads = {rank: rank_loads[rank] - expert_allocations[expert].get(rank, 0) for rank in locations}
                allocations = ep_load_balance._waterfill_allocations(expert_totals[expert], base_loads)
                if allocations[target] <= 0 or any(
                    allocations[replica_states[index].target_rank] <= 0 for index in existing_indices
                ):
                    continue

                proposed_loads = rank_loads.copy()
                for rank in locations:
                    proposed_loads[rank] = base_loads[rank] + allocations[rank]
                if ep_load_balance._rank_load_profile(proposed_loads) >= current_profile:
                    continue

                accepted = (expert, owner, target, existing_indices, allocations, proposed_loads)
                break
            if accepted is not None:
                break

        if accepted is None:
            break

        expert, owner, target, existing_indices, allocations, rank_loads = accepted
        target_slot = used_slots[target]
        used_slots[target] += 1
        replica_states.append(
            ep_load_balance._ReplicaState(
                source_expert=expert,
                source_rank=owner,
                target_rank=target,
                target_slot=target_slot,
                moved_tokens=allocations[target],
            )
        )
        replica_indices_by_expert[expert].append(len(replica_states) - 1)
        for index in existing_indices:
            state = replica_states[index]
            state.moved_tokens = allocations[state.target_rank]
        expert_allocations[expert] = allocations

    return replica_states, rank_loads_before, rank_loads, expert_allocations


@pytest.mark.parametrize("ep_size,local_experts,slots", [(2, 1, 1), (4, 3, 2), (5, 3, 1), (8, 32, 2)])
def test_heap_planner_matches_original_full_priority_scan(ep_size, local_experts, slots):
    experts = ep_size * local_experts
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        counts = torch.randint(0, 32, (ep_size, experts), generator=generator)
        if seed % 4 == 0:
            counts[:, 0] += 1024
        elif seed % 4 == 1:
            counts[0].zero_()
        elif seed % 4 == 2:
            counts.fill_(seed)
        args = (counts, ep_size, experts, local_experts, slots)
        assert ep_load_balance._plan_replicas(*args) == _reference_plan_replicas(*args), seed


def test_target_masks_support_more_than_sixty_four_ranks():
    counts = torch.zeros(65, 65, dtype=torch.long)
    counts[:, 0] = 1
    args = (counts, 65, 65, 1, 1)
    assert ep_load_balance._plan_replicas(*args) == _reference_plan_replicas(*args)


@pytest.mark.parametrize("slots", [1, 2])
def test_first_replica_pruning_preserves_integer_ties(slots):
    for totals in ((0, 0, 0, 0), (1, 0, 0, 0), (2, 2, 1, 1), (3, 3, 0, 0), (4, 1, 4, 1)):
        counts = torch.tensor([totals, (0, 0, 0, 0)], dtype=torch.long)
        args = (counts, 2, 4, 2, slots)
        assert ep_load_balance._plan_replicas(*args) == _reference_plan_replicas(*args), totals


@pytest.mark.parametrize(
    "total,granularity",
    [(0, 32), (1, 1), (31, 32), (32, 32), (33, 32), (127, 32), (128, 32), (129, 32), (251, 64), (8193, 32)],
)
def test_quantized_plan_conserves_occurrences_and_improves_load(total, granularity):
    counts = [[total // 4 + int(rank < total % 4), 0, 0, 0] for rank in range(4)]
    plans = [
        ep_load_balance._build_ep_balance_plan_from_counts(
            selected, torch.tensor(counts), 4, rank, 1, token_granularity=granularity
        )
        for rank, selected in enumerate(_selected_rows(counts))
    ]
    _assert_global_invariants(counts, plans)
    assert all(replica.moved_tokens % granularity == 0 for replica in plans[0].replicas)
    if plans[0].replicas:
        assert sorted(plans[0].rank_loads_after, reverse=True) < sorted(plans[0].rank_loads_before, reverse=True)


def test_quantized_top8_plan_keeps_a_feasible_whole_tile_transfer():
    totals = [64] + [16] * 7 + [14] * 24
    rows = [[] for _ in range(64)]
    cursor = 0
    for expert, occurrences in enumerate(totals):
        for offset in range(occurrences):
            rows[(cursor + offset) % len(rows)].append(expert)
        cursor += occurrences
    assert all(len(row) == len(set(row)) == 8 for row in rows)
    selections = torch.tensor(rows).chunk(4)
    counts = torch.stack([torch.bincount(ids.flatten(), minlength=len(totals)) for ids in selections])
    plans = [
        ep_load_balance._build_ep_balance_plan_from_counts(ids, counts, len(totals), rank, 1, token_granularity=32)
        for rank, ids in enumerate(selections)
    ]
    _assert_global_invariants(counts.tolist(), plans)
    assert plans[0].rank_loads_before == (176, 112, 112, 112)
    assert plans[0].rank_loads_after == (144, 144, 112, 112)
    assert [(r.source_expert, r.target_rank, r.moved_tokens) for r in plans[0].replicas] == [(0, 1, 32)]


def test_quantized_plan_recovers_a_tile_with_only_one_possible_recipient():
    counts = [[80, 0, 56, 0]] * 2
    plans = [
        ep_load_balance._build_ep_balance_plan_from_counts(ids, torch.tensor(counts), 4, rank, 1, token_granularity=32)
        for rank, ids in enumerate(_selected_rows(counts))
    ]
    _assert_global_invariants(counts, plans)
    assert plans[0].rank_loads_before == (160, 112)
    assert plans[0].rank_loads_after == (128, 144)
    assert [replica.moved_tokens for replica in plans[0].replicas] == [32]


@pytest.mark.parametrize(
    ("counts", "loads"),
    [([[16, 8, 8, 8]] * 4, (64, 32, 32, 32)), ([[15, 15, 0, 0]] * 2, (60, 0))],
)
def test_quantized_plan_keeps_identity_without_an_improving_whole_tile(counts, loads):
    plan = ep_load_balance._build_ep_balance_plan_from_counts(
        _selected_rows(counts)[0], torch.tensor(counts), 4, 0, 1, token_granularity=32
    )
    assert not plan.replicas
    assert plan.rank_loads_after == plan.rank_loads_before == loads


def _gloo_plan_worker(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        selected = torch.zeros((8, 1), dtype=torch.long)
        plan = build_ep_balance_plan(
            selected_experts=selected,
            num_experts=2,
            ep_group=dist.group.WORLD,
            max_replicas_per_rank=1,
        )
        expected = torch.full_like(selected, 3) if rank == 0 else torch.zeros_like(selected)
        assert torch.equal(plan.selected_physical_experts, expected)
        assert plan.input_splits == ((0, 8) if rank == 0 else (8, 0))
        with pytest.raises(TypeError if rank == 0 else ValueError):
            build_ep_balance_plan(
                selected_experts=None if rank == 0 else selected,
                num_experts=2,
                ep_group=dist.group.WORLD,
                max_replicas_per_rank=1,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CPU_2_RANKS)
def test_public_builder_gathers_real_ep_histograms_and_rewrites_locally(tmp_path: Path):
    rendezvous = f"file://{tmp_path / 'ep-plan-rendezvous'}"
    mp.spawn(_gloo_plan_worker, args=(_CPU_2_RANKS.nproc, rendezvous), nprocs=_CPU_2_RANKS.nproc, join=True)


class _OrdinaryExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(4, 8, 4))
        self.down_proj = nn.Parameter(torch.empty(4, 4, 4))


@pytest.fixture
def ep_group(monkeypatch):
    group = object()
    monkeypatch.setattr(ep_load_balance, "get_parallel_state", lambda: SimpleNamespace(ep_group=group))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    return group


def _qwen_experts(
    *,
    num_experts: int = 4,
    expert_rows: int | None = None,
    merged: bool = True,
    runtime_name: str = "Qwen3_5MoeExperts",
) -> nn.Module:
    def init(self):
        nn.Module.__init__(self)
        self.num_experts = num_experts
        self.veomni_moe = SimpleNamespace(impl="fused_triton", kwargs={})
        self.activation = "silu"
        rows = num_experts if expert_rows is None else expert_rows
        ndim_shape = (rows, 8, 4) if merged else (8, 4)
        self.gate_up_proj = nn.Parameter(torch.empty(ndim_shape))
        self.down_proj = nn.Parameter(torch.empty(ndim_shape))

    runtime_type = type(runtime_name, (nn.Module,), {"__init__": init, "_veomni_supports_ep_replicas": merged})
    return runtime_type()


@pytest.mark.parametrize("optimize_memory", [False, True])
def test_attachment_memory_pools_are_private_per_layer(ep_group, optimize_memory):
    model = nn.ModuleList(
        [_qwen_experts(expert_rows=2), _qwen_experts(expert_rows=2, runtime_name="FSDPQwen3_5MoeExperts")]
    )
    parameters = tuple(model.parameters())
    state_keys = tuple(model.state_dict())

    attach_ep_load_balancers(model, 1, optimize_memory=optimize_memory)

    controllers = [layer._veomni_ep_load_balancer for layer in model]
    assert all(
        controller.ep_group is ep_group and controller.optimize_memory is optimize_memory for controller in controllers
    )
    if optimize_memory:
        assert all(isinstance(controller.buffer_pool, ep_load_balance.ReplicaBufferPool) for controller in controllers)
        assert controllers[0].buffer_pool is not controllers[1].buffer_pool
    else:
        assert all(controller.buffer_pool is None for controller in controllers)
    assert tuple(model.parameters()) == parameters
    assert tuple(model.state_dict()) == state_keys


def test_attachment_targets_only_runtime_merged_qwen_experts(ep_group):
    first = _qwen_experts(expert_rows=2)
    incompatible = _qwen_experts(merged=False)
    ordinary = _OrdinaryExperts()
    second = _qwen_experts(expert_rows=2)
    model = nn.ModuleList([first, incompatible, ordinary, second])

    attached = attach_ep_load_balancers(model, max_replicas_per_rank=2)

    assert attached == 2
    assert not hasattr(incompatible, "_veomni_ep_load_balancer")
    assert not hasattr(ordinary, "_veomni_ep_load_balancer")
    for layer_index, module in enumerate((first, second)):
        controller = module._veomni_ep_load_balancer
        assert controller.layer_index == layer_index
        assert controller.ep_group is ep_group
        assert controller.max_replicas_per_rank == 2
        assert callable(controller.build_plan)


@pytest.mark.parametrize(
    "experts,rows,slots,match",
    [
        (3, 2, 1, "divisible"),
        (4, 2, 3, "num_local_experts"),
        (4, 2, 0, "positive"),
        (4, 4, 1, "global/pre-FSDP"),
        (4, 1, 1, "exactly 2 EP-local expert rows"),
    ],
)
def test_attachment_validates_before_install(ep_group, experts, rows, slots, match):
    model = nn.ModuleList([_qwen_experts(expert_rows=2), _qwen_experts(num_experts=experts, expert_rows=rows)])
    with pytest.raises(ValueError, match=match):
        attach_ep_load_balancers(model, slots)
    assert all(not hasattr(layer, "_veomni_ep_load_balancer") for layer in model)


_ACCELERATOR_2_RANKS = LaunchSpec(nproc=2, device="accelerator")


def _cuda_plan_worker(rank, rendezvous):
    from veomni.distributed.moe.ep_load_balance import build_ep_balance_plan, dispatch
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
        gate = torch.empty(8, 8, 3, device=device)
        down = torch.empty(8, 3, 4, device=device)
        custom = replace(
            actual, _host_routing=(torch.full_like(expected.selected_physical_experts, 99), selected.cpu())
        )
        balancer = SimpleNamespace(ep_group=dist.group.WORLD, build_plan=lambda ids: custom)
        with patch.object(dispatch, "get_parallel_state", return_value=SimpleNamespace(ep_group=dist.group.WORLD)):
            validated = dispatch._validate_ep_balance_dispatch(16, selected, gate, down, balancer)
            assert validated._host_routing is None
            torch.testing.assert_close(validated.selected_physical_experts, actual.selected_physical_experts)
            custom = replace(
                actual,
                selected_physical_experts=torch.full_like(selected, 99),
                _host_routing=(expected.selected_physical_experts, selected.cpu()),
            )
            with pytest.raises(ValueError, match="physical expert IDs"):
                dispatch._validate_ep_balance_dispatch(16, selected, gate, down, balancer)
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
