from collections import Counter

import pytest
import torch

from veomni.data.balanced_sampler import ComputeBalancedDistributedSampler


def _make_cu_dataset(doc_len_lists):
    rows = []
    for lens in doc_len_lists:
        cu = [0]
        for length in lens:
            cu.append(cu[-1] + length)
        rows.append({"cu_seq_lens_q": torch.tensor(cu, dtype=torch.int32), "input_ids": list(range(cu[-1]))})
    return rows


def test_cost_extraction_formats_sentinels_and_mapping_dataset_lists():
    ds_cu = _make_cu_dataset([[16], [8, 8], [4, 4, 4, 4]])
    assert ComputeBalancedDistributedSampler(ds_cu, num_replicas=1, rank=0).costs == [256, 128, 64]

    # Leading/trailing -1000 sentinels and repeated final offsets in cu_seq_lens_q.
    cu_edge = [{"cu_seq_lens_q": torch.tensor([-1000, 0, 6, 10, 10, -1000], dtype=torch.int32)}]
    assert ComputeBalancedDistributedSampler(cu_edge, num_replicas=1, rank=0).costs == [52]

    # VeOmni packed position_ids contract (resets at 0 mark document boundaries).
    pos_ds = [{"position_ids": torch.tensor([0, 1, 2, 0, 1, 2, 3, 4]), "attention_mask": torch.ones(8)}]
    assert ComputeBalancedDistributedSampler(pos_ds, num_replicas=1, rank=0).costs == [34]

    # MappingDataset returns list[dict] per index.
    list_ds = [[{"input_ids": [0] * 6}, {"input_ids": [0] * 4}], [{"input_ids": [0] * 5}]]
    assert ComputeBalancedDistributedSampler(list_ds, num_replicas=1, rank=0).costs == [52, 25]

    # All-zero 1D attention_mask returns 0 (does not fall through to input_ids); 2D mask falls back.
    mask_ds = [
        {"attention_mask": torch.zeros(6, dtype=torch.long), "input_ids": [0] * 6},
        {"attention_mask": torch.ones((4, 4), dtype=torch.bool), "input_ids": [0] * 4},
    ]
    assert ComputeBalancedDistributedSampler(mask_ds, num_replicas=1, rank=0).costs == [0, 16]

    # Precomputed costs bypass dataset indexing completely.
    pre = ComputeBalancedDistributedSampler(list_ds, num_replicas=1, rank=0, costs=[99, 11])
    assert pre.costs == [99, 11]


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_disjoint_equal_length_resave_and_epoch_reset(world_size: int):
    templates = [[16], [8, 8], [4, 4, 4, 4], [2] * 8]
    ds = _make_cu_dataset([templates[i % len(templates)] for i in range(32)])
    samplers = [ComputeBalancedDistributedSampler(ds, num_replicas=world_size, rank=r, seed=5) for r in range(world_size)]
    per_rank = [list(s) for s in samplers]
    assert len({len(x) for x in per_rank}) == 1
    assert Counter(i for xs in per_rank for i in xs) == Counter(range(32))

    # Mid-epoch checkpoint/resume, idempotent re-save before iter, and epoch advance reset.
    s0 = samplers[0]
    it = iter(s0)
    prefix = [next(it), next(it)]
    state = s0.state_dict()
    restored = ComputeBalancedDistributedSampler(ds, num_replicas=world_size, rank=0, seed=5)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert prefix + list(restored) == per_rank[0]

    restored.load_state_dict(state)
    restored.set_epoch(1)
    assert restored.state_dict() == {"yielded": 0, "epoch": 1}
    assert len(list(restored)) == len(per_rank[0])

    # Exhausting epoch 0 then calling set_epoch(1) resets the live cursor before iteration.
    live = ComputeBalancedDistributedSampler(ds, num_replicas=world_size, rank=0, seed=5)
    _ = list(live)
    live.set_epoch(1)
    snap = live.state_dict()
    assert snap == {"yielded": 0, "epoch": 1}
    fresh = ComputeBalancedDistributedSampler(ds, num_replicas=world_size, rank=0, seed=5)
    fresh.load_state_dict(snap)
    assert list(fresh) == list(live)


def test_reserves_incomplete_batch_tail_and_stable_shuffle_ties():
    # 6 packs across 2 DP ranks (3 packs/rank) with batch_size=2:
    # tail reservation prevents cost sorting from always dropping the 2 light packs.
    ds = _make_cu_dataset([[8], [8], [8], [8], [2, 2, 2, 2], [2, 2, 2, 2]])
    dropped_tails = set()
    for seed in (0, 7):
        for epoch in (0, 1, 2):
            samplers = [
                ComputeBalancedDistributedSampler(ds, batch_size=2, num_replicas=2, rank=r, seed=seed) for r in range(2)
            ]
            for s in samplers:
                s.set_epoch(epoch)
            per_rank = [list(s) for s in samplers]
            assert Counter(i for xs in per_rank for i in xs) == Counter(range(6))
            dropped_tails.add(frozenset(xs[2] for xs in per_rank))
    assert len(dropped_tails) > 1

    # Equal-cost ties preserve shuffled order rather than collapsing to dataset index order.
    eq_ds = _make_cu_dataset([[8]] * 4)
    schedules = set()
    for seed in (0, 1, 2, 3):
        for epoch in (0, 1):
            pair = []
            for r in range(2):
                s = ComputeBalancedDistributedSampler(eq_ds, num_replicas=2, rank=r, seed=seed, shuffle=True)
                s.set_epoch(epoch)
                pair.append(tuple(s))
            schedules.add(tuple(pair))
    assert len(schedules) > 1


def test_empty_and_small_dataset_drop_last_false():
    empty = ComputeBalancedDistributedSampler([], num_replicas=4, rank=0, drop_last=False)
    assert len(empty) == 0 and list(empty) == []

    ds1 = _make_cu_dataset([[16]])
    for r in range(4):
        s = ComputeBalancedDistributedSampler(ds1, num_replicas=4, rank=r, drop_last=False)
        assert len(s) == 1 and list(s) == [0]


def test_wave_balancing_eliminates_microstep_skew():
    ds = _make_cu_dataset([[16]] * 4 + [[8, 8]] * 4 + [[2] * 8] * 8)
    samplers = [ComputeBalancedDistributedSampler(ds, num_replicas=4, rank=r, window_steps=4, seed=0) for r in range(4)]
    rank_costs = [[samplers[0].costs[i] for i in list(s)] for s in samplers]
    assert [sum(c) for c in rank_costs] == [448, 448, 448, 448]
    for step in range(4):
        assert len({rank_costs[r][step] for r in range(4)}) == 1
