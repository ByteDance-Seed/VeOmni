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


def test_cost_extraction_cu_seqlens_seq_lens_and_input_ids():
    ds_cu = _make_cu_dataset([[16], [8, 8], [4, 4, 4, 4]])
    assert ComputeBalancedDistributedSampler(ds_cu, num_replicas=1, rank=0).costs == [256, 128, 64]

    ds_sl = [{"seq_lens": [16]}, {"seq_lens": [8, 8]}]
    assert ComputeBalancedDistributedSampler(ds_sl, num_replicas=1, rank=0).costs == [256, 128]

    ds_raw = [{"input_ids": [0] * 10}, {"input_ids": [0] * 5}]
    assert ComputeBalancedDistributedSampler(ds_raw, num_replicas=1, rank=0).costs == [100, 25]


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_disjoint_equal_length_and_epoch_resume(world_size: int):
    templates = [[16], [8, 8], [4, 4, 4, 4], [2] * 8]
    ds = _make_cu_dataset([templates[i % len(templates)] for i in range(32)])
    samplers = [ComputeBalancedDistributedSampler(ds, num_replicas=world_size, rank=r, seed=5) for r in range(world_size)]
    per_rank = [list(s) for s in samplers]
    assert len({len(x) for x in per_rank}) == 1
    assert Counter(i for xs in per_rank for i in xs) == Counter(range(32))

    # Mid-epoch checkpoint/resume on rank 0
    s0 = samplers[0]
    it = iter(s0)
    prefix = [next(it), next(it)]
    state = s0.state_dict()
    restored = ComputeBalancedDistributedSampler(ds, num_replicas=world_size, rank=0, seed=5)
    restored.load_state_dict(state)
    assert prefix + list(restored) == per_rank[0]


def test_wave_balancing_eliminates_microstep_skew():
    ds = _make_cu_dataset([[16]] * 4 + [[8, 8]] * 4 + [[2] * 8] * 8)
    samplers = [ComputeBalancedDistributedSampler(ds, num_replicas=4, rank=r, window_steps=4, seed=0) for r in range(4)]
    rank_costs = [[samplers[0].costs[i] for i in list(s)] for s in samplers]
    assert [sum(c) for c in rank_costs] == [448, 448, 448, 448]
    for step in range(4):
        assert len({rank_costs[r][step] for r in range(4)}) == 1
