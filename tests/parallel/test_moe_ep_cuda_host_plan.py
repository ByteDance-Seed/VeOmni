"""The CUDA planner must match the count-driven CPU reference exactly."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type, get_dist_comm_backend, get_torch_device


_ACCELERATOR_2_RANKS = LaunchSpec(nproc=2, device="accelerator")


def _worker(rank, rendezvous):
    from veomni.distributed.moe.ep_load_balance import build_ep_balance_plan, dispatch
    from veomni.distributed.moe.ep_load_balance.replicas import _build_ep_balance_plan_from_counts
    from veomni.ops.kernels.moe_experts.shared.group_gemm import _GROUP_GEMM_BLOCK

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
                token_granularity=_GROUP_GEMM_BLOCK["BLOCK_K"],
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


@pytest.mark.skipif(not IS_CUDA_AVAILABLE or get_torch_device().device_count() < 2, reason="Requires two CUDA devices")
@pytest.mark.launch_plan(provider=_ACCELERATOR_2_RANKS)
def test_cuda_host_planning_matches_reference(tmp_path):
    mp.spawn(_worker, args=(f"file://{tmp_path / 'cuda_host_plan'}",), nprocs=_ACCELERATOR_2_RANKS.nproc, join=True)
