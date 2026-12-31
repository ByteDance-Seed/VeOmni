"""Mixed HSDP / global table ownership across two logical two-rank nodes."""

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
from torch.distributed.tensor import Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.parallel_plan import ParallelPlan
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _table(state):
    model = torch.nn.Module()
    model.table = torch.nn.Embedding.from_pretrained(torch.arange(128, dtype=torch.float32).view(16, 8), freeze=False)
    plan = ParallelPlan({"ple": {"table.weight": Shard(0)}}, {"ple": {"table": 1}})
    plan.apply(model, state.extra_parallel_fsdp_device_mesh)
    return model.table.weight


class _Experts(torch.nn.Module):
    def __init__(self, expert_rank):
        super().__init__()
        generator = torch.Generator().manual_seed(100 + expert_rank)
        self.gate_up_proj = torch.nn.Parameter(torch.randn(2, 8, 4, generator=generator))

    def forward(self, x):
        return x @ self.gate_up_proj.transpose(-1, -2)


def _expert_updates(state, rank, *, defer_replica_sync=True):
    mesh = state.extra_parallel_fsdp_device_mesh["ep"]
    module = _Experts(state.extra_parallel_rank("ep"))
    fully_shard(
        module,
        mesh=mesh[mesh.mesh_dim_names[:-1]],
        shard_placement_fn=lambda p: Shard(1),
        offload_policy=CPUOffloadPolicy(pin_memory=False),
    )
    weight = module.gate_up_proj
    opt = torch.optim.AdamW([weight], lr=1e-4, foreach=False)
    observed = []
    generator = torch.Generator().manual_seed(911 + rank)
    for _ in range(2):
        for micro in range(4):
            if state.dp_replicate_enabled:
                module.set_requires_all_reduce(micro == 3 or not defer_replica_sync)
            x = torch.randn(2, 3, 4, generator=generator)
            (module(x).square().mean() / 4).backward()
        observed.append(weight.grad.full_tensor().detach().clone())
        opt.step()
        opt.zero_grad(set_to_none=True)
        observed.append(weight.full_tensor().detach().clone())
    return observed


def _worker(rank, rendezvous, checkpoint):
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=f"file://{rendezvous}")
    try:
        common = dict(
            dp_size=2,
            ulysses_size=2,
            device_type="cpu",
            extra_parallel_names=("ep", "ple"),
            extra_parallel_sizes=(2, 2),
            extra_parallel_placement_innermost=(False, False),
            name=None,
        )
        flat = _init_parallel_state(**common, dp_shard_size=2)
        plain_hybrid = _init_parallel_state(**common, dp_replicate_size=2)
        hybrid = _init_parallel_state(**common, dp_replicate_size=2, global_ple_mesh=True)
        assert plain_hybrid is not hybrid
        assert plain_hybrid.extra_parallel_fsdp_device_mesh["ple"].ndim == 3
        assert hybrid.fsdp_mesh.shape == (2, 2)
        assert hybrid.extra_parallel_fsdp_device_mesh["ep"].shape == (2, 1, 2)
        members = dist.get_process_group_ranks(hybrid.extra_parallel_group("ep"))
        assert members == [rank // 2 * 2, rank // 2 * 2 + 1]
        assert hybrid.extra_parallel_2d_rank_table("ple") == flat.extra_parallel_2d_rank_table("ple")
        reference = _expert_updates(flat, rank)
        for defer in (False, True):
            outputs = _expert_updates(hybrid, rank, defer_replica_sync=defer)
            for expected, actual in zip(reference, outputs, strict=True):
                torch.testing.assert_close(expected, actual, rtol=2e-5, atol=2e-6)
        original, restored = _table(flat), _table(hybrid)
        torch.testing.assert_close(original.to_local(), restored.to_local(), atol=0, rtol=0)
        dcp.save({"table": original.detach()}, checkpoint_id=checkpoint)
        with torch.no_grad():
            restored.to_local().zero_()
            dcp.load({"table": restored.detach()}, checkpoint_id=checkpoint)
        torch.testing.assert_close(original.to_local(), restored.to_local(), atol=0, rtol=0)
        torch.testing.assert_close(restored.full_tensor(), torch.arange(128, dtype=torch.float32).view(16, 8))
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


def test_global_ple_owner_and_checkpoint(tmp_path):
    mp.start_processes(_worker, args=(str(tmp_path / "rdzv"), str(tmp_path / "ckpt")), nprocs=4, start_method="fork")
