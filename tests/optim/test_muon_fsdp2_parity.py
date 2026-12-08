# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FSDP2 and FSDP2+EP parity tests for ``DistributedMuon``."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from veomni.distributed.parallel_state import (
    _init_parallel_state,
    clear_parallel_state,
    get_parallel_state,
    use_parallel_state,
)
from veomni.optim.muon import DistributedMuon
from veomni.utils.device import (
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
)


_CI_LAUNCH = LaunchSpec(nproc=4)


SEED = 4242
EP_SIZE = 2  # world_size = 4 -> ep_fsdp_size = 4 // 2 = 2.
QWEN3_MOE_TOY_CFG = "tests/toy_config/qwen3_moe_toy"


def _stable_hash(s: str) -> int:
    """Process-independent 31-bit hash for per-FQN gradient seeds."""
    digest = hashlib.md5(s.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _full_grad(fqn: str, full_shape, step: int) -> torch.Tensor:
    """Deterministic full-shape gradient for a single parameter."""
    seed = (SEED + step + _stable_hash(fqn)) & 0x7FFFFFFF
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(full_shape, generator=g, dtype=torch.float32)


def _ep_local_slice(full: torch.Tensor, ep_factor: int, ep_rank: int) -> torch.Tensor:
    """Return this EP rank's dim-0 chunk."""
    chunk = full.shape[0] // ep_factor
    return full[ep_rank * chunk : (ep_rank + 1) * chunk]


def _make_grads(
    model: nn.Module,
    full_shapes: dict,
    step: int,
    device: torch.device,
    ep_rank: int = 0,
    ep_size: int = 1,
) -> None:
    """Attach deterministic gradients matching each param's local sharding."""
    for fqn, p in model.named_parameters():
        if not p.requires_grad or fqn not in full_shapes:
            continue
        full = _full_grad(fqn, full_shapes[fqn], step)
        if isinstance(p, DTensor):
            ep_factor = full.shape[0] // p.shape[0]
            local_full = _ep_local_slice(full, ep_factor, ep_rank) if ep_factor > 1 else full
            full_dt = DTensor.from_local(
                local_full.to(device=device, dtype=p.dtype),
                device_mesh=p.device_mesh,
                placements=[Replicate()] * p.device_mesh.ndim,
                run_check=False,
            )
            p.grad = full_dt.redistribute(device_mesh=p.device_mesh, placements=p.placements)
        else:
            p.grad = full.to(device=device, dtype=p.dtype)


def _full_state_dict(model: nn.Module, ep_group=None) -> dict:
    """Return a ``name -> globally full tensor`` mapping."""
    out: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if isinstance(p, DTensor):
            local_full = p.full_tensor().detach()
            if ep_group is not None and p.ndim == 3:
                gathered = [torch.empty_like(local_full) for _ in range(dist.get_world_size(group=ep_group))]
                dist.all_gather(gathered, local_full.contiguous(), group=ep_group)
                local_full = torch.cat(gathered, dim=0)
            out[name] = local_full.cpu()
        else:
            out[name] = p.detach().cpu()
    return out


def _seed_all(seed: int, device: torch.device) -> None:
    """Re-seed CPU and the active accelerator generator before init."""
    torch.manual_seed(seed)
    device_backend = get_torch_device()
    if device.type == get_device_type() and hasattr(device_backend, "manual_seed_all"):
        device_backend.manual_seed_all(seed)


def _force_reinit(model: nn.Module, seed: int, device: torch.device) -> None:
    """Re-seed RNG and force HF's ``init_weights`` to re-initialize."""
    for module in model.modules():
        if hasattr(module, "_is_hf_initialized"):
            module._is_hf_initialized = False
    _seed_all(seed, device)
    model.init_weights()


class _ToyDenseBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.gelu(self.up(x)))


class _ToyDenseModel(nn.Module):
    """Three stacked Linear blocks; every weight is 2D and Muon-eligible."""

    _no_split_modules = ["_ToyDenseBlock"]

    def __init__(self, hidden: int = 32, intermediate: int = 64):
        super().__init__()
        self.block0 = _ToyDenseBlock(hidden, intermediate)
        self.block1 = _ToyDenseBlock(hidden, intermediate)
        self.block2 = _ToyDenseBlock(hidden, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block2(self.block1(self.block0(x))).sum()


def _build_dense_model(
    device: torch.device,
    hidden: int = 32,
    intermediate: int = 64,
    mixed_dtype: bool = False,
) -> nn.Module:
    torch.manual_seed(SEED)
    model = _ToyDenseModel(hidden=hidden, intermediate=intermediate).to(device)
    if mixed_dtype:
        model.block1.to(torch.bfloat16)
    return model


def _dense_muon(model: nn.Module, head_blocks: int) -> DistributedMuon:
    """Muon over every param, optionally splitting each matrix into row blocks.

    ``up`` gets ``head_blocks`` blocks and ``down`` half as many, so splitting
    produces *two* param groups: the all-to-all bucketing has to stay
    rank-consistent across groups, not just within one.
    """
    if head_blocks <= 1:
        grouped = list(model.parameters())
    else:
        by_blocks: dict = {}
        for name, p in model.named_parameters():
            blocks = head_blocks if name.endswith("up.weight") else head_blocks // 2
            by_blocks.setdefault(blocks, []).append(p)
        grouped = [{"params": params, "head_blocks": blocks} for blocks, params in sorted(by_blocks.items())]
    return DistributedMuon(
        grouped,
        lr=5e-3,
        weight_decay=0.0,
        momentum=0.9,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )


def _dense_golden_state(
    full_shapes: dict, hidden: int, intermediate: int, mixed_dtype: bool, head_blocks: int = 1
) -> dict:
    """Single-process reference for the dense FSDP2 path."""
    device = torch.device("cpu")
    model = _build_dense_model(device, hidden=hidden, intermediate=intermediate, mixed_dtype=mixed_dtype)
    opt = _dense_muon(model, head_blocks)
    for step in range(2):
        _make_grads(model, full_shapes, step, device)
        opt.step()
        opt.zero_grad()
    return _full_state_dict(model)


def _run_dense(
    hidden: int = 32,
    intermediate: int = 64,
    mixed_dtype: bool = False,
    head_blocks: int = 1,
    *,
    label: str = "dense",
    init_dist: bool = True,
) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    if init_dist:
        get_torch_device().set_device(f"{device_type}:{local_rank}")
        dist.init_process_group(backend=get_dist_comm_backend())
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"{device_type}:{local_rank}")

    model = _build_dense_model(device, hidden=hidden, intermediate=intermediate, mixed_dtype=mixed_dtype)
    full_shapes = {fqn: tuple(p.shape) for fqn, p in model.named_parameters() if p.requires_grad}
    fully_shard(model.block0)
    fully_shard(model.block1)
    fully_shard(model.block2)
    fully_shard(model)
    for name, p in model.named_parameters():
        assert isinstance(p, DTensor), f"[{label}] expected DTensor for {name}, got {type(p)}"

    opt = _dense_muon(model, head_blocks)
    a2a_chunk_sizes = []
    original_ortho_fsdp_group_all2all = opt._ortho_fsdp_group_all2all

    def checked_ortho_fsdp_group_all2all(updates, mesh, ns_kwargs):
        a2a_chunk_sizes.append(len(updates))
        assert len(updates) <= world_size
        return original_ortho_fsdp_group_all2all(updates, mesh, ns_kwargs)

    opt._ortho_fsdp_group_all2all = checked_ortho_fsdp_group_all2all
    for step in range(2):
        _make_grads(model, full_shapes, step, device)
        opt.step()
        opt.zero_grad()
    assert a2a_chunk_sizes
    assert sum(a2a_chunk_sizes) == 2 * len(full_shapes)

    fsdp_state = _full_state_dict(model)
    if rank == 0:
        golden = _dense_golden_state(
            full_shapes,
            hidden=hidden,
            intermediate=intermediate,
            mixed_dtype=mixed_dtype,
            head_blocks=head_blocks,
        )
        assert set(fsdp_state.keys()) == set(golden.keys())
        for k, v in golden.items():
            tol = 1e-2 if v.dtype == torch.bfloat16 else 1e-4
            torch.testing.assert_close(
                fsdp_state[k],
                v,
                atol=tol,
                rtol=tol,
                msg=f"[{label}] FSDP2 Muon update for {k!r} diverges from single-device Muon (world_size={world_size}).",
            )
        print(f"[rank0][{label}] dense FSDP2 / single-device parity OK across {len(golden)} param(s)")

    del model, opt, fsdp_state
    dist.barrier()
    if init_dist:
        dist.destroy_process_group()


def _run_dense_hsdp(
    hidden: int = 32, intermediate: int = 64, *, label: str = "dense_hsdp", init_dist: bool = True
) -> None:
    """Same as ``_run_dense`` but on a 2D HSDP mesh.

    Guards the regression where an HSDP ``(dp_replicate, dp_shard)`` mesh made
    every Muon param fall back to a redundant ``full_tensor()`` all-gather
    because the all-to-all path only recognised 1D meshes.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    if init_dist:
        get_torch_device().set_device(f"{device_type}:{local_rank}")
        dist.init_process_group(backend=get_dist_comm_backend())
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"{device_type}:{local_rank}")

    assert world_size % 2 == 0, "HSDP parity needs an even world size"
    shard_size = world_size // 2
    mesh = init_device_mesh(device_type, (2, shard_size), mesh_dim_names=("dp_replicate", "dp_shard"))

    model = _build_dense_model(device, hidden=hidden, intermediate=intermediate)
    full_shapes = {fqn: tuple(p.shape) for fqn, p in model.named_parameters() if p.requires_grad}
    for block in (model.block0, model.block1, model.block2):
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    for name, p in model.named_parameters():
        assert isinstance(p, DTensor), f"[{label}] expected DTensor for {name}, got {type(p)}"
        assert p.device_mesh.ndim == 2, f"[{label}] expected a 2D HSDP mesh for {name}"
        assert p.placements == (Replicate(), Shard(0)), f"[{label}] unexpected placements {p.placements} for {name}"

    opt = _dense_muon(model, head_blocks=1)
    a2a_chunk_sizes = []
    original_ortho_fsdp_group_all2all = opt._ortho_fsdp_group_all2all

    def checked_ortho_fsdp_group_all2all(updates, sub_mesh, ns_kwargs):
        # The path must run on the sliced shard dim, not the full HSDP mesh.
        assert sub_mesh.ndim == 1, f"expected a 1D shard submesh, got ndim={sub_mesh.ndim}"
        assert sub_mesh.size(0) == shard_size
        a2a_chunk_sizes.append(len(updates))
        assert len(updates) <= shard_size
        return original_ortho_fsdp_group_all2all(updates, sub_mesh, ns_kwargs)

    opt._ortho_fsdp_group_all2all = checked_ortho_fsdp_group_all2all

    gathered_numels = []
    original_full_tensor = DTensor.full_tensor

    def counting_full_tensor(self, *args, **kwargs):
        gathered_numels.append(self.numel())
        return original_full_tensor(self, *args, **kwargs)

    DTensor.full_tensor = counting_full_tensor
    try:
        for step in range(2):
            _make_grads(model, full_shapes, step, device)
            opt.step()
            opt.zero_grad()
    finally:
        DTensor.full_tensor = original_full_tensor

    assert not gathered_numels, (
        f"[{label}] HSDP Muon fell back to full_tensor() for {len(gathered_numels)} update(s); "
        "the all-to-all path should cover 2D replicate+shard meshes."
    )
    assert a2a_chunk_sizes
    assert sum(a2a_chunk_sizes) == 2 * len(full_shapes)

    hsdp_state = _full_state_dict(model)
    if rank == 0:
        golden = _dense_golden_state(full_shapes, hidden=hidden, intermediate=intermediate, mixed_dtype=False)
        assert set(hsdp_state.keys()) == set(golden.keys())
        for k, v in golden.items():
            torch.testing.assert_close(
                hsdp_state[k],
                v,
                atol=1e-4,
                rtol=1e-4,
                msg=f"[{label}] HSDP Muon update for {k!r} diverges from single-device Muon (world_size={world_size}).",
            )
        print(f"[rank0][{label}] dense HSDP / single-device parity OK across {len(golden)} param(s)")

    del model, opt, hsdp_state
    dist.barrier()
    if init_dist:
        dist.destroy_process_group()


def _eager_ops_config():
    """All-eager ``OpsImplementationConfig``."""
    from veomni.arguments.arguments_types import OpsImplementationConfig

    return OpsImplementationConfig(
        attn_implementation="eager",
        moe_implementation="eager",
        cross_entropy_loss_implementation="eager",
        rms_norm_implementation="eager",
        gated_mlp_implementation="eager",
        rotary_pos_emb_implementation="eager",
        load_balancing_loss_implementation="eager",
    )


def _build_qwen3_moe(device: torch.device) -> nn.Module:
    """Build the real Qwen3-MoE toy via ``build_foundation_model``."""
    from veomni.models import build_foundation_model

    return build_foundation_model(
        config_path=QWEN3_MOE_TOY_CFG,
        weights_path=None,
        torch_dtype="float32",
        init_device=device.type,
        ops_implementation=_eager_ops_config(),
    )


def _qwen3_moe_golden_state(
    device: torch.device,
    full_shapes: dict,
    *,
    nesterov: bool = True,
    steps: int = 1,
) -> dict:
    """Single-process golden Muon step(s) on the full Qwen3-MoE toy."""
    model = _build_qwen3_moe(device)
    _force_reinit(model, SEED, device)

    from veomni.optim.muon import split_muon_adamw_params

    muon_params, _, muon_names, _ = split_muon_adamw_params(model)
    opt = DistributedMuon(
        muon_params,
        lr=5e-3,
        weight_decay=0.0,
        momentum=0.9,
        nesterov=nesterov,
        adjust_lr_fn="match_rms_adamw",
    )
    name_to_param = dict(zip(muon_names, muon_params))
    for step_idx in range(steps):
        for fqn, p in name_to_param.items():
            full = _full_grad(fqn, full_shapes[fqn], step=step_idx)
            p.grad = full.to(device)
        opt.step()
        opt.zero_grad()

    out: dict[str, torch.Tensor] = {}
    name_set = set(muon_names)
    for name, p in model.named_parameters():
        if name in name_set:
            out[name] = p.detach().cpu()
    return out


def _one_param_budget_for(optimizer):
    """Swap budget equal to the next parameter's state, so a batch holds one non-empty parameter.

    Returning the *next* parameter's size (not the largest one) is what makes the
    budget admit exactly one parameter: the second candidate always satisfies
    ``bytes_moved + param_bytes > budget``. A largest-parameter budget would let
    several small parameters share a batch.
    """

    def budget(params=None):
        for p in params or ():
            size = optimizer._param_bytes[p]
            if size:
                return size
        return 0

    return budget


def _one_param_batch_assertion(swap_batches, param_bytes):
    """Wrap a swap-batch generator, asserting one non-empty parameter per batch."""

    def batches(params):
        for batch in swap_batches(params):
            non_empty = sum(1 for p in batch if param_bytes[p])
            assert non_empty == 1, f"swap budget must admit one non-empty parameter per batch, got {non_empty}"
            yield batch

    return batches


def _run_qwen3_moe(
    use_zero_comm: bool,
    *,
    init_dist: bool = True,
    offload: bool = False,
    nesterov: bool = True,
    steps: int = 1,
) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    if init_dist:
        get_torch_device().set_device(f"{device_type}:{local_rank}")
        dist.init_process_group(backend=get_dist_comm_backend())
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert world_size == 4, f"this test expects exactly 4 ranks, got {world_size}"

    ps = _init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        extra_parallel_sizes=(EP_SIZE,),
        extra_parallel_placement_innermost=(False,),
        extra_parallel_names=("ep",),
        dp_mode="fsdp2",
        name="muon_moe_ep2",
    )
    with use_parallel_state(ps):
        assert get_parallel_state() is ps
        ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
        ep_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep"]
        fsdp_mesh = ps.fsdp_mesh

        device = torch.device(f"{device_type}:{local_rank}")

        model = _build_qwen3_moe(device)
        _force_reinit(model, SEED, device)

        full_shapes = {fqn: tuple(p.shape) for fqn, p in model.named_parameters() if p.requires_grad}

        plan = model.get_parallel_plan()
        plan.apply(model, {"ep": ps.extra_parallel_fsdp_device_mesh["ep"]})

        shard_dim = 0 if use_zero_comm else 1
        for layer in model.model.layers:
            fully_shard(
                layer.mlp.experts,
                mesh=ep_fsdp_mesh,
                shard_placement_fn=lambda _p, _d=shard_dim: Shard(_d),
            )
            fully_shard(layer, mesh=fsdp_mesh)
        fully_shard(model, mesh=fsdp_mesh)

        sample_name = "model.layers.0.mlp.experts.gate_up_proj"
        p = dict(model.named_parameters()).get(sample_name)
        if p is not None:  # tolerate v4 vs v5 naming differences
            assert isinstance(p, DTensor), f"{sample_name} should be a DTensor under FSDP+EP"
            shard_dims = [pl.dim for pl in p.placements if isinstance(pl, Shard)]
            assert shard_dims == [shard_dim], (
                f"{sample_name}: expected Shard({shard_dim}), got placements={p.placements}; use_zero_comm={use_zero_comm}"
            )

        from veomni.optim.muon import split_muon_adamw_params

        muon_params, _, muon_names, _ = split_muon_adamw_params(model)
        muon_kwargs = dict(
            lr=5e-3,
            weight_decay=0.0,
            momentum=0.9,
            nesterov=nesterov,
            adjust_lr_fn="match_rms_adamw",
        )
        if offload:
            opt = DistributedMuon(muon_params, state_offload=True, **muon_kwargs)
            # The budget admits one parameter per offloaded batch, so the entries
            # of an all-to-all bucket (one per fsdp rank) land in separate batches
            # and the bucket outlives the batch that started it. A CPU-only run
            # would otherwise report an infinite budget and never exercise the
            # bucketed release, including the ``nesterov=False`` case where
            # ``update`` aliases the momentum buffer that is about to be swapped
            # out.
            opt._batch_budget_bytes = _one_param_budget_for(opt)
            # Pin the batch composition this scenario depends on. Without the
            # assertion a future change to ``_swap_in_batch`` could silently let
            # several small parameters share a batch, and the bucket would flush
            # inside one batch again.
            opt._swap_batches = _one_param_batch_assertion(opt._swap_batches, opt._param_bytes)
        else:
            opt = DistributedMuon(muon_params, **muon_kwargs)
        name_to_param = dict(zip(muon_names, muon_params))
        ep_rank = ps.extra_parallel_rank("ep")
        for step_idx in range(steps):
            for fqn, p in name_to_param.items():
                full = _full_grad(fqn, full_shapes[fqn], step=step_idx)
                if isinstance(p, DTensor):
                    ep_factor = full.shape[0] // p.shape[0]
                    local_full = _ep_local_slice(full, ep_factor, ep_rank) if ep_factor > 1 else full
                    full_dt = DTensor.from_local(
                        local_full.to(device),
                        device_mesh=p.device_mesh,
                        placements=[Replicate()] * p.device_mesh.ndim,
                        run_check=False,
                    )
                    p.grad = full_dt.redistribute(device_mesh=p.device_mesh, placements=p.placements)
                else:
                    p.grad = full.to(device)
            opt.step()
            opt.zero_grad()

        ep_group = ep_mesh.get_group()
        fsdp_state: dict[str, torch.Tensor] = {}
        name_set = set(muon_names)
        for name, p in model.named_parameters():
            if name not in name_set:
                continue
            if isinstance(p, DTensor):
                local_full = p.full_tensor().detach()
                if p.ndim == 3:
                    gathered = [torch.empty_like(local_full) for _ in range(dist.get_world_size(group=ep_group))]
                    dist.all_gather(gathered, local_full.contiguous(), group=ep_group)
                    local_full = torch.cat(gathered, dim=0)
                fsdp_state[name] = local_full.cpu()
            else:
                fsdp_state[name] = p.detach().cpu()

        del model, opt, name_to_param, muon_params
        device_backend = get_torch_device()
        if hasattr(device_backend, "empty_cache"):
            device_backend.empty_cache()

        if rank == 0:
            golden = _qwen3_moe_golden_state(device, full_shapes, nesterov=nesterov, steps=steps)
            common = set(fsdp_state.keys()) & set(golden.keys())
            assert common, (
                f"no common keys between fsdp ({list(fsdp_state)[:4]}...) and golden ({list(golden)[:4]}...)"
            )
            first_failure = None
            for k in sorted(common):
                a, b = fsdp_state[k], golden[k]
                if a.shape != b.shape:
                    first_failure = first_failure or (k, f"shape mismatch: {a.shape} vs {b.shape}")
                    continue
                diff = (a - b).abs()
                max_abs = diff.max().item()
                mean_abs = diff.mean().item()
                ref_max = b.abs().max().item()
                print(
                    f"[rank0] {k}: shape={tuple(a.shape)} max|diff|={max_abs:.3e} "
                    f"mean|diff|={mean_abs:.3e} max|ref|={ref_max:.3e}"
                )
                if max_abs > 5e-3 + 5e-3 * ref_max and first_failure is None:
                    first_failure = (k, f"max|diff|={max_abs:.3e} max|ref|={ref_max:.3e}")
            if first_failure is not None:
                raise AssertionError(
                    f"FSDP2+EP Muon update for {first_failure[0]!r} diverges from "
                    f"single-device Muon (use_zero_comm={use_zero_comm}, offload={offload}, "
                    f"nesterov={nesterov}): {first_failure[1]}"
                )
            print(
                f"[rank0] Qwen3-MoE FSDP2+EP / single-device parity OK "
                f"(use_zero_comm={use_zero_comm}, offload={offload}, nesterov={nesterov}) across {len(common)} param(s)"
            )

        dist.barrier()
    if init_dist:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            clear_parallel_state()


def _run_qwen3_moe_smoke(use_zero_comm: bool, *, init_dist: bool = True) -> None:
    """Real builder/optimizer integration smoke path migrated from test_muon_fsdp2_smoke.py."""
    from veomni.arguments.arguments_types import MixedPrecisionConfig, OpsImplementationConfig
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.models import build_foundation_model
    from veomni.optim import build_optimizer
    from veomni.optim.optimizer import MultiOptimizer

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    if init_dist:
        get_torch_device().set_device(f"{device_type}:{local_rank}")
        dist.init_process_group(backend=get_dist_comm_backend())
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert world_size == 4, f"this test expects exactly 4 ranks, got {world_size}"

    ps = _init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        extra_parallel_sizes=(EP_SIZE,),
        extra_parallel_placement_innermost=(False,),
        extra_parallel_names=("ep",),
        dp_mode="fsdp2",
        name="muon_moe_ep2",
    )
    with use_parallel_state(ps):
        assert get_parallel_state() is ps
        device = torch.device(f"{device_type}:{local_rank}")
        _seed_all(7777 + rank, device)

        ops_cfg = OpsImplementationConfig(
            attn_implementation="eager",
            moe_implementation="fused_triton",
            cross_entropy_loss_implementation="eager",
            rms_norm_implementation="eager",
            gated_mlp_implementation="eager",
            rotary_pos_emb_implementation="eager",
            load_balancing_loss_implementation="eager",
        )
        model = build_foundation_model(
            config_path=QWEN3_MOE_TOY_CFG,
            weights_path=None,
            torch_dtype="bfloat16",
            init_device="meta",
            ops_implementation=ops_cfg,
        )
        model = build_parallelize_model(
            model,
            init_device="meta",
            weights_path=None,
            mixed_precision=MixedPrecisionConfig(enable=False),
            enable_gradient_checkpointing=False,
            basic_modules=[],
            enable_reentrant=False,
            enable_forward_prefetch=True,
            broadcast_model_weights_from_rank0=False,
            max_load_broadcast_size=int(1e9),
            muon_expert_zero_comm=use_zero_comm,
        )

        expected_shard_dim = 0 if use_zero_comm else 1
        sample_name = "model.layers.0.mlp.experts.gate_up_proj"
        p = dict(model.named_parameters()).get(sample_name)
        assert p is not None, f"expected param {sample_name} to exist on the toy Qwen3-MoE v5 model"
        assert isinstance(p, DTensor), f"{sample_name} should be a DTensor under FSDP+EP, got {type(p)}"
        shard_dims = [pl.dim for pl in p.placements if isinstance(pl, Shard)]
        assert shard_dims == [expected_shard_dim], (
            f"{sample_name}: expected Shard({expected_shard_dim}), got placements={p.placements}; "
            f"use_zero_comm={use_zero_comm}"
        )

        optimizer = build_optimizer(
            model,
            lr=1e-4,
            weight_decay=0.01,
            fused=True,
            optimizer_type="muon",
            no_decay_modules=[],
            no_decay_params=[],
            muon_kwargs={
                "lr": 2e-2,
                "weight_decay": 0.0,
                "momentum": 0.9,
                "nesterov": True,
                "ns_steps": 5,
                "ns_coefficients": (3.4445, -4.7750, 2.0315),
                "eps": 1e-7,
                "adjust_lr_fn": "match_rms_adamw",
            },
        )
        assert isinstance(optimizer, MultiOptimizer)
        assert "muon_ep" in optimizer.optimizers_dict, (
            f"expected muon_ep sub-optimizer for EP-resident expert weights; "
            f"got optimizer keys: {sorted(optimizer.optimizers_dict.keys())}"
        )

        snap = {
            name: (param.full_tensor() if isinstance(param, DTensor) else param).detach().cpu().clone()
            for name, param in model.named_parameters()
        }

        inputs = torch.randint(0, 1000, (2, 8), device=device)
        out = model(input_ids=inputs, labels=inputs)
        loss = out.loss
        assert loss is not None and torch.isfinite(loss), f"loss is None or not finite: {loss}"
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        moved = 0
        for name, param in model.named_parameters():
            new = (param.full_tensor() if isinstance(param, DTensor) else param).detach().cpu()
            if not torch.equal(new, snap[name]):
                moved += 1
        assert moved > 0, "no parameter changed after a single optimizer step"

        if rank == 0:
            print(
                f"[rank0] smoke OK (use_zero_comm={use_zero_comm}): "
                f"loss={loss.item():.4f}, moved {moved}/{len(snap)} params"
            )

        del model, optimizer, snap, out, loss, inputs
        device_backend = get_torch_device()
        if hasattr(device_backend, "empty_cache"):
            device_backend.empty_cache()
        dist.barrier()

    if init_dist:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            clear_parallel_state()


def _run_dense_overlap(*, init_dist: bool = True) -> None:
    """Verify async all-to-all overlap_fn parity and non-blocking execution on 4-rank FSDP2."""
    from veomni.optim.muon import DEFAULT_NS_COEFFICIENTS, DEFAULT_NS_STEPS, _fsdp_all2all_submesh

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    if init_dist:
        get_torch_device().set_device(f"{device_type}:{local_rank}")
        dist.init_process_group(backend=get_dist_comm_backend())
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert world_size == 4, f"this test expects exactly 4 ranks, got {world_size}"

    mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("fsdp",))
    device = torch.device(f"{device_type}:{local_rank}")

    _seed_all(SEED, device)
    model = _ToyDenseModel(hidden=32, intermediate=64).to(device)
    for block in (model.block0, model.block1, model.block2):
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)

    opt = DistributedMuon(model.parameters(), lr=1e-2, momentum=0.9, nesterov=True)
    full_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    _make_grads(model, full_shapes, step=0, device=device)
    updates = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(updates) == 6
    submesh = _fsdp_all2all_submesh(updates[0])
    assert submesh is not None and submesh.size(0) == world_size

    ns_kwargs = {
        "ns_coefficients": DEFAULT_NS_COEFFICIENTS,
        "ns_steps": DEFAULT_NS_STEPS,
        "eps": 1e-7,
        "ns_implementation": "gram",
        "gram_ns_reset_iterations": (2,),
        "head_blocks": 1,
        "expert_ns_max_experts": -1,
    }

    device_backend = get_torch_device()
    # Test both a full world-sized chunk (4) and a partial trailing chunk (2).
    for chunk in (updates[:world_size], updates[world_size:]):
        if hasattr(device_backend, "synchronize"):
            device_backend.synchronize()
        if hasattr(device_backend, "reset_peak_memory_stats"):
            device_backend.reset_peak_memory_stats()
        blocking = opt._ortho_fsdp_group_all2all(chunk, submesh, ns_kwargs)
        blocking_peak = device_backend.max_memory_allocated() if hasattr(device_backend, "max_memory_allocated") else 0

        overlap_work = torch.randn(64, 64, device=device)
        overlap_calls = [0]

        def _overlap_compute(_w=overlap_work, _c=overlap_calls):
            _c[0] += 1
            _ = _w @ _w.T

        if hasattr(device_backend, "synchronize"):
            device_backend.synchronize()
        if hasattr(device_backend, "reset_peak_memory_stats"):
            device_backend.reset_peak_memory_stats()
        overlapped = opt._ortho_fsdp_group_all2all(chunk, submesh, ns_kwargs, overlap_fn=_overlap_compute)
        overlapped_peak = (
            device_backend.max_memory_allocated() if hasattr(device_backend, "max_memory_allocated") else 0
        )
        assert overlap_calls[0] == 2, f"expected 2 overlap calls (gather + scatter), got {overlap_calls[0]}"
        assert len(overlapped) == len(blocking)
        for a, b in zip(overlapped, blocking):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
        if blocking_peak > 0 and rank == 0:
            print(
                f"[rank0] chunk={len(chunk)} peak_mem blocking={blocking_peak} bytes "
                f"overlapped={overlapped_peak} bytes"
            )

    if rank == 0:
        print("[rank0] FSDP2 all-to-all overlap_fn parity OK (full + trailing chunks)")
    dist.barrier()

    if init_dist:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            clear_parallel_state()


def _run_dense_all() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    get_torch_device().set_device(f"{device_type}:{local_rank}")
    dist.init_process_group(backend=get_dist_comm_backend())
    scenarios = [
        lambda: _run_dense(label="dense", init_dist=False),
        lambda: _run_dense(hidden=2, intermediate=3, label="dense_empty", init_dist=False),
        lambda: _run_dense_hsdp(label="dense_hsdp", init_dist=False),
        lambda: _run_dense(mixed_dtype=True, label="dense_mixed_dtype", init_dist=False),
        lambda: _run_dense(head_blocks=4, label="dense_head_split", init_dist=False),
        lambda: _run_dense_overlap(init_dist=False),
    ]
    if os.environ.get("VEOMNI_REVERSE_SCENARIOS") == "1":
        scenarios = list(reversed(scenarios))
    try:
        for fn in scenarios:
            fn()
        dist.barrier()
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            clear_parallel_state()


def _run_moe_all() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = get_device_type()
    get_torch_device().set_device(f"{device_type}:{local_rank}")
    dist.init_process_group(backend=get_dist_comm_backend())
    scenarios = [
        lambda: _run_qwen3_moe(use_zero_comm=False, init_dist=False),
        lambda: _run_qwen3_moe(use_zero_comm=True, init_dist=False),
        # Offloaded Muon with a one-parameter budget over two steps: a bucket
        # spans swap batches, ``nesterov=False`` aliases the momentum buffer
        # being swapped out, and step 2 verifies the momentum written back to
        # host memory on step 1 matches the resident reference.
        lambda: _run_qwen3_moe(use_zero_comm=False, init_dist=False, offload=True, nesterov=False, steps=2),
        lambda: _run_qwen3_moe_smoke(use_zero_comm=False, init_dist=False),
        lambda: _run_qwen3_moe_smoke(use_zero_comm=True, init_dist=False),
    ]
    if os.environ.get("VEOMNI_REVERSE_SCENARIOS") == "1":
        scenarios = list(reversed(scenarios))
    try:
        for fn in scenarios:
            fn()
        dist.barrier()
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            clear_parallel_state()


def _has_devices(n: int) -> bool:
    try:
        return runner_device_count() >= n
    except Exception:
        return False


def _torchrun_cmd(nproc: int, mode: str, use_zero_comm: bool = False) -> list[str]:
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc_per_node={nproc}",
        "--standalone",
        os.path.abspath(__file__),
        f"--mode={mode}",
        f"--zero-comm={int(use_zero_comm)}",
    ]


@pytest.mark.launch_plan(provider=_CI_LAUNCH)
@pytest.mark.skipif(not _has_devices(4), reason="device_count should be >= 4")
def test_dense_parity_4gpu():
    """Fused 4-rank worker covering dense, empty-shards, 2D HSDP, mixed-dtype, head-split, and overlap."""
    cmd = _torchrun_cmd(nproc=_CI_LAUNCH.nproc, mode="dense_all")
    env = os.environ.copy()
    env.setdefault("NCCL_DEBUG", "WARN")
    result = subprocess.run(cmd, env=env, check=True)
    assert result.returncode == 0


@pytest.mark.launch_plan(provider=_CI_LAUNCH)
@pytest.mark.skipif(not _has_devices(4), reason="device_count should be >= 4")
def test_qwen3_moe_parity_4gpu():
    """Fused 4-rank worker covering default Shard(1) all-gather, zero-comm Shard(0), and an offloaded Muon run whose all-to-all buckets span swap batches."""
    cmd = _torchrun_cmd(nproc=_CI_LAUNCH.nproc, mode="moe_all")
    env = os.environ.copy()
    env.setdefault("NCCL_DEBUG", "WARN")
    result = subprocess.run(cmd, env=env, check=True)
    assert result.returncode == 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "dense_all",
            "moe_all",
            "dense",
            "dense_hsdp",
            "dense_empty",
            "dense_mixed_dtype",
            "dense_head_split",
            "dense_overlap",
            "moe",
            "moe_offload",
            "smoke",
        ],
        required=True,
    )
    parser.add_argument("--zero-comm", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "dense_all":
        _run_dense_all()
    elif args.mode == "moe_all":
        _run_moe_all()
    elif args.mode == "dense":
        _run_dense()
    elif args.mode == "dense_hsdp":
        _run_dense_hsdp()
    elif args.mode == "dense_empty":
        _run_dense(hidden=2, intermediate=3)
    elif args.mode == "dense_mixed_dtype":
        _run_dense(mixed_dtype=True)
    elif args.mode == "dense_head_split":
        # up is [64, 32] and down is [32, 64], so 4 blocks divide both evenly.
        _run_dense(head_blocks=4)
    elif args.mode == "dense_overlap":
        _run_dense_overlap()
    elif args.mode == "moe_offload":
        _run_qwen3_moe(use_zero_comm=False, offload=True, nesterov=False, steps=2)
    elif args.mode == "smoke":
        _run_qwen3_moe_smoke(use_zero_comm=bool(args.zero_comm))
    else:
        _run_qwen3_moe(use_zero_comm=bool(args.zero_comm))
