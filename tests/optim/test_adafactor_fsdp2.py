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

"""``optimizer_type="adafactor"``: parity with HF Adafactor on CPU, FSDP2, and FSDP2+EP+DCP."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from transformers.optimization import Adafactor

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from veomni.arguments.arguments_types import (
    AcceleratorConfig,
    FSDPConfig,
    MixedPrecisionConfig,
    ModelArguments,
    OptimizerConfig,
)
from veomni.checkpoint.dcp_checkpointer import (
    DistributedCheckpointer,
    ModelState,
    OptimizerState,
    drop_extra_parallel_dim,
    restore_extra_parallel_dim,
)
from veomni.distributed.parallel_plan import ParallelPlan
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, get_parallel_state
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.optim import build_optimizer
from veomni.optim.adafactor import DistributedAdafactor
from veomni.utils.device import get_device_type, get_torch_device


_CI_CPU = LaunchSpec(device="cpu")
_CI_ACCELERATOR_2 = LaunchSpec(nproc=2)
_CI_ACCELERATOR_4 = LaunchSpec(nproc=4)


def _optimizer(parameters, cls, *, scale_parameter: bool = False, beta1: float | None = None):
    return cls(
        parameters,
        lr=1.125e-4,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=beta1,
        weight_decay=1e-4,
        scale_parameter=scale_parameter,
        relative_step=False,
        warmup_init=False,
    )


@pytest.mark.launch_plan(provider=_CI_CPU)
@pytest.mark.parametrize("shape", [(4, 6), (7,), (2, 3, 5)])
@pytest.mark.parametrize("scale_parameter", [False, True])
@pytest.mark.parametrize("beta1", [None, 0.9])
def test_matches_hf_adafactor_on_plain_tensors(shape, scale_parameter, beta1):
    torch.manual_seed(0)
    dense = torch.randn(shape)
    reference = nn.Parameter(dense.clone())
    parameter = nn.Parameter(dense.clone())
    reference_optimizer = _optimizer([reference], Adafactor, scale_parameter=scale_parameter, beta1=beta1)
    optimizer = _optimizer([parameter], DistributedAdafactor, scale_parameter=scale_parameter, beta1=beta1)
    for _ in range(3):
        grad = torch.randn(shape)
        reference.grad = grad.clone()
        parameter.grad = grad.clone()
        reference_optimizer.step()
        optimizer.step()
        torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
        assert isinstance(optimizer.state[parameter]["RMS"], float)


@pytest.mark.launch_plan(provider=_CI_CPU)
def test_build_optimizer_and_config_validation():
    cfg = OptimizerConfig(type="adafactor")
    assert cfg.type == "adafactor"

    with pytest.raises(ValueError, match="state_offload"):
        OptimizerConfig(type="adafactor", state_offload="cpu")

    with pytest.raises(ValueError, match="Hyper FSDP"):
        ModelArguments(
            accelerator=AcceleratorConfig(fsdp_config=FSDPConfig(fsdp_mode="hyper_fsdp2")),
            optimizer=OptimizerConfig(type="adafactor"),
        )

    with pytest.raises(ValueError, match="fsdp_config.offload"):
        ModelArguments(
            accelerator=AcceleratorConfig(fsdp_config=FSDPConfig(offload=True)),
            optimizer=OptimizerConfig(type="adafactor"),
        )

    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.1, optimizer_type="adafactor")
    assert isinstance(optimizer, DistributedAdafactor)
    assert {group["weight_decay"] for group in optimizer.param_groups} <= {0.0, 0.1}
    assert all(group["lr"] == 1e-3 for group in optimizer.param_groups)


@pytest.mark.launch_plan(provider=_CI_CPU)
def test_closure_enables_grad_and_layout_mismatch_resets_step(tmp_path):
    # Closure computing loss.backward() must run with gradients enabled inside @torch.no_grad() step().
    torch.manual_seed(0)
    param = nn.Parameter(torch.randn(4, 6))
    opt = _optimizer([param], DistributedAdafactor)

    def _closure():
        opt.zero_grad()
        loss = (param**2).sum()
        loss.backward()
        return loss

    loss = opt.step(_closure)
    assert loss is not None and param.grad is not None and opt.state[param]["step"] == 1

    # Real DCP save/load round-trip toggling factoring in both directions (factored <-> unfactored):
    # DCP pre-initializes destination moment keys via `_init_optim_state` and still restores saved
    # `step`; the persisted `factored` marker must detect the layout change and reset `step` + moments
    # to match a fresh step-1 update (avoiding stale-step bias-correction blowup).
    ep_spec = SimpleNamespace(placement=Shard(0), persistent_fsdp_shard_dim=None, para_mesh=None)
    parallel_state = SimpleNamespace(dp_mode="fsdp2")
    for src_factored, dst_factored in ((True, False), (False, True)):
        torch.manual_seed(11)
        src_model = nn.Linear(6, 4, bias=False)
        src_specs = {} if src_factored else {id(src_model.weight): ep_spec}
        src_opt = DistributedAdafactor(
            src_model.parameters(),
            lr=1e-3,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=1e-4,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            extra_parallel_specs=src_specs,
        )
        for _ in range(5):
            src_model.weight.grad = torch.randn_like(src_model.weight)
            src_opt.step()
        assert src_opt.state[src_model.weight]["step"] == 5
        assert src_opt.state[src_model.weight]["factored"] is src_factored

        ckpt_dir = tmp_path / f"dcp_{src_factored}_to_{dst_factored}"
        dcp.save(
            {
                "model": ModelState(src_model),
                "optimizer": OptimizerState(src_model, src_opt, parallel_state=parallel_state),
            },
            checkpoint_id=ckpt_dir,
        )

        dst_model = nn.Linear(6, 4, bias=False)
        dst_specs = {} if dst_factored else {id(dst_model.weight): ep_spec}
        dst_opt = DistributedAdafactor(
            dst_model.parameters(),
            lr=1e-3,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=1e-4,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            extra_parallel_specs=dst_specs,
        )
        dcp.load(
            {
                "model": ModelState(dst_model),
                "optimizer": OptimizerState(dst_model, dst_opt, parallel_state=parallel_state, load=True),
            },
            checkpoint_id=ckpt_dir,
            planner=DefaultLoadPlanner(allow_partial_load=True),
        )

        # Reference fresh optimizer starting from the exact restored weights on the destination layout.
        fresh_model = nn.Linear(6, 4, bias=False)
        with torch.no_grad():
            fresh_model.weight.copy_(dst_model.weight)
        fresh_specs = {} if dst_factored else {id(fresh_model.weight): ep_spec}
        fresh_opt = DistributedAdafactor(
            fresh_model.parameters(),
            lr=1e-3,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=1e-4,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            extra_parallel_specs=fresh_specs,
        )

        next_grad = torch.randn_like(dst_model.weight)
        dst_model.weight.grad = next_grad.clone()
        fresh_model.weight.grad = next_grad.clone()
        dst_opt.step()
        fresh_opt.step()

        assert dst_opt.state[dst_model.weight]["step"] == 1
        assert dst_opt.state[dst_model.weight]["factored"] is dst_factored
        torch.testing.assert_close(dst_model.weight, fresh_model.weight, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=_CI_CPU)
def test_coalesced_multi_batch_and_mixed_dtypes_parity(monkeypatch):
    import veomni.optim.adafactor as adafactor_mod

    monkeypatch.setattr(adafactor_mod, "_COALESCE_MAX_LOCAL_NUMEL", 64)
    torch.manual_seed(17)
    specs = [
        ((6, 8), torch.float32),
        ((6, 8), torch.bfloat16),
        ((10,), torch.float32),
        ((3, 5, 4), torch.float32),
        ((4, 4), torch.float32),
        ((6, 8), torch.float32),
    ]
    ref_params = [nn.Parameter(torch.randn(shape, dtype=dtype)) for shape, dtype in specs]
    got_params = [nn.Parameter(p.detach().clone()) for p in ref_params]
    ref_opt = _optimizer(ref_params, Adafactor, scale_parameter=True, beta1=0.9)
    got_opt = _optimizer(got_params, DistributedAdafactor, scale_parameter=True, beta1=0.9)

    flush_calls = 0
    orig_flush = got_opt._flush_coalesced_batch

    def _counting_flush(batch):
        nonlocal flush_calls
        flush_calls += 1
        return orig_flush(batch)

    monkeypatch.setattr(got_opt, "_flush_coalesced_batch", _counting_flush)

    for _ in range(3):
        for rp, gp in zip(ref_params, got_params, strict=True):
            grad = torch.randn_like(rp)
            rp.grad = grad.clone()
            gp.grad = grad.clone()
        ref_opt.step()
        got_opt.step()
        for rp, gp, (_, dtype) in zip(ref_params, got_params, specs, strict=True):
            tol = 2e-2 if dtype == torch.bfloat16 else 0.0
            torch.testing.assert_close(gp, rp, rtol=tol, atol=tol)

    # Total local elements = 48 + 48 + 10 + 60 + 16 + 48 = 230 with cap 64 -> 4 batches/step * 3 steps = 12.
    assert flush_calls == 12


class _ToyDenseModel(nn.Module):
    _no_split_modules = ["Linear"]

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(6, 6, bias=True)

    def init_weights(self):
        torch.manual_seed(7)
        self.proj.weight.data.normal_(0.0, 0.1)
        self.proj.bias.data.normal_(0.0, 0.1)


class _ToyExperts(nn.Module):
    def __init__(self, num_experts: int = 4, out_dim: int = 8, in_dim: int = 6):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, out_dim, in_dim))
        self.bias = nn.Parameter(torch.empty(num_experts, out_dim))


class _ToyMoEModel(nn.Module):
    _no_split_modules = ["_ToyExperts"]

    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(6, 6, bias=True)
        self.experts = _ToyExperts()

    def init_weights(self):
        torch.manual_seed(123)
        self.dense.weight.data.normal_(0.0, 0.1)
        self.dense.bias.data.normal_(0.0, 0.1)
        self.experts.gate_up_proj.data.normal_(0.0, 0.1)
        self.experts.bias.data.normal_(0.0, 0.1)

    def get_parallel_plan(self):
        return ParallelPlan(
            extra_parallel_plan={
                "ep": {
                    "experts.gate_up_proj": Shard(0),
                    "experts.bias": Shard(0),
                }
            }
        )


def _distributed_fsdp2_worker(ckpt_dir: str) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_type = get_device_type()
    get_torch_device().set_device(f"{device_type}:{rank}")
    device = torch.device(device_type, rank)
    mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("dp_shard",))

    # 1. FSDP2 DTensor parity with HF Adafactor across Shard(0) and Shard(1) + state_dict resume.
    for shard_dim in (0, 1):
        dense = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 6) / 100
        dense_grad = torch.arange(24, 48, dtype=torch.float32, device=device).reshape(4, 6) / 100
        reference = nn.Parameter(dense.clone())
        reference_optimizer = _optimizer([reference], Adafactor)
        reference.grad = dense_grad.clone()
        reference_optimizer.step()

        parameter = nn.Parameter(distribute_tensor(dense, mesh, [Shard(shard_dim)]))
        parameter.grad = distribute_tensor(dense_grad, mesh, [Shard(shard_dim)])
        optimizer = _optimizer([parameter], DistributedAdafactor)
        optimizer.step()
        torch.testing.assert_close(parameter.full_tensor(), reference, rtol=2e-6, atol=2e-6)

        second_grad = dense_grad.flip(0).contiguous()
        reference.grad = second_grad.clone()
        reference_optimizer.step()
        parameter.grad = distribute_tensor(second_grad, mesh, [Shard(shard_dim)])
        optimizer.step()
        torch.testing.assert_close(parameter.full_tensor(), reference, rtol=2e-6, atol=2e-6)
        state = optimizer.state[parameter]
        assert isinstance(state["exp_avg_sq_row"], DTensor)
        assert isinstance(state["exp_avg_sq_col"], DTensor)
        assert isinstance(state["RMS"], float)

        # Resume must preserve both factored statistics, not merely permit further updates.
        saved_optimizer_state = deepcopy(optimizer.state_dict())
        resumed_dense = parameter.full_tensor().detach().clone()
        resumed_parameter = nn.Parameter(distribute_tensor(resumed_dense, mesh, [Shard(shard_dim)]))
        resumed_optimizer = _optimizer([resumed_parameter], DistributedAdafactor)
        resumed_optimizer.load_state_dict(saved_optimizer_state)
        third_grad = dense_grad.flip(1).contiguous()
        parameter.grad = distribute_tensor(third_grad, mesh, [Shard(shard_dim)])
        optimizer.step()
        resumed_parameter.grad = distribute_tensor(third_grad, mesh, [Shard(shard_dim)])
        resumed_optimizer.step()
        torch.testing.assert_close(resumed_parameter.full_tensor(), parameter.full_tensor(), rtol=2e-6, atol=2e-6)

    # 1b. Coalesced step bounds all-reduce calls to O(1) across many sharded DTensor parameters
    # with zero DTensor.redistribute calls while preserving HF Adafactor parity.
    from unittest.mock import patch

    torch.manual_seed(19)
    param_specs = [
        ((8, 12), Shard(0)),
        ((8, 12), Shard(1)),
        ((4, 8, 6), Shard(1)),
        ((12,), Shard(0)),
    ] * 6
    ref_params = [nn.Parameter(torch.randn(shape, device=device)) for shape, _ in param_specs]
    dt_params = [
        nn.Parameter(distribute_tensor(rp.detach().clone(), mesh, [placement]))
        for rp, (_, placement) in zip(ref_params, param_specs, strict=True)
    ]
    ref_multi_opt = _optimizer(ref_params, Adafactor, scale_parameter=True, beta1=0.9)
    dt_multi_opt = _optimizer(dt_params, DistributedAdafactor, scale_parameter=True, beta1=0.9)

    all_reduce_calls = 0
    redistribute_calls = 0
    orig_all_reduce = dist.all_reduce
    orig_redistribute = DTensor.redistribute

    def _counting_all_reduce(*args, **kwargs):
        nonlocal all_reduce_calls
        all_reduce_calls += 1
        return orig_all_reduce(*args, **kwargs)

    def _counting_redistribute(self, *args, **kwargs):
        nonlocal redistribute_calls
        redistribute_calls += 1
        return orig_redistribute(self, *args, **kwargs)

    for _ in range(2):
        for rp, dp, (_, placement) in zip(ref_params, dt_params, param_specs, strict=True):
            grad = torch.randn(rp.shape, device=device)
            rp.grad = grad.clone()
            dp.grad = distribute_tensor(grad, mesh, [placement])
        ref_multi_opt.step()
        with (
            patch.object(dist, "all_reduce", side_effect=_counting_all_reduce),
            patch.object(DTensor, "redistribute", _counting_redistribute),
        ):
            dt_multi_opt.step()

    for rp, dp in zip(ref_params, dt_params, strict=True):
        torch.testing.assert_close(dp.full_tensor(), rp, rtol=2e-6, atol=2e-6)
    # 2 steps across 24 mixed 1D/2D/3D sharded DTensor parameters: <= 3 coalesced all-reduces per step, 0 redistributes.
    assert all_reduce_calls <= 6, f"expected <= 6 coalesced all_reduce calls across 2 steps, got {all_reduce_calls}"
    assert redistribute_calls == 0, f"expected 0 DTensor.redistribute calls, got {redistribute_calls}"

    # 2. ExtraParallel DCP placement helpers preserve both Shard(1) (row state) and Replicate() (col state).
    ep_mesh = init_device_mesh(device_type, (world_size, 1), mesh_dim_names=("ep_fsdp", "ep"))
    fsdp_mesh = ep_mesh["ep_fsdp"]
    for placement in (Shard(1), Replicate()):
        dense_state = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 6)
        state_tensor = distribute_tensor(dense_state, fsdp_mesh, [placement])
        restored = restore_extra_parallel_dim(state_tensor, ep_mesh, fsdp_mesh)
        assert restored.placements == (placement, Shard(0)), restored.placements
        torch.testing.assert_close(restored.full_tensor(), dense_state)
        dropped = drop_extra_parallel_dim(restored, fsdp_mesh)
        assert dropped.placements == (placement,), dropped.placements
        torch.testing.assert_close(dropped.full_tensor(), dense_state)

    # 3. Plain non-EP FSDP2 DistributedCheckpointer save/load roundtrip.
    _init_parallel_state(dp_size=world_size, dp_shard_size=world_size, dp_mode="fsdp2")
    try:
        torch.manual_seed(31)
        base_w = torch.randn(6, 6, device=device)
        base_b = torch.randn(6, device=device)

        def _make_dense():
            m = build_parallelize_model(
                _ToyDenseModel(),
                init_device="meta",
                weights_path=None,
                mixed_precision=MixedPrecisionConfig(enable=False),
                enable_gradient_checkpointing=False,
                basic_modules=[],
            )
            with torch.no_grad():
                m.proj.weight.copy_(distribute_tensor(base_w, m.proj.weight.device_mesh, m.proj.weight.placements))
                m.proj.bias.copy_(distribute_tensor(base_b, m.proj.bias.device_mesh, m.proj.bias.placements))
            return m, build_optimizer(m, lr=1e-3, weight_decay=1e-2, optimizer_type="adafactor")

        model, opt = _make_dense()
        gw1, gb1 = torch.randn(6, 6, device=device), torch.randn(6, device=device)
        model.proj.weight.grad = distribute_tensor(gw1, model.proj.weight.device_mesh, model.proj.weight.placements)
        model.proj.bias.grad = distribute_tensor(gb1, model.proj.bias.device_mesh, model.proj.bias.placements)
        opt.step()

        DistributedCheckpointer.save(ckpt_dir, {"model": model, "optimizer": opt})
        dist.barrier()

        resumed_model, resumed_opt = _make_dense()
        DistributedCheckpointer.load(ckpt_dir, {"model": resumed_model, "optimizer": resumed_opt})
        dist.barrier()

        gw2, gb2 = gw1.flip(0).contiguous(), gb1.flip(0).contiguous()
        for m, o in ((model, opt), (resumed_model, resumed_opt)):
            m.proj.weight.grad = distribute_tensor(gw2, m.proj.weight.device_mesh, m.proj.weight.placements)
            m.proj.bias.grad = distribute_tensor(gb2, m.proj.bias.device_mesh, m.proj.bias.placements)
            o.step()

        torch.testing.assert_close(
            resumed_model.proj.weight.full_tensor(), model.proj.weight.full_tensor(), rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            resumed_model.proj.bias.full_tensor(), model.proj.bias.full_tensor(), rtol=1e-6, atol=1e-6
        )
    finally:
        clear_parallel_state()


def _distributed_ep_fsdp2_worker(ckpt_dir: str) -> None:
    """4-rank test with ``ep_size=2, ep_fsdp_size=2``: HF parity + 2D/3D EP + DistributedCheckpointer."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_type = get_device_type()
    get_torch_device().set_device(f"{device_type}:{rank}")
    device = torch.device(device_type, rank)

    _init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        dp_mode="fsdp2",
        extra_parallel_sizes=(2,),
        extra_parallel_names=("ep",),
    )
    ps = get_parallel_state()
    ep_rank = ps.ep_rank
    try:
        torch.manual_seed(123)
        base_dense_w = torch.randn(6, 6, device=device)
        base_dense_b = torch.randn(6, device=device)
        base_experts = torch.randn(4, 8, 6, device=device)
        base_experts_bias = torch.randn(4, 8, device=device)

        # Single-rank HF Adafactor reference on full unsharded tensors.
        ref_dense_w = nn.Parameter(base_dense_w.clone())
        ref_dense_b = nn.Parameter(base_dense_b.clone())
        ref_experts = nn.Parameter(base_experts.clone())
        ref_experts_bias = nn.Parameter(base_experts_bias.clone())
        ref_opt = Adafactor(
            [
                {"params": [ref_dense_w, ref_experts], "weight_decay": 1e-2},
                {"params": [ref_dense_b, ref_experts_bias], "weight_decay": 0.0},
            ],
            lr=1e-2,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )

        def _make_sharded_model_and_opt():
            model = build_parallelize_model(
                _ToyMoEModel(),
                init_device="meta",
                weights_path=None,
                mixed_precision=MixedPrecisionConfig(enable=False),
                enable_gradient_checkpointing=False,
                basic_modules=[],
            )
            with torch.no_grad():
                model.dense.weight.copy_(
                    distribute_tensor(base_dense_w, model.dense.weight.device_mesh, model.dense.weight.placements)
                )
                model.dense.bias.copy_(
                    distribute_tensor(base_dense_b, model.dense.bias.device_mesh, model.dense.bias.placements)
                )
                local_e = base_experts[ep_rank * 2 : (ep_rank + 1) * 2].contiguous()
                model.experts.gate_up_proj.copy_(
                    distribute_tensor(
                        local_e, model.experts.gate_up_proj.device_mesh, model.experts.gate_up_proj.placements
                    )
                )
                local_eb = base_experts_bias[ep_rank * 2 : (ep_rank + 1) * 2].contiguous()
                model.experts.bias.copy_(
                    distribute_tensor(
                        local_eb,
                        model.experts.bias.device_mesh,
                        model.experts.bias.placements,
                    )
                )
            opt = build_optimizer(
                model, lr=1e-2, weight_decay=1e-2, optimizer_type="adafactor", no_decay_params=["bias"]
            )
            return model, opt

        model, opt = _make_sharded_model_and_opt()

        # Deliberately uneven per-expert gradient magnitudes (10x on EP rank 0 vs 0.1x on EP rank 1)
        # so global update_rms across EP ranks is load-bearing for EP=2 vs EP=1 parity.
        grad_w1 = torch.randn(6, 6, device=device)
        grad_b1 = torch.randn(6, device=device)
        grad_e1 = torch.randn(4, 8, 6, device=device)
        grad_e1[:2] *= 10.0
        grad_e1[2:] *= 0.1
        grad_eb1 = torch.randn(4, 8, device=device)
        grad_eb1[:2] *= 10.0
        grad_eb1[2:] *= 0.1

        def _assign_grads(
            m: nn.Module, gw: torch.Tensor, gb: torch.Tensor, ge: torch.Tensor, geb: torch.Tensor
        ) -> None:
            m.dense.weight.grad = distribute_tensor(gw, m.dense.weight.device_mesh, m.dense.weight.placements)
            m.dense.bias.grad = distribute_tensor(gb, m.dense.bias.device_mesh, m.dense.bias.placements)
            local_e = ge[ep_rank * 2 : (ep_rank + 1) * 2].contiguous()
            m.experts.gate_up_proj.grad = distribute_tensor(
                local_e, m.experts.gate_up_proj.device_mesh, m.experts.gate_up_proj.placements
            )
            local_eb = geb[ep_rank * 2 : (ep_rank + 1) * 2].contiguous()
            m.experts.bias.grad = distribute_tensor(local_eb, m.experts.bias.device_mesh, m.experts.bias.placements)

        # Step 1: check parity with single-rank HF Adafactor + verify state placements on ep_fsdp=2.
        ref_dense_w.grad, ref_dense_b.grad = grad_w1.clone(), grad_b1.clone()
        ref_experts.grad, ref_experts_bias.grad = grad_e1.clone(), grad_eb1.clone()
        ref_opt.step()

        _assign_grads(model, grad_w1, grad_b1, grad_e1, grad_eb1)
        opt.step()

        ep_sub_opt = opt.optimizers_dict["ep"]
        e3d_state = ep_sub_opt.state[model.experts.gate_up_proj]
        assert e3d_state["exp_avg_sq_row"].placements == (Shard(1),)
        assert e3d_state["exp_avg_sq_col"].placements == (Replicate(),)
        assert isinstance(e3d_state["RMS"], float)
        e2d_state = ep_sub_opt.state[model.experts.bias]
        assert "exp_avg_sq" in e2d_state, f"keys={list(e2d_state)}"
        assert e2d_state["exp_avg_sq"].placements == model.experts.bias.placements
        torch.testing.assert_close(model.dense.weight.full_tensor(), ref_dense_w, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(model.dense.bias.full_tensor(), ref_dense_b, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            model.experts.gate_up_proj.full_tensor(),
            ref_experts[ep_rank * 2 : (ep_rank + 1) * 2],
            rtol=1e-5,
            atol=1e-5,
        )
        # 2D EP bias uses unfactored exp_avg_sq (so step 1 only validates finite update + DCP survival).
        assert torch.isfinite(model.experts.bias.full_tensor()).all()

        # Save + load through production DistributedCheckpointer (with _ExtraParallelSavePlanner).
        DistributedCheckpointer.save(ckpt_dir, {"model": model, "optimizer": opt})
        dist.barrier()

        resumed_model, resumed_opt = _make_sharded_model_and_opt()
        DistributedCheckpointer.load(ckpt_dir, {"model": resumed_model, "optimizer": resumed_opt})
        dist.barrier()

        # Step 2: resumed run matches both live run and single-rank HF reference.
        grad_w2 = grad_w1.flip(0).contiguous()
        grad_b2 = grad_b1.flip(0).contiguous()
        grad_e2 = grad_e1.flip(1).contiguous()
        grad_eb2 = grad_eb1.flip(1).contiguous()
        ref_dense_w.grad, ref_dense_b.grad = grad_w2.clone(), grad_b2.clone()
        ref_experts.grad, ref_experts_bias.grad = grad_e2.clone(), grad_eb2.clone()
        ref_opt.step()

        for m, o in ((model, opt), (resumed_model, resumed_opt)):
            _assign_grads(m, grad_w2, grad_b2, grad_e2, grad_eb2)
            o.step()

        torch.testing.assert_close(
            resumed_model.dense.weight.full_tensor(), model.dense.weight.full_tensor(), rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            resumed_model.dense.bias.full_tensor(), model.dense.bias.full_tensor(), rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            resumed_model.experts.gate_up_proj.full_tensor(),
            model.experts.gate_up_proj.full_tensor(),
            rtol=1e-6,
            atol=1e-6,
        )
        torch.testing.assert_close(
            resumed_model.experts.gate_up_proj.full_tensor(),
            ref_experts[ep_rank * 2 : (ep_rank + 1) * 2],
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            resumed_model.experts.bias.full_tensor(),
            model.experts.bias.full_tensor(),
            rtol=1e-6,
            atol=1e-6,
        )
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_2)
@pytest.mark.skipif(runner_device_count() < 2, reason="needs 2 devices")
def test_fsdp2_adafactor_2gpu(tmp_path):
    from ..tools.launch_utils import torchrun

    torchrun(_distributed_fsdp2_worker, _CI_ACCELERATOR_2.nproc, str(tmp_path))


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_4)
@pytest.mark.skipif(runner_device_count() < 4, reason="needs 4 devices")
def test_fsdp2_ep_adafactor_4gpu(tmp_path):
    from ..tools.launch_utils import torchrun

    torchrun(_distributed_ep_fsdp2_worker, _CI_ACCELERATOR_4.nproc, str(tmp_path))
