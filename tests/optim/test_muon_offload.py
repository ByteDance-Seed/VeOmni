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

"""Single-process CPU parity tests for the offloaded ``DistributedMuon``.

Muon's only state is ``momentum_buffer``, so offloading it must not change a
single arithmetic operation: the update, the parameter classification, the
head-split groups and the model-wide split against AdamW all stay in
``DistributedMuon``. These tests pin that by stepping the resident and the
offloaded optimizer with identical parameters and gradients and comparing
parameters, momentum buffers and checkpoint round-trips.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.optim.muon import DistributedMuon


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


_MUON_KWARGS = dict(
    lr=2e-2,
    momentum=0.95,
    nesterov=True,
    weight_decay=0.0,
    ns_steps=5,
    ns_implementation="gram",
    adjust_lr_fn="match_rms_adamw",
)


def _offloaded(params, **kwargs):
    """``DistributedMuon`` whose momentum is streamed from host memory."""
    return DistributedMuon(params, state_offload=True, **kwargs)


@pytest.fixture(scope="module")
def cpu_mesh(tmp_path_factory):
    owns_pg = not dist.is_initialized()
    if owns_pg:
        store = dist.FileStore(str(tmp_path_factory.mktemp("muon_offload") / "store"), 1)
        dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    mesh = init_device_mesh("cpu", (1,))
    yield mesh
    if owns_pg and dist.is_initialized():
        dist.destroy_process_group()


def _dtensor(local: torch.Tensor, mesh) -> DTensor:
    return DTensor.from_local(local, mesh, [Shard(0)], run_check=False)


def _pair(shape, mesh=None, dtype=torch.float32):
    """Return (stock param, offloaded param) with identical values."""
    torch.manual_seed(7)
    init = torch.randn(shape, dtype=dtype)
    if mesh is None:
        return nn.Parameter(init.clone()), nn.Parameter(init.clone())
    return nn.Parameter(_dtensor(init.clone(), mesh)), nn.Parameter(_dtensor(init.clone(), mesh))


def _local(t):
    """Local shard of a DTensor (also when it is wrapped in an ``nn.Parameter``)."""
    return t.to_local() if hasattr(t, "to_local") else t


def _assert_close(a, b, atol=1e-6, rtol=1e-6):
    torch.testing.assert_close(_local(a), _local(b), atol=atol, rtol=rtol)


def _step_pair(stock, offloaded, stock_p, off_p, shape, mesh, steps=3):
    for _ in range(steps):
        grad = torch.randn(shape)
        if mesh is not None:
            stock_p.grad = _dtensor(grad.clone(), mesh)
            off_p.grad = _dtensor(grad.clone(), mesh)
        else:
            stock_p.grad = grad.clone()
            off_p.grad = grad.clone()
        stock.step()
        offloaded.step()
        _assert_close(stock_p, off_p)


def _assert_momentum_matches(stock, swap, stock_p, swap_p):
    torch.testing.assert_close(
        swap._host_states[swap_p]["momentum_buffer"],
        _local(stock.state[stock_p]["momentum_buffer"]).cpu(),
    )


class TestParity:
    def test_2d_local_param_matches_distributed_muon(self):
        shape = (6, 4)
        stock_p, swap_p = _pair(shape)
        stock = DistributedMuon([stock_p], **_MUON_KWARGS)
        swap = _offloaded([swap_p], **_MUON_KWARGS)

        _step_pair(stock, swap, stock_p, swap_p, shape, None)
        _assert_momentum_matches(stock, swap, stock_p, swap_p)
        # The offloaded state is back on the host and its device shell is empty.
        assert swap._device_states[swap_p]["momentum_buffer"].untyped_storage().nbytes() == 0

    def test_3d_expert_stack_matches_distributed_muon(self):
        shape = (3, 5, 4)
        stock_p, swap_p = _pair(shape)
        stock = DistributedMuon([stock_p], **_MUON_KWARGS)
        swap = _offloaded([swap_p], **_MUON_KWARGS)

        _step_pair(stock, swap, stock_p, swap_p, shape, None)
        _assert_momentum_matches(stock, swap, stock_p, swap_p)

    def test_sharded_2d_param_matches_distributed_muon(self, cpu_mesh):
        shape = (6, 4)
        stock_p, swap_p = _pair(shape, cpu_mesh)
        stock = DistributedMuon([stock_p], **_MUON_KWARGS)
        swap = _offloaded([swap_p], **_MUON_KWARGS)

        _step_pair(stock, swap, stock_p, swap_p, shape, cpu_mesh)
        _assert_momentum_matches(stock, swap, stock_p, swap_p)

    def test_no_nesterov_and_weight_decay_match(self, cpu_mesh):
        shape = (7, 5)
        kwargs = {**_MUON_KWARGS, "nesterov": False, "weight_decay": 0.1}
        stock_p, swap_p = _pair(shape, cpu_mesh)
        stock = DistributedMuon([stock_p], **kwargs)
        swap = _offloaded([swap_p], **kwargs)

        _step_pair(stock, swap, stock_p, swap_p, shape, cpu_mesh)
        _assert_momentum_matches(stock, swap, stock_p, swap_p)

    def test_head_split_group_matches(self, cpu_mesh):
        shape = (8, 4)
        kwargs = {**_MUON_KWARGS, "head_blocks": 2}
        stock_p, swap_p = _pair(shape, cpu_mesh)
        stock = DistributedMuon([{"params": [stock_p], "head_blocks": 2}], **kwargs)
        swap = _offloaded([{"params": [swap_p], "head_blocks": 2}], **kwargs)

        _step_pair(stock, swap, stock_p, swap_p, shape, cpu_mesh)
        _assert_momentum_matches(stock, swap, stock_p, swap_p)

    def test_state_is_created_when_a_frozen_parameter_becomes_trainable(self):
        # Stock optimizers create state on the first gradient, so a parameter that
        # is frozen at construction must allocate its host buffers on that first
        # step instead of dying on the ``_host_states`` lookup in ``_swap_in_batch``.
        shape = (5, 3)
        stock_p, swap_p = _pair(shape)
        swap_p.requires_grad_(False)

        stock = DistributedMuon([stock_p], **_MUON_KWARGS)
        swap = _offloaded([swap_p], **_MUON_KWARGS)
        assert swap_p not in swap._host_states

        swap_p.requires_grad_(True)
        _step_pair(stock, swap, stock_p, swap_p, shape, None, steps=2)

        _assert_momentum_matches(stock, swap, stock_p, swap_p)

    def test_batch_budget_is_the_free_memory_fraction(self, cpu_mesh, monkeypatch):
        # There is no extra reserve: the budget is exactly free memory times the
        # fraction, and the constructor default matches OptimizerConfig's 0.8.
        swap_p = nn.Parameter(_dtensor(torch.randn(5, 3), cpu_mesh))
        swap = _offloaded([swap_p], **_MUON_KWARGS)
        assert swap.device_memory_fraction == 0.8

        # Non-CPU sentinel: exercise the budgeted path without naming a real
        # backend, which the device-api guard rejects in tests.
        monkeypatch.setattr(swap, "_device_type", "mock")
        monkeypatch.setattr(swap, "_device_free_bytes", lambda: 1_000_000)
        assert swap._batch_budget_bytes(swap.param_groups[0]["params"]) == 800_000

    @pytest.mark.parametrize("nesterov", [True, False])
    def test_nesterov_releases_momentum_before_cross_batch_bucket_flush(self, cpu_mesh, monkeypatch, nesterov):
        """With ``nesterov=True``, ``update`` does not alias ``momentum_buffer``,
        so a pending all-to-all bucket releases ``buf`` at the batch boundary
        instead of holding 2x device state until the bucket flushes. With
        ``nesterov=False``, ``update`` aliases ``buf``, so ``buf`` must remain
        live across the batch boundary until the bucket flushes."""
        import veomni.optim.muon as muon_mod

        shape = (6, 4)
        p0 = nn.Parameter(_dtensor(torch.randn(shape), cpu_mesh))
        p1 = nn.Parameter(_dtensor(torch.randn(shape), cpu_mesh))
        opt = _offloaded([p0, p1], **{**_MUON_KWARGS, "nesterov": nesterov})

        # Force 1 param per batch so p0 and p1 land in separate batches.
        opt._batch_budget_bytes = lambda *_args: opt._param_bytes[p0]

        class _FakeSubmesh:
            def size(self, dim: int = 0) -> int:
                return 2

        fake_mesh = _FakeSubmesh()
        monkeypatch.setattr(muon_mod, "_fsdp_all2all_submesh", lambda _u: fake_mesh)

        # Observe p0's momentum storage right when batch 2 swaps p1 in (after
        # batch 1's _release_pending_storages has run, before p1 flushes).
        p0_nbytes_at_batch2: list[int] = []
        real_swap_in = opt._swap_in_batch

        def _spy_swap_in(params, index):
            if index == 1:
                p0_nbytes_at_batch2.append(opt._device_states[p0]["momentum_buffer"].untyped_storage().nbytes())
            return real_swap_in(params, index)

        monkeypatch.setattr(opt, "_swap_in_batch", _spy_swap_in)
        monkeypatch.setattr(
            opt,
            "_ortho_fsdp_group_all2all",
            lambda updates, _mesh, _ns: [u.to_local().clone() for u in updates],
        )

        p0.grad = _dtensor(torch.randn(shape), cpu_mesh)
        p1.grad = _dtensor(torch.randn(shape), cpu_mesh)
        opt.step()

        assert len(p0_nbytes_at_batch2) == 1
        if nesterov:
            assert p0_nbytes_at_batch2[0] == 0
        else:
            assert p0_nbytes_at_batch2[0] == opt._param_bytes[p0]
        # After step() finishes, every device storage is released.
        for p in (p0, p1):
            assert opt._device_states[p]["momentum_buffer"].untyped_storage().nbytes() == 0

    def test_sparse_grad_rejects_before_swapping_in(self):
        p = nn.Parameter(torch.randn(4, 4))
        opt = _offloaded([p], **_MUON_KWARGS)
        p.grad = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4))
        with pytest.raises(RuntimeError, match="sparse gradients"):
            opt.step()
        assert opt._device_states[p]["momentum_buffer"].untyped_storage().nbytes() == 0
        assert not opt._swap_in_events


class TestCheckpoint:
    def test_stock_state_loads_into_offloaded_and_continues_identically(self):
        shape = (5, 3)
        stock_p, swap_p = _pair(shape)
        stock = DistributedMuon([stock_p], **_MUON_KWARGS)
        swap = _offloaded([swap_p], **_MUON_KWARGS)

        _step_pair(stock, swap, stock_p, swap_p, shape, None, steps=2)

        fresh_p = nn.Parameter(swap_p.detach().clone())
        fresh = _offloaded([fresh_p], **_MUON_KWARGS)
        # ``state_dict`` hands out the live host buffers; a deep copy keeps the
        # two optimizers independent, as a real checkpoint round-trip would be.
        fresh.load_state_dict(copy.deepcopy(stock.state_dict()))
        torch.testing.assert_close(
            fresh._host_states[fresh_p]["momentum_buffer"],
            _local(stock.state[stock_p]["momentum_buffer"]).cpu(),
        )

        grad = torch.randn(shape)
        stock_p.grad = grad.clone()
        fresh_p.grad = grad.clone()
        stock.step()
        fresh.step()
        _assert_close(stock_p, fresh_p)

    def test_offloaded_state_loads_into_stock_and_continues_identically(self):
        shape = (5, 3)
        stock_p, swap_p = _pair(shape)
        stock = DistributedMuon([stock_p], **_MUON_KWARGS)
        swap = _offloaded([swap_p], **_MUON_KWARGS)
        _step_pair(stock, swap, stock_p, swap_p, shape, None, steps=2)

        fresh_p = nn.Parameter(stock_p.detach().clone())
        fresh = DistributedMuon([fresh_p], **_MUON_KWARGS)
        fresh.load_state_dict(copy.deepcopy(swap.state_dict()))
        torch.testing.assert_close(
            _local(fresh.state[fresh_p]["momentum_buffer"]).cpu(),
            swap._host_states[swap_p]["momentum_buffer"],
        )

        grad = torch.randn(shape)
        swap_p.grad = grad.clone()
        fresh_p.grad = grad.clone()
        swap.step()
        fresh.step()
        _assert_close(swap_p, fresh_p)

    def test_state_dict_reads_from_host(self, cpu_mesh):
        shape = (6, 4)
        _, swap_p = _pair(shape, cpu_mesh)
        swap = _offloaded([swap_p], **_MUON_KWARGS)
        swap_p.grad = _dtensor(torch.randn(shape), cpu_mesh)
        swap.step()

        state = swap.state_dict()
        holder = state["state"][0]["momentum_buffer"]
        assert isinstance(holder, DTensor)
        assert holder.to_local().device.type == "cpu"
        assert holder.to_local().data_ptr() == swap._host_states[swap_p]["momentum_buffer"].data_ptr()
        # Compute still reads the pristine shell, not the rebound state entry.
        assert swap._device_shells[swap_p]["momentum_buffer"] is not holder

    def test_dcp_roundtrip_restores_host_state(self, cpu_mesh, tmp_path):
        """The production checkpoint path: DCP reads the host buffers and a fresh
        optimizer restores them bitwise, without materializing them on device."""
        import torch.distributed.checkpoint as dcp

        from veomni.checkpoint.dcp_checkpointer import OptimizerState

        class _Tiny(nn.Module):
            def __init__(self, seed: int):
                super().__init__()
                torch.manual_seed(seed)
                self.weight = nn.Parameter(
                    DTensor.from_local(torch.randn(6, 4), cpu_mesh, [Shard(0)], run_check=False)
                )

        parallel_state = SimpleNamespace(dp_mode="fsdp2")

        src_model = _Tiny(seed=31)
        src_opt = _offloaded(list(src_model.parameters()), **_MUON_KWARGS)
        for _ in range(3):
            src_model.weight.grad = _dtensor(torch.randn(6, 4), cpu_mesh)
            src_opt.step()

        dcp.save(
            {"optimizer": OptimizerState(src_model, src_opt, parallel_state=parallel_state)},
            checkpoint_id=tmp_path,
        )

        dst_model = _Tiny(seed=99)
        dst_opt = _offloaded(list(dst_model.parameters()), **_MUON_KWARGS)
        dcp.load(
            {"optimizer": OptimizerState(dst_model, dst_opt, parallel_state=parallel_state, load=True)},
            checkpoint_id=tmp_path,
        )

        param = src_model.weight
        torch.testing.assert_close(
            dst_opt._host_states[dst_model.weight]["momentum_buffer"],
            src_opt._host_states[param]["momentum_buffer"],
        )
        # Nothing was left on the accelerator-equivalent device buffer.
        assert dst_opt._device_states[dst_model.weight]["momentum_buffer"].untyped_storage().nbytes() == 0


class TestBuildWiring:
    def test_build_optimizer_routes_muon_state_offload_to_batched_leaves(self):
        from veomni.arguments.arguments_types import OptimizerConfig
        from veomni.optim.optimizer import MultiOptimizer, build_optimizer

        class _Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(8, 4)  # forced to AdamW (embedding)
                self.proj = nn.Linear(4, 4)  # 2D hidden weight -> Muon

        cfg = OptimizerConfig(type="muon", state_offload="cpu")
        opt = build_optimizer(model=_Toy(), lr=1e-4, weight_decay=0.01, optimizer_type="muon", optimizer_config=cfg)

        assert isinstance(opt, MultiOptimizer)
        muon_leaf = opt.optimizers_dict["muon"]
        assert isinstance(muon_leaf, DistributedMuon)
        assert muon_leaf.state_offload is True
        # The AdamW sibling offloads its two moments through the same pipeline.
        from veomni.optim.swap_adamw import SwapAdamW

        assert isinstance(opt.optimizers_dict["adamw"], SwapAdamW)

    def test_build_optimizer_keeps_resident_muon_without_state_offload(self):
        from veomni.optim.optimizer import MultiOptimizer, build_optimizer

        class _Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(8, 4)
                self.proj = nn.Linear(4, 4)

        opt = build_optimizer(model=_Toy(), lr=1e-4, optimizer_type="muon")
        assert isinstance(opt, MultiOptimizer)
        muon_leaf = opt.optimizers_dict["muon"]
        assert isinstance(muon_leaf, DistributedMuon)
        assert muon_leaf.state_offload is False
