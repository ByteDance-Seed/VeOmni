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

"""Unit and device-stream tests for offloaded ``DistributedMuon``.

Covers both CPU-only paths (scheduled with ``LaunchSpec(device="cpu")``) and
single-accelerator paths (CUDA / Ascend NPU, skipped when no accelerator is
present):

* ``TestParity`` (CPU): resident vs offloaded update/momentum parity across 2D,
  3D, sharded DTensor, ``nesterov=False``, head-split, frozen-to-trainable,
  batch-budget sizing, cross-batch all-to-all bucket release timing + 2-step
  value-level momentum parity, and early sparse-gradient rejection.
* ``TestCheckpoint`` (CPU): stock <-> offloaded ``state_dict`` /
  ``load_state_dict``, host-backed DTensor export, single-optimizer DCP
  round-trip, and ``MultiOptimizer`` cross-flavor sharded DCP round-trips.
* ``TestBuildWiring`` (CPU): ``build_optimizer`` -> ``_build_muon_with_adamw``
  routing and full ``MultiOptimizer`` step parity.
* ``TestAcceleratorOffload`` (1 accelerator): real async H2D/D2H copy streams,
  pinned host buffers, live free-memory budgeting, forced multi-batch streaming
  for both ``nesterov`` modes, and 1-rank device-mesh ``MultiOptimizer`` DCP
  round-trip exercising ``rewrap_dtensor_local``'s mismatched-device branch.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.optim.muon import DistributedMuon
from veomni.utils.device import STREAM_DEVICE_TYPES, get_device_type


_CPU_PLAN = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_ACCELERATOR_REQUIRED = pytest.mark.skipif(get_device_type() == "cpu", reason="accelerator backend required")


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
    try:
        yield mesh
    finally:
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


def _assert_momentum_matches(stock, swap, stock_p, swap_p, *, atol=None, rtol=None):
    torch.testing.assert_close(
        swap._host_states[swap_p]["momentum_buffer"],
        _local(stock.state[stock_p]["momentum_buffer"]).cpu(),
        atol=atol,
        rtol=rtol,
    )


class _MuonModel(nn.Module):
    """A 2-D projection (Muon) beside a 1-D bias (AdamW), as the split expects."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Parameter(torch.randn(16, 32))
        self.bias = nn.Parameter(torch.randn(32))


class _ShardedMuonModel(nn.Module):
    """A sharded 2-D projection (Muon) beside a sharded 1-D bias (AdamW)."""

    def __init__(self, mesh) -> None:
        super().__init__()
        self.proj = nn.Parameter(distribute_tensor(torch.randn(8, 16), mesh, [Shard(0)]))
        self.bias = nn.Parameter(distribute_tensor(torch.randn(16), mesh, [Shard(0)]))


def _build_multi_optimizer(offload: bool, model: nn.Module | None = None):
    from veomni.arguments.arguments_types import OptimizerConfig
    from veomni.optim.optimizer import build_optimizer

    model = _MuonModel() if model is None else model
    config = OptimizerConfig(
        type="muon",
        lr=1e-4,
        muon_lr=1e-4,
        muon_ns_implementation="gram",
        state_offload="cpu" if offload else "none",
    )
    optimizer = build_optimizer(model, lr=1e-4, optimizer_type="muon", optimizer_config=config)
    return model, optimizer


@_CPU_PLAN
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
        live across the batch boundary until the bucket flushes, and the host
        momentum written back by the deferred release must stay bit-for-bit
        identical to a resident ``DistributedMuon`` across multiple steps."""
        import veomni.optim.muon as muon_mod

        shape = (6, 4)
        torch.manual_seed(11)
        init0 = torch.randn(shape)
        init1 = torch.randn(shape)
        ref_p0 = nn.Parameter(_dtensor(init0.clone(), cpu_mesh))
        ref_p1 = nn.Parameter(_dtensor(init1.clone(), cpu_mesh))
        p0 = nn.Parameter(_dtensor(init0.clone(), cpu_mesh))
        p1 = nn.Parameter(_dtensor(init1.clone(), cpu_mesh))

        kwargs = {**_MUON_KWARGS, "nesterov": nesterov}
        ref_opt = DistributedMuon([ref_p0, ref_p1], **kwargs)
        opt = _offloaded([p0, p1], **kwargs)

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

        # Run real orthogonalization inside the bucket collective so any in-place
        # mutation of an aliased ``nesterov=False`` update would corrupt the
        # host momentum written back by deferred ``_release_momentum``.
        def _real_ortho_bucket(target_opt):
            def _ortho(updates, _mesh, ns_kwargs):
                return [target_opt._compute_ortho(u, muon_mod._KIND_FSDP_GATHER_2D, **ns_kwargs) for u in updates]

            return _ortho

        monkeypatch.setattr(opt, "_swap_in_batch", _spy_swap_in)
        monkeypatch.setattr(opt, "_ortho_fsdp_group_all2all", _real_ortho_bucket(opt))
        monkeypatch.setattr(ref_opt, "_ortho_fsdp_group_all2all", _real_ortho_bucket(ref_opt))

        for step_idx in range(2):
            torch.manual_seed(100 + step_idx)
            g0 = torch.randn(shape)
            g1 = torch.randn(shape)
            ref_p0.grad = _dtensor(g0.clone(), cpu_mesh)
            ref_p1.grad = _dtensor(g1.clone(), cpu_mesh)
            p0.grad = _dtensor(g0.clone(), cpu_mesh)
            p1.grad = _dtensor(g1.clone(), cpu_mesh)

            ref_opt.step()
            opt.step()

            assert len(p0_nbytes_at_batch2) == step_idx + 1
            if nesterov:
                assert p0_nbytes_at_batch2[-1] == 0
            else:
                assert p0_nbytes_at_batch2[-1] == opt._param_bytes[p0]

            for ref_p, off_p in ((ref_p0, p0), (ref_p1, p1)):
                assert opt._device_states[off_p]["momentum_buffer"].untyped_storage().nbytes() == 0
                _assert_momentum_matches(ref_opt, opt, ref_p, off_p, atol=0.0, rtol=0.0)
                _assert_close(ref_p, off_p, atol=0.0, rtol=0.0)

    def test_sparse_grad_rejects_before_swapping_in(self):
        p = nn.Parameter(torch.randn(4, 4))
        opt = _offloaded([p], **_MUON_KWARGS)
        p.grad = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4))
        with pytest.raises(RuntimeError, match="sparse gradients"):
            opt.step()
        assert opt._device_states[p]["momentum_buffer"].untyped_storage().nbytes() == 0
        assert not opt._swap_in_events


@_CPU_PLAN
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

    @pytest.mark.parametrize(
        "save_offload,load_offload",
        [
            (True, True),
            (True, False),
            (False, True),
        ],
    )
    def test_sharded_dcp_roundtrip_via_multi_optimizer(self, cpu_mesh, tmp_path, save_offload, load_offload):
        """Sharded ``state_offload='cpu'`` survives real ``MultiOptimizer`` + DCP
        save/load, including cross-flavor offload <-> resident resume."""
        from veomni.checkpoint.dcp_checkpointer import OptimizerState

        torch.manual_seed(17)
        src_model, src_opt = _build_multi_optimizer(offload=save_offload, model=_ShardedMuonModel(cpu_mesh))

        for step_idx in range(2):
            torch.manual_seed(200 + step_idx)
            src_model.proj.grad = distribute_tensor(torch.randn(8, 16), cpu_mesh, [Shard(0)])
            src_model.bias.grad = distribute_tensor(torch.randn(16), cpu_mesh, [Shard(0)])
            src_opt.step()
            src_opt.zero_grad()

        src_muon = src_opt.optimizers_dict["muon"]
        expected_mom = src_muon.state[src_model.proj]["momentum_buffer"].to_local().clone()
        assert expected_mom.abs().sum().item() > 0.0
        if save_offload:
            assert src_model.proj in src_muon._host_states
            assert src_muon._host_states[src_model.proj]["momentum_buffer"].device.type == "cpu"
            assert not hasattr(src_muon._host_states[src_model.proj]["momentum_buffer"], "placements")
            exported_buf = src_muon.state[src_model.proj]["momentum_buffer"]
            assert isinstance(exported_buf, DTensor)
            assert exported_buf.placements == src_model.proj.placements
            assert exported_buf.to_local().device.type == "cpu"

        ckpt_dir = tmp_path / f"ckpt_{save_offload}_{load_offload}"
        dcp.save({"optimizer": OptimizerState(src_model, src_opt)}, checkpoint_id=str(ckpt_dir))

        dst_model, dst_opt = _build_multi_optimizer(offload=load_offload, model=_ShardedMuonModel(cpu_mesh))
        with torch.no_grad():
            dst_model.proj.to_local().copy_(src_model.proj.to_local())
            dst_model.bias.to_local().copy_(src_model.bias.to_local())

        dcp.load({"optimizer": OptimizerState(dst_model, dst_opt, load=True)}, checkpoint_id=str(ckpt_dir))

        dst_muon = dst_opt.optimizers_dict["muon"]
        restored_mom = (
            dst_muon._host_states[dst_model.proj]["momentum_buffer"]
            if load_offload
            else dst_muon.state[dst_model.proj]["momentum_buffer"].to_local()
        )
        torch.testing.assert_close(restored_mom, expected_mom, atol=0.0, rtol=0.0)

        # Next step after resume must match across both Muon and AdamW halves.
        torch.manual_seed(300)
        grad_p = torch.randn(8, 16)
        grad_b = torch.randn(16)
        src_model.proj.grad = distribute_tensor(grad_p.clone(), cpu_mesh, [Shard(0)])
        src_model.bias.grad = distribute_tensor(grad_b.clone(), cpu_mesh, [Shard(0)])
        dst_model.proj.grad = distribute_tensor(grad_p.clone(), cpu_mesh, [Shard(0)])
        dst_model.bias.grad = distribute_tensor(grad_b.clone(), cpu_mesh, [Shard(0)])
        src_opt.step()
        dst_opt.step()

        torch.testing.assert_close(dst_model.proj.to_local(), src_model.proj.to_local(), atol=0.0, rtol=0.0)
        bias_tol = 0.0 if save_offload == load_offload else 1e-6
        torch.testing.assert_close(dst_model.bias.to_local(), src_model.bias.to_local(), atol=bias_tol, rtol=bias_tol)


@_CPU_PLAN
class TestBuildWiring:
    def test_build_optimizer_routes_muon_state_offload_to_batched_leaves(self):
        from veomni.optim.optimizer import MultiOptimizer
        from veomni.optim.swap_adamw import SwapAdamW

        model, opt = _build_multi_optimizer(offload=True)
        assert isinstance(opt, MultiOptimizer)
        muon_leaf = opt.optimizers_dict["muon"]
        assert isinstance(muon_leaf, DistributedMuon)
        assert muon_leaf.state_offload is True
        assert isinstance(opt.optimizers_dict["adamw"], SwapAdamW)

        model.proj.grad = torch.randn_like(model.proj)
        model.bias.grad = torch.randn_like(model.bias)
        opt.step()

        assert model.proj in muon_leaf._host_states
        host_buf = muon_leaf._host_states[model.proj]["momentum_buffer"]
        assert host_buf.device.type == "cpu"
        bound = muon_leaf.state[model.proj]["momentum_buffer"]
        assert bound.device.type == "cpu"
        assert bound.data_ptr() == host_buf.data_ptr()

    def test_build_optimizer_keeps_resident_muon_without_state_offload(self):
        from veomni.optim.optimizer import MultiOptimizer
        from veomni.optim.swap_adamw import SwapAdamW

        model, opt = _build_multi_optimizer(offload=False)
        assert isinstance(opt, MultiOptimizer)
        muon_leaf = opt.optimizers_dict["muon"]
        assert isinstance(muon_leaf, DistributedMuon)
        assert muon_leaf.state_offload is False
        assert not isinstance(opt.optimizers_dict["adamw"], SwapAdamW)

        model.proj.grad = torch.randn_like(model.proj)
        model.bias.grad = torch.randn_like(model.bias)
        opt.step()

        assert not getattr(muon_leaf, "_host_states", {})
        assert "momentum_buffer" in muon_leaf.state[model.proj]

    def test_offloaded_multi_optimizer_step_matches_resident(self):
        """Through the full builder path, offload stays numerically identical."""
        torch.manual_seed(0)
        off_model, off_opt = _build_multi_optimizer(offload=True)
        res_model, res_opt = _build_multi_optimizer(offload=False)

        with torch.no_grad():
            res_model.proj.copy_(off_model.proj)
            res_model.bias.copy_(off_model.bias)

        torch.manual_seed(3)
        for _ in range(2):
            grad_p = torch.randn_like(off_model.proj)
            grad_b = torch.randn_like(off_model.bias)
            for model in (off_model, res_model):
                model.proj.grad = grad_p.clone()
                model.bias.grad = grad_b.clone()
            off_opt.step()
            res_opt.step()
            torch.testing.assert_close(off_model.proj, res_model.proj, atol=0.0, rtol=0.0)
            # SwapAdamW uses single-tensor elementwise ops on CPU while stock AdamW
            # uses foreach kernels, which can differ by 1 ULP in float32.
            torch.testing.assert_close(off_model.bias, res_model.bias, atol=1e-6, rtol=1e-6)


@_ACCELERATOR_REQUIRED
class TestAcceleratorOffload:
    @pytest.mark.parametrize("nesterov", [True, False])
    def test_matches_resident_muon_on_accelerator(self, nesterov):
        torch.manual_seed(31)
        device_type = get_device_type()
        shapes = [(16, 12), (3, 10, 8)]

        ref_params = []
        off_params = []
        for shape in shapes:
            init = torch.randn(shape, device=device_type)
            ref_params.append(nn.Parameter(init.clone()))
            off_params.append(nn.Parameter(init.clone()))

        kwargs = {**_MUON_KWARGS, "weight_decay": 0.05, "nesterov": nesterov}
        ref_opt = DistributedMuon(ref_params, **kwargs)
        off_opt = _offloaded(off_params, **kwargs)

        assert off_opt._use_streams == (device_type in STREAM_DEVICE_TYPES)
        assert off_opt._batch_budget_bytes(off_params) > 0

        for _ in range(5):
            for ref_p, off_p, shape in zip(ref_params, off_params, shapes):
                grad = torch.randn(shape, device=device_type)
                ref_p.grad = grad.clone()
                off_p.grad = grad.clone()
            ref_opt.step()
            off_opt.step()

            for ref_p, off_p in zip(ref_params, off_params):
                torch.testing.assert_close(off_p.detach(), ref_p.detach(), atol=1e-5, rtol=1e-5)

        assert not off_opt._swap_in_events
        for ref_p, off_p in zip(ref_params, off_params):
            assert off_opt._device_states[off_p]["momentum_buffer"].untyped_storage().nbytes() == 0
            torch.testing.assert_close(
                off_opt._host_states[off_p]["momentum_buffer"],
                ref_opt.state[ref_p]["momentum_buffer"].cpu(),
                atol=1e-5,
                rtol=1e-5,
            )

    @pytest.mark.parametrize("nesterov", [True, False])
    def test_multi_batch_streaming_on_accelerator(self, nesterov, monkeypatch):
        """Force one parameter per batch on real copy streams and verify parity."""
        torch.manual_seed(37)
        device_type = get_device_type()
        shape = (16, 12)
        num_params = 4

        ref_params = []
        off_params = []
        for _ in range(num_params):
            init = torch.randn(shape, device=device_type)
            ref_params.append(nn.Parameter(init.clone()))
            off_params.append(nn.Parameter(init.clone()))

        kwargs = {**_MUON_KWARGS, "weight_decay": 0.05, "nesterov": nesterov}
        ref_opt = DistributedMuon(ref_params, **kwargs)
        off_opt = _offloaded(off_params, **kwargs)

        one_param_bytes = off_opt._param_bytes[off_params[0]]
        monkeypatch.setattr(off_opt, "_batch_budget_bytes", lambda *_args: one_param_bytes)

        batch_sizes: list[int] = []
        real_swap_batches = off_opt._swap_batches

        def _spy_batches(params):
            for batch in real_swap_batches(params):
                batch_sizes.append(len(batch))
                yield batch

        monkeypatch.setattr(off_opt, "_swap_batches", _spy_batches)

        for _ in range(3):
            batch_sizes.clear()
            for ref_p, off_p in zip(ref_params, off_params):
                grad = torch.randn(shape, device=device_type)
                ref_p.grad = grad.clone()
                off_p.grad = grad.clone()
            ref_opt.step()
            off_opt.step()

            assert batch_sizes == [1] * num_params
            for ref_p, off_p in zip(ref_params, off_params):
                torch.testing.assert_close(off_p.detach(), ref_p.detach(), atol=1e-5, rtol=1e-5)

        assert not off_opt._swap_in_events
        for ref_p, off_p in zip(ref_params, off_params):
            assert off_opt._device_states[off_p]["momentum_buffer"].untyped_storage().nbytes() == 0
            torch.testing.assert_close(
                off_opt._host_states[off_p]["momentum_buffer"],
                ref_opt.state[ref_p]["momentum_buffer"].cpu(),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_dcp_roundtrip_on_accelerator_device_mesh(self, tmp_path):
        """Exercises mismatched-device DTensor rewrap, pinned host memory, and
        MultiOptimizer DCP round-trip on a real accelerator."""
        from veomni.checkpoint.dcp_checkpointer import OptimizerState

        device_type = get_device_type()
        owns_pg = not dist.is_initialized()
        if owns_pg:
            store = dist.FileStore(str(tmp_path / "store"), 1)
            dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
        try:
            mesh = init_device_mesh(device_type, (1,))

            class _DeviceSharded(nn.Module):
                def __init__(self, seed: int) -> None:
                    super().__init__()
                    torch.manual_seed(seed)
                    self.proj = nn.Parameter(
                        DTensor.from_local(torch.randn(8, 16, device=device_type), mesh, [Shard(0)], run_check=False)
                    )
                    self.bias = nn.Parameter(
                        DTensor.from_local(torch.randn(16, device=device_type), mesh, [Shard(0)], run_check=False)
                    )

            src_model, src_opt = _build_multi_optimizer(offload=True, model=_DeviceSharded(seed=41))
            res_model, res_opt = _build_multi_optimizer(offload=False, model=_DeviceSharded(seed=41))
            for step_idx in range(2):
                torch.manual_seed(400 + step_idx)
                gp = torch.randn(8, 16, device=device_type)
                gb = torch.randn(16, device=device_type)
                for m in (src_model, res_model):
                    m.proj.grad = DTensor.from_local(gp.clone(), mesh, [Shard(0)], run_check=False)
                    m.bias.grad = DTensor.from_local(gb.clone(), mesh, [Shard(0)], run_check=False)
                src_opt.step()
                res_opt.step()
                src_opt.zero_grad()
                res_opt.zero_grad()

            torch.testing.assert_close(src_model.proj.to_local(), res_model.proj.to_local(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(src_model.bias.to_local(), res_model.bias.to_local(), atol=1e-5, rtol=1e-5)

            src_muon = src_opt.optimizers_dict["muon"]
            holder = src_muon.state[src_model.proj]["momentum_buffer"]
            assert isinstance(holder, DTensor)
            assert holder.to_local().device.type == "cpu"
            assert holder.to_local().data_ptr() == src_muon._host_states[src_model.proj]["momentum_buffer"].data_ptr()

            parallel_state = SimpleNamespace(dp_mode="fsdp2")
            ckpt_dir = tmp_path / "device_ckpt"
            dcp.save(
                {"optimizer": OptimizerState(src_model, src_opt, parallel_state=parallel_state)},
                checkpoint_id=str(ckpt_dir),
            )

            dst_model, dst_opt = _build_multi_optimizer(offload=True, model=_DeviceSharded(seed=99))
            dcp.load(
                {"optimizer": OptimizerState(dst_model, dst_opt, parallel_state=parallel_state, load=True)},
                checkpoint_id=str(ckpt_dir),
            )

            dst_muon = dst_opt.optimizers_dict["muon"]
            torch.testing.assert_close(
                dst_muon._host_states[dst_model.proj]["momentum_buffer"],
                src_muon._host_states[src_model.proj]["momentum_buffer"],
                atol=0.0,
                rtol=0.0,
            )
            assert dst_muon.state[dst_model.proj]["momentum_buffer"].to_local().device.type == "cpu"
            assert dst_muon._device_states[dst_model.proj]["momentum_buffer"].untyped_storage().nbytes() == 0
        finally:
            if owns_pg and dist.is_initialized():
                dist.destroy_process_group()
