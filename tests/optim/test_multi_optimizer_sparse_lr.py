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

"""An unused optimizer leaf still has a scheduler-controlled learning rate."""

from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer
from veomni.optim.optimizer import MultiOptimizer


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _build():
    model = torch.nn.Linear(2, 2)
    weight = torch.optim.AdamW([model.weight], lr=0.01, foreach=False)
    bias = torch.optim.AdamW([model.bias], lr=0.01, foreach=False)
    optimizer = MultiOptimizer(model, {"weight": weight, "bias": bias}, ["weight", "bias"])
    return model, weight, bias, optimizer


def test_sparse_leaf_preserves_learning_rate_without_creating_state():
    model, weight, bias, optimizer = _build()
    model.weight.grad = torch.ones_like(model.weight)
    weight.step()
    weight.zero_grad()
    bias.param_groups[0]["lr"] = 0.0025
    result = optimizer._sparse_state_dict()
    assert result["param_groups.bias.lr"] == 0.0025
    assert not bias.state


@pytest.mark.parametrize("initialized", [False, True])
def test_sparse_leaf_rejects_instance_serializer_that_renumbers_ids(initialized):
    model = torch.nn.Linear(2, 2)
    leaf = torch.optim.AdamW(
        [{"params": [model.weight], "lr": 0.01}, {"params": [model.bias], "lr": 0.02}], foreach=False
    )
    optimizer = MultiOptimizer(model, {"leaf": leaf}, ["leaf"])
    if initialized:
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        leaf.step()
        leaf.zero_grad()
    previous_state_count = len(leaf.state)
    original = leaf.state_dict

    def swapped():
        state = original()
        first, second = state["param_groups"]
        first["params"], second["params"] = second["params"], first["params"]
        return state

    leaf.state_dict = swapped
    with pytest.raises(RuntimeError, match="instance-patched state_dict"):
        optimizer._sparse_state_dict()
    assert len(leaf.state) == previous_state_count


def test_sparse_leaf_uses_optimizer_state_dict_post_hook():
    _, _, bias, optimizer = _build()

    def change_serialized_lr(_optimizer, state):
        state["param_groups"][0]["lr"] = 0.037
        return state

    bias.register_state_dict_post_hook(change_serialized_lr)
    result = optimizer._sparse_state_dict()
    assert result["param_groups.bias.lr"] == 0.037
    assert bias.param_groups[0]["lr"] == 0.01
    assert not bias.state


def test_sparse_leaf_preserves_tensor_learning_rate():
    model = torch.nn.Linear(2, 2)
    learning_rate = torch.tensor(0.0025)
    leaf = torch.optim.AdamW([model.bias], lr=learning_rate, foreach=False)
    optimizer = MultiOptimizer(model, {"bias": leaf}, ["bias"])
    result = optimizer._sparse_state_dict()
    torch.testing.assert_close(result["param_groups.bias.lr"], learning_rate, rtol=0, atol=0)
    assert not leaf.state


def test_sparse_leaf_serializes_state_created_by_pre_hook():
    model = torch.nn.Linear(2, 2)
    leaf = torch.optim.AdamW([model.bias], lr=0.01, foreach=False)
    optimizer = MultiOptimizer(model, {"bias": leaf}, ["bias"])

    def add_state(opt):
        opt.state[model.bias]["custom"] = torch.ones_like(model.bias)

    leaf.register_state_dict_pre_hook(add_state)
    result = optimizer._sparse_state_dict()
    torch.testing.assert_close(result["state.bias.custom"], torch.ones_like(model.bias), rtol=0, atol=0)


def test_sparse_leaf_respects_post_hook_parameter_reordering():
    model = torch.nn.Linear(2, 2)
    leaf = torch.optim.AdamW(
        [{"params": [model.weight], "lr": 0.01}, {"params": [model.bias], "lr": 0.02}], foreach=False
    )
    optimizer = MultiOptimizer(model, {"leaf": leaf}, ["leaf"])

    def swap_serialized_groups(_optimizer, state):
        first, second = state["param_groups"]
        first["params"], second["params"] = second["params"], first["params"]
        return state

    leaf.register_state_dict_post_hook(swap_serialized_groups)
    result = optimizer._sparse_state_dict()
    assert result["param_groups.weight.lr"] == 0.02
    assert result["param_groups.bias.lr"] == 0.01
    assert not leaf.state


def test_sparse_leaf_respects_live_group_reordering_in_post_hook():
    model = torch.nn.Linear(2, 2)
    leaf = torch.optim.AdamW(
        [{"params": [model.weight], "lr": 0.01}, {"params": [model.bias], "lr": 0.02}], foreach=False
    )
    optimizer = MultiOptimizer(model, {"leaf": leaf}, ["leaf"])

    def reverse_live_groups(opt, state):
        opt.param_groups.reverse()
        return state

    leaf.register_state_dict_post_hook(reverse_live_groups)
    result = optimizer._sparse_state_dict()
    assert result["param_groups.weight.lr"] == 0.01
    assert result["param_groups.bias.lr"] == 0.02
    assert len(leaf._optimizer_state_dict_pre_hooks) == 0
    assert len(leaf._optimizer_state_dict_post_hooks) == 1


@pytest.mark.parametrize("patched", [False, True])
def test_sparse_leaf_preserves_custom_optimizer_state_dict_and_dcp_wrapper(patched):
    calls = []

    class CustomAdamW(torch.optim.AdamW):
        def state_dict(self):
            calls.append(True)
            return super().state_dict()

    model = torch.nn.Linear(2, 2)
    leaf = CustomAdamW(model.parameters(), lr=0.0025, foreach=False)
    if patched:
        from torch.distributed.checkpoint.state_dict import _patch_optimizer_state_dict

        _patch_optimizer_state_dict(model, optimizers=(leaf,))
    optimizer = MultiOptimizer(model, {"leaf": leaf}, ["leaf"])
    result = optimizer._sparse_state_dict()
    assert calls == [True]
    assert result["param_groups.weight.lr"] == 0.0025
    assert not leaf.state


def test_sparse_leaf_reentrant_hook_fails_without_leaking_temporary_hooks():
    model = torch.nn.Linear(2, 2)
    leaf = torch.optim.AdamW(model.parameters(), foreach=False)
    optimizer = MultiOptimizer(model, {"leaf": leaf}, ["leaf"])
    entered = False

    def reenter(opt):
        nonlocal entered
        if not entered:
            entered = True
            try:
                opt.state_dict()
            finally:
                entered = False

    leaf.register_state_dict_pre_hook(reenter)
    with pytest.raises(RuntimeError, match="Cannot reenter"):
        optimizer._sparse_state_dict()
    assert not leaf.state
    assert len(leaf._optimizer_state_dict_pre_hooks) == 1
    assert not leaf._optimizer_state_dict_post_hooks


def test_sparse_leaf_learning_rate_survives_dcp_roundtrip(tmp_path):
    model, weight, bias, optimizer = _build()
    model.weight.grad = torch.ones_like(model.weight)
    weight.step()
    weight.zero_grad()
    bias.param_groups[0]["lr"] = 0.0025
    parallel = SimpleNamespace(dp_mode="ddp")
    DistributedCheckpointer.save(str(tmp_path), {"model": model, "optimizer": optimizer}, parallel_state=parallel)
    assert not bias.state
    restored_model, _, restored_bias, restored = _build()
    DistributedCheckpointer.load(
        str(tmp_path), {"model": restored_model, "optimizer": restored}, parallel_state=parallel
    )
    assert restored_bias.param_groups[0]["lr"] == 0.0025


def test_sparse_leaf_post_hook_live_reorder_survives_dcp_roundtrip(tmp_path):
    def build():
        model = torch.nn.Linear(2, 2)
        leaf = torch.optim.AdamW(
            [{"params": [model.weight], "lr": 0.01}, {"params": [model.bias], "lr": 0.02}], foreach=False
        )
        return model, leaf, MultiOptimizer(model, {"leaf": leaf}, ["leaf"])

    model, leaf, optimizer = build()
    leaf.register_state_dict_post_hook(lambda opt, state: (opt.param_groups.reverse(), state)[1])
    parallel = SimpleNamespace(dp_mode="ddp")
    DistributedCheckpointer.save(str(tmp_path), {"model": model, "optimizer": optimizer}, parallel_state=parallel)
    restored_model, restored_leaf, restored = build()
    DistributedCheckpointer.load(
        str(tmp_path), {"model": restored_model, "optimizer": restored}, parallel_state=parallel
    )
    assert restored_leaf.param_groups[0]["lr"] == 0.01
    assert restored_leaf.param_groups[1]["lr"] == 0.02


def _fsdp2_empty_leaf_worker(rank, checkpoint, endpoint):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.fsdp import fully_shard

    from veomni.distributed.parallel_state import _init_parallel_state, get_parallel_state
    from veomni.optim.lr_scheduler import build_lr_scheduler

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        _init_parallel_state(dp_size=2, dp_mode="fsdp2", device_type="cpu")
        parallel = get_parallel_state()

        def build(seed):
            torch.manual_seed(seed)
            model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
            for layer in model:
                fully_shard(layer, mesh=parallel.dp_shard_mesh)
            fully_shard(model, mesh=parallel.dp_shard_mesh)
            first = torch.optim.AdamW(model[0].parameters(), lr=0.01, foreach=False)
            second = torch.optim.AdamW(model[1].parameters(), lr=0.01, foreach=False)
            return model, first, second, MultiOptimizer(model, {"first": first, "second": second}, ["first", "second"])

        model, first, second, optimizer = build(42)
        scheduler = build_lr_scheduler(
            optimizer, train_steps=4, lr=0.01, lr_decay_style="linear", lr_warmup_ratio=0, lr_min=0.0
        )
        model(torch.ones(2, 4)).sum().backward()
        for param in model[1].parameters():
            param.grad = None
        first.step()
        first.zero_grad()
        for _ in range(3):
            second.step()
            scheduler.step()
        assert second.param_groups[0]["lr"] == 0.0025
        assert first.state
        assert not second.state
        source_shards = [param.to_local().detach().clone() for param in model.parameters()]
        DistributedCheckpointer.save(
            checkpoint,
            {"model": model, "optimizer": optimizer, "extra_state": {"lr_scheduler": scheduler.state_dict()}},
            parallel_state=parallel,
        )
        assert not second.state

        restored_model, _, restored_second, restored = build(123)
        restored_scheduler = build_lr_scheduler(
            restored, train_steps=4, lr=0.01, lr_decay_style="linear", lr_warmup_ratio=0, lr_min=0.0
        )
        recovered = {"model": restored_model, "optimizer": restored, "extra_state": {}}
        DistributedCheckpointer.load(checkpoint, recovered, parallel_state=parallel)
        restored_scheduler.load_state_dict(recovered["extra_state"]["lr_scheduler"])
        assert restored_second.param_groups[0]["lr"] == 0.0025
        for expected, param in zip(source_shards, restored_model.parameters(), strict=True):
            torch.testing.assert_close(expected, param.to_local(), rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
def test_sparse_leaf_learning_rate_survives_two_rank_fsdp2_dcp(tmp_path):
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_fsdp2_empty_leaf_worker, args=(str(tmp_path / "ckpt"),), nprocs=2)
