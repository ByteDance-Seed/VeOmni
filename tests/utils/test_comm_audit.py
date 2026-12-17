# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import _get_current_dispatch_mode

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed import parallel_state
from veomni.trainer.callbacks.comm_audit_callback import CommAuditCallback
from veomni.utils.comm_audit import CommAuditor


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture
def local_group(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), world_size=1, rank=0)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def test_eager_and_functional_routes_and_restoration(local_group, monkeypatch):
    ops = torch.ops._c10d_functional
    name = local_group.group_name
    x = torch.ones(4)

    def nested(tensor, **kwargs):
        return ops.wait_tensor(ops.all_reduce(tensor, "sum", name))

    monkeypatch.setattr(dist, "all_reduce", nested)
    mode = _get_current_dispatch_mode()
    original = {api: api.all_reduce for api in (dist, dist.distributed_c10d)}
    audit = CommAuditor()
    audit.install()
    try:
        dist.all_reduce(tensor=x, group=local_group)
        dist.distributed_c10d.all_reduce(x)
        ops.wait_tensor(ops.all_reduce(x, "sum", name))
        ops.wait_tensor(ops.all_gather_into_tensor(x, 1, name))
        ops.wait_tensor(ops.reduce_scatter_tensor(x, "sum", 1, name))
        ops.wait_tensor(ops.all_to_all_single(x, [4], [4], name))
        dist.barrier()
    finally:
        audit.uninstall()
    audit.uninstall()
    for api, func in original.items():
        assert api.all_reduce is func
    assert _get_current_dispatch_mode() is mode
    dist.all_reduce(x)
    ops.wait_tensor(ops.all_reduce(x, "sum", name))
    summary = audit.summary()
    assert summary["calls"] == 7
    assert summary["bytes"] == 6 * 16
    routes = {(row["op_name"], row["dispatch_path"]): row for row in summary["routes"]}
    assert routes["all_reduce", "c10d_python"]["calls"] == 2
    assert routes["all_reduce", "c10d_functional"]["calls"] == 1
    assert all(row["group_name"] == "world" for row in routes.values())


def test_compiled_functional_collective_and_real_mesh(local_group, monkeypatch):
    # A single replica has no dp_replicate dimension in its device mesh.
    mesh = dist.init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
    for key in ("dp", "dp_sp", "dp_shard_sp"):
        mesh["dp_shard"]._flatten(mesh_dim_name=key)
    state = parallel_state.ParallelState(device_mesh=mesh, device_type="cpu")
    monkeypatch.setattr(parallel_state, "_PARALLEL_STATE_REGISTRY", {"base": state})
    ops = torch.ops._c10d_functional
    name = local_group.group_name

    @torch.compile(fullgraph=True, backend="aot_eager")
    def compiled(x):
        return ops.wait_tensor(ops.all_reduce(x, "sum", name))

    with CommAuditor() as audit:
        compiled(torch.ones(2))
    assert audit.summary()["calls"] == 1
    assert audit.summary()["routes"][0]["dispatch_path"] == "c10d_functional"


def test_group_resolution_split_modes_and_buckets(monkeypatch):
    ep = SimpleNamespace(group_name="42")
    fsdp = object()
    ep_fsdp, ep_flat = object(), object()
    registry = {
        "base": SimpleNamespace(fsdp_group=fsdp),
        "llm": SimpleNamespace(
            ep_group=ep,
            extra_parallel_fsdp_device_mesh={"ep": SimpleNamespace(get_group=lambda name: ep_fsdp)},
            extra_parallel_flat_device_mesh={"ep": SimpleNamespace(get_group=lambda: ep_flat)},
        ),
        "encoder": parallel_state.ParallelState(),
    }
    monkeypatch.setattr(parallel_state, "_PARALLEL_STATE_REGISTRY", registry)
    monkeypatch.setattr(dist, "all_to_all_single", lambda *args, **kwargs: "work")
    x = torch.zeros(6)
    with CommAuditor() as audit:
        assert dist.all_to_all_single(x, x, None, None, fsdp) == "work"
        dist.all_to_all_single(x, x, [3, 3], [3, 3], ep)
        dist.all_to_all_single(output=x, input=x, input_split_sizes=torch.tensor([1, 5]), group=ep)
        dist.all_to_all_single(x, x, [2, 4], None, ep)
        dist.all_to_all_single(x, x, input_split_sizes=torch.empty(2, device="meta"), group=object())
        assert audit.group_name("42") == "llm:ep"
        assert audit.group_name(ep_fsdp) == "llm:ep_fsdp"
        assert audit.group_name(ep_flat) == "llm:ep_flat"
        assert audit.group_name(None) == "world"
    routes = {(row["group_name"], row["split_mode"]): row for row in audit.summary()["routes"]}
    assert routes["fsdp", "implicit_equal"]["byte_bucket"] == 16
    assert routes["llm:ep", "explicit_uniform"]["max_over_mean_split"] == 1
    variable = routes["llm:ep", "explicit_variable"]
    assert variable["max_over_mean_split"] == pytest.approx(5 / 3)
    assert variable["calls"] == 2
    assert variable["bytes"] == 48
    assert ("unregistered_pg", "unknown") in routes


def test_all_python_extractors_and_exception_cleanup(monkeypatch):
    names = (
        "all_reduce",
        "all_gather_into_tensor",
        "all_gather",
        "reduce_scatter_tensor",
        "reduce_scatter",
        "all_to_all_single",
        "all_to_all",
        "broadcast",
        "barrier",
    )
    for name in names:
        monkeypatch.setattr(dist, name, lambda *args, **kwargs: None)
    orig = {(api, name): getattr(api, name) for name in names for api in (dist, dist.distributed_c10d)}
    mode = _get_current_dispatch_mode()
    x = torch.ones(4)
    with pytest.raises(ValueError, match="interrupted"), CommAuditor() as audit:
        dist.all_gather_into_tensor(output_tensor=x, input_tensor=x)
        dist.all_gather([x], x)
        dist.reduce_scatter_tensor(output=x, input=x)
        dist.reduce_scatter(x, [x, x])
        dist.all_to_all(output_tensor_list=[x], input_tensor_list=[x, x])
        dist.broadcast(x, 0)
        raise ValueError("interrupted")
    assert audit.summary()["bytes"] == 8 * 16
    assert all(getattr(api, name) is func for (api, name), func in orig.items())
    assert _get_current_dispatch_mode() is mode


def _trainer(tmp_path, cfg=None):
    train = SimpleNamespace(comm_audit=cfg, checkpoint=SimpleNamespace(output_dir=tmp_path))
    return SimpleNamespace(
        args=SimpleNamespace(train=train), state=SimpleNamespace(global_step=0), step_env_metrics={}
    )


def test_callback_window_and_single_gather(monkeypatch, tmp_path, local_group):
    trainer = _trainer(tmp_path)
    monkeypatch.setenv("VEOMNI_COMM_AUDIT_STEPS", "2,4")
    callback = CommAuditCallback(trainer)
    original = dist.all_reduce
    gather = dist.gather_object
    gathered = []

    def track(*args, **kwargs):
        gathered.append(True)
        return gather(*args, **kwargs)

    monkeypatch.setattr(dist, "gather_object", track)
    try:
        for step in range(1, 6):
            trainer.state.global_step = step
            callback.on_step_begin(trainer.state)
            assert (dist.all_reduce is not original) == (2 <= step < 4)
            dist.all_reduce(torch.zeros(4))
            trainer.step_env_metrics = {}
            callback.on_step_end(trainer.state)
            if step == 3:
                # Window [2, 4) finishes at step 3 on_step_end so post-step checkpoint/eval collectives are excluded.
                dist.all_reduce(torch.zeros(4))
                assert trainer.step_env_metrics["comm_audit/calls_per_step"] == 1
                assert trainer.step_env_metrics["comm_audit/small_lt4kb_calls_per_step"] == 1
    finally:
        callback.on_train_end(trainer.state)
    assert len(gathered) == 1
    summary = json.loads((tmp_path / "comm_audit_summary.json").read_text())
    assert summary["ranks"][0]["calls"] == 2
    assert summary == trainer.state.comm_audit_summary
    assert summary["metrics"]["comm_audit/bytes_per_step_mb"] == pytest.approx(16 / 1e6)


def test_disabled_and_early_train_end(tmp_path, monkeypatch):
    monkeypatch.delenv("VEOMNI_COMM_AUDIT_STEPS", raising=False)
    trainer = _trainer(tmp_path)
    original = dist.barrier
    trainer.state.global_step = 2
    CommAuditCallback(trainer).on_step_begin(trainer.state)
    assert dist.barrier is original
    trainer.args.train.comm_audit = SimpleNamespace(enable=True, start_step=2, end_step=5)
    callback = CommAuditCallback(trainer)
    callback.on_step_begin(trainer.state)
    try:
        assert dist.barrier is not original
    finally:
        callback.on_train_end(trainer.state)
    assert dist.barrier is original
