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

from scripts.ci.accelerator.launch_plan import LaunchSpec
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
    monkeypatch.setattr(dist, "all_to_all", lambda out, inp, **kwargs: out[0].copy_(inp[0]))
    original = {api: api.all_reduce for api in (dist, dist.distributed_c10d)}
    with pytest.raises(ValueError, match="interrupted"), CommAuditor() as audit:
        dist.all_reduce(tensor=x, group=local_group)
        dist.distributed_c10d.all_reduce(x)
        ops.wait_tensor(ops.all_reduce(x, "sum", name))
        ops.wait_tensor(ops.all_gather_into_tensor(x, 1, name))
        ops.wait_tensor(ops.reduce_scatter_tensor(x, "sum", 1, name))
        ops.wait_tensor(ops.all_to_all_single(x, [4], [4], name))
        dist.all_to_all([torch.empty_like(x)], [x], group=local_group)
        dist.barrier()
        raise ValueError("interrupted")
    for api, func in original.items():
        assert api.all_reduce is func
    dist.all_reduce(x)
    ops.wait_tensor(ops.all_reduce(x, "sum", name))
    summary = audit.summary()
    assert summary["calls"] == 8
    assert summary["bytes"] == 7 * 16
    assert summary["a2a_bytes"] == 2 * 16
    routes = {(row["op_name"], row["dispatch_path"]): row for row in summary["routes"]}
    assert routes["all_reduce", "c10d_python"]["calls"] == 2
    assert routes["all_reduce", "c10d_functional"]["calls"] == 1
    assert routes["all_to_all", "c10d_python"]["bytes"] == 16


def test_compiled_functional_collective_and_callback_window(local_group, monkeypatch, tmp_path):
    ops = torch.ops._c10d_functional
    name = local_group.group_name

    @torch.compile(fullgraph=True, backend="aot_eager")
    def compiled(x):
        return ops.wait_tensor(ops.all_reduce(x, "sum", name))

    train = SimpleNamespace(comm_audit=None, checkpoint=SimpleNamespace(output_dir=tmp_path))
    trainer = SimpleNamespace(
        args=SimpleNamespace(train=train), state=SimpleNamespace(global_step=0), step_env_metrics={}
    )
    monkeypatch.setenv("VEOMNI_COMM_AUDIT_STEPS", "2,4")
    callback = CommAuditCallback(trainer)
    original = dist.all_reduce
    try:
        for step in range(1, 5):
            trainer.state.global_step = step
            callback.on_step_begin(trainer.state)
            assert (dist.all_reduce is not original) == (2 <= step < 4)
            compiled(torch.ones(4))
            trainer.step_env_metrics = {}
            callback.on_step_end(trainer.state)
    finally:
        callback.on_train_end(trainer.state)
    assert dist.all_reduce is original
    summary = json.loads((tmp_path / "comm_audit_summary.json").read_text())
    assert summary["ranks"][0]["calls"] == 2
    assert summary["ranks"][0]["routes"][0]["dispatch_path"] == "c10d_functional"
