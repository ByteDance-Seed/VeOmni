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

"""``RotaryTables`` must survive the FSDP2 mixed-precision input cast."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import resolve_op
from veomni.ops.kernels.rope.tables import RotaryTables


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture
def gloo_mesh():
    if not dist.is_gloo_available():
        pytest.skip("CPU FSDP2 requires Gloo")
    if dist.is_initialized():
        if dist.get_world_size() != 1 or dist.get_backend() != "gloo":
            pytest.skip("An incompatible process group is already active")
        yield dist.init_device_mesh("cpu", (1,))
        return

    with TemporaryDirectory(dir=".") as tmp:
        # A relative path keeps the Windows FileStore independent of the checkout's encoding.
        store = dist.FileStore(f"{Path(tmp).name}/rdzv", 1)
        dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        try:
            yield dist.init_device_mesh("cpu", (1,))
        finally:
            dist.destroy_process_group()


@torch.no_grad()
def test_fsdp2_preserves_wrapped_tables_and_fp32_rotation(gloo_mesh):
    rope = resolve_op("rope", "full", "eager").wrapper

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.query = torch.nn.Parameter(torch.ones(1, 1, 4))

        def forward(self, tables):
            cos, sin = tables
            q = self.query.float()
            rotated, _ = rope(q, q, cos, sin)
            return (cos.dtype, sin.dtype), rotated

    angles = torch.tensor([[0.1, 0.2, 0.1, 0.2]])
    cos, sin = angles.cos(), angles.sin()
    block = Block()
    _, reference = block((cos, sin))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, cast_forward_inputs=True)
    fully_shard(block, mesh=gloo_mesh, mp_policy=policy)

    plain_dtypes, plain = block((cos, sin))
    wrapped_dtypes, wrapped = block(RotaryTables(cos, sin))
    assert plain_dtypes == (torch.bfloat16, torch.bfloat16)
    assert wrapped_dtypes == (torch.float32, torch.float32)
    assert not torch.equal(plain, reference)
    torch.testing.assert_close(wrapped, reference, rtol=0, atol=0)


def test_unpacking_and_indexing_match_a_two_element_sequence():
    cos = torch.randn(3, 4)
    sin = torch.randn(3, 4)
    tables = RotaryTables(cos, sin)

    unpacked_cos, unpacked_sin = tables
    assert len(tables) == 2
    assert tables[0] is tables.values[0]
    assert tables[-1] is tables.values[1]
    torch.testing.assert_close(unpacked_cos, cos.float())
    torch.testing.assert_close(unpacked_sin, sin.float())


def test_tables_are_promoted_to_fp32():
    cos = torch.randn(2, 4, dtype=torch.float64)
    sin = torch.randn(2, 4, dtype=torch.bfloat16)
    tables = RotaryTables(cos, sin)

    assert tables.values[0].dtype == torch.float32
    assert tables.values[1].dtype == torch.float32
    torch.testing.assert_close(tables.values[0], cos.float())
    torch.testing.assert_close(tables.values[1], sin.float())


def test_inverse_sin_is_opt_in():
    cos = torch.randn(3, 4)
    sin = torch.randn(3, 4)

    assert RotaryTables(cos, sin).inverse_sin is None
    tables = RotaryTables(cos, sin, with_inverse_sin=True)
    torch.testing.assert_close(tables.inverse_sin, -sin.float())


def test_torch_compile_fullgraph_unpacks_tables():
    def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        tables = RotaryTables(cos, sin)
        table_cos, table_sin = tables
        return x * table_cos + x * table_sin

    compiled = torch.compile(rotate, backend="eager", fullgraph=True)
    x = torch.randn(4, 8)
    cos = torch.randn(4, 8)
    sin = torch.randn(4, 8)
    torch.testing.assert_close(compiled(x, cos, sin), rotate(x, cos, sin))
