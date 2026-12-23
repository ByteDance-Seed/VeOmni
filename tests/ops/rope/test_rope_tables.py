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

import functools

import pytest
import torch

from veomni.ops.kernels.rope.tables import RotaryTables


def _fsdp2_cast_helpers():
    state = pytest.importorskip("torch.distributed.fsdp._fully_shard._fsdp_state")
    return state._apply_to_tensors, state._cast_fp_tensor


def test_fsdp2_cast_forward_inputs_keeps_wrapped_tables_fp32():
    """The tree walk FSDP2 runs in ``_pre_forward`` must not see the tables."""
    apply_to_tensors, cast_fp_tensor = _fsdp2_cast_helpers()
    cos = torch.randn(5, 8, dtype=torch.float32)
    sin = torch.randn(5, 8, dtype=torch.float32)
    cast = functools.partial(cast_fp_tensor, torch.bfloat16)

    (plain_cos, plain_sin), tables = apply_to_tensors(cast, ((cos, sin), RotaryTables(cos, sin)))

    assert plain_cos.dtype == torch.bfloat16, "plain tuples are cast by FSDP2"
    assert plain_sin.dtype == torch.bfloat16
    assert tables.values[0].dtype == torch.float32
    assert tables.values[1].dtype == torch.float32
    torch.testing.assert_close(tables.values[0], cos)
    torch.testing.assert_close(tables.values[1], sin)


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


def test_rotation_matches_fp32_reference_after_fsdp2_cast():
    """A cast tuple loses precision; the wrapped tables reproduce FP32 exactly."""
    apply_to_tensors, cast_fp_tensor = _fsdp2_cast_helpers()
    cast = functools.partial(cast_fp_tensor, torch.bfloat16)
    cos = torch.randn(4, 8, dtype=torch.float32)
    sin = torch.randn(4, 8, dtype=torch.float32)
    q = torch.randn(4, 8, dtype=torch.float32)
    reference = q * cos + q * sin

    (cast_cos, cast_sin), tables = apply_to_tensors(cast, ((cos, sin), RotaryTables(cos, sin)))
    cast_output = (q * cast_cos.float() + q * cast_sin.float()).float()
    wrapped_cos, wrapped_sin = tables
    wrapped_output = q * wrapped_cos + q * wrapped_sin

    assert not torch.equal(cast_output, reference), "BF16 tables should change the result"
    assert torch.equal(wrapped_output, reference)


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
