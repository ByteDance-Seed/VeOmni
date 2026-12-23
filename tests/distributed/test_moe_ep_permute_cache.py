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

import pytest
import torch

from veomni.distributed.moe.moe_layer import _transpose_order
from veomni.distributed.moe.moe_utils import sort_chunks_by_idxs


@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (4, 8), (8, 16), (16, 8), (8, 32)])
def test_transpose_order_matches_arange_and_caches(rows: int, cols: int):
    expected = torch.arange(rows * cols).reshape(rows, cols).T.ravel().tolist()
    first = _transpose_order(rows, cols)
    second = _transpose_order(rows, cols)

    assert list(first) == expected
    assert first is second


def test_sort_chunks_by_idxs_accepts_sequence_and_matches_tensor():
    torch.manual_seed(0)
    counts = torch.tensor([[3, 0, 5, 2], [4, 1, 0, 6]], dtype=torch.long)
    x = torch.randn(int(counts.sum()), 16, requires_grad=True)
    x_seq = x.detach().clone().requires_grad_(True)
    order = _transpose_order(2, 4)

    out_tensor = sort_chunks_by_idxs(x, counts.ravel(), order)
    out_seq = sort_chunks_by_idxs(x_seq, counts.ravel().tolist(), order)
    assert torch.equal(out_tensor, out_seq)

    grad = torch.randn_like(out_tensor)
    out_tensor.backward(grad)
    out_seq.backward(grad)
    assert torch.equal(x.grad, x_seq.grad)
