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

"""FlexAttention execution of a generic prefix-tree ancestor mask."""

import pytest
import torch
from torch.nn.attention.flex_attention import flex_attention

from veomni.data.prefix_tree import build_prefix_tree_plan
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.skipif(
    not IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE,
    reason="prefix-tree FlexAttention validation needs an NVIDIA CUDA device",
)


def test_prefix_tree_flex_mask_matches_dense():
    device = torch.device(get_device_type())
    seqs = [
        [10, 11, 12, 20, 21],
        [10, 11, 12, 30, 31],
        [10, 11, 12, 20, 40],
    ]
    input_ids = torch.tensor([token for seq in seqs for token in seq], dtype=torch.long, device=device)[None]
    cu = torch.tensor([0, 5, 10, 15], dtype=torch.int32, device=device)
    plan = build_prefix_tree_plan(input_ids, cu)
    assert plan is not None
    plan = plan.to(device)

    block_mask = plan.flex_attention_mask(device)
    torch.manual_seed(0)
    query, key, value = (torch.randn(1, 2, plan.node_count, 32, device=device, dtype=torch.float32) for _ in range(3))
    output = flex_attention(query, key, value, block_mask=block_mask)

    scores = torch.matmul(query, key.transpose(-1, -2)) * (query.shape[-1] ** -0.5)
    dense_mask = plan.dense_attention_mask(device)
    scores = scores.masked_fill(~dense_mask, float("-inf"))
    expected = torch.matmul(torch.softmax(scores, dim=-1), value)

    torch.testing.assert_close(output, expected, atol=5e-4, rtol=5e-4)
