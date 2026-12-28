# Copyright 2026 ByteDance Ltd. and/or its affiliates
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
"""Regression test for Qwen4-Exp QSA indexer FP32 key reuse across query chunks."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _FP32CastCounter(TorchDispatchMode):
    def __init__(self, target_shape: tuple[int, ...]) -> None:
        self.target_shape = target_shape
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.ops.aten._to_copy.default
            and args
            and isinstance(args[0], torch.Tensor)
            and tuple(args[0].shape) == self.target_shape
            and args[0].dtype == torch.bfloat16
            and kwargs.get("dtype") == torch.float32
        ):
            self.count += 1
        return func(*args, **kwargs)


def test_qsa_indexer_reuses_fp32_pooled_keys_across_query_chunks(monkeypatch):
    torch.manual_seed(0)
    config = SimpleNamespace(
        hidden_size=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        ops_config=SimpleNamespace(
            rotary_pos_emb_implementation="eager",
            qsa_indexer_implementation="eager",
            rms_norm_implementation="eager",
        ),
    )
    indexer = modeling_qwen4_exp.Qwen4ExpTextQSAIndexer(config, layer_idx=0).to(dtype=torch.bfloat16)
    hidden = torch.randn(1, 24, 16, dtype=torch.bfloat16)
    cos = torch.ones(1, 24, 8, dtype=torch.bfloat16)
    sin = torch.zeros(1, 24, 8, dtype=torch.bfloat16)

    single_chunk_counter = _FP32CastCounter(target_shape=(6, 8))
    with torch.no_grad(), single_chunk_counter:
        reference = indexer(hidden, (cos, sin), None, None)

    monkeypatch.setattr(modeling_qwen4_exp, "_QSA_INDEXER_CHUNK_ELEMENTS", 24)
    # 24 tokens / compress_ratio 4 -> 6 pooled blocks of width 8.
    # elements_per_query = 1 * 6 * 2 = 12 -> query_chunk_size = 2 -> 12 chunks.
    multi_chunk_counter = _FP32CastCounter(target_shape=(6, 8))
    with torch.no_grad(), multi_chunk_counter:
        chunked = indexer(hidden, (cos, sin), None, None)

    assert torch.equal(chunked, reference)
    # Without hoisting pooled_keys[0].float(), 12 query chunks would add 11 extra
    # BF16->FP32 casts of the (6, 8) pooled key table.
    assert multi_chunk_counter.count == single_chunk_counter.count
