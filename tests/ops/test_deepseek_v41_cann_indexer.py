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

from unittest.mock import patch

import torch

from veomni.ops.kernels.dsa.indexer.deepseek_v41 import cann as dsv41_cann
from veomni.ops.kernels.dsa.indexer.deepseek_v41 import eager as dsv41_eager


def _make_causal_ranges(doc_lengths: list[int], ratio: int) -> tuple[torch.Tensor, torch.Tensor]:
    rs_parts, re_parts = [], []
    k_offset = 0
    for length in doc_lengths:
        pos = torch.arange(length, dtype=torch.int32)
        groups = length // ratio
        rs = torch.full((length,), k_offset, dtype=torch.int32)
        re = k_offset + torch.minimum((pos + 1) // ratio, torch.tensor(groups, dtype=torch.int32))
        rs_parts.append(rs)
        re_parts.append(re)
        k_offset += groups
    return torch.cat(rs_parts), torch.cat(re_parts)


def test_parse_cann_causal_runs_single_and_cp_shard():
    ratio, topk = 4, 512
    rs_full, re_full = _make_causal_ranges([8192], ratio)

    # Full single doc: single CANN run with residual == 0
    runs = dsv41_cann.parse_cann_causal_runs(rs_full, re_full, topk=topk)
    assert runs == [(0, 8192, 0, 2048, 4, 0, True)]

    # Mid CP shard with non-zero residual
    rs_shard, re_shard = rs_full[4096:6147], re_full[4096:6147]
    runs_shard = dsv41_cann.parse_cann_causal_runs(rs_shard, re_shard, topk=topk)
    assert runs_shard == [(0, 2051, 0, 1536, 4, 3, True)]


def test_parse_cann_causal_runs_packed_and_zigzag_two_halves():
    ratio, topk = 4, 512
    rs_full, re_full = _make_causal_ranges([4096, 4096], ratio)

    # Packed 2-doc sequence: two independent CANN runs
    runs = dsv41_cann.parse_cann_causal_runs(rs_full, re_full, topk=topk)
    assert runs == [
        (0, 4096, 0, 1024, 4, 0, True),
        (4096, 8192, 1024, 2048, 4, 0, True),
    ]

    # Zigzag-rebalanced shard combining early half (short, < topk) + late half (eligible)
    rs_zz = torch.cat([rs_full[0:512], rs_full[3584:4096]])
    re_zz = torch.cat([re_full[0:512], re_full[3584:4096]])
    runs_zz = dsv41_cann.parse_cann_causal_runs(rs_zz, re_zz, topk=topk)
    assert len(runs_zz) == 2
    assert runs_zz[0] == (0, 512, 0, 128, 0, 0, False)  # S_k=128 < topk=512 -> fallback
    assert runs_zz[1] == (512, 1024, 0, 1024, 4, 0, True)  # S_k=1024 >= topk=512 -> CANN


def test_cann_wrapper_falls_back_cleanly_to_eager():
    torch.manual_seed(0)
    B, S, H, D, C, topk = 1, 32, 4, 16, 16, 8
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, C, D, dtype=torch.bfloat16)
    w = torch.randn(B, S, H, dtype=torch.bfloat16)
    rs = torch.zeros(S, dtype=torch.int32)
    re = torch.arange(1, S + 1, dtype=torch.int32).clamp(max=C)

    out_cann = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, candidate_block_size=4, candidate_topk_blocks=2)
    out_eager = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, candidate_block_size=4, candidate_topk_blocks=2)
    assert torch.equal(out_cann[0], out_eager[0])
    assert out_cann[1] is None and out_eager[1] is None
    assert torch.equal(out_cann[2], out_eager[2])


def test_cann_wrapper_dispatches_under_grad_enabled_and_preserves_fp32_weights():
    """Training forward (grad enabled, return_scores=False) must hit CANN and keep FP32 weights."""
    S, C, H, D, ratio, topk = 2048, 512, 4, 16, 4, 512
    rs, re = _make_causal_ranges([S], ratio)
    q = torch.randn(1, S, H, D, dtype=torch.bfloat16)
    k = torch.randn(1, C, D, dtype=torch.bfloat16)
    # Use high-precision FP32 weights that would lose precision if rounded through BF16
    w = torch.full((1, S, H), 0.12345678, dtype=torch.float32)

    seen_calls = []

    class _FakeOps:
        def lightning_indexer(self, q_in, k_in, w_in, k_topk, **kwargs):
            seen_calls.append((q_in.shape, k_in.shape, w_in.dtype, float(w_in[0, 0, 0].item()), k_topk, kwargs["cmp_ratio"]))
            sel = torch.arange(k_topk, dtype=torch.int32).view(1, 1, 1, k_topk).expand(1, q_in.shape[1], 1, k_topk).clone()
            return sel, None

    with (
        patch.object(dsv41_cann, "_ops", return_value=_FakeOps()),
        patch.object(dsv41_cann, "_causal_metadata", return_value=(torch.empty(0), torch.zeros(1, dtype=torch.int32))),
        patch.object(dsv41_cann, "_is_npu_tensor", return_value=True),
        torch.enable_grad(),
    ):
        idx, sc, em = dsv41_cann.wrapper(q, k, w, rs, re, topk, return_scores=False)

    assert len(seen_calls) == 1
    assert seen_calls[0][2] == torch.float32
    assert abs(seen_calls[0][3] - 0.12345678) < 1e-7
    assert seen_calls[0][4] == topk
    assert seen_calls[0][5] == ratio
    assert idx.shape == (1, S, topk) and idx.dtype == torch.int32
    assert sc is None and em is None

