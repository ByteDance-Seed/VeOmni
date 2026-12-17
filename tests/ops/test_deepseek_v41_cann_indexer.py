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

import importlib.util
from unittest.mock import patch

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.dsa.indexer.deepseek_v41 import cann as dsv41_cann
from veomni.ops.kernels.dsa.indexer.deepseek_v41 import eager as dsv41_eager
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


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

    out_cann = dsv41_cann.wrapper(
        q, k, w, rs, re, topk, is_candidate_source=True, candidate_block_size=4, candidate_topk_blocks=2
    )
    out_eager = dsv41_eager.wrapper(
        q, k, w, rs, re, topk, is_candidate_source=True, candidate_block_size=4, candidate_topk_blocks=2
    )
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
            seen_calls.append(
                (q_in.shape, k_in.shape, w_in.dtype, float(w_in[0, 0, 0].item()), k_topk, kwargs["cmp_ratio"])
            )
            sel = (
                torch.arange(k_topk, dtype=torch.int32)
                .view(1, 1, 1, k_topk)
                .expand(1, q_in.shape[1], 1, k_topk)
                .clone()
            )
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


def test_parse_cann_causal_runs_uses_host_precomputed_metadata():
    """Precomputed host metadata from CompressionPlan resolves runs without device copies."""
    ratio, topk = 4, 512
    rs, re = _make_causal_ranges([4096, 4096], ratio)
    rs._cann_causal_runs = (
        (0, 4096, 0, 1024, 4, 0),
        (4096, 8192, 1024, 2048, 4, 0),
    )

    with patch.object(torch, "stack", side_effect=AssertionError("should not copy ranges when precomputed")):
        runs = dsv41_cann.parse_cann_causal_runs(rs, re, topk=topk)

    assert runs == [
        (0, 4096, 0, 1024, 4, 0, True),
        (4096, 8192, 1024, 2048, 4, 0, True),
    ]


def test_parse_cann_causal_runs_handles_inference_tensors():
    """Inference-mode CPU tensors parse cleanly without relying on tensor _version."""
    with torch.inference_mode():
        rs, re = _make_causal_ranges([4096], ratio=4)
        assert rs.is_inference() and re.is_inference()
        runs = dsv41_cann.parse_cann_causal_runs(rs, re, topk=512)
    assert runs == [(0, 4096, 0, 1024, 4, 0, True)]


def test_parse_cann_causal_runs_avoids_d2h_sync_on_device_ranges_without_metadata():
    """Non-CPU range tensors without host metadata must fall back to eager without copying to CPU."""
    with torch.inference_mode():
        rs_meta = torch.empty(4096, dtype=torch.int32, device="meta")
        re_meta = torch.empty(4096, dtype=torch.int32, device="meta")
        # Meta tensors cannot be copied to CPU; succeeding proves zero host-device transfer.
        runs = dsv41_cann.parse_cann_causal_runs(rs_meta, re_meta, topk=512)
    assert runs == [(0, 4096, 0, 0, 0, 0, False)]

    # Once host metadata is attached, the same non-CPU tensor resolves CANN eligibility on host.
    rs_meta = torch.empty(4096, dtype=torch.int32, device="meta")
    re_meta = torch.empty(4096, dtype=torch.int32, device="meta")
    rs_meta._cann_causal_runs = ((0, 4096, 0, 1024, 4, 0),)
    assert dsv41_cann.parse_cann_causal_runs(rs_meta, re_meta, topk=512) == [(0, 4096, 0, 1024, 4, 0, True)]


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
def test_cann_wrapper_real_npu_visibility_padding_and_parity():
    """Real-NPU test: causal visibility, -1 padding, packed rebasing, and FP32 selection parity."""
    device = torch.device(get_device_type())
    ratio, topk, H, D = 4, 512, 32, 128
    doc_lengths = [2560, 2560]  # 640 + 640 compressed keys; both docs have early rows < topk and late rows >= topk
    rs_cpu, re_cpu = _make_causal_ranges(doc_lengths, ratio)
    rs = rs_cpu.to(device)
    re = re_cpu.to(device)
    # Without host-precomputed metadata, device ranges fall back to eager without D2H copies.
    assert dsv41_cann.parse_cann_causal_runs(rs, re, topk=topk) == [(0, int(rs.shape[0]), 0, 0, 0, 0, False)]
    # Attach host-precomputed causal runs matching CompressionPlan to dispatch the CANN kernel.
    rs._cann_causal_runs = (
        (0, doc_lengths[0], 0, doc_lengths[0] // ratio, ratio, 0),
        (doc_lengths[0], sum(doc_lengths), doc_lengths[0] // ratio, sum(doc_lengths) // ratio, ratio, 0),
    )
    S, C = int(rs.shape[0]), sum(length // ratio for length in doc_lengths)

    torch.manual_seed(123)
    q = torch.randn(1, S, H, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, C, D, device=device, dtype=torch.bfloat16)
    w = torch.randn(1, S, H, device=device, dtype=torch.float32) * 0.1

    with torch.enable_grad():
        idx, sc, em = dsv41_cann.wrapper(q, k, w, rs, re, topk, return_scores=False)

    assert idx.shape == (1, S, topk)
    assert idx.dtype == torch.int32
    assert sc is None and em is None

    idx_2d = idx[0]
    vis_counts = re - rs

    # 1. Early causal rows (fewer than topk visible keys) must pad invalid slots with -1
    early_rows = (vis_counts < topk).nonzero(as_tuple=True)[0]
    assert early_rows.numel() > 0
    for row in (int(early_rows[0]), int(early_rows[len(early_rows) // 2]), int(early_rows[-1])):
        row_idx = idx_2d[row]
        valid_slots = row_idx[row_idx >= 0]
        pad_slots = row_idx[row_idx < 0]
        assert pad_slots.numel() == topk - int(vis_counts[row])
        assert bool((pad_slots == -1).all())
        if valid_slots.numel() > 0:
            assert int(valid_slots.min()) >= int(rs[row])
            assert int(valid_slots.max()) < int(re[row])

    # 2. Full causal rows (>= topk visible keys) must stay strictly within [rs[row], re[row]) (tests packed rebasing)
    full_rows = (vis_counts >= topk).nonzero(as_tuple=True)[0]
    assert full_rows.numel() > 0
    full_idx = idx_2d[full_rows]
    assert bool((full_idx >= rs[full_rows].unsqueeze(1)).all())
    assert bool((full_idx < re[full_rows].unsqueeze(1)).all())

    # 3. Selection parity against exact FP32 reference across both packed documents
    sample_rows = torch.tensor([doc_lengths[0] - 8, doc_lengths[0] - 1, S - 8, S - 1], device=device)
    lo = rs[sample_rows].unsqueeze(1)
    hi = re[sample_rows].unsqueeze(1)
    pos = torch.arange(C, device=device).unsqueeze(0)
    valid = (pos >= lo) & (pos < hi)
    per_head = torch.einsum("bmhd,bcd->bmhc", q[:, sample_rows].float(), k.float()).relu()
    ref_scores = (
        (per_head * w[:, sample_rows].float().unsqueeze(-1)).sum(dim=2).masked_fill(~valid.unsqueeze(0), -1e30)
    )
    ref_idx = ref_scores[0].topk(topk, dim=-1).indices

    assert torch.equal(idx_2d[sample_rows].sort(dim=-1).values, ref_idx.to(torch.int32).sort(dim=-1).values)
