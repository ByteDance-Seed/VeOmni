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
from contextlib import ExitStack
from types import SimpleNamespace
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
    with torch.device("meta"):  # CPU parsing must not depend on the default device.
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
    S, C, H, D, ratio, topk = 2048, 512, 4, 128, 4, 512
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


@pytest.mark.parametrize("heads,dim", [(32, 16), (32, 32), (32, 64), (0, 128), (65, 128), (96, 128), (128, 128)])
def test_unsupported_geometry_skips_vendor(heads, dim):
    rs, re = _make_causal_ranges([512], 1)
    q = torch.empty(1, 512, heads, dim, dtype=torch.bfloat16)
    k = torch.empty(1, 512, dim, dtype=torch.bfloat16)
    w = torch.empty(1, 512, heads)
    with (
        patch.object(dsv41_cann, "_is_npu_tensor", return_value=True),
        patch.object(dsv41_cann, "_ops") as vendor,
        patch.object(dsv41_eager, "wrapper") as eager,
    ):
        assert dsv41_cann.wrapper(q, k, w, rs, re, 512) is eager.return_value
        eager.assert_called_once()
        vendor.assert_not_called()


@pytest.mark.parametrize("ratio", [128, 129, 256])
@pytest.mark.parametrize("host", [True, False])
def test_ratio_limit_for_host_and_cpu_ranges(ratio, host):
    length = 3 * ratio
    rs = torch.zeros(length, dtype=torch.int32)
    re = torch.arange(509 * ratio + 1, 512 * ratio + 1, dtype=torch.int32) // ratio
    if host:
        rs._cann_causal_runs = ((0, length, 0, 512, ratio, 0),)
    runs = dsv41_cann.parse_cann_causal_runs(rs, re, 512)
    assert len(runs) == 1 and runs[0][-1] == (ratio == 128)
    if ratio > 128:
        q = torch.empty(1, length, 1, 128, dtype=torch.bfloat16)
        k = torch.empty(1, 512, 128, dtype=torch.bfloat16)
        with (
            patch.object(dsv41_cann, "_is_npu_tensor", return_value=True),
            patch.object(dsv41_cann, "_ops") as vendor,
            patch.object(dsv41_eager, "wrapper") as eager,
        ):
            assert dsv41_cann.wrapper(q, k, torch.empty(1, length, 1), rs, re, 512) is eager.return_value
            vendor.assert_not_called()


def _model_plan(lengths, ratio, device="cpu", unit_stride=True):
    from veomni.models.seed_omni.modules.deepseek_v41.llm.modeling import build_compression_plans

    positions = torch.cat([torch.arange(n, device=device) for n in lengths])[None]
    slices = tuple((sum(lengths[:i]), sum(lengths[: i + 1])) for i in range(len(lengths)))
    positions._sequence_slices = slices
    if unit_stride:
        positions._unit_stride_slices = True
    else:
        positions[0, 3] = 2
    return build_compression_plans(SimpleNamespace(compress_ratios=[ratio]), positions, slices)[ratio]


def test_model_runs_follow_repeated_query_slices_and_unit_stride():
    plan = _model_plan([1032, 1032], 2)
    second = plan.narrow_queries(1032, 2064)
    for view in (second, second.narrow_queries(0, 1032)):
        assert view.range_starts._cann_causal_runs == ((0, 1032, 516, 1032, 2, 0),)
    cross = plan.narrow_queries(700, 2064).narrow_queries(100, 1363)
    assert cross.range_starts._cann_causal_runs == ((0, 232, 0, 516, 2, 0), (232, 1263, 516, 1031, 2, 1))
    single = _model_plan([1600], 2).narrow_queries(900, 1500).narrow_queries(101, 301)
    assert single.range_starts._cann_causal_runs == ((0, 200, 0, 600, 2, 1),)
    irregular = _model_plan([1032], 2, unit_stride=False)
    assert irregular.range_ends[3] == 1
    for view in (irregular, irregular.narrow_queries(0, 1031).narrow_queries(1, 1030)):
        assert not hasattr(view.range_starts, "_cann_causal_runs")


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
@pytest.mark.parametrize(
    "ratio,lengths,views,hits",
    [
        (1, [517], [], 1),
        (2, [1032, 1032], [(1032, 2064), (0, 1032)], 1),
        (2, [1033, 17, 1041], [(500, 2091), (101, 1589)], 2),
        (4, [2560, 2560], [], 2),
        (128, [65665], [(65400, 65665)], 1),
    ],
)
def test_cann_wrapper_real_npu_visibility_padding_and_parity(ratio, lengths, views, hits):
    """Verify every row, including a short eager run between two CANN runs."""
    device = torch.device(get_device_type())
    topk, H, D = 512, 64 if ratio == 128 else 32, 128
    plan = _model_plan(lengths, ratio, device)
    rs_cpu, re_cpu = _make_causal_ranges(lengths, ratio)
    for start, end in views:
        plan = plan.narrow_queries(start, end)
        rs_cpu, re_cpu = rs_cpu[start:end], re_cpu[start:end]
    rs, re = plan.range_starts, plan.range_ends
    S, C = rs.numel(), plan.compressed_len
    assert torch.equal(rs.cpu(), rs_cpu) and torch.equal(re.cpu(), re_cpu)

    torch.manual_seed(123)
    q = torch.randn(1, S, H, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, C, D, device=device, dtype=torch.bfloat16)
    w = torch.randn(1, S, H, device=device, dtype=torch.float32) * 0.1

    ops = dsv41_cann._ops()
    dsv41_cann._causal_metadata.cache_clear()
    with (
        torch.enable_grad(),
        patch.object(ops, "lightning_indexer", wraps=ops.lightning_indexer) as kernel,
        patch.object(ops, "lightning_indexer_metadata", wraps=ops.lightning_indexer_metadata) as metadata,
        patch.object(dsv41_eager, "wrapper", wraps=dsv41_eager.wrapper) as eager,
    ):
        idx, sc, em = dsv41_cann.wrapper(q, k, w, rs, re, topk)
    assert kernel.call_count == hits
    assert eager.call_count == len(rs._cann_causal_runs) - hits
    assert metadata.called
    for call in kernel.call_args_list + metadata.call_args_list:
        assert call.kwargs["cmp_ratio"] == ratio
        assert (call.kwargs["cmp_residual_k"] is None) == (ratio == 1)

    assert idx.shape == (1, S, topk)
    assert idx.dtype == torch.int32
    assert sc is None and em is None

    idx_2d = idx[0]
    ordered = idx_2d.cpu().sort(dim=-1).values
    valid = ordered >= 0
    assert torch.equal(valid.sum(1), (re_cpu - rs_cpu).clamp(max=topk))
    assert (ordered[~valid] == -1).all()
    assert ((~valid) | ((ordered >= rs_cpu[:, None]) & (ordered < re_cpu[:, None]))).all()
    assert ((~valid[:, :-1]) | (ordered[:, :-1] < ordered[:, 1:])).all()

    # Compare the last full rows in each eligible run to an independent FP32 reference.
    sample_rows = torch.tensor(
        [row for _, end, lo, hi, *_ in rs._cann_causal_runs if hi - lo >= topk for row in (end - 2, end - 1)],
        device=device,
    )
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


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
@pytest.mark.parametrize("length,topk,hits", [(1024, 512, 1), (512, 512, 0), (1024, 256, 0)])
def test_cann_wrapper_cpu_zigzag_ranges_on_npu(length, topk, hits):
    """CPU bounds must work for mixed runs and both whole-call eager paths."""
    device = torch.device(get_device_type())
    rs, re = _make_causal_ranges([4096], 4)
    rs, re = (torch.cat((r[:512], r[-512:]))[:length] for r in (rs, re))
    q = torch.zeros(1, length, 2, 128, device=device, dtype=torch.bfloat16)
    k = torch.zeros(1, 1024, 128, device=device, dtype=torch.bfloat16)
    # Distinct scores increasing with key index, without BF16 rounding ties.
    q[:, :, 0, 0] = q[:, :, 1, 1] = 1
    pos = torch.arange(1024, device=device)
    k[0, :, 0], k[0, :, 1] = pos // 128, pos % 128
    w = torch.ones(1, length, 2, device=device, dtype=torch.float32)
    w[:, :, 0] = 128
    ops = dsv41_cann._ops()
    with patch.object(ops, "lightning_indexer", wraps=ops.lightning_indexer) as kernel:
        idx, _, _ = dsv41_cann.wrapper(q, k, w, rs, re, topk)
    assert kernel.call_count == hits
    expected = (re[:, None] - torch.arange(topk, 0, -1)).clamp_min(-1)
    assert torch.equal(idx[0].cpu().sort(-1).values, expected)


class _FakeTwoStageOps:
    """Stub ``cann_ops_transformer.ops`` recording the paired two-stage Lightning Indexer calls."""

    def __init__(self, candidate_ids: list[torch.Tensor]):
        self.candidate_ids = list(candidate_ids)
        self.dense_calls = 0
        self.source_calls: list[tuple[int, int, dict]] = []
        self.sparse_calls: list[tuple[int, int, int, dict]] = []

    def lightning_indexer(self, q, k, w, topk, **kwargs):
        sel = (
            torch.arange(topk, dtype=torch.int32)
            .clamp_max(k.shape[1] - 1)
            .view(1, 1, 1, topk)
            .expand(1, q.shape[1], 1, topk)
            .contiguous()
        )
        if "candidate_topk_blocks" not in kwargs:
            self.dense_calls += 1
            return sel, None
        self.source_calls.append((q.shape[1], k.shape[1], kwargs))
        return sel, None, self.candidate_ids.pop(0).view(1, q.shape[1], 1, -1), None

    def sparse_lightning_indexer(self, q, k, w, topk, candidate_block_indices, **kwargs):
        self.sparse_calls.append((q.shape[1], k.shape[1], candidate_block_indices.shape[-1], kwargs))
        return (
            torch.arange(topk, dtype=torch.int32)
            .clamp_max(k.shape[1] - 1)
            .view(1, 1, 1, topk)
            .expand(1, q.shape[1], 1, topk)
            .contiguous(),
            None,
        )


def _two_stage_inputs(doc_lengths: list[int], ratio: int, topk: int = 512) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(0)
    rs, re = _make_causal_ranges(doc_lengths, ratio)
    seq_len, width = rs.numel(), sum(n // ratio for n in doc_lengths)
    q = torch.randn(1, seq_len, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, width, 128, dtype=torch.bfloat16)
    w = torch.rand(1, seq_len, 4, dtype=torch.float32)
    return q, k, w, rs, re, topk


def _patched_two_stage_ops(fake: _FakeTwoStageOps) -> ExitStack:
    stack = ExitStack()
    stack.enter_context(patch.object(dsv41_cann, "_ops", return_value=fake))
    stack.enter_context(patch.object(dsv41_cann, "_is_npu_tensor", return_value=True))
    stack.enter_context(patch.object(dsv41_cann, "_causal_metadata", return_value=torch.empty(0)))
    return stack


def test_cann_two_stage_falls_back_to_eager_without_sparse_kernel():
    """Before CANN 9.3.0-beta.2 only the dense kernel exists, so both stages stay eager."""
    q, k, w, rs, re, topk = _two_stage_inputs([2048, 2000], 4)
    stage = dict(candidate_block_size=8, candidate_topk_blocks=64)
    eager_src = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
    eager_cons = dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=eager_src[2], **stage)
    fake = _FakeTwoStageOps([])
    with _patched_two_stage_ops(fake), patch.object(dsv41_cann, "sparse_indexer_supported", return_value=False):
        src = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
        cons = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=eager_src[2], **stage)
    assert fake.dense_calls == 0 and fake.source_calls == [] and fake.sparse_calls == []
    assert torch.equal(src[0], eager_src[0]) and torch.equal(src[2], eager_src[2])
    assert torch.equal(cons[0], eager_cons[0])


def test_cann_two_stage_dispatches_paired_kernels_and_publishes_packed_mask():
    """Stage 1 runs the dense kernel in candidate mode per document; consumers run the sparse kernel."""
    q, k, w, rs, re, topk = _two_stage_inputs([2052, 2048], 4)
    stage = dict(candidate_block_size=8, candidate_topk_blocks=64)
    ids = [torch.full((2052, 64), -1, dtype=torch.int32), torch.full((2048, 64), -1, dtype=torch.int32)]
    ids[0][:, [0, 2, 63]] = torch.tensor([0, 2, 63], dtype=torch.int32)
    ids[1][:, [0, 1, 2]] = torch.tensor([0, 1, 62], dtype=torch.int32)
    fake = _FakeTwoStageOps(ids)
    with _patched_two_stage_ops(fake):
        src, student, mask = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
        cons, _, emitted = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=mask, **stage)

    # Document 0 (offset 0) runs both kernels; document 1 starts at compressed key 513 and stays on the
    # eager grid in both stages, so no kernel ids are published for its rows.
    assert [(n, c) for n, c, _ in fake.source_calls] == [(2052, 513)]
    for _, _, kwargs in fake.source_calls:
        assert kwargs["candidate_topk_blocks"] == 64 and kwargs["candidate_block_size"] == 8
        assert kwargs["return_value"] == 0 and kwargs["cmp_ratio"] == 4 and kwargs["mask_mode"] == 3
    assert student is None
    # Sparse results are document-local and get the packed key offset back.
    assert fake.dense_calls == 0
    assert [(n, c, width) for n, c, width, _ in fake.sparse_calls] == [(2052, 513, 64)]
    for _, _, _, kwargs in fake.sparse_calls:
        assert kwargs["candidate_block_size"] == 8 and kwargs["cmp_ratio"] == 4 and kwargs["mask_mode"] == 3
    assert cons[0, 0, 0] == 0
    assert emitted is None

    eager_src, _, eager_mask = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
    eager_cons = dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=eager_mask, **stage)
    # The published mask is the packed-grid bool mask eager consumers read: document 0 comes from the
    # kernel ids, document 1 equals the eager candidate set.
    num_blocks = -(-1025 // 8)
    assert mask.shape == (1, 4100, num_blocks) and mask.dtype == torch.bool
    expected = torch.zeros(4100, num_blocks, dtype=torch.bool)
    expected[:2052, [0, 2, 63]] = True
    assert torch.equal(mask[0, :2052], expected[:2052]) and torch.equal(mask[0, 2052:], eager_mask[0, 2052:])
    assert [(a, b) for a, b, _ in mask._cann_native_spans] == [(0, 2052)]
    assert torch.equal(mask._cann_native_spans[0][2], ids[0])
    assert torch.equal(src[0, 2052:], eager_src[0, 2052:])
    assert torch.equal(cons[0, 2052:], eager_cons[0][0, 2052:])
    # Eager consumers accept the same mask through the shared-state contract.
    assert eager_cons[0].shape == (1, 4100, 512)


def test_cann_two_stage_keeps_short_documents_on_eager():
    """Documents shorter than topk stay eager in both stages and keep their packed-grid mask rows."""
    # 608 tokens put the second document at compressed key 152, a block boundary, so it runs the kernels.
    q, k, w, rs, re, topk = _two_stage_inputs([608, 4096], 4)
    stage = dict(candidate_block_size=8, candidate_topk_blocks=64)
    eager_src = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
    ids = [torch.full((4096, 64), -1, dtype=torch.int32)]
    ids[0][:, 0] = 3
    fake = _FakeTwoStageOps(ids)
    with _patched_two_stage_ops(fake):
        src = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
        cons = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=src[2], **stage)
    assert [(n, c) for n, c, _ in fake.source_calls] == [(4096, 1024)]
    assert [(a, b) for a, b, _ in src[2]._cann_native_spans] == [(608, 4704)]
    assert torch.equal(src[0][:, :608], eager_src[0][:, :608]) and torch.equal(src[2][0, :608], eager_src[2][0, :608])
    # Document 1 starts at compressed key 152 (packed block 19), so its document-local block 3 is packed block 22.
    assert src[2][0, 608:].sum() == 4096 and src[2][0, 608:, 22].all()
    assert [(n, c, width) for n, c, width, _ in fake.sparse_calls] == [(4096, 1024, 64)]
    eager_cons = dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=src[2], **stage)
    assert torch.equal(cons[0][:, :608], eager_cons[0][:, :608])


def test_cann_consumer_with_eager_mask_stays_eager():
    """A mask published by an eager or TileLang source carries no document-local ids, so consumers stay eager."""
    q, k, w, rs, re, topk = _two_stage_inputs([2048], 4)
    stage = dict(candidate_block_size=8, candidate_topk_blocks=64)
    mask = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)[2]
    fake = _FakeTwoStageOps([])
    with _patched_two_stage_ops(fake):
        cons = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=mask, **stage)
    assert fake.dense_calls == 0 and fake.source_calls == [] and fake.sparse_calls == []
    assert torch.equal(cons[0], dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=mask, **stage)[0])


@pytest.mark.parametrize("block_size,topk_blocks", [(6, 64), (8, 100), (8, 2112)])
def test_cann_two_stage_rejects_unsupported_candidate_geometry(block_size, topk_blocks):
    """Geometry the kernels cannot run is a config error, not a silent eager two-stage path."""
    q, k, w, rs, re, topk = _two_stage_inputs([2048], 4)
    fake = _FakeTwoStageOps([])
    with _patched_two_stage_ops(fake), pytest.raises(ValueError, match="candidate_block_size"):
        dsv41_cann.wrapper(
            q,
            k,
            w,
            rs,
            re,
            topk,
            is_candidate_source=True,
            candidate_block_size=block_size,
            candidate_topk_blocks=topk_blocks,
        )
    assert fake.source_calls == [] and fake.sparse_calls == []


def _sorted_cpu(idx: torch.Tensor) -> torch.Tensor:
    return idx[0].cpu().sort(dim=-1).values


def _block_ranking(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    rs: torch.Tensor,
    re: torch.Tensor,
    block_size: int,
    topk_blocks: int,
):
    """Return the eager per-row candidate block ranks (0 = best) and the number of visible blocks per row."""
    seq_len, width = rs.numel(), k.shape[1]
    device = q.device
    blk = torch.empty((seq_len, width // block_size), dtype=torch.float32, device=device)
    visible_blocks = torch.empty((seq_len, width // block_size), dtype=torch.bool, device=device)
    cols = torch.arange(width, device=device)
    for begin in range(0, seq_len, 1024):
        end = min(begin + 1024, seq_len)
        with torch.no_grad():
            per_head = torch.einsum("bshd,btd->bsht", q[:, begin:end], k).float().relu()
            scores = (per_head * w[:, begin:end].float().unsqueeze(-1)).sum(dim=2)[0]
        visible = (cols >= rs[begin:end, None]) & (cols < re[begin:end, None])
        scores = scores.masked_fill(~visible, -torch.inf).view(end - begin, -1, block_size)
        blk[begin:end] = scores.amax(-1)
        visible_blocks[begin:end] = torch.isfinite(scores).any(-1)
    return blk.argsort(dim=-1, descending=True).argsort(dim=-1).cpu(), visible_blocks.sum(-1).cpu()


def _key_ranking(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, rs: torch.Tensor, re: torch.Tensor):
    """Return the eager FP32 per-row key ranks (0 = best) and the number of visible keys per row."""
    seq_len, width = rs.numel(), k.shape[1]
    device = q.device
    rank = torch.empty((seq_len, width), dtype=torch.int64, device=device)
    cols = torch.arange(width, device=device)
    for begin in range(0, seq_len, 1024):
        end = min(begin + 1024, seq_len)
        with torch.no_grad():
            per_head = torch.einsum("bshd,btd->bsht", q[:, begin:end], k).float().relu()
            scores = (per_head * w[:, begin:end].float().unsqueeze(-1)).sum(dim=2)[0]
        visible = (cols >= rs[begin:end, None]) & (cols < re[begin:end, None])
        order = scores.masked_fill(~visible, -torch.inf).argsort(dim=-1, descending=True)
        rank[begin:end].scatter_(-1, order, torch.arange(width, device=device).expand(end - begin, -1))
    return rank.cpu(), ((cols >= rs[:, None]) & (cols < re[:, None])).sum(-1).cpu()


def _assert_topk_matches_eager(
    kernel: torch.Tensor, eager: torch.Tensor, rank: torch.Tensor, num_visible: torch.Tensor, topk: int, rows=None
):
    """Sorted top-k ids equal eager on rows with fewer visible keys than ``topk``; elsewhere only keys
    whose FP32 scores tie within a few ranks of the cut may swap under the kernel's scoring precision."""
    kernel, eager = _sorted_cpu(kernel), _sorted_cpu(eager)
    if rows is not None:
        kernel, eager, rank, num_visible = kernel[rows], eager[rows], rank[rows], num_visible[rows]
    partial = num_visible < topk
    assert torch.equal(kernel[partial], eager[partial])
    full = ~partial
    width = rank.shape[1]
    kernel_set = torch.zeros(kernel.shape[:-1] + (width,), dtype=torch.bool)
    kernel_set.scatter_(-1, kernel.clamp_min(0).long(), kernel >= 0)
    eager_set = torch.zeros_like(kernel_set)
    eager_set.scatter_(-1, eager.clamp_min(0).long(), eager >= 0)
    kernel_only = torch.where(kernel_set & ~eager_set, rank, -1)[full]
    eager_only = torch.where(eager_set & ~kernel_set, rank, 10**6)[full]
    assert (kernel_only[kernel_only >= 0] < topk + 8).all()
    assert (eager_only[eager_only < 10**6] >= topk - 8).all()


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
def test_cann_two_stage_parity_on_npu():
    """Both stages reproduce the eager two-stage indexer when every document is block aligned."""
    if not dsv41_cann.sparse_indexer_supported():
        pytest.skip("requires the paired two-stage Lightning Indexer kernels (CANN 9.3.0-beta.2)")
    device = torch.device(get_device_type())
    topk, ratio, block_size, topk_blocks = 512, 4, 8, 64
    plan = _model_plan([4096, 4096], ratio, device)
    rs, re = plan.range_starts, plan.range_ends
    S, C = rs.numel(), plan.compressed_len
    torch.manual_seed(7)
    q = torch.randn(1, S, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, C, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(1, S, 8, device=device, dtype=torch.float32) * 0.1
    stage = dict(candidate_block_size=block_size, candidate_topk_blocks=topk_blocks)

    eager_src, _, eager_mask = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
    eager_cons = dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=eager_mask, **stage)

    ops = dsv41_cann._ops()
    dsv41_cann._causal_metadata.cache_clear()
    with (
        patch.object(ops, "lightning_indexer", wraps=ops.lightning_indexer) as dense,
        patch.object(ops, "sparse_lightning_indexer", wraps=ops.sparse_lightning_indexer) as sparse,
        patch.object(dsv41_eager, "wrapper", wraps=dsv41_eager.wrapper) as eager,
    ):
        src, _, mask = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
        cons, _, _ = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=mask, **stage)
    assert dense.call_count == 2 and sparse.call_count == 2 and eager.call_count == 0

    # Stage 1 keeps the dense top-k of the source layer. Rows with fewer visible keys than ``topk`` match
    # exactly; elsewhere keys whose FP32 scores tie within a few ranks of the cut may swap under the
    # kernel's own scoring precision.
    key_rank, key_visible = _key_ranking(q, k, w, rs, re)
    _assert_topk_matches_eager(src, eager_src, key_rank, key_visible, topk)
    # The candidate mask follows the same block ranking. Rows with fewer visible blocks than the budget
    # keep every visible block on both paths; elsewhere only blocks whose FP32 scores tie within a few
    # ranks of the ``candidate_topk_blocks`` cut may swap under the kernel's own scoring precision.
    rank, num_visible = _block_ranking(q, k, w, rs, re, block_size, topk_blocks)
    kernel_mask, eager_mask_rows = mask[0].cpu(), eager_mask[0].cpu()
    partial = (num_visible > 0) & (num_visible < topk_blocks)
    assert torch.equal(kernel_mask[partial], eager_mask_rows[partial])
    full = num_visible >= topk_blocks
    kernel_only = torch.where(kernel_mask & ~eager_mask_rows, rank, -1)[full]
    eager_only = torch.where(eager_mask_rows & ~kernel_mask, rank, 10**6)[full]
    assert (kernel_only[kernel_only >= 0] < topk_blocks + 8).all()
    assert (eager_only[eager_only < 10**6] >= topk_blocks - 8).all()
    same = (kernel_mask == eager_mask_rows).all(-1)
    assert same.float().mean() > 0.9
    # Stage 2 ranks exactly the same candidate keys as the eager consumer wherever the masks agree.
    assert torch.equal(_sorted_cpu(cons[:, same, :]), _sorted_cpu(eager_cons[0][:, same, :]))


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
def test_cann_two_stage_misaligned_documents_on_npu():
    """A document whose compressed offset is not block-aligned stays on the eager grid in both stages."""
    if not dsv41_cann.sparse_indexer_supported():
        pytest.skip("requires the paired two-stage Lightning Indexer kernels (CANN 9.3.0-beta.2)")
    device = torch.device(get_device_type())
    topk, ratio, block_size, topk_blocks = 512, 4, 8, 64
    # The second document starts at compressed key 1025, which is not a multiple of the block size.
    lengths = [4100, 4096]
    plan = _model_plan(lengths, ratio, device)
    rs, re = plan.range_starts, plan.range_ends
    S, C = rs.numel(), plan.compressed_len
    torch.manual_seed(11)
    q = torch.randn(1, S, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, C, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(1, S, 8, device=device, dtype=torch.float32) * 0.1
    stage = dict(candidate_block_size=block_size, candidate_topk_blocks=topk_blocks)

    eager_src, _, eager_mask = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
    eager_cons = dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=eager_mask, **stage)
    ops = dsv41_cann._ops()
    dsv41_cann._causal_metadata.cache_clear()
    with (
        patch.object(ops, "sparse_lightning_indexer", wraps=ops.sparse_lightning_indexer) as sparse,
        patch.object(dsv41_eager, "wrapper", wraps=dsv41_eager.wrapper) as eager,
    ):
        src, _, mask = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
        cons, _, _ = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=mask, **stage)
    # Document 0 runs both kernels; the misaligned document 1 runs eager for the source and the consumer.
    assert sparse.call_count == 1 and eager.call_count == 2

    num_blocks = -(-C // block_size)
    assert mask.shape == (1, S, num_blocks)
    aligned, misaligned = slice(0, lengths[0]), slice(lengths[0], S)
    assert [(a, b) for a, b, _ in mask._cann_native_spans] == [(0, lengths[0])]
    assert torch.equal(mask[0].cpu()[misaligned], eager_mask[0].cpu()[misaligned])
    assert torch.equal(_sorted_cpu(src[:, misaligned]), _sorted_cpu(eager_src[:, misaligned]))
    assert torch.equal(_sorted_cpu(cons[:, misaligned]), _sorted_cpu(eager_cons[0][:, misaligned]))
    # The kernel document follows the eager ranking up to ties near the cuts, and its consumer only
    # returns candidate keys inside the visible range.
    key_rank, key_visible = _key_ranking(q, k, w, rs, re)
    _assert_topk_matches_eager(src, eager_src, key_rank, key_visible, topk, rows=aligned)
    expanded = mask[0].repeat_interleave(block_size, dim=-1)[:, :C]
    valid = cons[0] >= 0
    assert expanded.gather(-1, cons[0].clamp_min(0).long())[valid].all()
    assert (((cons[0] >= rs[:, None]) & (cons[0] < re[:, None])) | ~valid).all()


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
def test_cann_two_stage_pads_short_documents_on_npu():
    """Documents with fewer blocks than ``candidate_topk_blocks`` get -1 padded ids and keep the eager ranking."""
    if not dsv41_cann.sparse_indexer_supported():
        pytest.skip("requires the paired two-stage Lightning Indexer kernels (CANN 9.3.0-beta.2)")
    device = torch.device(get_device_type())
    topk, ratio, block_size, topk_blocks = 512, 4, 8, 128
    # 65 and 129 compressed blocks: the first document never fills the candidate budget.
    plan = _model_plan([2080, 4128], ratio, device)
    rs, re = plan.range_starts, plan.range_ends
    S = rs.numel()
    torch.manual_seed(13)
    q = torch.randn(1, S, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, plan.compressed_len, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(1, S, 8, device=device, dtype=torch.float32) * 0.1
    stage = dict(candidate_block_size=block_size, candidate_topk_blocks=topk_blocks)

    eager_mask = dsv41_eager.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)[2]
    eager_cons = dsv41_eager.wrapper(q, k, w, rs, re, topk, candidates=eager_mask, **stage)[0]
    ops = dsv41_cann._ops()
    dsv41_cann._causal_metadata.cache_clear()
    with (
        patch.object(ops, "sparse_lightning_indexer", wraps=ops.sparse_lightning_indexer) as sparse,
        patch.object(dsv41_eager, "wrapper", wraps=dsv41_eager.wrapper) as eager,
    ):
        _, _, mask = dsv41_cann.wrapper(q, k, w, rs, re, topk, is_candidate_source=True, **stage)
        cons, _, _ = dsv41_cann.wrapper(q, k, w, rs, re, topk, candidates=mask, **stage)
    assert sparse.call_count == 2 and eager.call_count == 0

    spans = mask._cann_native_spans
    assert [(a, b) for a, b, _ in spans] == [(0, 2080), (2080, S)]
    assert all(ids.shape == (b - a, topk_blocks) and ids.dtype == torch.int32 for a, b, ids in spans)
    assert (spans[0][2][:, 65:] == -1).all() and (spans[0][2][:, :65] >= 0).any()
    # Rows seeing fewer candidate blocks than the budget keep every visible block, so their masks match eager
    # exactly; the last rows of document 1 may swap blocks whose FP32 scores tie within a few ranks of the cut.
    # Rows without any visible key are skipped: eager pins the block holding ``range_ends - 1`` even then.
    rank, num_visible = _block_ranking(q, k, w, rs, re, block_size, topk_blocks)
    kernel_mask, eager_mask_rows = mask[0].cpu(), eager_mask[0].cpu()
    partial = (num_visible > 0) & (num_visible < topk_blocks)
    assert (num_visible[:2080] < topk_blocks).all()
    assert torch.equal(kernel_mask[partial], eager_mask_rows[partial])
    full = num_visible >= topk_blocks
    kernel_only = torch.where(kernel_mask & ~eager_mask_rows, rank, -1)[full]
    eager_only = torch.where(eager_mask_rows & ~kernel_mask, rank, 10**6)[full]
    assert (kernel_only[kernel_only >= 0] < topk_blocks + 8).all()
    assert (eager_only[eager_only < 10**6] >= topk_blocks - 8).all()
    expanded = mask[0].repeat_interleave(block_size, dim=-1)[:, : plan.compressed_len]
    valid = cons[0] >= 0
    assert expanded.gather(-1, cons[0].clamp_min(0).long())[valid].all()
    assert (((cons[0] >= rs[:, None]) & (cons[0] < re[:, None])) | ~valid).all()
    # Rows with at most ``topk`` visible keys select everything visible on both paths; longer rows rank a tail
    # of nearly tied scores, where the kernel's own scoring precision may swap the last few keys.
    everything = (re - rs).cpu() <= topk
    assert everything.any() and not everything.all()
    assert torch.equal(_sorted_cpu(cons[:, everything, :]), eager_cons[0][everything].cpu().sort(dim=-1).values)
