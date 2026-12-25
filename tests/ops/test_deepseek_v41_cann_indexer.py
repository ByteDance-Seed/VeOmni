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
