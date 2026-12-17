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

"""Unit tests for interval-union Chrome trace summarization."""

import gzip
import json
from pathlib import Path

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils.profile_summary import (
    _main,
    export_profile_summary,
    merge_intervals_us,
    summarize_chrome_trace,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _write_gzip_trace(path: Path, payload: dict) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def test_merge_intervals_us_edge_cases():
    assert merge_intervals_us([]) == 0.0
    assert merge_intervals_us([(10.0, 10.0), (20.0, 5.0)]) == 0.0
    # Disjoint
    assert merge_intervals_us([(0.0, 100.0), (200.0, 350.0)]) == 250.0
    # Nested
    assert merge_intervals_us([(0.0, 1000.0), (200.0, 500.0), (250.0, 300.0)]) == 1000.0
    # Touching / adjacent
    assert merge_intervals_us([(0.0, 100.0), (100.0, 250.0), (250.0, 400.0)]) == 400.0
    # Unsorted with partial overlaps
    assert (
        merge_intervals_us(
            [
                (500.0, 900.0),
                (100.0, 600.0),
                (0.0, 50.0),
                (850.0, 1000.0),
            ]
        )
        == 950.0
    )


def test_summarize_chrome_trace_exact_overlap_and_subcategories(tmp_path: Path):
    # Compute stream [0, 1000] = 1.0 ms across all 4 compute subcategories.
    # Comm stream: overlapped AllGather [200, 800] (0.6 ms) + exposed ReduceScatter [1000, 1200] (0.2 ms).
    # Copy stream: exposed D2H Memcpy [1200, 1300] (0.1 ms).
    # Exposed GPU idle gap: [1300, 1500] (0.2 ms) inside ProfilerStep#5 [0, 1500].
    trace_payload = {
        "schemaVersion": 1,
        "deviceProperties": [{"id": 0, "name": "NVIDIA H20"}],
        "traceEvents": [
            {
                "ph": "X",
                "cat": "user_annotation",
                "pid": 100,
                "tid": 100,
                "name": "ProfilerStep#5",
                "ts": 0,
                "dur": 1500,
            },
            # Mirror GPU annotation must not double-count profiled_steps_count or gpu_busy_ms.
            {
                "ph": "X",
                "cat": "gpu_user_annotation",
                "pid": 0,
                "tid": 7,
                "name": "ProfilerStep#5",
                "ts": 5,
                "dur": 1295,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 7,
                "name": "void flash::flash_fwd_kernel<cutlass::bfloat16_t>",
                "ts": 0,
                "dur": 400,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 7,
                "name": "nvjet_sm90_tst_256x160_64x4_TNT",
                "ts": 400,
                "dur": 450,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 7,
                "name": "_rms_norm_forward_kernel",
                "ts": 850,
                "dur": 100,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 7,
                "name": "vectorized_elementwise_kernel_add",
                "ts": 950,
                "dur": 50,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 16,
                "name": "ncclDevKernel_AllGather_RING_LL",
                "ts": 200,
                "dur": 600,
            },
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 16,
                "name": "ncclDevKernel_ReduceScatter_Sum_f32_RING_LL",
                "ts": 1000,
                "dur": 200,
            },
            {
                "ph": "X",
                "cat": "gpu_memcpy",
                "pid": 0,
                "tid": 20,
                "name": "Memcpy DtoH (Device -> Pinned)",
                "ts": 1200,
                "dur": 100,
            },
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "pid": 100,
                "tid": 100,
                "name": "cudaLaunchKernel",
                "ts": 0,
                "dur": 25,
            },
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "pid": 100,
                "tid": 100,
                "name": "cudaStreamSynchronize",
                "ts": 1200,
                "dur": 150,
            },
        ],
    }
    trace_file = _write_gzip_trace(tmp_path / "veomni_rank0_100.pt.trace.json.gz", trace_payload)
    summary = summarize_chrome_trace(trace_file)

    assert summary["device_name"] == "NVIDIA H20"
    assert summary["profiled_steps_count"] == 1
    assert summary["trace_span_ms"] == 1.5
    assert summary["compute_union_ms"] == 1.0
    assert summary["comm_union_ms"] == 0.8
    assert summary["comm_overlapped_ms"] == 0.6
    assert summary["comm_exposed_ms"] == 0.2
    assert summary["comm_overlap_ratio"] == pytest.approx(0.75)
    assert summary["memcpy_memset_union_ms"] == 0.1
    assert summary["memcpy_exposed_ms"] == 0.1
    assert summary["gpu_busy_ms"] == 1.3
    assert summary["gpu_idle_exposed_ms"] == 0.2
    assert summary["host_sync_calls"] == 1
    assert summary["host_sync_total_ms"] == 0.15
    assert summary["kernel_launch_calls"] == 1
    assert summary["kernel_launch_total_ms"] == 0.025

    # FlashAttention with cutlass::bfloat16_t template arg must classify as attention, not gemm_matmul.
    assert summary["compute_breakdown"]["attention"]["total_ms"] == 0.4
    assert summary["compute_breakdown"]["gemm_matmul"]["total_ms"] == 0.45
    assert summary["compute_breakdown"]["norm_rope_loss_triton"]["total_ms"] == 0.1
    assert summary["compute_breakdown"]["elementwise_other"]["total_ms"] == 0.05

    assert summary["comm_breakdown"]["all_gather"]["total_ms"] == 0.6
    assert summary["comm_breakdown"]["reduce_scatter"]["total_ms"] == 0.2
    assert len(summary["top_comm_kernels"]) == 2
    assert summary["top_comm_kernels"][0]["collective"] == "all_gather"
    assert summary["top_comm_kernels"][1]["collective"] == "reduce_scatter"


def test_summarize_chrome_trace_partial_comm_overlap(tmp_path: Path):
    # Compute [0, 1000] (1.0 ms), AllGather [200, 800] + ReduceScatter [800, 1200] (1.0 ms comm,
    # 0.8 ms overlapped [200, 1000], 0.2 ms exposed [1000, 1200]), Memcpy [1200, 1300], Idle [1300, 1500].
    trace_payload = {
        "traceEvents": [
            {"ph": "X", "cat": "user_annotation", "pid": 1, "tid": 1, "name": "ProfilerStep#5", "ts": 0, "dur": 1500},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 1, "name": "nvjet_gemm", "ts": 0, "dur": 1000},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 2, "name": "ncclDevKernel_AllGather", "ts": 200, "dur": 600},
            {
                "ph": "X",
                "cat": "kernel",
                "pid": 0,
                "tid": 2,
                "name": "ncclDevKernel_ReduceScatter",
                "ts": 800,
                "dur": 400,
            },
            {"ph": "X", "cat": "gpu_memcpy", "pid": 0, "tid": 3, "name": "Memcpy DtoH", "ts": 1200, "dur": 100},
        ]
    }
    trace_file = _write_gzip_trace(tmp_path / "partial.pt.trace.json.gz", trace_payload)
    summary = summarize_chrome_trace(trace_file)

    assert summary["compute_union_ms"] == 1.0
    assert summary["comm_union_ms"] == 1.0
    assert summary["comm_overlapped_ms"] == 0.8
    assert summary["comm_exposed_ms"] == 0.2
    assert summary["memcpy_exposed_ms"] == 0.1
    assert summary["gpu_idle_exposed_ms"] == 0.2


def test_export_profile_summary_latest_rank0_and_missing_trace(tmp_path: Path):
    assert export_profile_summary(str(tmp_path / "does_not_exist.pt.trace.json.gz")) is None

    mem_pkl = tmp_path / "veomni_rank0_42.pkl"
    mem_pkl.write_bytes(b"snapshot-bytes")

    rank0_trace = _write_gzip_trace(
        tmp_path / "veomni_rank0_42.pt.trace.json.gz",
        {
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "pid": 0, "tid": 1, "name": "nvjet_gemm", "ts": 0, "dur": 500},
            ]
        },
    )
    rank1_trace = _write_gzip_trace(
        tmp_path / "veomni_rank1_42.pt.trace.json.gz",
        {
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "pid": 0, "tid": 1, "name": "nvjet_gemm", "ts": 0, "dur": 900},
            ]
        },
    )

    out0 = export_profile_summary(
        str(rank0_trace),
        output_dir=str(tmp_path),
        global_rank=0,
        gpu_memory_file=str(mem_pkl),
    )
    assert out0 == str(tmp_path / "profile_summary_rank0_42.json")
    latest_path = tmp_path / "profile_summary_latest.json"
    assert latest_path.is_file()

    latest_data = json.loads(latest_path.read_text(encoding="utf-8"))
    assert latest_data["global_rank"] == 0
    assert latest_data["compute_union_ms"] == 0.5
    assert latest_data["gpu_memory_file"] == str(mem_pkl)
    assert latest_data["gpu_memory_file_size_bytes"] == len(b"snapshot-bytes")

    # Non-zero rank writes its own summary without overwriting rank 0's profile_summary_latest.json.
    out1 = export_profile_summary(str(rank1_trace), output_dir=str(tmp_path), global_rank=1)
    assert out1 == str(tmp_path / "profile_summary_rank1_42.json")
    assert json.loads(latest_path.read_text(encoding="utf-8"))["global_rank"] == 0


def test_ascend_directory_trace_and_cli_entrypoint(tmp_path: Path):
    ascend_dir = tmp_path / "worker0_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    ascend_dir.mkdir(parents=True)
    trace_view = ascend_dir / "trace_view.json"
    trace_view.write_text(
        json.dumps(
            [
                {"ph": "M", "pid": 99, "name": "process_name", "args": {"name": "Ascend Hardware"}},
                {"ph": "X", "pid": 99, "tid": 1, "cat": "", "name": "MatMulV3", "ts": 0, "dur": 800},
                {"ph": "X", "pid": 99, "tid": 2, "cat": "", "name": "hcom_allGather__1", "ts": 400, "dur": 600},
            ]
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "cli_out.json"
    rc = _main([str(tmp_path / "worker0_ascend_pt"), "--out", str(out_json), "--top-k", "5"])
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["trace_span_ms"] == 1.0
    assert summary["compute_union_ms"] == 0.8
    assert summary["comm_union_ms"] == 0.6
    assert summary["comm_overlapped_ms"] == 0.4
    assert summary["comm_exposed_ms"] == 0.2


_REAL_H20_TRACE = Path(
    "/mnt/ephemeral/temp-cache/rsi_rocket/runs/baseline_before/traces/veomni_rank0_1797252244.pt.trace.json.gz"
)


@pytest.mark.skipif(not _REAL_H20_TRACE.is_file(), reason="Pre-recorded H20 trace fixture not present on this host")
def test_real_h20_trace_invariants(tmp_path: Path):
    summary_path = export_profile_summary(str(_REAL_H20_TRACE), output_dir=str(tmp_path), global_rank=0)
    assert summary_path is not None
    summary = json.loads((tmp_path / "profile_summary_latest.json").read_text(encoding="utf-8"))

    assert summary["device_name"] == "NVIDIA H20"
    assert summary["profiled_steps_count"] == 2
    assert 0.0 < summary["gpu_busy_pct"] <= 100.0
    assert 0.0 < summary["comm_exposed_pct"] < summary["comm_pct"] < 100.0
    assert 0.0 < summary["comm_overlap_ratio"] <= 1.0
    assert summary["host_sync_calls"] > 0
    # Disjoint partition identity: compute_union + comm_exposed + memcpy_exposed + gpu_idle_exposed == trace_span
    partition_sum = (
        summary["compute_union_ms"]
        + summary["comm_exposed_ms"]
        + summary["memcpy_exposed_ms"]
        + summary["gpu_idle_exposed_ms"]
    )
    assert partition_sum == pytest.approx(summary["trace_span_ms"], abs=1e-4)
    assert summary["stage_breakdown"] == {}


def test_summarize_chrome_trace_stage_breakdown_overlap(tmp_path: Path):
    """``stage_breakdown`` computes host wall_ms/calls and overlapping device compute/exposed-comm."""
    # Timeline (us):
    # - data_wait:        [0, 100]        -> wall=0.1 ms, compute=0.0, comm_exposed=0.0
    # - forward_backward: [100, 1100]     -> wall=1.0 ms (contains 2 forward_mb + 2 backward_mb)
    #   - forward_mb #1:  [100, 350]      -> compute [100, 300] (0.2), comm [250, 350] (0.05 overlapped, 0.05 exposed)
    #   - backward_mb #1: [350, 600]      -> compute [350, 550] (0.2), comm [500, 600] (0.05 overlapped, 0.05 exposed)
    #   - forward_mb #2:  [600, 850]      -> compute [600, 850] (0.25), comm none
    #   - backward_mb #2: [850, 1100]     -> compute [850, 1000] (0.15), comm [950, 1100] (0.05 overlapped, 0.10 exposed)
    # - clip_grad_norm:   [1100, 1250]    -> compute [1100, 1150] (0.05), comm [1150, 1250] (0.10 exposed)
    # - optimizer_step:   [1250, 1500]    -> compute [1250, 1450] (0.20), comm none
    trace_payload = {
        "traceEvents": [
            {"ph": "X", "cat": "user_annotation", "pid": 1, "tid": 1, "name": "ProfilerStep#1", "ts": 0, "dur": 1500},
            {"ph": "X", "cat": "user_annotation", "pid": 1, "tid": 1, "name": "veomni/data_wait", "ts": 0, "dur": 100},
            {
                "ph": "X",
                "cat": "user_annotation",
                "pid": 1,
                "tid": 1,
                "name": "veomni/forward_backward",
                "ts": 100,
                "dur": 1000,
            },
            # Mix user_annotation and cpu_op to verify both categories are matched.
            {"ph": "X", "cat": "cpu_op", "pid": 1, "tid": 1, "name": "veomni/forward_mb", "ts": 100, "dur": 250},
            {
                "ph": "X",
                "cat": "user_annotation",
                "pid": 1,
                "tid": 1,
                "name": "veomni/backward_mb",
                "ts": 350,
                "dur": 250,
            },
            {"ph": "X", "cat": "cpu_op", "pid": 1, "tid": 1, "name": "veomni/forward_mb", "ts": 600, "dur": 250},
            {
                "ph": "X",
                "cat": "user_annotation",
                "pid": 1,
                "tid": 1,
                "name": "veomni/backward_mb",
                "ts": 850,
                "dur": 250,
            },
            # GPU mirror annotation must NOT double-count calls or wall_ms.
            {
                "ph": "X",
                "cat": "gpu_user_annotation",
                "pid": 0,
                "tid": 7,
                "name": "veomni/forward_backward",
                "ts": 100,
                "dur": 1000,
            },
            {
                "ph": "X",
                "cat": "user_annotation",
                "pid": 1,
                "tid": 1,
                "name": "veomni/clip_grad_norm",
                "ts": 1100,
                "dur": 150,
            },
            {
                "ph": "X",
                "cat": "user_annotation",
                "pid": 1,
                "tid": 1,
                "name": "veomni/optimizer_step",
                "ts": 1250,
                "dur": 250,
            },
            # Unrelated veomni/* annotation should be ignored.
            {"ph": "X", "cat": "user_annotation", "pid": 1, "tid": 1, "name": "veomni/other", "ts": 0, "dur": 50},
            # Device compute kernels
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "name": "nvjet_gemm", "ts": 100, "dur": 200},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "name": "nvjet_gemm", "ts": 350, "dur": 200},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "name": "nvjet_gemm", "ts": 600, "dur": 250},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "name": "nvjet_gemm", "ts": 850, "dur": 150},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "name": "foreach_norm", "ts": 1100, "dur": 50},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 7, "name": "adamw_fused", "ts": 1250, "dur": 200},
            # Device comm kernels
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 16, "name": "allgather_kernel", "ts": 250, "dur": 100},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 16, "name": "reducescatter_kernel", "ts": 500, "dur": 100},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 16, "name": "reducescatter_kernel", "ts": 950, "dur": 150},
            {"ph": "X", "cat": "kernel", "pid": 0, "tid": 16, "name": "allreduce_kernel", "ts": 1150, "dur": 100},
        ]
    }
    trace_file = _write_gzip_trace(tmp_path / "stages.pt.trace.json.gz", trace_payload)
    summary = summarize_chrome_trace(trace_file)

    stages = summary["stage_breakdown"]
    assert list(stages.keys()) == [
        "data_wait",
        "forward_backward",
        "forward_mb",
        "backward_mb",
        "clip_grad_norm",
        "optimizer_step",
    ]

    assert stages["data_wait"]["calls"] == 1
    assert stages["data_wait"]["wall_ms"] == pytest.approx(0.1)
    assert stages["data_wait"]["compute_union_ms"] == pytest.approx(0.0)
    assert stages["data_wait"]["comm_exposed_ms"] == pytest.approx(0.0)

    assert stages["forward_backward"]["calls"] == 1
    assert stages["forward_backward"]["wall_ms"] == pytest.approx(1.0)
    assert stages["forward_backward"]["compute_union_ms"] == pytest.approx(0.8)
    assert stages["forward_backward"]["comm_exposed_ms"] == pytest.approx(0.2)

    assert stages["forward_mb"]["calls"] == 2
    assert stages["forward_mb"]["wall_ms"] == pytest.approx(0.5)
    assert stages["forward_mb"]["compute_union_ms"] == pytest.approx(0.45)
    assert stages["forward_mb"]["comm_exposed_ms"] == pytest.approx(0.05)

    assert stages["backward_mb"]["calls"] == 2
    assert stages["backward_mb"]["wall_ms"] == pytest.approx(0.5)
    assert stages["backward_mb"]["compute_union_ms"] == pytest.approx(0.35)
    assert stages["backward_mb"]["comm_exposed_ms"] == pytest.approx(0.15)

    assert stages["clip_grad_norm"]["calls"] == 1
    assert stages["clip_grad_norm"]["wall_ms"] == pytest.approx(0.15)
    assert stages["clip_grad_norm"]["compute_union_ms"] == pytest.approx(0.05)
    assert stages["clip_grad_norm"]["comm_exposed_ms"] == pytest.approx(0.1)

    assert stages["optimizer_step"]["calls"] == 1
    assert stages["optimizer_step"]["wall_ms"] == pytest.approx(0.25)
    assert stages["optimizer_step"]["compute_union_ms"] == pytest.approx(0.2)
    assert stages["optimizer_step"]["comm_exposed_ms"] == pytest.approx(0.0)

    # Top-level summary fields remain exact and unchanged.
    assert summary["trace_span_ms"] == pytest.approx(1.5)
    assert summary["compute_union_ms"] == pytest.approx(1.05)
    assert summary["comm_exposed_ms"] == pytest.approx(0.3)
