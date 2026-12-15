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

"""Interval-union Chrome trace summarizer for multi-stream GPU/NPU training profiles.

Multi-stream distributed training overlaps compute kernels with collective communication
and async memory copies on separate hardware streams. Summing raw kernel durations
double-counts concurrent streams and exceeds 100% of wall time; merging ``(ts, ts + dur)``
intervals via :func:`merge_intervals_us` computes exact busy, overlapped, exposed-comm,
exposed-memcpy, and exposed-idle time.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from . import logging as veomni_logging


logger = veomni_logging.get_logger(__name__)

# Compiled patterns avoid per-event Python substring loops and hardware literal checks.
_COMM_NAME_RE = re.compile(
    r"nccl|rccl|hccl|xccl|cncl|hcom|allreduce|all_reduce|allgather|all_gather|"
    r"reducescatter|reduce_scatter|all_to_all|alltoall|sendrecv|c10d",
    re.IGNORECASE,
)
_HOST_SYNC_RE = re.compile(
    r"^(?:(?:cuda|cu|hip|xpu)(?:Stream|Device|Ctx|Event)Synchronize|"
    r"aclrtSynchronize(?:Stream|Device|Event))\b",
    re.IGNORECASE,
)
_HOST_LAUNCH_RE = re.compile(
    r"^(?:(?:cuda|cu|hip|zeCommandListAppend)LaunchKernel|cuLaunchKernelEx|aclrtLaunchKernel)",
    re.IGNORECASE,
)

# Check attention BEFORE gemm_matmul because FlashAttention C++ templates include
# `cutlass::bfloat16_t` / `cutlass::half_t` in their type parameters.
_ATTN_NAME_RE = re.compile(
    r"flash|fmha|sdpa|flex_attention|paged_attention|mla_|flash_mla|deltanet|"
    r"gated_delta|attention_forward|attention_backward|attn_fwd|attn_bwd",
    re.IGNORECASE,
)
_GEMM_NAME_RE = re.compile(
    r"nvjet|gemm|cublas|cutlass|rocblas|hipblas|matmul|bgemm|addmm|bmm|"
    r"xmma|wgmma|splitkreduce|deep_gemm|grouped_gemm",
    re.IGNORECASE,
)
_NORM_ROPE_LOSS_TRITON_RE = re.compile(
    r"triton|liger|quack|rms_norm|rmsnorm|layernorm|layer_norm|"
    r"rope|rotary|cross_entropy|swiglu|geglu|fused_linear",
    re.IGNORECASE,
)
_VEOMNI_STAGE_RE = re.compile(
    r"^veomni/(data_wait|forward_mb|backward_mb|forward_backward|clip_grad_norm|optimizer_step)$"
)
_VEOMNI_STAGE_ORDER = (
    "data_wait",
    "forward_backward",
    "forward_mb",
    "backward_mb",
    "clip_grad_norm",
    "optimizer_step",
)

_NON_DEVICE_CATS = frozenset(
    {
        "cpu_op",
        "python_function",
        "user_annotation",
        "gpu_user_annotation",
        "cpu_instant_event",
        "fwdbwd",
        "ac2g",
        "async_npu",
        "async_gpu",
        "overhead",
        "trace",
        "cann",
        "acl",
    }
)
_NPU_DEVICE_CATS = frozenset({"ai_core", "aicore", "ai_vector_core", "aicpu", "hccl"})
_TRACE_SUFFIXES = (
    ".pt.trace.json.gz",
    ".trace.json.gz",
    ".json.gz",
    ".pt.trace.json",
    ".trace.json",
    ".json",
)
_MAX_KERNEL_NAME_LEN = 120


@dataclass
class _KernelAgg:
    category: str
    collective: Optional[str] = None
    calls: int = 0
    total_us: float = 0.0
    max_us: float = 0.0

    def add(self, dur_us: float) -> None:
        self.calls += 1
        self.total_us += dur_us
        if dur_us > self.max_us:
            self.max_us = dur_us


def _merge_spans_us(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return sorted disjoint merged ``(start, end)`` spans in microseconds."""
    valid = [(float(s), float(e)) for s, e in intervals if e > s]
    if not valid:
        return []

    valid.sort(key=lambda iv: iv[0])
    merged: list[tuple[float, float]] = []
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def _intersect_merged_spans_us(
    spans_a: Sequence[tuple[float, float]],
    spans_b: Sequence[tuple[float, float]],
) -> float:
    """Return total overlap duration (in us) between two sorted disjoint span lists."""
    i = 0
    j = 0
    n = len(spans_a)
    m = len(spans_b)
    total = 0.0
    while i < n and j < m:
        s_a, e_a = spans_a[i]
        s_b, e_b = spans_b[j]
        lo = s_a if s_a > s_b else s_b
        hi = e_a if e_a < e_b else e_b
        if hi > lo:
            total += hi - lo
        if e_a <= e_b:
            i += 1
        else:
            j += 1
    return total


def merge_intervals_us(intervals: Sequence[tuple[float, float]]) -> float:
    """Return exact interval-union duration in microseconds in ``O(N log N)`` time.

    Non-positive intervals (``end <= start``) are ignored. Adjacent intervals
    (``next_start == cur_end``) and overlapping intervals are merged into one span.
    """
    return sum(e - s for s, e in _merge_spans_us(intervals))


def _resolve_trace_file(trace_path: str | os.PathLike[str]) -> Path:
    path = Path(trace_path)
    if path.is_dir():
        candidates = (
            path / "ASCEND_PROFILER_OUTPUT" / "trace_view.json",
            path / "ASCEND_PROFILER_OUTPUT" / "trace_view.json.gz",
            path / "trace_view.json",
            path / "trace_view.json.gz",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"No Chrome trace JSON found under directory: {trace_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Trace file does not exist: {trace_path}")
    return path


def _normalize_kernel_name(name: str) -> str:
    collapsed = " ".join(name.split())
    if len(collapsed) > _MAX_KERNEL_NAME_LEN:
        return collapsed[: _MAX_KERNEL_NAME_LEN - 3] + "..."
    return collapsed


def _classify_collective(name_l: str) -> str:
    if "allgather" in name_l or "all_gather" in name_l:
        return "all_gather"
    if "reducescatter" in name_l or "reduce_scatter" in name_l:
        return "reduce_scatter"
    if "allreduce" in name_l or "all_reduce" in name_l:
        return "all_reduce"
    if "alltoall" in name_l or "all_to_all" in name_l:
        return "all_to_all"
    if "send" in name_l or "recv" in name_l or "broadcast" in name_l:
        return "p2p_or_bcast"
    return "other_comm"


def _classify_compute_subcat(name: str) -> str:
    if _ATTN_NAME_RE.search(name):
        return "attention"
    if _GEMM_NAME_RE.search(name):
        return "gemm_matmul"
    if _NORM_ROPE_LOSS_TRITON_RE.search(name):
        return "norm_rope_loss_triton"
    return "elementwise_other"


def _pct(part_us: float, span_us: float) -> float:
    return round(100.0 * part_us / span_us, 4) if span_us > 0.0 else 0.0


def summarize_chrome_trace(
    trace_path: str | os.PathLike[str],
    *,
    top_k: int = 15,
) -> dict[str, Any]:
    """Parse a Chrome/Kineto or Ascend ``trace_view.json`` trace into interval-union metrics.

    Args:
        trace_path: Path to ``.json``, ``.json.gz``, or an Ascend profiler output directory.
        top_k: Maximum number of kernel groups to emit in ``top_kernels``.

    Returns:
        Structured dictionary with stream-overlap interval-union metrics, compute/comm
        sub-category breakdowns, top kernels, and host synchronization statistics.
    """
    resolved = _resolve_trace_file(trace_path)
    opener = gzip.open if resolved.name.endswith(".gz") else open
    with opener(resolved, "rt", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        events = payload
        device_props: list[dict[str, Any]] = []
    elif isinstance(payload, dict):
        events = payload.get("traceEvents", [])
        raw_props = payload.get("deviceProperties")
        device_props = raw_props if isinstance(raw_props, list) else []
    else:
        events = []
        device_props = []

    ascend_hw_pids: set[Any] = set()
    for ev in events:
        if isinstance(ev, dict) and ev.get("ph") == "M" and ev.get("name") == "process_name":
            args = ev.get("args")
            proc_name = str(args.get("name", "")).strip().lower() if isinstance(args, dict) else ""
            if proc_name == "ascend hardware":
                ascend_hw_pids.add(ev.get("pid"))

    cpu_step_intervals: list[tuple[float, float]] = []
    stage_intervals: dict[str, list[tuple[float, float]]] = {}
    compute_intervals: list[tuple[float, float]] = []
    comm_intervals: list[tuple[float, float]] = []
    memcpy_intervals: list[tuple[float, float]] = []

    kernel_aggs: dict[tuple[str, str], _KernelAgg] = {}
    compute_subcat_us: dict[str, float] = {
        "gemm_matmul": 0.0,
        "attention": 0.0,
        "norm_rope_loss_triton": 0.0,
        "elementwise_other": 0.0,
    }
    compute_subcat_calls: dict[str, int] = dict.fromkeys(compute_subcat_us, 0)
    comm_subcat_us: dict[str, float] = {}
    comm_subcat_calls: dict[str, int] = {}

    host_sync_calls = 0
    host_sync_total_us = 0.0
    kernel_launch_calls = 0
    kernel_launch_total_us = 0.0

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur = ev.get("dur")
        ts = ev.get("ts")
        if dur is None or ts is None:
            continue
        dur_f = float(dur)
        if dur_f <= 0.0:
            continue
        ts_f = float(ts)
        iv = (ts_f, ts_f + dur_f)

        cat_l = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        name_l = name.lower()

        if name.startswith("ProfilerStep#"):
            if cat_l != "gpu_user_annotation":
                cpu_step_intervals.append(iv)
            continue

        is_device_event = False
        if cat_l not in _NON_DEVICE_CATS and not cat_l.endswith(("_runtime", "_driver")):
            if (
                "kernel" in cat_l
                or "memcpy" in cat_l
                or "memset" in cat_l
                or cat_l in _NPU_DEVICE_CATS
                or ev.get("pid") in ascend_hw_pids
            ):
                is_device_event = True

        if not is_device_event:
            if cat_l in ("user_annotation", "cpu_op"):
                stage_match = _VEOMNI_STAGE_RE.match(name)
                if stage_match is not None:
                    stage_intervals.setdefault(stage_match.group(1), []).append(iv)
            if _HOST_SYNC_RE.search(name):
                host_sync_calls += 1
                host_sync_total_us += dur_f
            elif _HOST_LAUNCH_RE.search(name):
                kernel_launch_calls += 1
                kernel_launch_total_us += dur_f
            continue

        norm_name = _normalize_kernel_name(name or cat_l or "unknown_device_op")
        if "memcpy" in cat_l or "memset" in cat_l or name_l.startswith(("memcpy", "memset")):
            category = "memcpy_memset"
            collective = None
            memcpy_intervals.append(iv)
        elif _COMM_NAME_RE.search(name_l) or cat_l == "hccl":
            category = "comm"
            collective = _classify_collective(name_l)
            comm_intervals.append(iv)
            comm_subcat_us[collective] = comm_subcat_us.get(collective, 0.0) + dur_f
            comm_subcat_calls[collective] = comm_subcat_calls.get(collective, 0) + 1
        else:
            category = "compute"
            collective = None
            compute_intervals.append(iv)
            subcat = _classify_compute_subcat(name)
            compute_subcat_us[subcat] += dur_f
            compute_subcat_calls[subcat] += 1

        agg_key = (category, norm_name)
        agg = kernel_aggs.get(agg_key)
        if agg is None:
            agg = _KernelAgg(category=category, collective=collective)
            kernel_aggs[agg_key] = agg
        agg.add(dur_f)

    all_device_intervals = compute_intervals + comm_intervals + memcpy_intervals
    if cpu_step_intervals:
        trace_span_us = merge_intervals_us(cpu_step_intervals + all_device_intervals)
    elif all_device_intervals:
        min_s = min(s for s, _ in all_device_intervals)
        max_e = max(e for _, e in all_device_intervals)
        trace_span_us = max(0.0, max_e - min_s)
    else:
        trace_span_us = 0.0

    compute_spans = _merge_spans_us(compute_intervals)
    comm_spans = _merge_spans_us(comm_intervals)
    compute_comm_spans = _merge_spans_us(compute_intervals + comm_intervals)
    compute_union_us = sum(e - s for s, e in compute_spans)
    comm_union_us = sum(e - s for s, e in comm_spans)
    memcpy_memset_union_us = merge_intervals_us(memcpy_intervals)
    compute_comm_union_us = sum(e - s for s, e in compute_comm_spans)
    gpu_busy_us = merge_intervals_us(all_device_intervals)

    stage_breakdown: dict[str, dict[str, Any]] = {}
    if stage_intervals:
        for stage_name in _VEOMNI_STAGE_ORDER:
            raw_ivs = stage_intervals.get(stage_name)
            if not raw_ivs:
                continue
            merged_stage = _merge_spans_us(raw_ivs)
            wall_us = sum(e - s for s, e in merged_stage)
            stage_compute_us = _intersect_merged_spans_us(compute_spans, merged_stage)
            stage_comm_us = _intersect_merged_spans_us(comm_spans, merged_stage)
            stage_compute_comm_us = _intersect_merged_spans_us(compute_comm_spans, merged_stage)
            stage_comm_exposed_us = max(0.0, stage_compute_comm_us - stage_compute_us)
            stage_breakdown[stage_name] = {
                "calls": len(raw_ivs),
                "wall_ms": round(wall_us / 1000.0, 6),
                "pct_of_trace_span": _pct(wall_us, trace_span_us),
                "compute_union_ms": round(stage_compute_us / 1000.0, 6),
                "comm_union_ms": round(stage_comm_us / 1000.0, 6),
                "comm_exposed_ms": round(stage_comm_exposed_us / 1000.0, 6),
            }

    gpu_idle_exposed_us = max(0.0, trace_span_us - gpu_busy_us)
    comm_overlapped_us = max(0.0, compute_union_us + comm_union_us - compute_comm_union_us)
    comm_exposed_us = max(0.0, compute_comm_union_us - compute_union_us)
    memcpy_exposed_us = max(0.0, gpu_busy_us - compute_comm_union_us)

    total_raw_device_us = sum(agg.total_us for agg in kernel_aggs.values())
    total_raw_compute_us = sum(compute_subcat_us.values())
    total_raw_comm_us = sum(comm_subcat_us.values())

    compute_breakdown = {
        subcat: {
            "calls": compute_subcat_calls[subcat],
            "total_ms": round(raw_us / 1000.0, 6),
            "pct_of_compute_raw": _pct(raw_us, total_raw_compute_us),
        }
        for subcat, raw_us in compute_subcat_us.items()
    }
    comm_breakdown = {
        coll: {
            "calls": comm_subcat_calls[coll],
            "total_ms": round(raw_us / 1000.0, 6),
            "pct_of_comm_raw": _pct(raw_us, total_raw_comm_us),
        }
        for coll, raw_us in sorted(comm_subcat_us.items(), key=lambda kv: kv[1], reverse=True)
    }

    sorted_aggs = sorted(kernel_aggs.items(), key=lambda item: item[1].total_us, reverse=True)
    top_kernels = [
        {
            "name": norm_name,
            "category": agg.category,
            "calls": agg.calls,
            "total_ms": round(agg.total_us / 1000.0, 6),
            "mean_us": round(agg.total_us / agg.calls, 3),
            "max_us": round(agg.max_us, 3),
            "pct_of_raw_kernel_time": _pct(agg.total_us, total_raw_device_us),
        }
        for (_, norm_name), agg in sorted_aggs[: max(0, top_k)]
    ]

    comm_aggs = [(norm_name, agg) for (cat, norm_name), agg in sorted_aggs if cat == "comm"]
    top_comm_kernels = [
        {
            "name": norm_name,
            "category": "comm",
            "collective": agg.collective or "other_comm",
            "calls": agg.calls,
            "total_ms": round(agg.total_us / 1000.0, 6),
            "mean_us": round(agg.total_us / agg.calls, 3),
            "max_us": round(agg.max_us, 3),
            "pct_of_raw_kernel_time": _pct(agg.total_us, total_raw_device_us),
            "pct_of_comm_raw": _pct(agg.total_us, total_raw_comm_us),
        }
        for norm_name, agg in comm_aggs[:5]
    ]

    device_name = None
    if device_props and isinstance(device_props[0], dict):
        device_name = device_props[0].get("name")

    return {
        "schema_version": 1,
        "device_name": device_name,
        "profiled_steps_count": len(cpu_step_intervals),
        "device_events_count": len(all_device_intervals),
        "trace_span_us": round(trace_span_us, 3),
        "trace_span_ms": round(trace_span_us / 1000.0, 6),
        "gpu_busy_ms": round(gpu_busy_us / 1000.0, 6),
        "gpu_busy_pct": _pct(gpu_busy_us, trace_span_us),
        "gpu_idle_exposed_ms": round(gpu_idle_exposed_us / 1000.0, 6),
        "gpu_idle_exposed_pct": _pct(gpu_idle_exposed_us, trace_span_us),
        "compute_union_ms": round(compute_union_us / 1000.0, 6),
        "compute_pct": _pct(compute_union_us, trace_span_us),
        "comm_union_ms": round(comm_union_us / 1000.0, 6),
        "comm_pct": _pct(comm_union_us, trace_span_us),
        "comm_overlapped_ms": round(comm_overlapped_us / 1000.0, 6),
        "comm_overlap_ratio": round(comm_overlapped_us / comm_union_us, 6) if comm_union_us > 0.0 else 0.0,
        "comm_exposed_ms": round(comm_exposed_us / 1000.0, 6),
        "comm_exposed_pct": _pct(comm_exposed_us, trace_span_us),
        "memcpy_memset_union_ms": round(memcpy_memset_union_us / 1000.0, 6),
        "memcpy_memset_pct": _pct(memcpy_memset_union_us, trace_span_us),
        "memcpy_exposed_ms": round(memcpy_exposed_us / 1000.0, 6),
        "memcpy_exposed_pct": _pct(memcpy_exposed_us, trace_span_us),
        "host_sync_calls": host_sync_calls,
        "host_sync_total_ms": round(host_sync_total_us / 1000.0, 6),
        "kernel_launch_calls": kernel_launch_calls,
        "kernel_launch_total_ms": round(kernel_launch_total_us / 1000.0, 6),
        "compute_breakdown": compute_breakdown,
        "comm_breakdown": comm_breakdown,
        "stage_breakdown": stage_breakdown,
        "top_kernels": top_kernels,
        "top_comm_kernels": top_comm_kernels,
    }


def _strip_trace_stem(trace_path: Path) -> str:
    name = trace_path.name
    for suffix in _TRACE_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return trace_path.stem or "trace"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def export_profile_summary(
    trace_file: str,
    *,
    output_dir: Optional[str] = None,
    global_rank: int = 0,
    gpu_memory_file: Optional[str] = None,
) -> Optional[str]:
    """Summarize ``trace_file`` and write per-rank + ``profile_summary_latest.json`` artifacts.

    Returns ``None`` if ``trace_file`` does not exist on disk (for example in unit tests
    where ``export_chrome_trace`` is mocked).
    """
    if not trace_file or not os.path.exists(trace_file):
        return None

    trace_path = Path(trace_file)
    summary = summarize_chrome_trace(trace_path)
    summary["trace_file"] = str(trace_file)
    summary["global_rank"] = int(global_rank)
    if gpu_memory_file and os.path.isfile(gpu_memory_file):
        summary["gpu_memory_file"] = str(gpu_memory_file)
        summary["gpu_memory_file_size_bytes"] = os.path.getsize(gpu_memory_file)
    else:
        summary["gpu_memory_file"] = None
        summary["gpu_memory_file_size_bytes"] = None

    resolved_dir = Path(output_dir) if output_dir is not None else trace_path.resolve().parent
    resolved_dir.mkdir(parents=True, exist_ok=True)

    stem = _strip_trace_stem(trace_path)
    rank_prefix = f"veomni_rank{global_rank}_"
    if stem.startswith(rank_prefix):
        stem = stem[len(rank_prefix) :]
    summary_path = resolved_dir / f"profile_summary_rank{global_rank}_{stem}.json"
    _atomic_write_json(summary_path, summary)

    latest_path = resolved_dir / "profile_summary_latest.json"
    if global_rank == 0 or not latest_path.exists():
        _atomic_write_json(latest_path, summary)

    logger.info(f"Profiling summary saved at {summary_path}.")
    return str(summary_path)


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m veomni.utils.profile_summary",
        description="Compute stream-aware interval-union summary from a PyTorch/Ascend Chrome trace.",
    )
    parser.add_argument("trace_path", help="Path to .json, .pt.trace.json.gz, or Ascend profiler directory.")
    parser.add_argument("--out", default=None, help="Optional output JSON path.")
    parser.add_argument("--top-k", type=int, default=15, help="Number of top kernel groups to include (default: 15).")
    args = parser.parse_args(argv)

    summary = summarize_chrome_trace(args.trace_path, top_k=args.top_k)
    summary["trace_file"] = str(args.trace_path)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_path, summary)
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
