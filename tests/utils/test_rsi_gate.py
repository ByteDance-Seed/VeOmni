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

"""CPU unit tests for the quantitative RSI & regression gate comparator (`veomni.utils.rsi_gate`)."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils.rsi_gate import (
    build_markdown_summary,
    compare_runs,
)
from veomni.utils.rsi_gate import (
    main as rsi_gate_main,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _write_run_dir(
    run_dir: Path,
    *,
    manifest_overrides: Optional[Dict[str, Any]] = None,
    summary_overrides: Optional[Dict[str, Any]] = None,
    metrics_rows: Optional[List[Dict[str, Any]]] = None,
    profile_summary: Optional[Dict[str, Any]] = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "hardware": {
            "device_type": "accelerator",
            "device_name": "NVIDIA H20",
            "world_size": 4,
        },
        "model": {"model_type": "qwen3"},
        "batching": {"seed": 42},
    }
    if manifest_overrides:
        for k, v in manifest_overrides.items():
            if isinstance(v, dict) and isinstance(manifest.get(k), dict):
                manifest[k].update(v)
            else:
                manifest[k] = v

    summary: Dict[str, Any] = {
        "schema_version": 1,
        "status": "completed",
        "steady_state": {
            "step_time_s": {
                "p50": 4.67,
                "p90": 4.80,
                "p95": 4.82,
                "mean": 4.69,
                "min": 4.58,
                "max": 4.83,
                "cv": 0.02,
            },
            "tokens_per_s": {
                "p50": 7000.0,
                "p90": 7140.0,
                "p95": 7150.0,
                "mean": 6980.0,
                "min": 6770.0,
                "max": 7150.0,
                "cv": 0.02,
            },
        },
        "vram": {
            "vram_total_gb": 95.0,
            "allocator_allocated_max_gb": 39.2,
            "allocator_reserved_max_gb": 48.4,
            "device_used_max_gb": 51.8,
            "outside_allocator_max_gb": 3.4,
            "outside_allocator_leak_mb_per_step": 0.05,
            "true_headroom_min_gb": 43.2,
        },
        "host_memory": {
            "proc_rss_step1_gb": 2.12,
            "proc_rss_max_gb": 2.52,
            "proc_rss_growth_gb": 0.01,
            "proc_rss_steady_leak_mb_per_step": 0.02,
            "system_used_max_pct": 12.0,
        },
        "stability": {
            "nan_or_inf_steps": 0,
            "loss_spike_count": 0,
            "grad_norm_spike_count": 1,
            "steady_alloc_retries_total": 0,
            "steady_recompiles_total": 0,
            "steady_triton_compiles_total": 0,
            "max_straggler_ratio": 1.01,
            "adam_extreme_ratio_count_max": 0,
        },
        "nan_or_inf_steps": 0,
        "steady_alloc_retries_total": 0,
        "steady_recompiles_total": 0,
        "lifetime_max_reserved_gb": 48.4,
        "max_straggler_ratio": 1.01,
    }
    if summary_overrides:
        for k, v in summary_overrides.items():
            if isinstance(v, dict) and isinstance(summary.get(k), dict):
                merged = deepcopy(summary[k])
                for sk, sv in v.items():
                    if isinstance(sv, dict) and isinstance(merged.get(sk), dict):
                        merged[sk].update(sv)
                    else:
                        merged[sk] = sv
                summary[k] = merged
            else:
                summary[k] = v

    if metrics_rows is None:
        metrics_rows = [
            {"step": 1, "loss": 1.5000, "grad_norm": 5.000},
            {"step": 2, "loss": 1.4000, "grad_norm": 4.000},
            {"step": 3, "loss": 1.3000, "grad_norm": 3.000},
            {"step": 4, "loss": 1.2000, "grad_norm": 2.000},
        ]

    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(row) for row in metrics_rows) + "\n",
        encoding="utf-8",
    )
    if profile_summary is not None:
        traces_dir = run_dir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        (traces_dir / "profile_summary_latest.json").write_text(
            json.dumps(profile_summary, indent=2),
            encoding="utf-8",
        )
    return run_dir


def test_rsi_gate_throughput_win_keep_and_cli_output(tmp_path, capsys):
    base = _write_run_dir(
        tmp_path / "base",
        profile_summary={
            "compute_union_ms": 4000.0,
            "comm_exposed_ms": 500.0,
            "gpu_idle_exposed_ms": 170.0,
            "host_sync_total_ms": 80.0,
        },
    )
    # baseline cv=0.02 => threshold is max(2%, 2*2%) = 4.0%. Candidate achieves ~8% speedup + ~8.7% tokens/s gain.
    cand = _write_run_dir(
        tmp_path / "cand",
        summary_overrides={
            "steady_state": {
                "step_time_s": {"p50": 4.30, "p95": 4.45},
                "tokens_per_s": {"p50": 7600.0},
            }
        },
        profile_summary={
            "compute_union_ms": 3950.0,
            "comm_exposed_ms": 250.0,
            "gpu_idle_exposed_ms": 100.0,
            "host_sync_total_ms": 15.0,
        },
    )
    out_file = tmp_path / "cand" / "gate_verdict.json"
    rc = rsi_gate_main([str(base), str(cand), "--mode", "rsi", "--strict-math", "--output", str(out_file)])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert "KEEP" in stdout
    assert "Profiler Summary Delta" in stdout
    assert out_file.is_file()
    verdict = json.loads(out_file.read_text(encoding="utf-8"))
    assert verdict["verdict"] == "KEEP"
    assert verdict["passed"] is True
    assert verdict["win_summary"]["throughput_win"] is True
    assert verdict["failed_guardrails"] == []


def test_rsi_gate_noise_floor_and_token_spoof_reverted(tmp_path):
    base = _write_run_dir(tmp_path / "base")
    # Only 2.5% speedup when 2 * baseline.cv = 4.0% => below noise floor -> REVERT
    cand_noisy = _write_run_dir(
        tmp_path / "cand_noisy",
        summary_overrides={
            "steady_state": {
                "step_time_s": {"p50": 4.55, "p95": 4.70},
                "tokens_per_s": {"p50": 7180.0},
            }
        },
    )
    res_noisy = compare_runs(base, cand_noisy, mode="rsi")
    assert res_noisy["verdict"] == "REVERT"
    assert res_noisy["win_summary"]["guardrails_passed"] is True
    assert res_noisy["win_summary"]["throughput_win"] is False

    # Faster step_time_s (10%) but tokens_per_s unchanged (fewer tokens per step) -> REVERT
    cand_spoof = _write_run_dir(
        tmp_path / "cand_spoof",
        summary_overrides={
            "steady_state": {
                "step_time_s": {"p50": 4.20, "p95": 4.35},
                "tokens_per_s": {"p50": 7010.0},
            }
        },
    )
    res_spoof = compare_runs(base, cand_spoof, mode="rsi")
    assert res_spoof["verdict"] == "REVERT"
    assert res_spoof["win_summary"]["throughput_win"] is False


def test_rsi_gate_vram_win_keep_and_regression_mode(tmp_path):
    base = _write_run_dir(tmp_path / "base")
    # Saves 4.8 GiB (> max(1 GiB, 3% of 51.8 = 1.55 GiB)) with neutral throughput (+0.2% p50, +0.4% p95)
    cand_vram = _write_run_dir(
        tmp_path / "cand_vram",
        summary_overrides={
            "steady_state": {
                "step_time_s": {"p50": 4.68, "p95": 4.84},
            },
            "vram": {
                "device_used_max_gb": 47.0,
                "allocator_reserved_max_gb": 43.6,
            },
        },
    )
    res_vram = compare_runs(base, cand_vram, mode="rsi")
    assert res_vram["verdict"] == "KEEP"
    assert res_vram["win_summary"]["vram_win"] is True

    # Identical candidate fails RSI mode (no win) but passes regression mode
    cand_same = _write_run_dir(tmp_path / "cand_same")
    assert compare_runs(base, cand_same, mode="rsi")["verdict"] == "REVERT"
    assert compare_runs(base, cand_same, mode="regression")["verdict"] == "PASS"

    # Regression mode fails on 6% slowdown
    cand_slow = _write_run_dir(
        tmp_path / "cand_slow",
        summary_overrides={"steady_state": {"step_time_s": {"p50": 4.96, "p95": 5.10}}},
    )
    res_slow = compare_runs(base, cand_slow, mode="regression")
    assert res_slow["verdict"] == "FAIL"
    assert "step_time_p50_non_regression" in res_slow["failed_guardrails"]


def test_rsi_gate_manifest_and_four_pillar_guardrails(tmp_path):
    base = _write_run_dir(tmp_path / "base")

    # 1. Manifest incompatibility (seed mismatch)
    cand_seed = _write_run_dir(
        tmp_path / "cand_seed",
        manifest_overrides={"batching": {"seed": 99}},
        summary_overrides={
            "steady_state": {"step_time_s": {"p50": 4.00, "p95": 4.10}, "tokens_per_s": {"p50": 8000.0}}
        },
    )
    res_seed = compare_runs(base, cand_seed, mode="rsi")
    assert res_seed["verdict"] == "REVERT"
    assert "batching.seed" in res_seed["failed_guardrails"]

    # 2. Strict-math vs relaxed BF16 kernel tolerances
    cand_bf16 = _write_run_dir(
        tmp_path / "cand_bf16",
        metrics_rows=[
            {"step": 1, "loss": 1.5030, "grad_norm": 5.050},
            {"step": 2, "loss": 1.4025, "grad_norm": 4.040},
            {"step": 3, "loss": 1.3020, "grad_norm": 3.030},
            {"step": 4, "loss": 1.2020, "grad_norm": 2.020},
        ],
        summary_overrides={
            "steady_state": {"step_time_s": {"p50": 4.20, "p95": 4.35}, "tokens_per_s": {"p50": 7800.0}}
        },
    )
    assert compare_runs(base, cand_bf16, mode="rsi", strict_math=False)["verdict"] == "KEEP"
    res_strict = compare_runs(base, cand_bf16, mode="rsi", strict_math=True)
    assert res_strict["verdict"] == "REVERT"
    assert "stepwise_loss_parity" in res_strict["failed_guardrails"]
    assert "stepwise_grad_norm_parity" in res_strict["failed_guardrails"]

    # 3. Multiple guardrail violations across all 4 pillars
    cand_bad = _write_run_dir(
        tmp_path / "cand_bad",
        summary_overrides={
            "steady_state": {"step_time_s": {"p50": 4.20, "p95": 5.20}, "tokens_per_s": {"p50": 7800.0}},
            "vram": {
                "device_used_max_gb": 54.0,
                "outside_allocator_max_gb": 4.5,
                "outside_allocator_leak_mb_per_step": 2.5,
            },
            "host_memory": {
                "proc_rss_max_gb": 8.0,
                "proc_rss_steady_leak_mb_per_step": 8.0,
                "system_used_max_pct": 95.0,
            },
            "stability": {
                "nan_or_inf_steps": 1,
                "loss_spike_count": 2,
                "grad_norm_spike_count": 3,
                "adam_extreme_ratio_count_max": 4,
                "steady_alloc_retries_total": 1,
                "steady_recompiles_total": 2,
                "steady_triton_compiles_total": 3,
                "max_straggler_ratio": 1.25,
            },
        },
    )
    res_bad = compare_runs(base, cand_bad, mode="rsi")
    assert res_bad["verdict"] == "REVERT"
    expected_failures = {
        "nan_or_inf_steps",
        "loss_spike_count",
        "grad_norm_spike_count",
        "adam_extreme_ratio_count_max",
        "steady_alloc_retries_total",
        "steady_recompiles_total",
        "steady_triton_compiles_total",
        "max_straggler_ratio",
        "vram.device_used_max_gb",
        "outside_allocator_max_gb",
        "outside_allocator_leak_mb_per_step",
        "proc_rss_max_gb",
        "system_used_max_pct",
        "proc_rss_steady_leak_mb_per_step",
        "step_time_p95_delta_pct",
        "step_time_p95_p50_ratio",
    }
    assert expected_failures.issubset(set(res_bad["failed_guardrails"]))
    md = build_markdown_summary(res_bad)
    assert "## RSI Gate Verdict: **REVERT**" in md
    assert rsi_gate_main([str(base), str(cand_bad), "--mode", "rsi"]) == 1


def test_rsi_gate_global_batch_size_strict_alignment_measured_tps_and_attempt_checks(tmp_path):
    base = _write_run_dir(
        tmp_path / "base",
        manifest_overrides={"batching": {"global_batch_size": 64}},
        summary_overrides={"total_steps": 4},
    )

    # 1. Fixed-batch comparison rejects global_batch_size mismatch; explicit flag allows work-normalized comparison.
    cand_gbs = _write_run_dir(
        tmp_path / "cand_gbs",
        manifest_overrides={"batching": {"global_batch_size": 32}},
        summary_overrides={
            "total_steps": 4,
            "steady_state": {"step_time_s": {"p50": 4.20, "p95": 4.35}, "tokens_per_s": {"p50": 7600.0}},
        },
    )
    res_gbs_reject = compare_runs(base, cand_gbs, mode="rsi")
    assert res_gbs_reject["verdict"] == "REVERT"
    assert "batching.global_batch_size" in res_gbs_reject["failed_guardrails"]
    res_gbs_allow = compare_runs(base, cand_gbs, mode="rsi", allow_batch_size_change=True)
    assert res_gbs_allow["verdict"] == "KEEP"

    # 2. Strict-math requires full step alignment (partial overlap and loss_last_5 fallback must FAIL).
    cand_extra_steps = _write_run_dir(
        tmp_path / "cand_extra_steps",
        manifest_overrides={"batching": {"global_batch_size": 64}},
        summary_overrides={
            "total_steps": 5,
            "steady_state": {"step_time_s": {"p50": 4.20, "p95": 4.35}, "tokens_per_s": {"p50": 7600.0}},
        },
        metrics_rows=[
            {"step": 1, "loss": 1.5000, "grad_norm": 5.000},
            {"step": 2, "loss": 1.4000, "grad_norm": 4.000},
            {"step": 3, "loss": 1.3000, "grad_norm": 3.000},
            {"step": 4, "loss": 1.2000, "grad_norm": 2.000},
            {"step": 5, "loss": 9.9000, "grad_norm": 99.000},
        ],
    )
    res_partial = compare_runs(base, cand_extra_steps, mode="rsi", strict_math=True)
    assert res_partial["verdict"] == "REVERT"
    assert "stepwise_loss_parity" in res_partial["failed_guardrails"]
    assert "stepwise_grad_norm_parity" in res_partial["failed_guardrails"]

    # 3. Missing tokens_per_s.p50 must NOT declare a throughput win, while VRAM win still passes.
    base_no_tps = _write_run_dir(
        tmp_path / "base_no_tps",
        manifest_overrides={"batching": {"global_batch_size": 64}},
        summary_overrides={"steady_state": {"tokens_per_s": {"p50": None}}},
    )
    cand_no_tps = _write_run_dir(
        tmp_path / "cand_no_tps",
        manifest_overrides={"batching": {"global_batch_size": 64}},
        summary_overrides={"steady_state": {"step_time_s": {"p50": 4.20, "p95": 4.35}, "tokens_per_s": {"p50": None}}},
    )
    res_no_tps = compare_runs(base_no_tps, cand_no_tps, mode="rsi")
    assert res_no_tps["verdict"] == "REVERT"
    assert res_no_tps["win_summary"]["throughput_win"] is False

    cand_no_tps_vram = _write_run_dir(
        tmp_path / "cand_no_tps_vram",
        manifest_overrides={"batching": {"global_batch_size": 64}},
        summary_overrides={
            "steady_state": {"step_time_s": {"p50": 4.68, "p95": 4.84}, "tokens_per_s": {"p50": None}},
            "vram": {"device_used_max_gb": 47.0, "allocator_reserved_max_gb": 43.6},
        },
    )
    res_no_tps_vram = compare_runs(base_no_tps, cand_no_tps_vram, mode="rsi")
    assert res_no_tps_vram["verdict"] == "KEEP"
    assert res_no_tps_vram["win_summary"]["vram_win"] is True

    # 4. Stale summary (attempt_id mismatch) and incomplete artifacts fail guardrails.
    cand_stale = _write_run_dir(
        tmp_path / "cand_stale",
        manifest_overrides={"attempt_id": "new_attempt", "batching": {"global_batch_size": 64}},
        summary_overrides={
            "attempt_id": "old_attempt",
            "artifacts_incomplete": True,
            "steady_state": {"step_time_s": {"p50": 4.20, "p95": 4.35}, "tokens_per_s": {"p50": 7600.0}},
        },
    )
    res_stale = compare_runs(base, cand_stale, mode="rsi")
    assert res_stale["verdict"] == "REVERT"
    assert "attempt_id_consistency" in res_stale["failed_guardrails"]
    assert "artifacts_complete" in res_stale["failed_guardrails"]
