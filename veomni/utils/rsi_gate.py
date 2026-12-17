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

"""Quantitative RSI & performance-regression gate comparator over VeOmni native telemetry.

Usage:
    python3 -m veomni.utils.rsi_gate <baseline_dir> <candidate_dir> \\
        [--mode rsi|regression] [--strict-math] [--output <gate_verdict.json>]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


DEFAULT_RSI_TOLERANCES: Dict[str, float] = {
    # Pillar 1: Correctness & numerical stability
    "strict_loss_abs_tol": 1e-4,
    "relaxed_loss_rel_tol": 1e-2,
    "strict_grad_norm_rel_tol": 1e-3,
    "relaxed_grad_norm_rel_tol": 2.5e-2,
    # Pillar 2: Runtime hygiene
    "max_straggler_ratio_floor": 1.08,
    "max_straggler_ratio_delta": 0.02,
    # Pillar 3: VRAM & outside-allocator memory
    "max_vram_increase_gb": 1.0,
    "max_outside_allocator_increase_gb": 0.50,
    "max_outside_allocator_leak_mb_per_step": 1.0,
    # Pillar 4: Host memory & tail latency
    "max_proc_rss_increase_gb": 4.0,
    "max_system_mem_used_pct": 90.0,
    "max_proc_rss_leak_mb_per_step": 5.0,
    "max_p95_regression_pct": 2.5,
    "max_p95_p50_ratio_floor": 1.10,
    "max_p95_p50_ratio_delta": 0.03,
    # RSI win criteria
    "rsi_min_speedup_pct": 2.0,
    "rsi_cv_multiplier": 2.0,
    "rsi_min_vram_win_gb": 1.0,
    "rsi_min_vram_win_pct": 3.0,
    "rsi_vram_win_max_p50_regression_pct": 0.5,
    "rsi_vram_win_max_p95_regression_pct": 1.5,
    # Regression-mode throughput non-regression
    "regression_max_p50_regression_pct": 2.0,
}


def _finite(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _get_nested(mapping: Optional[Mapping[str, Any]], *path: str) -> Any:
    cur: Any = mapping
    for key in path:
        if not isinstance(cur, Mapping) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _read_json_optional(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else None


def _read_jsonl_optional(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                records.append(item)
    return records


def load_run_artifacts(run_dir: Path) -> Dict[str, Any]:
    """Load `run_manifest.json`, `run_summary.json`, `metrics.jsonl`, and optional profiler summary."""
    summary_path = run_dir / "run_summary.json"
    summary = _read_json_optional(summary_path)
    if summary is None:
        raise FileNotFoundError(f"Required telemetry artifact not found: {summary_path}")

    manifest = _read_json_optional(run_dir / "run_manifest.json")
    metrics = _read_jsonl_optional(run_dir / "metrics.jsonl")
    profile_summary = _read_json_optional(run_dir / "traces" / "profile_summary_latest.json")
    if profile_summary is None:
        profile_summary = _read_json_optional(run_dir / "profile_summary_latest.json")

    return {
        "dir": str(run_dir),
        "manifest": manifest,
        "summary": summary,
        "metrics": metrics,
        "profile_summary": profile_summary,
    }


def _check_entry(
    pillar: str,
    name: str,
    status: str,
    *,
    baseline: Any = None,
    candidate: Any = None,
    delta: Any = None,
    threshold: str = "",
    detail: str = "",
) -> Dict[str, Any]:
    return {
        "pillar": pillar,
        "name": name,
        "status": status,  # "PASS", "FAIL", "SKIP"
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "threshold": threshold,
        "detail": detail,
    }


def validate_manifest_compatibility(
    base_manifest: Optional[Mapping[str, Any]],
    cand_manifest: Optional[Mapping[str, Any]],
    *,
    allow_batch_size_change: bool = False,
) -> List[Dict[str, Any]]:
    """Verify baseline and candidate runs share identical hardware, world size, model type, batching, and seed."""
    checks: List[Dict[str, Any]] = []
    if base_manifest is None or cand_manifest is None:
        checks.append(
            _check_entry(
                "compatibility",
                "manifest_present",
                "SKIP",
                baseline=base_manifest is not None,
                candidate=cand_manifest is not None,
                threshold="both manifests present",
                detail="One or both run_manifest.json files are missing; skipped manifest compatibility checks.",
            )
        )
        return checks

    compat_fields: List[Tuple[str, Tuple[str, ...]]] = [
        ("hardware.device_type", ("hardware", "device_type")),
        ("hardware.device_name", ("hardware", "device_name")),
        ("hardware.world_size", ("hardware", "world_size")),
        ("model.model_type", ("model", "model_type")),
        ("batching.seed", ("batching", "seed")),
    ]
    if not allow_batch_size_change:
        compat_fields.append(("batching.global_batch_size", ("batching", "global_batch_size")))

    for label, path in compat_fields:
        bval = _get_nested(base_manifest, *path)
        cval = _get_nested(cand_manifest, *path)
        if bval is None or cval is None:
            checks.append(
                _check_entry(
                    "compatibility",
                    label,
                    "SKIP",
                    baseline=bval,
                    candidate=cval,
                    threshold="equal",
                )
            )
        elif bval == cval:
            checks.append(
                _check_entry(
                    "compatibility",
                    label,
                    "PASS",
                    baseline=bval,
                    candidate=cval,
                    threshold="equal",
                )
            )
        else:
            checks.append(
                _check_entry(
                    "compatibility",
                    label,
                    "FAIL",
                    baseline=bval,
                    candidate=cval,
                    threshold="equal",
                    detail=f"Mismatch on {label}: baseline={bval!r} vs candidate={cval!r}",
                )
            )
    return checks


def _filter_records_for_attempt(
    records: List[Dict[str, Any]],
    summary: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Filter step records to the summary's attempt (preserving any earlier resumed prefix steps)."""
    attempt_id = summary.get("attempt_id")
    if not attempt_id:
        return records
    tagged_steps = [
        rec.get("step") for rec in records if rec.get("attempt_id") == attempt_id and isinstance(rec.get("step"), int)
    ]
    if not tagged_steps:
        return [rec for rec in records if not rec.get("attempt_id")]
    min_attempt_step = min(tagged_steps)
    return [
        rec
        for rec in records
        if rec.get("attempt_id") == attempt_id or (isinstance(rec.get("step"), int) and rec["step"] < min_attempt_step)
    ]


def _extract_step_map(records: List[Dict[str, Any]], key: str) -> Dict[int, float]:
    step_map: Dict[int, float] = {}
    for rec in records:
        step = rec.get("step")
        val = _finite(rec.get(key))
        if isinstance(step, int) and val is not None:
            step_map[step] = val
    return step_map


def _align_step_series(
    base_records: List[Dict[str, Any]],
    cand_records: List[Dict[str, Any]],
    key: str,
) -> List[Tuple[int, float, float]]:
    base_map = _extract_step_map(base_records, key)
    cand_map = _extract_step_map(cand_records, key)
    common_steps = sorted(set(base_map) & set(cand_map))
    return [(step, base_map[step], cand_map[step]) for step in common_steps]


def _resolve_vram_pair(
    base_summary: Mapping[str, Any], cand_summary: Mapping[str, Any]
) -> Tuple[str, Optional[float], Optional[float]]:
    """Select apples-to-apples primary VRAM metric (driver device_used if available on both, else reserved)."""
    b_dev = _finite(_get_nested(base_summary, "vram", "device_used_max_gb"))
    if b_dev is None:
        b_dev = _finite(base_summary.get("device_used_max_gb"))
    c_dev = _finite(_get_nested(cand_summary, "vram", "device_used_max_gb"))
    if c_dev is None:
        c_dev = _finite(cand_summary.get("device_used_max_gb"))
    if b_dev is not None and c_dev is not None:
        return "vram.device_used_max_gb", b_dev, c_dev

    b_res = _finite(_get_nested(base_summary, "vram", "allocator_reserved_max_gb"))
    if b_res is None:
        b_res = _finite(base_summary.get("lifetime_max_reserved_gb"))
    c_res = _finite(_get_nested(cand_summary, "vram", "allocator_reserved_max_gb"))
    if c_res is None:
        c_res = _finite(cand_summary.get("lifetime_max_reserved_gb"))
    return "vram.allocator_reserved_max_gb", b_res, c_res


def _resolve_stability_val(summary: Mapping[str, Any], key: str, top_level_fallback: Optional[str] = None) -> Any:
    val = _get_nested(summary, "stability", key)
    if val is not None:
        return val
    if top_level_fallback is not None:
        return summary.get(top_level_fallback)
    return summary.get(key)


def compare_runs(
    baseline_dir: str | Path,
    candidate_dir: str | Path,
    *,
    mode: str = "rsi",
    strict_math: bool = False,
    allow_batch_size_change: bool = False,
    tolerances: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Compare candidate telemetry against baseline across all 4 guardrail pillars and win criteria."""
    if mode not in ("rsi", "regression"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'rsi' or 'regression'.")

    tol = dict(DEFAULT_RSI_TOLERANCES)
    if tolerances:
        tol.update({k: float(v) for k, v in tolerances.items()})

    base_art = load_run_artifacts(Path(baseline_dir))
    cand_art = load_run_artifacts(Path(candidate_dir))
    base_sum = base_art["summary"]
    cand_sum = cand_art["summary"]
    base_metrics = _filter_records_for_attempt(base_art["metrics"], base_sum)
    cand_metrics = _filter_records_for_attempt(cand_art["metrics"], cand_sum)

    checks: List[Dict[str, Any]] = []
    checks.extend(
        validate_manifest_compatibility(
            base_art["manifest"],
            cand_art["manifest"],
            allow_batch_size_change=allow_batch_size_change,
        )
    )

    # Verify manifest and summary belong to the same attempt and artifacts are complete.
    cand_manifest = cand_art["manifest"]
    cand_manifest_attempt = cand_manifest.get("attempt_id") if isinstance(cand_manifest, Mapping) else None
    cand_summary_attempt = cand_sum.get("attempt_id")
    if cand_manifest_attempt and cand_summary_attempt and cand_manifest_attempt != cand_summary_attempt:
        checks.append(
            _check_entry(
                "correctness",
                "attempt_id_consistency",
                "FAIL",
                baseline=cand_manifest_attempt,
                candidate=cand_summary_attempt,
                threshold="manifest.attempt_id == summary.attempt_id",
                detail=(
                    f"Candidate run_manifest.json attempt_id={cand_manifest_attempt!r} does not match "
                    f"run_summary.json attempt_id={cand_summary_attempt!r} (stale summary from a prior attempt)."
                ),
            )
        )
    if cand_sum.get("artifacts_incomplete"):
        checks.append(
            _check_entry(
                "correctness",
                "artifacts_complete",
                "FAIL",
                candidate=False,
                threshold="artifacts_incomplete == false",
                detail="Candidate telemetry reported an I/O error while writing run artifacts.",
            )
        )

    # Pillar 1: Correctness, Spikes & Adam Invariants
    cand_status = cand_sum.get("status")
    checks.append(
        _check_entry(
            "correctness",
            "run_status",
            "PASS" if cand_status == "completed" else "FAIL",
            baseline=base_sum.get("status"),
            candidate=cand_status,
            threshold="completed",
        )
    )

    base_nan = _finite(_resolve_stability_val(base_sum, "nan_or_inf_steps", "nan_or_inf_steps"))
    cand_nan = _finite(_resolve_stability_val(cand_sum, "nan_or_inf_steps", "nan_or_inf_steps"))
    checks.append(
        _check_entry(
            "correctness",
            "nan_or_inf_steps",
            "PASS" if (cand_nan is not None and int(cand_nan) == 0) else "FAIL",
            baseline=int(base_nan) if base_nan is not None else None,
            candidate=int(cand_nan) if cand_nan is not None else None,
            delta=(int(cand_nan - base_nan) if cand_nan is not None and base_nan is not None else None),
            threshold="== 0",
        )
    )

    # Stepwise loss parity
    base_loss_map = _extract_step_map(base_metrics, "loss")
    cand_loss_map = _extract_step_map(cand_metrics, "loss")
    common_loss_steps = sorted(set(base_loss_map) & set(cand_loss_map))
    loss_pairs = [(step, base_loss_map[step], cand_loss_map[step]) for step in common_loss_steps]
    loss_coverage_error: Optional[str] = None
    if strict_math:
        base_expected = base_sum.get("total_steps")
        cand_expected = cand_sum.get("total_steps")
        if not base_loss_map or not cand_loss_map:
            loss_coverage_error = "Strict-math mode requires complete per-step loss records in metrics.jsonl."
        elif set(base_loss_map) != set(cand_loss_map):
            loss_coverage_error = (
                f"Strict-math step mismatch: baseline has {len(base_loss_map)} steps, "
                f"candidate has {len(cand_loss_map)} steps ({len(common_loss_steps)} overlapping)."
            )
        elif isinstance(base_expected, int) and base_expected > 0 and len(base_loss_map) != base_expected:
            loss_coverage_error = (
                f"Baseline metrics.jsonl has {len(base_loss_map)} loss steps vs summary total_steps={base_expected}."
            )
        elif isinstance(cand_expected, int) and cand_expected > 0 and len(cand_loss_map) != cand_expected:
            loss_coverage_error = (
                f"Candidate metrics.jsonl has {len(cand_loss_map)} loss steps vs summary total_steps={cand_expected}."
            )
    elif not loss_pairs:
        b_l5 = base_sum.get("loss_last_5") or []
        c_l5 = cand_sum.get("loss_last_5") or []
        if isinstance(b_l5, list) and isinstance(c_l5, list) and len(b_l5) == len(c_l5) and b_l5:
            loss_pairs = [
                (idx + 1, float(bv), float(cv))
                for idx, (bv, cv) in enumerate(zip(b_l5, c_l5))
                if _finite(bv) is not None and _finite(cv) is not None
            ]

    if loss_coverage_error is not None:
        checks.append(
            _check_entry(
                "correctness",
                "stepwise_loss_parity",
                "FAIL",
                baseline=len(base_loss_map),
                candidate=len(cand_loss_map),
                threshold=f"full step alignment & max |Δloss| <= {tol['strict_loss_abs_tol']:.1e}",
                detail=loss_coverage_error,
            )
        )
    elif loss_pairs:
        max_abs_loss = max(abs(c - b) for _, b, c in loss_pairs)
        max_rel_loss = max(abs(c - b) / max(abs(b), 1e-4) for _, b, c in loss_pairs)
        _, b_last, c_last = loss_pairs[-1]
        last_upward_rel = (c_last - b_last) / max(abs(b_last), 1e-4)
        if strict_math:
            loss_ok = max_abs_loss <= tol["strict_loss_abs_tol"]
            loss_thresh = f"max |Δloss| <= {tol['strict_loss_abs_tol']:.1e}"
            loss_delta = max_abs_loss
        else:
            loss_ok = max_rel_loss <= tol["relaxed_loss_rel_tol"] and last_upward_rel <= tol["relaxed_loss_rel_tol"]
            loss_thresh = f"max |Δloss|/|loss| <= {tol['relaxed_loss_rel_tol']:.2%}"
            loss_delta = max_rel_loss
        checks.append(
            _check_entry(
                "correctness",
                "stepwise_loss_parity",
                "PASS" if loss_ok else "FAIL",
                baseline=round(b_last, 6),
                candidate=round(c_last, 6),
                delta=round(loss_delta, 6),
                threshold=loss_thresh,
                detail=f"{len(loss_pairs)} aligned steps; max_abs={max_abs_loss:.3e}, max_rel={max_rel_loss:.3e}",
            )
        )
    else:
        checks.append(
            _check_entry(
                "correctness",
                "stepwise_loss_parity",
                "SKIP",
                threshold="aligned stepwise loss",
                detail="No aligned loss series found in metrics.jsonl or run_summary.json.",
            )
        )

    # Stepwise grad_norm parity
    base_gn_map = _extract_step_map(base_metrics, "grad_norm")
    cand_gn_map = _extract_step_map(cand_metrics, "grad_norm")
    common_gn_steps = sorted(set(base_gn_map) & set(cand_gn_map))
    gn_pairs = [(step, base_gn_map[step], cand_gn_map[step]) for step in common_gn_steps]
    gn_coverage_error: Optional[str] = None
    if strict_math:
        if not base_gn_map or not cand_gn_map:
            gn_coverage_error = "Strict-math mode requires complete per-step grad_norm records in metrics.jsonl."
        elif set(base_gn_map) != set(cand_gn_map):
            gn_coverage_error = (
                f"Strict-math grad_norm step mismatch: baseline has {len(base_gn_map)} steps, "
                f"candidate has {len(cand_gn_map)} steps ({len(common_gn_steps)} overlapping)."
            )
        elif base_loss_map and set(base_gn_map) != set(base_loss_map):
            gn_coverage_error = (
                f"Strict-math grad_norm steps ({len(base_gn_map)}) do not cover all loss steps ({len(base_loss_map)})."
            )

    if gn_coverage_error is not None:
        checks.append(
            _check_entry(
                "correctness",
                "stepwise_grad_norm_parity",
                "FAIL",
                baseline=len(base_gn_map),
                candidate=len(cand_gn_map),
                threshold=f"full step alignment & max rel Δ <= {tol['strict_grad_norm_rel_tol']:.2%}",
                detail=gn_coverage_error,
            )
        )
    elif gn_pairs:
        max_rel_gn = max(abs(c - b) / max(abs(b), 1e-6) for _, b, c in gn_pairs)
        gn_tol = tol["strict_grad_norm_rel_tol"] if strict_math else tol["relaxed_grad_norm_rel_tol"]
        checks.append(
            _check_entry(
                "correctness",
                "stepwise_grad_norm_parity",
                "PASS" if max_rel_gn <= gn_tol else "FAIL",
                baseline=round(gn_pairs[-1][1], 6),
                candidate=round(gn_pairs[-1][2], 6),
                delta=round(max_rel_gn, 6),
                threshold=f"max rel Δ <= {gn_tol:.2%}",
                detail=f"{len(gn_pairs)} aligned steps",
            )
        )
    else:
        checks.append(
            _check_entry(
                "correctness",
                "stepwise_grad_norm_parity",
                "SKIP",
                threshold="aligned stepwise grad_norm",
            )
        )

    # Spike counts
    for spike_key in ("loss_spike_count", "grad_norm_spike_count"):
        b_sp = _finite(_resolve_stability_val(base_sum, spike_key))
        c_sp = _finite(_resolve_stability_val(cand_sum, spike_key))
        if b_sp is not None and c_sp is not None:
            checks.append(
                _check_entry(
                    "correctness",
                    spike_key,
                    "PASS" if int(c_sp) <= int(b_sp) else "FAIL",
                    baseline=int(b_sp),
                    candidate=int(c_sp),
                    delta=int(c_sp - b_sp),
                    threshold="<= baseline",
                )
            )
        else:
            checks.append(
                _check_entry("correctness", spike_key, "SKIP", baseline=b_sp, candidate=c_sp, threshold="<= baseline")
            )

    # Adam extreme ratio invariant (when diagnostic_interval > 0)
    b_adam = _finite(_resolve_stability_val(base_sum, "adam_extreme_ratio_count_max"))
    c_adam = _finite(_resolve_stability_val(cand_sum, "adam_extreme_ratio_count_max"))
    if c_adam is not None:
        checks.append(
            _check_entry(
                "correctness",
                "adam_extreme_ratio_count_max",
                "PASS" if int(c_adam) == 0 else "FAIL",
                baseline=int(b_adam) if b_adam is not None else None,
                candidate=int(c_adam),
                threshold="== 0",
            )
        )
    else:
        checks.append(_check_entry("correctness", "adam_extreme_ratio_count_max", "SKIP", threshold="== 0"))

    # Pillar 2: Runtime Hygiene (retries, recompiles, Triton, stragglers)
    for zero_key in ("steady_alloc_retries_total", "steady_recompiles_total", "steady_triton_compiles_total"):
        b_val = _finite(_resolve_stability_val(base_sum, zero_key, zero_key))
        c_val = _finite(_resolve_stability_val(cand_sum, zero_key, zero_key))
        if c_val is not None:
            checks.append(
                _check_entry(
                    "hygiene",
                    zero_key,
                    "PASS" if int(c_val) == 0 else "FAIL",
                    baseline=int(b_val) if b_val is not None else None,
                    candidate=int(c_val),
                    delta=(int(c_val - b_val) if b_val is not None else None),
                    threshold="== 0",
                )
            )
        else:
            checks.append(_check_entry("hygiene", zero_key, "SKIP", threshold="== 0"))

    b_strag = _finite(_resolve_stability_val(base_sum, "max_straggler_ratio", "max_straggler_ratio"))
    c_strag = _finite(_resolve_stability_val(cand_sum, "max_straggler_ratio", "max_straggler_ratio"))
    if c_strag is not None:
        strag_limit = max(
            tol["max_straggler_ratio_floor"],
            (b_strag + tol["max_straggler_ratio_delta"]) if b_strag is not None else tol["max_straggler_ratio_floor"],
        )
        checks.append(
            _check_entry(
                "hygiene",
                "max_straggler_ratio",
                "PASS" if c_strag <= strag_limit else "FAIL",
                baseline=round(b_strag, 4) if b_strag is not None else None,
                candidate=round(c_strag, 4),
                delta=round(c_strag - b_strag, 4) if b_strag is not None else None,
                threshold=f"<= {strag_limit:.4f}",
            )
        )
    else:
        checks.append(
            _check_entry(
                "hygiene", "max_straggler_ratio", "SKIP", threshold=f"<= {tol['max_straggler_ratio_floor']:.2f}"
            )
        )

    # Pillar 3: VRAM & Outside-Allocator Memory
    vram_label, base_vram, cand_vram = _resolve_vram_pair(base_sum, cand_sum)
    if base_vram is not None and cand_vram is not None:
        vram_delta = cand_vram - base_vram
        checks.append(
            _check_entry(
                "vram",
                vram_label,
                "PASS" if vram_delta <= tol["max_vram_increase_gb"] else "FAIL",
                baseline=round(base_vram, 4),
                candidate=round(cand_vram, 4),
                delta=round(vram_delta, 4),
                threshold=f"Δ <= +{tol['max_vram_increase_gb']:.2f} GiB",
            )
        )
    else:
        checks.append(
            _check_entry(
                "vram",
                vram_label,
                "SKIP",
                baseline=base_vram,
                candidate=cand_vram,
                threshold=f"Δ <= +{tol['max_vram_increase_gb']:.2f} GiB",
            )
        )

    b_out = _finite(_get_nested(base_sum, "vram", "outside_allocator_max_gb"))
    if b_out is None:
        b_out = _finite(base_sum.get("outside_allocator_max_gb"))
    c_out = _finite(_get_nested(cand_sum, "vram", "outside_allocator_max_gb"))
    if c_out is None:
        c_out = _finite(cand_sum.get("outside_allocator_max_gb"))
    if b_out is not None and c_out is not None:
        out_delta = c_out - b_out
        checks.append(
            _check_entry(
                "vram",
                "outside_allocator_max_gb",
                "PASS" if out_delta <= tol["max_outside_allocator_increase_gb"] else "FAIL",
                baseline=round(b_out, 4),
                candidate=round(c_out, 4),
                delta=round(out_delta, 4),
                threshold=f"Δ <= +{tol['max_outside_allocator_increase_gb']:.2f} GiB",
            )
        )
    else:
        checks.append(
            _check_entry(
                "vram",
                "outside_allocator_max_gb",
                "SKIP",
                baseline=b_out,
                candidate=c_out,
                threshold=f"Δ <= +{tol['max_outside_allocator_increase_gb']:.2f} GiB",
            )
        )

    b_out_leak = _finite(_get_nested(base_sum, "vram", "outside_allocator_leak_mb_per_step"))
    if b_out_leak is None:
        b_out_leak = _finite(base_sum.get("outside_allocator_leak_mb_per_step"))
    c_out_leak = _finite(_get_nested(cand_sum, "vram", "outside_allocator_leak_mb_per_step"))
    if c_out_leak is None:
        c_out_leak = _finite(cand_sum.get("outside_allocator_leak_mb_per_step"))
    if c_out_leak is not None:
        checks.append(
            _check_entry(
                "vram",
                "outside_allocator_leak_mb_per_step",
                "PASS" if c_out_leak <= tol["max_outside_allocator_leak_mb_per_step"] else "FAIL",
                baseline=round(b_out_leak, 4) if b_out_leak is not None else None,
                candidate=round(c_out_leak, 4),
                threshold=f"<= {tol['max_outside_allocator_leak_mb_per_step']:.2f} MiB/step",
            )
        )
    else:
        checks.append(
            _check_entry(
                "vram",
                "outside_allocator_leak_mb_per_step",
                "SKIP",
                threshold=f"<= {tol['max_outside_allocator_leak_mb_per_step']:.2f} MiB/step",
            )
        )

    # Pillar 4: Host Memory & p95 Tail Latency
    b_rss = _finite(_get_nested(base_sum, "host_memory", "proc_rss_max_gb"))
    if b_rss is None:
        b_rss = _finite(base_sum.get("host_rss_max_gb"))
    c_rss = _finite(_get_nested(cand_sum, "host_memory", "proc_rss_max_gb"))
    if c_rss is None:
        c_rss = _finite(cand_sum.get("host_rss_max_gb"))
    if b_rss is not None and c_rss is not None:
        rss_delta = c_rss - b_rss
        checks.append(
            _check_entry(
                "host_and_tail",
                "proc_rss_max_gb",
                "PASS" if rss_delta <= tol["max_proc_rss_increase_gb"] else "FAIL",
                baseline=round(b_rss, 4),
                candidate=round(c_rss, 4),
                delta=round(rss_delta, 4),
                threshold=f"Δ <= +{tol['max_proc_rss_increase_gb']:.2f} GiB",
            )
        )
    else:
        checks.append(
            _check_entry(
                "host_and_tail",
                "proc_rss_max_gb",
                "SKIP",
                baseline=b_rss,
                candidate=c_rss,
                threshold=f"Δ <= +{tol['max_proc_rss_increase_gb']:.2f} GiB",
            )
        )

    b_sys_pct = _finite(_get_nested(base_sum, "host_memory", "system_used_max_pct"))
    c_sys_pct = _finite(_get_nested(cand_sum, "host_memory", "system_used_max_pct"))
    if c_sys_pct is not None:
        checks.append(
            _check_entry(
                "host_and_tail",
                "system_used_max_pct",
                "PASS" if c_sys_pct <= tol["max_system_mem_used_pct"] else "FAIL",
                baseline=round(b_sys_pct, 2) if b_sys_pct is not None else None,
                candidate=round(c_sys_pct, 2),
                threshold=f"<= {tol['max_system_mem_used_pct']:.1f}%",
            )
        )
    else:
        checks.append(
            _check_entry(
                "host_and_tail",
                "system_used_max_pct",
                "SKIP",
                threshold=f"<= {tol['max_system_mem_used_pct']:.1f}%",
            )
        )

    b_rss_leak = _finite(_get_nested(base_sum, "host_memory", "proc_rss_steady_leak_mb_per_step"))
    c_rss_leak = _finite(_get_nested(cand_sum, "host_memory", "proc_rss_steady_leak_mb_per_step"))
    if c_rss_leak is not None:
        checks.append(
            _check_entry(
                "host_and_tail",
                "proc_rss_steady_leak_mb_per_step",
                "PASS" if c_rss_leak <= tol["max_proc_rss_leak_mb_per_step"] else "FAIL",
                baseline=round(b_rss_leak, 4) if b_rss_leak is not None else None,
                candidate=round(c_rss_leak, 4),
                threshold=f"<= {tol['max_proc_rss_leak_mb_per_step']:.2f} MiB/step",
            )
        )
    else:
        checks.append(
            _check_entry(
                "host_and_tail",
                "proc_rss_steady_leak_mb_per_step",
                "SKIP",
                threshold=f"<= {tol['max_proc_rss_leak_mb_per_step']:.2f} MiB/step",
            )
        )

    b_p50 = _finite(_get_nested(base_sum, "steady_state", "step_time_s", "p50"))
    c_p50 = _finite(_get_nested(cand_sum, "steady_state", "step_time_s", "p50"))
    b_cv = _finite(_get_nested(base_sum, "steady_state", "step_time_s", "cv")) or 0.0
    b_p95 = _finite(_get_nested(base_sum, "steady_state", "step_time_s", "p95"))
    c_p95 = _finite(_get_nested(cand_sum, "steady_state", "step_time_s", "p95"))

    p50_delta_pct: Optional[float] = None
    if b_p50 is not None and c_p50 is not None and b_p50 > 0.0:
        p50_delta_pct = (c_p50 - b_p50) / b_p50 * 100.0

    p95_delta_pct: Optional[float] = None
    if b_p95 is not None and c_p95 is not None and b_p95 > 0.0:
        p95_delta_pct = (c_p95 - b_p95) / b_p95 * 100.0
        checks.append(
            _check_entry(
                "host_and_tail",
                "step_time_p95_delta_pct",
                "PASS" if p95_delta_pct <= tol["max_p95_regression_pct"] else "FAIL",
                baseline=round(b_p95, 4),
                candidate=round(c_p95, 4),
                delta=f"{p95_delta_pct:+.2f}%",
                threshold=f"<= +{tol['max_p95_regression_pct']:.2f}%",
            )
        )
        if b_p50 is not None and c_p50 is not None and b_p50 > 0.0 and c_p50 > 0.0:
            b_ratio = b_p95 / b_p50
            c_ratio = c_p95 / c_p50
            ratio_limit = max(tol["max_p95_p50_ratio_floor"], b_ratio + tol["max_p95_p50_ratio_delta"])
            checks.append(
                _check_entry(
                    "host_and_tail",
                    "step_time_p95_p50_ratio",
                    "PASS" if c_ratio <= ratio_limit else "FAIL",
                    baseline=round(b_ratio, 4),
                    candidate=round(c_ratio, 4),
                    delta=round(c_ratio - b_ratio, 4),
                    threshold=f"<= {ratio_limit:.4f}",
                )
            )
    else:
        checks.append(
            _check_entry(
                "host_and_tail",
                "step_time_p95_delta_pct",
                "SKIP",
                baseline=b_p95,
                candidate=c_p95,
                threshold=f"<= +{tol['max_p95_regression_pct']:.2f}%",
            )
        )

    # Throughput / Win Decision
    b_tps = _finite(_get_nested(base_sum, "steady_state", "tokens_per_s", "p50"))
    c_tps = _finite(_get_nested(cand_sum, "steady_state", "tokens_per_s", "p50"))
    tps_gain_pct: Optional[float] = None
    if b_tps is not None and c_tps is not None and b_tps > 0.0:
        tps_gain_pct = (c_tps - b_tps) / b_tps * 100.0

    guardrails_passed = all(c["status"] != "FAIL" for c in checks)

    win_summary: Dict[str, Any] = {
        "mode": mode,
        "guardrails_passed": guardrails_passed,
        "throughput_win": False,
        "vram_win": False,
        "step_time_p50_delta_pct": round(p50_delta_pct, 4) if p50_delta_pct is not None else None,
        "tokens_per_s_p50_delta_pct": round(tps_gain_pct, 4) if tps_gain_pct is not None else None,
        "vram_delta_gb": round(cand_vram - base_vram, 4)
        if (base_vram is not None and cand_vram is not None)
        else None,
    }

    if mode == "regression":
        reg_limit = max(tol["regression_max_p50_regression_pct"], tol["rsi_cv_multiplier"] * b_cv * 100.0)
        if allow_batch_size_change:
            if tps_gain_pct is not None:
                tps_non_reg = tps_gain_pct >= -reg_limit
                checks.append(
                    _check_entry(
                        "performance",
                        "tokens_per_s_p50_non_regression",
                        "PASS" if tps_non_reg else "FAIL",
                        baseline=round(b_tps, 2) if b_tps is not None else None,
                        candidate=round(c_tps, 2) if c_tps is not None else None,
                        delta=f"{tps_gain_pct:+.2f}%",
                        threshold=f">= -{reg_limit:.2f}% (work-normalized)",
                    )
                )
                passed = guardrails_passed and tps_non_reg
            else:
                checks.append(
                    _check_entry(
                        "performance",
                        "tokens_per_s_p50_non_regression",
                        "FAIL",
                        detail="Missing measured tokens_per_s.p50 required when allow_batch_size_change=True",
                    )
                )
                passed = False
        elif p50_delta_pct is not None:
            p50_ok = p50_delta_pct <= reg_limit
            checks.append(
                _check_entry(
                    "performance",
                    "step_time_p50_non_regression",
                    "PASS" if p50_ok else "FAIL",
                    baseline=round(b_p50, 4) if b_p50 is not None else None,
                    candidate=round(c_p50, 4) if c_p50 is not None else None,
                    delta=f"{p50_delta_pct:+.2f}%",
                    threshold=f"<= +{reg_limit:.2f}%",
                )
            )
            passed = guardrails_passed and p50_ok
        else:
            checks.append(
                _check_entry("performance", "step_time_p50_non_regression", "FAIL", detail="Missing step_time_s.p50")
            )
            passed = False
        verdict = "PASS" if passed else "FAIL"
    else:
        speedup_thresh = max(tol["rsi_min_speedup_pct"], tol["rsi_cv_multiplier"] * b_cv * 100.0)
        step_speedup_pct = -p50_delta_pct if p50_delta_pct is not None else None
        tps_ok = tps_gain_pct is not None and tps_gain_pct >= speedup_thresh
        if allow_batch_size_change:
            throughput_win = bool(tps_ok)
        else:
            throughput_win = bool(step_speedup_pct is not None and step_speedup_pct >= speedup_thresh and tps_ok)

        vram_win = False
        vram_saved_gb: Optional[float] = None
        vram_win_thresh: Optional[float] = None
        if base_vram is not None and cand_vram is not None and base_vram > 0.0:
            vram_saved_gb = base_vram - cand_vram
            vram_win_thresh = max(tol["rsi_min_vram_win_gb"], (tol["rsi_min_vram_win_pct"] / 100.0) * base_vram)
            if allow_batch_size_change:
                p50_neutral = tps_gain_pct is not None and tps_gain_pct >= -tol["rsi_vram_win_max_p50_regression_pct"]
                p95_neutral = True
            else:
                p50_neutral = p50_delta_pct is not None and p50_delta_pct <= tol["rsi_vram_win_max_p50_regression_pct"]
                p95_neutral = (
                    True if p95_delta_pct is None else (p95_delta_pct <= tol["rsi_vram_win_max_p95_regression_pct"])
                )
            vram_win = bool(vram_saved_gb >= vram_win_thresh and p50_neutral and p95_neutral)

        win_summary["throughput_win"] = throughput_win
        win_summary["throughput_win_threshold_pct"] = round(speedup_thresh, 4)
        win_summary["vram_win"] = vram_win
        win_summary["vram_win_threshold_gb"] = round(vram_win_thresh, 4) if vram_win_thresh is not None else None

        checks.append(
            _check_entry(
                "rsi_win",
                "throughput_win",
                "PASS" if throughput_win else "FAIL",
                baseline=round(b_p50, 4) if b_p50 is not None else None,
                candidate=round(c_p50, 4) if c_p50 is not None else None,
                delta=(f"{step_speedup_pct:+.2f}% speedup" if step_speedup_pct is not None else None),
                threshold=f">= +{speedup_thresh:.2f}% (and measured tokens/s parity)",
                detail=(
                    f"tokens_per_s delta={tps_gain_pct:+.2f}%"
                    if tps_gain_pct is not None
                    else "Missing measured tokens_per_s.p50"
                ),
            )
        )
        checks.append(
            _check_entry(
                "rsi_win",
                "vram_win",
                "PASS" if vram_win else "FAIL",
                baseline=round(base_vram, 4) if base_vram is not None else None,
                candidate=round(cand_vram, 4) if cand_vram is not None else None,
                delta=(f"{vram_saved_gb:+.2f} GiB saved" if vram_saved_gb is not None else None),
                threshold=(
                    f">= {vram_win_thresh:.2f} GiB saved & Δp50 <= +{tol['rsi_vram_win_max_p50_regression_pct']:.1f}%"
                    if vram_win_thresh is not None
                    else f">= max({tol['rsi_min_vram_win_gb']:.1f} GiB, {tol['rsi_min_vram_win_pct']:.1f}%)"
                ),
            )
        )

        passed = guardrails_passed and (throughput_win or vram_win)
        verdict = "KEEP" if passed else "REVERT"

    profile_delta: Optional[Dict[str, Any]] = None
    b_prof = base_art["profile_summary"]
    c_prof = cand_art["profile_summary"]
    if b_prof is not None and c_prof is not None:
        profile_delta = {}
        for pkey in ("compute_union_ms", "comm_exposed_ms", "gpu_idle_exposed_ms", "host_sync_total_ms"):
            bv = _finite(b_prof.get(pkey))
            cv = _finite(c_prof.get(pkey))
            if bv is not None and cv is not None:
                profile_delta[pkey] = {
                    "baseline": round(bv, 3),
                    "candidate": round(cv, 3),
                    "delta": round(cv - bv, 3),
                }

    failed_guardrails = [c["name"] for c in checks if c["status"] == "FAIL" and c["pillar"] != "rsi_win"]

    return {
        "schema_version": 1,
        "verdict": verdict,
        "passed": passed,
        "mode": mode,
        "strict_math": strict_math,
        "baseline_dir": str(baseline_dir),
        "candidate_dir": str(candidate_dir),
        "failed_guardrails": failed_guardrails,
        "win_summary": win_summary,
        "checks": checks,
        "profile_delta": profile_delta,
    }


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.4g}"
    return str(val)


def build_markdown_summary(result: Mapping[str, Any]) -> str:
    """Render a compact Markdown comparison table suitable for CLI and agent transcripts."""
    verdict = result["verdict"]
    mode = result["mode"]
    strict_label = "strict-math" if result.get("strict_math") else "bf16-kernel"
    lines = [
        f"## RSI Gate Verdict: **{verdict}** (`mode={mode}`, `{strict_label}`)",
        "",
        f"- Baseline: `{result['baseline_dir']}`",
        f"- Candidate: `{result['candidate_dir']}`",
    ]
    failed = result.get("failed_guardrails") or []
    if failed:
        lines.append(f"- Failed guardrails: `{', '.join(failed)}`")
    lines.extend(
        [
            "",
            "| Pillar | Metric | Baseline | Candidate | Delta | Threshold | Status |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for chk in result.get("checks", []):
        lines.append(
            f"| {chk['pillar']} | `{chk['name']}` | {_fmt(chk['baseline'])} | {_fmt(chk['candidate'])} "
            f"| {_fmt(chk['delta'])} | {chk['threshold'] or '-'} | **{chk['status']}** |"
        )

    prof = result.get("profile_delta")
    if isinstance(prof, Mapping) and prof:
        lines.extend(
            [
                "",
                "### Profiler Summary Delta (`profile_summary_latest.json`)",
                "",
                "| Metric | Baseline (ms) | Candidate (ms) | Delta (ms) |",
                "|---|---|---|---|",
            ]
        )
        for pkey, pvals in prof.items():
            lines.append(f"| `{pkey}` | {pvals['baseline']:.3f} | {pvals['candidate']:.3f} | {pvals['delta']:+.3f} |")

    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m veomni.utils.rsi_gate",
        description="Compare VeOmni baseline and candidate telemetry directories against RSI / regression gates.",
    )
    parser.add_argument(
        "baseline_dir", type=Path, help="Directory containing baseline run_summary.json / metrics.jsonl"
    )
    parser.add_argument(
        "candidate_dir", type=Path, help="Directory containing candidate run_summary.json / metrics.jsonl"
    )
    parser.add_argument(
        "--mode",
        choices=("rsi", "regression"),
        default="rsi",
        help="Gate mode: 'rsi' requires guardrails + speedup/VRAM win (KEEP/REVERT); 'regression' checks non-regression (PASS/FAIL).",
    )
    parser.add_argument(
        "--strict-math",
        action="store_true",
        help="Use tight systems/overlap parity tolerances (|Δloss| <= 1e-4, rel Δgrad_norm <= 1e-3).",
    )
    parser.add_argument(
        "--allow-batch-size-change",
        action="store_true",
        help="Allow differing manifest batching.global_batch_size and require work-normalized tokens_per_s comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write structured JSON verdict (e.g. <candidate_dir>/gate_verdict.json).",
    )
    args = parser.parse_args(argv)

    result = compare_runs(
        args.baseline_dir,
        args.candidate_dir,
        mode=args.mode,
        strict_math=args.strict_math,
        allow_batch_size_change=args.allow_batch_size_change,
    )
    sys.stdout.write(build_markdown_summary(result))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")

    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
