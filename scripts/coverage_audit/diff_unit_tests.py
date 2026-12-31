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

"""Unit-test coverage sweep and cross-platform (GPU + NPU) dual-coverage diff & report generator."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import queue
import subprocess
import sys
import time
from pathlib import Path

from .cov_engine import (
    REPO_ROOT,
    WholeRepoBranchTracer,
    analyze_repo_coverage,
    build_child_env,
    compute_dual_diff,
    discover_visible_cards,
    load_and_merge_cov_files,
    save_cov,
)


def collect_test_targets() -> list[str]:
    test_root = REPO_ROOT / "tests"
    skip_dirs = {"e2e", "train_scripts", "toy_config", "tools"}
    targets: list[str] = []
    for p in sorted(test_root.rglob("test_*.py")):
        rel_parts = p.relative_to(test_root).parts
        if any(d in skip_dirs for d in rel_parts):
            continue
        targets.append(str(p.relative_to(REPO_ROOT)))
    return targets


def run_test_batch_worker(batch_id: int, test_files: list[str], out_dir: Path) -> None:
    import pytest

    t0 = time.perf_counter()
    tracer = WholeRepoBranchTracer()
    tracer.start()
    try:
        rc = int(pytest.main(["-q", "--no-header", "-o", "addopts=", "--tb=no", *test_files]))
    except Exception:
        rc = 99
    finally:
        cov = tracer.stop()

    save_cov(cov, out_dir / f"ut_batch{batch_id:02d}.cov.json")
    (out_dir / f"ut_batch{batch_id:02d}.status.json").write_text(
        json.dumps(
            {"batch": batch_id, "rc": rc, "n_files": len(test_files), "elapsed": round(time.perf_counter() - t0, 2)}
        ),
        encoding="utf-8",
    )
    print(
        f"[UT-Batch{batch_id:02d}] {len(test_files):2d} files -> rc={rc} ({time.perf_counter() - t0:.1f}s)", flush=True
    )


def run_unit_test_sweep(out_dir: Path, max_cards: int = 8) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("ut_batch*.json"):
        old.unlink()

    dev_type, cards = discover_visible_cards(max_cards)
    targets = collect_test_targets()
    batch_size = 8
    batches = [targets[i : i + batch_size] for i in range(0, len(targets), batch_size)]

    t0 = time.perf_counter()
    print(
        f"=== [{dev_type.upper()}] Running {len(targets)} unit-test files in {len(batches)} batches across {len(cards)} cards ===",
        flush=True,
    )

    card_q: queue.Queue[str] = queue.Queue()
    for c in cards:
        card_q.put(c)

    def _run_batch(bid: int) -> int:
        card = card_q.get()
        try:
            env = build_child_env(dev_type, [card])
            try:
                r = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.coverage_audit.diff_unit_tests",
                        "--batch-id",
                        str(bid),
                        "--batch-files-json",
                        json.dumps(batches[bid]),
                        "--out-dir",
                        str(out_dir),
                    ],
                    env=env,
                    cwd=str(REPO_ROOT),
                    timeout=90,
                )
                return r.returncode
            except subprocess.TimeoutExpired:
                print(f"[UT-Batch{bid:02d}] TIMEOUT (90s)", flush=True)
                return 124
        finally:
            card_q.put(card)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(_run_batch, range(len(batches))))

    merged = load_and_merge_cov_files(sorted(out_dir.glob("ut_batch*.cov.json")))
    merged_path = out_dir / "test_cov.json"
    save_cov(merged, merged_path)
    print(f"[{dev_type.upper()}] Unit-test sweep finished in {time.perf_counter() - t0:.1f}s -> {merged_path}")
    return merged_path


def generate_unified_reports(
    prod_cov_files: list[Path],
    test_cov_files: list[Path],
    meta_files: list[Path],
    report_dir: Path,
) -> tuple[Path, Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in meta_files if p.is_file()]
    platforms = sorted({m.get("platform", "unknown") for m in metas})
    has_npu = "npu" in platforms

    prod_cov = load_and_merge_cov_files(prod_cov_files)
    test_cov = load_and_merge_cov_files(test_cov_files) if test_cov_files else {}

    analysis = analyze_repo_coverage(prod_cov)
    diff = compute_dual_diff(prod_cov, test_cov, has_npu_cov=has_npu)

    # Per-platform coverage comparison when >=2 platforms present
    per_platform_hits: dict[str, int] = {}
    for p in prod_cov_files:
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            label = p.parent.name
            per_platform_hits[label] = sum(1 for v in d.values() if v.get("hit_lines"))

    # --- 1. Full Production Coverage Report ---
    full_lines = [
        "# VeOmni Unified Cross-Platform Coverage Report (GPU + NPU)",
        "",
        f"- **Merged Platforms**: `{', '.join(platforms) or 'local'}` (`has_npu_cov={has_npu}`)",
        f"- **Per-Artifact Files Hit**: `{per_platform_hits}`",
    ]
    for m in metas:
        full_lines.append(
            f"- **{m.get('platform', '?').upper()} Run**: "
            f"L1={m.get('l1_pass', 0)}/{m.get('l1_total', 0)} passed, "
            f"L2={m.get('l2_pass', 0)}/{m.get('l2_total', 0)} passed, "
            f"L3={m.get('l3_pass', 0)}/{m.get('l3_total', 0)} passed "
            f"(total `{m.get('elapsed_s', 0)}s`)"
        )

    full_lines += [
        "",
        "## Whole-Repo Branch Coverage by Subsystem (Fail-Fast `raise`/`assert` Auto-Exempted)",
        "",
        "| Subsystem | Files Hit / Total | Logic `if` | Exempted Fail-Fast | Both Sides Hit | Always-One-Side (Live Fn) | Never Hit (Live Fn) | Cold Fn `if` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tot = dict.fromkeys(
        (
            "files_hit",
            "files_total",
            "logic_if",
            "failfast_exempted",
            "both_hit",
            "one_side",
            "never_hit_in_live_fn",
            "never_hit_cold_fn",
        ),
        0,
    )
    for pkg, st in analysis["pkg_stats"].items():
        for k in tot:
            tot[k] += st.get(k, 0)
        full_lines.append(
            f"| `{pkg}` | {st.get('files_hit', 0)}/{st.get('files_total', 0)} | {st.get('logic_if', 0)} | "
            f"{st.get('failfast_exempted', 0)} | {st.get('both_hit', 0)} | {st.get('one_side', 0)} | "
            f"{st.get('never_hit_in_live_fn', 0)} | {st.get('never_hit_cold_fn', 0)} |"
        )
    full_lines.append(
        f"| **TOTAL** | **{tot['files_hit']}/{tot['files_total']}** | **{tot['logic_if']}** | "
        f"**{tot['failfast_exempted']}** | **{tot['both_hit']}** | **{tot['one_side']}** | "
        f"**{tot['never_hit_in_live_fn']}** | **{tot['never_hit_cold_fn']}** |"
    )

    full_lines += [
        "",
        "## Top 25 Executed Files by Suspect Defensive/Dead Branches (Inside Live Functions)",
        "",
        "| File | Logic `if` | Both Hit | Always-One-Side | Dead in Live Fn | Cold Fn `if` |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fs in analysis["file_summaries"][:25]:
        full_lines.append(
            f"| `{fs['file']}` | {fs['logic_if']} | {fs['both_hit']} | {fs['one_side']} | {fs['dead_in_live_fn']} | {fs['cold_fn_if']} |"
        )

    full_report = report_dir / "full_report.md"
    full_report.write_text("\n".join(full_lines) + "\n", encoding="utf-8")

    # --- 2. P0 TEST-ONLY & P1 NEITHER-HIT Diff Report ---
    diff_lines = [
        "# VeOmni Unified Dual-Coverage Diff: `TEST-ONLY` & Dead Defensive Branches",
        "",
        f"- **Merged Platforms**: `{', '.join(platforms) or 'local'}` (`has_npu_cov={has_npu}`)",
        f"- **P0 — Actionable `TEST-ONLY` Branches (Inside Live Prod Functions)**: **{len(diff['p0_test_only'])}** *(excluded non-CI platform/optional-pkg: {len(diff['p0_platform_test_only'])})*",
        f"- **P1 — Actionable `NEITHER-HIT` Dead Branches (Inside Live Prod Functions)**: **{len(diff['p1_neither_live_fn'])}** *(excluded non-CI platform/optional-pkg: {len(diff['p1_platform_neither'])})*",
        f"- **P2 — Actionable Constant (`ALWAYS_TRUE`/`ALWAYS_FALSE`) Across Prod + Tests**: **{len(diff['p2_constant'])}**",
        "",
        "## P0 `TEST-ONLY` by Subsystem",
        "",
        "| Subsystem | Actionable P0 `TEST-ONLY` |",
        "| --- | ---: |",
    ]
    for pkg, cnt in diff["pkg_p0"].items():
        diff_lines.append(f"| `{pkg}` | {cnt} |")

    diff_lines += [
        "",
        "## Top 30 Hotspot Files by P0 `TEST-ONLY` Defensive Branches",
        "",
        "| File | P0 `TEST-ONLY` | P1 `NEITHER-HIT` (Live Fn) |",
        "| --- | ---: | ---: |",
    ]
    p1_map = dict(diff["file_p1"])
    for fn, cnt in diff["file_p0"][:30]:
        diff_lines.append(f"| `{fn}` | {cnt} | {p1_map.get(fn, 0)} |")

    for title, prefixes in [
        ("`veomni/ops/`", ("veomni/ops/",)),
        ("`veomni/models/`", ("veomni/models/",)),
        (
            "`veomni/distributed/`, `veomni/trainer/`, `veomni/optim/`, `veomni/checkpoint/`, `veomni/lora/`",
            ("veomni/distributed/", "veomni/trainer/", "veomni/optim/", "veomni/checkpoint/", "veomni/lora/"),
        ),
    ]:
        diff_lines += ["", f"## Sample P0 `TEST-ONLY` Branches in {title} (First 40)", ""]
        items = [x for x in diff["p0_test_only"] if x["file"].startswith(prefixes)]
        for x in items[:40]:
            diff_lines.append(
                f"- `{x['file']}:{x['line']}` (`{x['fn']}`) **[{','.join(x['sides'])}]**: `if {x['test_src'][:100]}`"
            )

    diff_lines += ["", "## Sample P1 `NEITHER-HIT` Dead Branches Inside Live Functions (First 40)", ""]
    for x in diff["p1_neither_live_fn"][:40]:
        diff_lines.append(f"- `{x['file']}:{x['line']}` (`{x['fn']}`): `if {x['test_src'][:100]}`")

    test_only_report = report_dir / "test_only_report.md"
    test_only_report.write_text("\n".join(diff_lines) + "\n", encoding="utf-8")

    # --- 3. Compact Step Summary for GitHub Actions ---
    summary_lines = full_lines[:28] + ["", "---", ""] + diff_lines[:32]
    summary_path = report_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return full_report, test_only_report, summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-id", type=int, default=-1)
    parser.add_argument("--batch-files-json", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--max-cards", type=int, default=8)
    parser.add_argument("--merge-and-report", action="store_true")
    parser.add_argument("--prod-cov", nargs="*", default=[])
    parser.add_argument("--test-cov", nargs="*", default=[])
    parser.add_argument("--meta", nargs="*", default=[])
    parser.add_argument("--report-dir", type=str, default="")
    args = parser.parse_args()

    if args.batch_id >= 0:
        run_test_batch_worker(args.batch_id, json.loads(args.batch_files_json), Path(args.out_dir))
        return

    if args.merge_and_report:
        full_r, diff_r, sum_r = generate_unified_reports(
            [Path(p) for p in args.prod_cov],
            [Path(p) for p in args.test_cov],
            [Path(p) for p in args.meta],
            Path(args.report_dir),
        )
        print(f"Unified reports written:\n  - {full_r}\n  - {diff_r}\n  - {sum_r}")
        return

    run_unit_test_sweep(Path(args.out_dir), max_cards=args.max_cards)


if __name__ == "__main__":
    main()
