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

"""Single-command orchestrator for one accelerator platform (CUDA GPU or Ascend NPU)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .cov_engine import REPO_ROOT, discover_visible_cards, load_and_merge_cov_files, save_cov
from .diff_unit_tests import generate_unified_reports, run_unit_test_sweep


def _load_status_glob(out_dir: Path, pattern: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for p in sorted(out_dir.glob(pattern)):
        merged.update(json.loads(p.read_text(encoding="utf-8")))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VeOmni L1+L2+L3 coverage scan on current accelerator (GPU or NPU)."
    )
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--max-cards", type=int, default=8)
    parser.add_argument("--run-unit-tests", action="store_true", help="Also run whole-repo unit-test coverage sweep")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    ut_dir = out_dir / "ut_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    dev_type, cards = discover_visible_cards(args.max_cards)
    t_all = time.perf_counter()
    print(f"=== VeOmni Coverage Audit on {dev_type.upper()} (cards={cards}) ===", flush=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.coverage_audit.layer1_model_kernel",
            "--max-workers",
            str(len(cards)),
            "--out-dir",
            str(raw_dir),
        ],
        cwd=str(REPO_ROOT),
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.coverage_audit.layer2_args_matrix",
            "--max-cards",
            str(len(cards)),
            "--out-dir",
            str(raw_dir),
        ],
        cwd=str(REPO_ROOT),
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.coverage_audit.layer3_distributed",
            "--max-cards",
            str(len(cards)),
            "--out-dir",
            str(raw_dir),
        ],
        cwd=str(REPO_ROOT),
        check=False,
    )

    # Merge L1+L2+L3 into a single compact `prod_cov.json`
    prod_cov = load_and_merge_cov_files(sorted(raw_dir.glob("*.cov.json")))
    prod_cov_path = out_dir / "prod_cov.json"
    save_cov(prod_cov, prod_cov_path)

    test_cov_path: Path | None = None
    if args.run_unit_tests:
        raw_test_cov = run_unit_test_sweep(ut_dir, max_cards=len(cards))
        test_cov_path = out_dir / "test_cov.json"
        if raw_test_cov.resolve() != test_cov_path.resolve() and raw_test_cov.is_file():
            test_cov_path.write_bytes(raw_test_cov.read_bytes())

    l1 = _load_status_glob(raw_dir, "l1_job*.status.json")
    l2 = _load_status_glob(raw_dir, "l2_case*.status.json")
    l3 = _load_status_glob(raw_dir, "l3_case*.status.json")

    meta = {
        "platform": dev_type,
        "cards": cards,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "l1_total": len(l1),
        "l1_pass": sum(1 for v in l1.values() if str(v.get("status", "")).startswith("PASS")),
        "l1_statuses": {k: v.get("status") for k, v in sorted(l1.items())},
        "l2_total": len(l2),
        "l2_pass": sum(1 for v in l2.values() if v.get("status") == "PASS"),
        "l2_statuses": {k: v.get("status") for k, v in sorted(l2.items())},
        "l3_total": len(l3),
        "l3_pass": sum(1 for v in l3.values() if v.get("status") == "PASS"),
        "l3_statuses": {k: v.get("status") for k, v in sorted(l3.items())},
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Generate single-platform report too
    generate_unified_reports(
        [prod_cov_path],
        [test_cov_path] if test_cov_path is not None else [],
        [meta_path],
        out_dir / "reports",
    )
    print(f"\n=== [{dev_type.upper()}] Audit complete in {meta['elapsed_s']}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
