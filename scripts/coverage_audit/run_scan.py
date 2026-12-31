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

"""Single-command orchestrator for one accelerator platform (CUDA GPU or Ascend NPU) with HDFS archiving."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .cov_engine import REPO_ROOT, discover_visible_cards, load_and_merge_cov_files, save_cov
from .diff_unit_tests import generate_unified_reports, run_unit_test_sweep


_KEY_PKGS = (
    "torch",
    "triton",
    "diffusers",
    "liger_kernel",
    "fla",
    "tilelang",
    "tile_kernels",
    "deep_gemm",
    "torchao",
    "flash_attn",
    "flash_attn_interface",
    "magi_attention",
    "sageattention",
    "kernels",
    "hyper_parallel",
    "quack",
    "cann_ops_transformer",
    "fla_npu",
)


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=str(REPO_ROOT), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _detect_hardware_metadata(dev_type: str) -> dict[str, Any]:
    from veomni.utils.device import get_device_name, get_gpu_compute_capability

    info: dict[str, Any] = {
        "platform": dev_type,
        "device_name": dev_type,
        "compute_capability": None,
        "ascend_soc": None,
    }
    try:
        info["device_name"] = str(get_device_name())
    except Exception:
        pass
    if dev_type == "cuda":
        try:
            info["compute_capability"] = int(get_gpu_compute_capability())
        except Exception:
            pass
    elif dev_type == "npu":
        info["ascend_soc"] = info["device_name"]

    # Auto-derive a clean, filesystem-safe hw_tag
    name_low = info["device_name"].lower()
    if dev_type == "cuda":
        cc = info["compute_capability"] or 0
        for sku in ("gb200", "b200", "h200", "h100", "h800", "h20", "l20", "a100", "a800"):
            if sku in name_low:
                info["auto_hw_tag"] = f"{sku}_sm{cc}"
                break
        else:
            slug = re.sub(r"[^a-z0-9]+", "_", name_low).strip("_")[:24] or "gpu"
            info["auto_hw_tag"] = f"{slug}_sm{cc}"
    elif dev_type == "npu":
        if "950" in name_low:
            info["auto_hw_tag"] = "ascend_950_a5"
        elif "910c" in name_low or "910_93" in name_low:
            info["auto_hw_tag"] = "ascend_910c_a3"
        else:
            info["auto_hw_tag"] = "ascend_910b_a2"
    else:
        info["auto_hw_tag"] = dev_type

    info["installed_pkgs"] = {p: bool(importlib.util.find_spec(p)) for p in _KEY_PKGS}
    return info


def _load_status_glob(out_dir: Path, pattern: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for p in sorted(out_dir.glob(pattern)):
        merged.update(json.loads(p.read_text(encoding="utf-8")))
    return merged


def _archive_to_hdfs(out_dir: Path, hdfs_root: Path, commit_sha: str, hw_tag: str) -> Path:
    dest = hdfs_root / commit_sha / hw_tag
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("prod_cov.json", "test_cov.json", "meta.json"):
        src = out_dir / fname
        if src.is_file():
            shutil.copy2(src, dest / fname)
    rep_src = out_dir / "reports"
    if rep_src.is_dir():
        rep_dst = dest / "reports"
        rep_dst.mkdir(parents=True, exist_ok=True)
        for md in rep_src.glob("*.md"):
            shutil.copy2(md, rep_dst / md.name)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeOmni L1+L2+L3(+L4)+L5 coverage scan on current accelerator.")
    parser.add_argument(
        "--out-dir", type=str, required=True, help="Local scratch directory (use /tmp/..., never HDFS FUSE)"
    )
    parser.add_argument("--max-cards", type=int, default=8)
    parser.add_argument("--run-unit-tests", action="store_true", help="Also run whole-repo unit-test coverage sweep")
    parser.add_argument(
        "--hdfs-root",
        type=str,
        default="",
        help="Optional shared HDFS dir to archive final artifacts under <hdfs-root>/<commit_sha>/<hw_tag>/",
    )
    parser.add_argument(
        "--hw-tag", type=str, default="", help="Optional explicit hardware profile tag (auto-detected if omitted)"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    ut_dir = out_dir / "ut_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    dev_type, cards = discover_visible_cards(args.max_cards)
    hw_info = _detect_hardware_metadata(dev_type)
    hw_tag = args.hw_tag or hw_info["auto_hw_tag"]
    commit_sha = _git_short_sha()
    t_all = time.perf_counter()
    print(f"=== VeOmni Coverage Audit on {hw_tag} (commit={commit_sha}, cards={cards}) ===", flush=True)

    # Layer 1: Models x Kernels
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
    # Layer 2: Arguments Matrix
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
    # Layer 3: Distributed / LoRA / Resume / VLMTrainer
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
    # Layer 4 (optional): Low-precision & SM90/SM100/A3 specialized matrix when present
    if (Path(__file__).resolve().parent / "layer4_low_precision.py").is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.coverage_audit.layer4_low_precision",
                "--max-cards",
                str(len(cards)),
                "--out-dir",
                str(raw_dir),
            ],
            cwd=str(REPO_ROOT),
            check=False,
        )
    # Layer 5: External VeRL Consumer Contract Suite (return_log_probs, top-k distill, MoE router replay/monitor)
    subprocess.run(
        [sys.executable, "-m", "scripts.coverage_audit.layer5_verl_consumers", "--out-dir", str(raw_dir)],
        cwd=str(REPO_ROOT),
        check=False,
    )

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
    l4 = _load_status_glob(raw_dir, "l4_*.status.json")
    l5 = _load_status_glob(raw_dir, "l5_*.status.json")

    meta = {
        "commit_sha": commit_sha,
        "hw_tag": hw_tag,
        "platform": dev_type,
        "device_name": hw_info["device_name"],
        "compute_capability": hw_info["compute_capability"],
        "ascend_soc": hw_info["ascend_soc"],
        "cards": cards,
        "installed_pkgs": hw_info["installed_pkgs"],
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
        "l4_total": len(l4),
        "l4_pass": sum(1 for v in l4.values() if v.get("status") == "PASS"),
        "l5_total": len(l5),
        "l5_pass": sum(1 for v in l5.values() if v.get("status") == "PASS"),
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    generate_unified_reports(
        [prod_cov_path],
        [test_cov_path] if test_cov_path is not None else [],
        [meta_path],
        out_dir / "reports",
    )

    if args.hdfs_root:
        archived = _archive_to_hdfs(out_dir, Path(args.hdfs_root), commit_sha, hw_tag)
        print(f"=== [{hw_tag}] Archived to shared HDFS: {archived} ===", flush=True)

    print(f"\n=== [{hw_tag}] Audit complete in {meta['elapsed_s']}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
