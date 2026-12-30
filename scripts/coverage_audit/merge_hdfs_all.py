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

"""Master multi-card HDFS coordinator: merge all hardware coverage under ``<hdfs_root>/<commit_sha>/*/``."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .cov_engine import (
    REPO_ROOT,
    analyze_repo_coverage,
    eval_if,
    extract_file_ifs,
    load_and_merge_cov_files,
)


def _dynamic_untested_hw_regex(metas: list[dict[str, Any]]) -> tuple[re.Pattern[str], list[str], list[str]]:
    """Build an exclusion regex ONLY for hardware architectures NOT present in ``metas``."""
    tags = {str(m.get("hw_tag", "")).lower() for m in metas}
    ccs = {int(m.get("compute_capability", 0) or 0) for m in metas}
    socs = {str(m.get("ascend_soc", "")).lower() for m in metas}
    platforms = {str(m.get("platform", "")).lower() for m in metas}

    has_sm90 = 90 in ccs or any("sm90" in t or "h20" in t or "h100" in t or "h800" in t for t in tags)
    has_sm100 = any(c >= 100 for c in ccs) or any("sm100" in t or "gb200" in t or "b200" in t for t in tags)
    has_npu_a2 = "npu" in platforms or any("910b" in t or "_a2" in t for t in tags)
    has_npu_a3 = any("910c" in t or "910_93" in s or "_a3" in t for t in tags for s in (socs or {""}))
    has_npu_a5 = any("950" in t or "950" in s or "_a5" in t for t in tags for s in (socs or {""}))

    tested_summary = sorted(tags) or sorted(platforms)
    untested_patterns = [
        r"mlu|xpu|rocm|hip|gfx942|gfx950|aiter|IS_MLU_AVAILABLE|IS_XPU_AVAILABLE|is_rocm|is_mlu|MODELING_BACKEND|_HAS_|is_package_available"
    ]
    untested_labels = ["ROCm (gfx942/950)", "MLU", "XPU"]

    if not has_sm90 and not has_sm100:
        untested_patterns.append(
            r"sm90|_HOPPER|compute_capability.*90|tilelang|deep_gemm|deepgemm|flash_attention_3|flash_attention_4|qat|fp8|fp4|mxfp"
        )
        untested_labels.append("NVIDIA Hopper SM90 (H20/H100)")
    if not has_sm100:
        untested_patterns.append(r"sm100|_BLACKWELL|compute_capability.*100|magi_attention")
        untested_labels.append("NVIDIA Blackwell SM100 (GB200/B200)")
    if not has_npu_a2:
        untested_patterns.append(r"npu|cann|torch_npu|hccl|ascend|IS_NPU_AVAILABLE|is_npu")
        untested_labels.append("Ascend 910B (A2)")
    if not has_npu_a3:
        untested_patterns.append(r"fla_npu|Ascend910C|Ascend910_93|hyper_multicore")
        untested_labels.append("Ascend 910C (A3)")
    if not has_npu_a5:
        untested_patterns.append(r"Ascend950|ubuf_size_bytes")
        untested_labels.append("Ascend 950 (A5)")

    return re.compile("|".join(untested_patterns), re.IGNORECASE), tested_summary, untested_labels


def merge_commit_directory(commit_dir: Path, *, allow_mixed_commits: bool = False) -> Path:
    hw_dirs = sorted(
        p
        for p in commit_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "prod_cov.json").is_file()
    )
    if not hw_dirs:
        raise FileNotFoundError(f"No <hw_tag>/prod_cov.json found under {commit_dir}")

    metas: list[dict[str, Any]] = []
    prod_files: list[Path] = []
    test_files: list[Path] = []
    per_hw_cov: dict[str, dict[str, Any]] = {}

    commit_shas = set()
    for hd in hw_dirs:
        tag = hd.name
        prod_p = hd / "prod_cov.json"
        prod_files.append(prod_p)
        per_hw_cov[tag] = load_and_merge_cov_files([prod_p])

        test_p = hd / "test_cov.json"
        if test_p.is_file():
            test_files.append(test_p)

        meta_p = hd / "meta.json"
        if meta_p.is_file():
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            m.setdefault("hw_tag", tag)
            metas.append(m)
            if m.get("commit_sha"):
                commit_shas.add(m["commit_sha"])
        else:
            metas.append({"hw_tag": tag, "platform": tag})

    if len(commit_shas) > 1 and not allow_mixed_commits:
        raise ValueError(
            f"Mixed commit SHAs detected under {commit_dir}: {sorted(commit_shas)}. "
            "Pass --allow-mixed-commits only if you intentionally merge different revisions."
        )

    merged_prod = load_and_merge_cov_files(prod_files)
    merged_test = load_and_merge_cov_files(test_files) if test_files else {}

    out_dir = commit_dir / "_unified_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-card-type contribution analysis
    hw_file_sets = {tag: {rel for rel, v in cov.items() if v.get("hit_lines")} for tag, cov in per_hw_cov.items()}
    all_hit_files = set().union(*hw_file_sets.values()) if hw_file_sets else set()

    contrib_lines = [
        f"# VeOmni Per-Card-Type Coverage Contribution (`{commit_dir.name}`)",
        "",
        f"- **Total Hardware Profiles Merged**: `{len(hw_dirs)}` (`{', '.join(hw_file_sets.keys())}`)",
        f"- **Commit SHA(s)**: `{', '.join(sorted(commit_shas)) or 'unspecified'}`",
        f"- **Total Unique Files Hit Across All Cards**: **{len(all_hit_files)}**",
        "",
        "| Card Profile (`hw_tag`) | Device / Arch | Files Hit | **Exclusively Unlocked Files** | L1 / L2 / L3 / L4 / L5 Pass |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    meta_by_tag = {m["hw_tag"]: m for m in metas}
    for tag, fset in sorted(hw_file_sets.items()):
        others = set().union(*(s for t, s in hw_file_sets.items() if t != tag)) if len(hw_file_sets) > 1 else set()
        unique_files = sorted(fset - others)
        m = meta_by_tag.get(tag, {})
        arch = m.get("device_name") or m.get("platform", "?")
        cc = m.get("compute_capability")
        if cc:
            arch = f"{arch} (SM{cc})"
        pass_str = (
            f"L1:{m.get('l1_pass', '-')}/{m.get('l1_total', '-')} "
            f"L2:{m.get('l2_pass', '-')}/{m.get('l2_total', '-')} "
            f"L3:{m.get('l3_pass', '-')}/{m.get('l3_total', '-')} "
            f"L4:{m.get('l4_pass', '-')}/{m.get('l4_total', '-')} "
            f"L5:{m.get('l5_pass', '-')}/{m.get('l5_total', '-')}"
        )
        contrib_lines.append(f"| `{tag}` | {arch} | {len(fset)} | **{len(unique_files)}** | {pass_str} |")

    for tag, fset in sorted(hw_file_sets.items()):
        others = set().union(*(s for t, s in hw_file_sets.items() if t != tag)) if len(hw_file_sets) > 1 else set()
        unique_files = sorted(fset - others)
        if unique_files:
            contrib_lines += ["", f"### Files Exclusively Covered by `{tag}` ({len(unique_files)})", ""]
            for uf in unique_files[:30]:
                contrib_lines.append(f"- `{uf}`")

    (out_dir / "hw_contribution.md").write_text("\n".join(contrib_lines) + "\n", encoding="utf-8")

    # 2. Whole-repo branch coverage table
    analysis = analyze_repo_coverage(merged_prod)
    untested_re, tested_list, untested_labels = _dynamic_untested_hw_regex(metas)

    full_lines = [
        f"# VeOmni All-Hardware Unified Coverage Report (`{commit_dir.name}`)",
        "",
        f"- **Tested Hardware Profiles**: `{', '.join(tested_list)}`",
        f"- **Remaining Untested-Hardware Whitelist**: `{', '.join(untested_labels)}`",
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
    (out_dir / "full_report.md").write_text("\n".join(full_lines) + "\n", encoding="utf-8")

    # 3. Dynamic-exemption Dual-Coverage Diff (P0 TEST-ONLY / P1 NEITHER-HIT / P2 CONSTANT)
    py_files = sorted((REPO_ROOT / "veomni").rglob("*.py"))
    p0: list[dict[str, Any]] = []
    p0_exempt: list[dict[str, Any]] = []
    p1: list[dict[str, Any]] = []
    p2: list[dict[str, Any]] = []
    pkg_p0: Counter[str] = Counter()
    file_p0: Counter[str] = Counter()
    file_p1: Counter[str] = Counter()

    for pf in py_files:
        rel = str(pf.relative_to(REPO_ROOT))
        parts = rel.split("/")
        pkg = f"{parts[0]}/{parts[1]}" if len(parts) > 2 else parts[0]
        pc = merged_prod.get(rel)
        tc = merged_test.get(rel)
        if pc is None and tc is None:
            continue

        for r in extract_file_ifs(pf, rel):
            if r.body_is_failfast and not r.has_else:
                continue
            p_fn, p_cond, p_true, p_false = eval_if(r, pc)
            t_fn, t_cond, t_true, t_false = eval_if(r, tc)
            exempt = bool(untested_re.search(rel) or untested_re.search(r.test_src))

            sides = []
            if t_true and not p_true and not r.body_is_failfast:
                sides.append("TRUE_BODY")
            if t_false and not p_false and not r.else_is_failfast and (r.has_else or (p_cond and p_true)):
                sides.append("FALSE/ELSE")

            if sides and p_fn:
                item = {
                    "file": rel,
                    "pkg": pkg,
                    "line": r.lineno,
                    "fn": r.enclosing_fn,
                    "sides": sides,
                    "test_src": r.test_src,
                }
                if exempt:
                    p0_exempt.append(item)
                else:
                    p0.append(item)
                    pkg_p0[pkg] += 1
                    file_p0[rel] += 1

            if p_fn and not p_cond and not t_cond and not exempt:
                p1.append({"file": rel, "pkg": pkg, "line": r.lineno, "fn": r.enclosing_fn, "test_src": r.test_src})
                file_p1[rel] += 1

            if p_cond and (p_true ^ p_false) and not (t_true and t_false) and not exempt:
                if not ((p_true and r.else_is_failfast) or (p_false and r.body_is_failfast)):
                    p2.append(
                        {
                            "file": rel,
                            "pkg": pkg,
                            "line": r.lineno,
                            "fn": r.enclosing_fn,
                            "tag": "ALWAYS_TRUE" if p_true else "ALWAYS_FALSE",
                            "test_src": r.test_src,
                        }
                    )

    diff_lines = [
        f"# VeOmni All-Hardware P0 `TEST-ONLY` & Dead Branch Report (`{commit_dir.name}`)",
        "",
        f"- **Tested Hardware Profiles**: `{', '.join(tested_list)}`",
        f"- **Untested-Hardware Whitelist**: `{', '.join(untested_labels)}`",
        f"- **P0 — Actionable `TEST-ONLY` Branches (Inside Live Prod Functions)**: **{len(p0)}** *(exempted untested-hw: {len(p0_exempt)})*",
        f"- **P1 — Actionable `NEITHER-HIT` Dead Branches (Inside Live Prod Functions)**: **{len(p1)}**",
        f"- **P2 — Actionable Constant (`ALWAYS_TRUE`/`ALWAYS_FALSE`) Branches**: **{len(p2)}**",
        "",
        "## P0 `TEST-ONLY` by Subsystem",
        "",
        "| Subsystem | Actionable P0 `TEST-ONLY` |",
        "| --- | ---: |",
    ]
    for pkg, cnt in pkg_p0.most_common():
        diff_lines.append(f"| `{pkg}` | {cnt} |")

    diff_lines += [
        "",
        "## Top 30 Hotspot Files by P0 `TEST-ONLY`",
        "",
        "| File | P0 `TEST-ONLY` | P1 `NEITHER-HIT` |",
        "| --- | ---: | ---: |",
    ]
    for fn, cnt in file_p0.most_common(30):
        diff_lines.append(f"| `{fn}` | {cnt} | {file_p1.get(fn, 0)} |")

    for label, prefixes in [
        ("`veomni/ops/`", ("veomni/ops/",)),
        ("`veomni/models/`", ("veomni/models/",)),
        (
            "`veomni/distributed/`, `veomni/trainer/`, `veomni/optim/`, `veomni/checkpoint/`, `veomni/lora/`",
            ("veomni/distributed/", "veomni/trainer/", "veomni/optim/", "veomni/checkpoint/", "veomni/lora/"),
        ),
    ]:
        diff_lines += ["", f"## Sample P0 `TEST-ONLY` in {label} (First 40)", ""]
        for x in [i for i in p0 if i["file"].startswith(prefixes)][:40]:
            diff_lines.append(
                f"- `{x['file']}:{x['line']}` (`{x['fn']}`) **[{','.join(x['sides'])}]**: `if {x['test_src'][:100]}`"
            )

    (out_dir / "test_only_report.md").write_text("\n".join(diff_lines) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(
        "\n".join(contrib_lines[:22] + ["", "---", ""] + full_lines[:26] + ["", "---", ""] + diff_lines[:28]) + "\n",
        encoding="utf-8",
    )

    print(f"Unified all-hardware report written to {out_dir}")
    print(f"  Profiles merged : {tested_list}")
    print(f"  Total files hit : {tot['files_hit']}/{tot['files_total']} | Both-hit: {tot['both_hit']}")
    print(f"  P0 TEST-ONLY    : {len(p0)} (exempted untested-hw: {len(p0_exempt)})")
    print(f"  P1 NEITHER-HIT  : {len(p1)} | P2 CONSTANT: {len(p2)}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge all card-type coverage profiles under a shared HDFS commit dir."
    )
    parser.add_argument(
        "--commit-dir", type=str, required=True, help="Path like /mnt/hdfs/user_dir/veomni/converage/<COMMIT_SHA>"
    )
    parser.add_argument("--allow-mixed-commits", action="store_true")
    args = parser.parse_args()
    merge_commit_directory(Path(args.commit_dir), allow_mixed_commits=args.allow_mixed_commits)


if __name__ == "__main__":
    main()
