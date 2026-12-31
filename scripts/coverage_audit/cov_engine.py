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

"""Zero-dependency Python 3.12 sys.monitoring branch coverage engine + device helpers + AST analyzer."""

from __future__ import annotations

import ast
import dis
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
VEOMNI_PREFIX = str((REPO_ROOT / "veomni").resolve()) + os.sep


# ---------------------------------------------------------------------------
# 1. Cross-platform (CUDA + Ascend NPU) device & visible-card slicing helpers
# ---------------------------------------------------------------------------


def discover_visible_cards(max_cards: int = 8) -> tuple[str, list[str]]:
    """Return ``(device_type, visible_card_ids)`` respecting CI runner slices.

    On Ascend 910B CI, odd-numbered slices expose cards ``8..15`` via
    ``ASCEND_RT_VISIBLE_DEVICES`` / ``ASCEND_VISIBLE_DEVICES``. Never hardcode
    ``0..7`` when assigning cards to child workers.
    """
    from veomni.utils.device import get_device_type, get_torch_device

    dev_type = get_device_type()
    raw_env = ""
    if dev_type == "npu":
        raw_env = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("ASCEND_VISIBLE_DEVICES") or ""
    elif dev_type == "cuda":
        raw_env = os.environ.get("CUDA_VISIBLE_DEVICES") or ""

    if raw_env.strip():
        cards = [c.strip() for c in raw_env.split(",") if c.strip()]
    else:
        try:
            count = int(get_torch_device().device_count())
        except Exception:
            count = 1
        cards = [str(i) for i in range(max(1, count))]

    return dev_type, cards[:max_cards]


def build_child_env(dev_type: str, cards: list[str], extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment pinned to ``cards`` on CUDA or Ascend NPU."""
    env = os.environ.copy()
    card_str = ",".join(cards)
    if dev_type == "npu":
        env["ASCEND_RT_VISIBLE_DEVICES"] = card_str
        env["ASCEND_VISIBLE_DEVICES"] = card_str
    elif dev_type == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = card_str
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.setdefault("HF_HUB_OFFLINE", "1")
    if extra:
        env.update(extra)
    return env


def get_local_device(local_rank: int = 0):
    import torch

    from veomni.utils.device import get_device_type, get_torch_device

    dev_type = get_device_type()
    if dev_type != "cpu":
        get_torch_device().set_device(local_rank)
        return torch.device(f"{dev_type}:{local_rank}")
    return torch.device("cpu")


def clear_device_cache() -> None:
    from veomni.utils.device import empty_cache

    try:
        empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 2. Whole-repo sys.monitoring branch + line tracer
# ---------------------------------------------------------------------------


class WholeRepoBranchTracer:
    """Near-native speed line + branch tracer for all files under ``veomni/``."""

    def __init__(self, prefix: str = VEOMNI_PREFIX) -> None:
        self.prefix = prefix
        self.hit_lines: dict[str, set[int]] = defaultdict(set)
        self._raw_branches: dict[tuple[str, Any], dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        self.tool_id = sys.monitoring.COVERAGE_ID
        self._active = False

    def _on_line(self, code, lineno: int):
        fn = code.co_filename
        if not fn.startswith(self.prefix):
            return sys.monitoring.DISABLE
        self.hit_lines[fn].add(lineno)
        return sys.monitoring.DISABLE

    def _on_branch(self, code, offset: int, dest: int):
        fn = code.co_filename
        if not fn.startswith(self.prefix):
            return sys.monitoring.DISABLE
        seen = self._raw_branches[(fn, code)][offset]
        seen.add(dest)
        if len(seen) >= 2:
            return sys.monitoring.DISABLE
        return None

    def start(self) -> None:
        if self._active:
            return
        sys.monitoring.use_tool_id(self.tool_id, "veomni_coverage_audit")
        sys.monitoring.register_callback(self.tool_id, sys.monitoring.events.LINE, self._on_line)
        sys.monitoring.register_callback(self.tool_id, sys.monitoring.events.BRANCH, self._on_branch)
        sys.monitoring.set_events(
            self.tool_id,
            sys.monitoring.events.LINE | sys.monitoring.events.BRANCH,
        )
        self._active = True

    def stop(self) -> dict[str, dict[str, Any]]:
        if self._active:
            sys.monitoring.set_events(self.tool_id, 0)
            sys.monitoring.register_callback(self.tool_id, sys.monitoring.events.LINE, None)
            sys.monitoring.register_callback(self.tool_id, sys.monitoring.events.BRANCH, None)
            sys.monitoring.free_tool_id(self.tool_id)
            self._active = False

        branch_jumps: dict[str, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        for (fn, code), off_map in self._raw_branches.items():
            try:
                pos = {inst.offset: inst.positions.lineno for inst in dis.get_instructions(code)}
            except Exception:
                continue
            for off, dests in off_map.items():
                src_ln = pos.get(off)
                if src_ln is None:
                    continue
                for d in dests:
                    dst_ln = pos.get(d)
                    if dst_ln is not None:
                        branch_jumps[fn][src_ln].add(dst_ln)

        out: dict[str, dict[str, Any]] = {}
        all_files = set(self.hit_lines.keys()) | set(branch_jumps.keys())
        for fn in all_files:
            try:
                rel = str(Path(fn).resolve().relative_to(REPO_ROOT))
            except Exception:
                continue
            out[rel] = {
                "hit_lines": sorted(self.hit_lines.get(fn, set())),
                "branch_jumps": {str(k): sorted(v) for k, v in branch_jumps.get(fn, {}).items()},
            }
        return out


def save_cov(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Normalize sets -> sorted lists if needed
    serializable = {}
    for rel, entry in data.items():
        serializable[rel] = {
            "hit_lines": sorted(entry.get("hit_lines", ())),
            "branch_jumps": {str(k): sorted(v) for k, v in entry.get("branch_jumps", {}).items()},
        }
    path.write_text(json.dumps(serializable), encoding="utf-8")


def merge_cov_dicts(cov_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged_lines: dict[str, set[int]] = defaultdict(set)
    merged_jumps: dict[str, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for cov in cov_list:
        for rel, entry in cov.items():
            merged_lines[rel].update(entry.get("hit_lines", ()))
            for k, vs in entry.get("branch_jumps", {}).items():
                merged_jumps[rel][int(k)].update(vs)
    out = {}
    for rel in sorted(set(merged_lines.keys()) | set(merged_jumps.keys())):
        out[rel] = {
            "hit_lines": merged_lines[rel],
            "branch_jumps": dict(merged_jumps[rel]),
        }
    return out


def load_and_merge_cov_files(paths: list[Path]) -> dict[str, dict[str, Any]]:
    loaded = []
    for p in paths:
        if p.is_file():
            loaded.append(json.loads(p.read_text(encoding="utf-8")))
    return merge_cov_dicts(loaded)


# ---------------------------------------------------------------------------
# 3. AST Fail-Fast & Function-Scoped Branch Analyzer
# ---------------------------------------------------------------------------


def is_failfast_body(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    for s in stmts:
        if isinstance(s, (ast.Raise, ast.Assert)):
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            fn = s.value.func
            if isinstance(fn, ast.Attribute) and fn.attr in {
                "warning",
                "warning_rank0",
                "error",
                "error_rank0",
                "info",
                "info_rank0",
                "debug",
            }:
                continue
        if isinstance(s, ast.Assign):
            continue
        return False
    return isinstance(stmts[-1], (ast.Raise, ast.Assert))


def is_boilerplate_if(node: ast.If) -> bool:
    t = node.test
    if isinstance(t, ast.Name) and t.id == "TYPE_CHECKING":
        return True
    if isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING":
        return True
    if isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__":
        return True
    return False


def first_exec_lines(stmts: list[ast.stmt]) -> set[int]:
    if not stmts:
        return set()
    first = stmts[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        if len(stmts) > 1:
            first = stmts[1]
    start = first.lineno
    end = getattr(first, "end_lineno", start) or start
    if isinstance(first, ast.If):
        end = getattr(first.test, "end_lineno", start) or start
    elif isinstance(first, (ast.For, ast.AsyncFor)):
        end = getattr(first.iter, "end_lineno", start) or start
    elif isinstance(first, ast.With):
        end = getattr(first.items[-1], "end_lineno", start) or start
    elif isinstance(first, ast.Try):
        end = start
    return set(range(start, end + 1))


@dataclass
class IfRecord:
    rel_file: str
    enclosing_fn: str
    fn_first_lines: set[int]
    lineno: int
    test_src: str
    has_else: bool
    body_is_failfast: bool
    else_is_failfast: bool
    cond_lines: set[int]
    body_first_lines: set[int]
    body_range: tuple[int, int]
    else_first_lines: set[int]


def extract_file_ifs(abs_file: Path, rel_file: str) -> list[IfRecord]:
    try:
        src = abs_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_file)
    except Exception:
        return []

    records: list[IfRecord] = []

    def walk(node: ast.AST, fn_name: str, fn_lines: set[int]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = f"{fn_name}.{node.name}" if fn_name else node.name
            fn_lines = first_exec_lines(node.body)
        elif isinstance(node, ast.ClassDef):
            fn_name = f"{fn_name}.{node.name}" if fn_name else node.name
        elif isinstance(node, ast.If):
            if not is_boilerplate_if(node):
                cond_end = getattr(node.test, "end_lineno", node.lineno) or node.lineno
                b_start = node.body[0].lineno
                b_end = getattr(node.body[-1], "end_lineno", b_start) or b_start
                records.append(
                    IfRecord(
                        rel_file=rel_file,
                        enclosing_fn=fn_name or "<module>",
                        fn_first_lines=fn_lines,
                        lineno=node.lineno,
                        test_src=ast.unparse(node.test),
                        has_else=bool(node.orelse),
                        body_is_failfast=is_failfast_body(node.body),
                        else_is_failfast=is_failfast_body(node.orelse) if node.orelse else False,
                        cond_lines=set(range(node.lineno, cond_end + 1)),
                        body_first_lines=first_exec_lines(node.body),
                        body_range=(b_start, b_end),
                        else_first_lines=first_exec_lines(node.orelse) if node.orelse else set(),
                    )
                )
        for child in ast.iter_child_nodes(node):
            walk(child, fn_name, fn_lines)

    walk(tree, "", set())
    records.sort(key=lambda r: r.lineno)
    return records


def eval_if(rec: IfRecord, cov_entry: dict[str, Any] | None) -> tuple[bool, bool, bool, bool]:
    """Return ``(fn_hit, cond_hit, true_hit, false_hit)``."""
    if cov_entry is None:
        return (False, False, False, False)
    hit_lines: set[int] = cov_entry["hit_lines"]
    jumps: dict[int, set[int]] = cov_entry["branch_jumps"]

    fn_hit = bool(rec.fn_first_lines & hit_lines) if rec.fn_first_lines else True
    cond_hit = bool(rec.cond_lines & hit_lines)
    true_hit = bool(rec.body_first_lines & hit_lines)

    if rec.has_else:
        false_hit = bool(rec.else_first_lines & hit_lines)
    else:
        b_start, b_end = rec.body_range
        false_hit = False
        for cln in rec.cond_lines:
            for dst in jumps.get(cln, ()):
                if dst < b_start or dst > b_end:
                    false_hit = True
                    break
            if false_hit:
                break
    return (fn_hit, cond_hit, true_hit, false_hit)


def analyze_repo_coverage(merged_cov: dict[str, dict[str, Any]]) -> dict[str, Any]:
    py_files = sorted((REPO_ROOT / "veomni").rglob("*.py"))

    pkg_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    file_summaries = []
    executed_fn_always_one_side = []
    executed_fn_never_reached_if = []

    for pf in py_files:
        rel = str(pf.relative_to(REPO_ROOT))
        parts = rel.split("/")
        pkg = f"{parts[0]}/{parts[1]}" if len(parts) > 2 else parts[0]

        cov_entry = merged_cov.get(rel)
        file_hit = cov_entry is not None and len(cov_entry["hit_lines"]) > 0
        pkg_stats[pkg]["files_total"] += 1
        if file_hit:
            pkg_stats[pkg]["files_hit"] += 1

        recs = extract_file_ifs(pf, rel)
        f_logic = 0
        f_failfast = 0
        f_both = 0
        f_one_side = 0
        f_unreached_in_hit_fn = 0
        f_unreached_cold_fn = 0

        for r in recs:
            if r.body_is_failfast and not r.has_else:
                f_failfast += 1
                pkg_stats[pkg]["failfast_exempted"] += 1
                continue
            f_logic += 1
            pkg_stats[pkg]["logic_if"] += 1

            fn_hit, cond_hit, true_hit, false_hit = eval_if(r, cov_entry)

            if true_hit and false_hit:
                f_both += 1
                pkg_stats[pkg]["both_hit"] += 1
            elif cond_hit and (true_hit ^ false_hit):
                if (true_hit and r.else_is_failfast) or (false_hit and r.body_is_failfast):
                    f_failfast += 1
                    pkg_stats[pkg]["failfast_exempted"] += 1
                    f_logic -= 1
                    pkg_stats[pkg]["logic_if"] -= 1
                else:
                    f_one_side += 1
                    pkg_stats[pkg]["one_side"] += 1
                    tag = "ALWAYS_TRUE" if true_hit else "ALWAYS_FALSE"
                    executed_fn_always_one_side.append((rel, r.lineno, r.enclosing_fn, tag, r.test_src))
            elif cond_hit and not true_hit and not false_hit:
                f_one_side += 1
                pkg_stats[pkg]["one_side"] += 1
            else:
                if fn_hit:
                    f_unreached_in_hit_fn += 1
                    pkg_stats[pkg]["never_hit_in_live_fn"] += 1
                    executed_fn_never_reached_if.append((rel, r.lineno, r.enclosing_fn, r.test_src))
                else:
                    f_unreached_cold_fn += 1
                    pkg_stats[pkg]["never_hit_cold_fn"] += 1

        if file_hit and f_logic > 0:
            file_summaries.append(
                {
                    "file": rel,
                    "pkg": pkg,
                    "logic_if": f_logic,
                    "failfast": f_failfast,
                    "both_hit": f_both,
                    "one_side": f_one_side,
                    "dead_in_live_fn": f_unreached_in_hit_fn,
                    "cold_fn_if": f_unreached_cold_fn,
                    "suspect_total": f_one_side + f_unreached_in_hit_fn,
                }
            )

    file_summaries.sort(key=lambda x: x["suspect_total"], reverse=True)
    return {
        "pkg_stats": {k: dict(v) for k, v in sorted(pkg_stats.items())},
        "file_summaries": file_summaries,
        "always_one_side": executed_fn_always_one_side,
        "dead_in_live_fn": executed_fn_never_reached_if,
    }


# Hardware/platform regex for cross-platform diff classification.
# When both GPU and NPU coverage are merged, only non-CI platforms (MLU/XPU/ROCm/Hopper-only/missing optional wheels)
# remain in this bucket.
NON_CI_PLATFORM_RE = re.compile(
    r"(mlu|xpu|rocm|hip|sm90|sm100|compute_capability|_HOPPER|_BLACKWELL|"
    r"magi_attention|sage_attention|flash_attention_3|flash_attention_4|"
    r"aiter|tilelang|deep_gemm|deepgemm|IS_MLU_AVAILABLE|IS_XPU_AVAILABLE|"
    r"is_rocm|is_mlu|MODELING_BACKEND|_HAS_|is_package_available)",
    re.IGNORECASE,
)

NPU_PLATFORM_RE = re.compile(
    r"(npu|cann|torch_npu|hccl|ascend|IS_NPU_AVAILABLE|is_npu)",
    re.IGNORECASE,
)


def is_excluded_platform_branch(rel_file: str, test_src: str, *, include_npu: bool) -> bool:
    if any(k in rel_file for k in ("/tilelang.py",)):
        return True
    if NON_CI_PLATFORM_RE.search(test_src):
        return True
    if not include_npu:
        if any(k in rel_file for k in ("/cann.py", "/torch_npu.py", "/npu_", "_asc.py", "hccl_")):
            return True
        if NPU_PLATFORM_RE.search(test_src):
            return True
    return False


def compute_dual_diff(
    prod_cov: dict[str, Any],
    test_cov: dict[str, Any],
    *,
    has_npu_cov: bool = False,
) -> dict[str, Any]:
    py_files = sorted((REPO_ROOT / "veomni").rglob("*.py"))

    p0_test_only: list[dict[str, Any]] = []
    p0_platform_test_only: list[dict[str, Any]] = []
    p1_neither_live_fn: list[dict[str, Any]] = []
    p1_platform_neither: list[dict[str, Any]] = []
    p2_constant: list[dict[str, Any]] = []

    pkg_p0: Counter[str] = Counter()
    file_p0: Counter[str] = Counter()
    file_p1: Counter[str] = Counter()

    for pf in py_files:
        rel = str(pf.relative_to(REPO_ROOT))
        parts = rel.split("/")
        pkg = f"{parts[0]}/{parts[1]}" if len(parts) > 2 else parts[0]

        pc = prod_cov.get(rel)
        tc = test_cov.get(rel)
        if pc is None and tc is None:
            continue

        recs = extract_file_ifs(pf, rel)
        for r in recs:
            if r.body_is_failfast and not r.has_else:
                continue
            p_fn, p_cond, p_true, p_false = eval_if(r, pc)
            t_fn, t_cond, t_true, t_false = eval_if(r, tc)
            plat = is_excluded_platform_branch(rel, r.test_src, include_npu=has_npu_cov)

            test_only_sides = []
            if t_true and not p_true and not r.body_is_failfast:
                test_only_sides.append("TRUE_BODY")
            if t_false and not p_false and not r.else_is_failfast:
                if r.has_else or (p_cond and p_true):
                    test_only_sides.append("FALSE/ELSE")

            if test_only_sides and p_fn:
                item = {
                    "file": rel,
                    "pkg": pkg,
                    "line": r.lineno,
                    "fn": r.enclosing_fn,
                    "sides": test_only_sides,
                    "test_src": r.test_src,
                }
                if plat:
                    p0_platform_test_only.append(item)
                else:
                    p0_test_only.append(item)
                    pkg_p0[pkg] += 1
                    file_p0[rel] += 1

            if p_fn and not p_cond and not t_cond:
                item = {"file": rel, "pkg": pkg, "line": r.lineno, "fn": r.enclosing_fn, "test_src": r.test_src}
                if plat:
                    p1_platform_neither.append(item)
                else:
                    p1_neither_live_fn.append(item)
                    file_p1[rel] += 1

            if p_cond and (p_true ^ p_false) and not (t_true and t_false) and not plat:
                if not ((p_true and r.else_is_failfast) or (p_false and r.body_is_failfast)):
                    p2_constant.append(
                        {
                            "file": rel,
                            "pkg": pkg,
                            "line": r.lineno,
                            "fn": r.enclosing_fn,
                            "tag": "ALWAYS_TRUE" if p_true else "ALWAYS_FALSE",
                            "test_src": r.test_src,
                        }
                    )

    return {
        "p0_test_only": p0_test_only,
        "p0_platform_test_only": p0_platform_test_only,
        "p1_neither_live_fn": p1_neither_live_fn,
        "p1_platform_neither": p1_platform_neither,
        "p2_constant": p2_constant,
        "pkg_p0": dict(pkg_p0.most_common()),
        "file_p0": file_p0.most_common(30),
        "file_p1": file_p1.most_common(25),
    }
