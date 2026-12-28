#!/usr/bin/env python3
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

"""Lightweight AST-based test hygiene checker enforcing objective rules in tests/AGENTS.md.

Designed to run in <1s on CPU-only CI runners without third-party dependencies.
In ``--diff-base`` mode, newly added/copied test files under ``tests/`` are
checked for all rules (including unmarked pure-CPU tests), while modified or
renamed legacy test files are checked only on newly added lines so unrelated
historical code is never flagged.

Inline escape hatch for genuinely exceptional cases::

    # test-hygiene: ignore[sys-modules-mutation]
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


IGNORE_RE = re.compile(r"#\s*test-hygiene:\s*ignore\[([a-z0-9_,\s-]+)\]")
HUNK_NEW_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

PRIVATE_INTERNAL_NAMES = frozenset({"_fsdp_state", "_get_fsdp_state", "_make_subclass"})
SYS_MODULES_MUTATION_METHODS = frozenset({"setdefault", "update", "pop", "popitem", "clear"})
MONKEYPATCH_MUTATION_METHODS = frozenset({"setitem", "delitem"})

# Env var names indicating machine-local checkpoints unavailable in CI.
# Deliberately excludes PyTorch distributed vars (LOCAL_RANK, LOCAL_WORLD_SIZE)
# and shared CI NFS variables (CI_*).
LOCAL_CKPT_ENV_RE = re.compile(
    r"^(?!CI_)(?:(?:[A-Z0-9_]+_)?(?:MODEL|CKPT|CHECKPOINT)_PATH"
    r"|LOCAL_(?:MODEL|CKPT|CHECKPOINT)[A-Z0-9_]*"
    r"|LOCAL_[A-Z0-9_]+_(?:PATH|DIR))$"
)

# Directories that launch external training scripts/subprocesses by design.
UNMARKED_CPU_SKIP_PREFIXES = ("tests/e2e/", "tests/train_scripts/")

# Conservative tokens indicating a test file may touch accelerators, distributed
# process groups, GPU/NPU kernels, or external training subprocesses. Any match
# suppresses `unmarked-cpu-test` to keep false positives at zero.
ACCELERATOR_OR_LAUNCH_TOKENS = (
    "launch_plan",
    "ci_launch_plan",
    "LaunchSpec",
    'device="accelerator"',
    "device='accelerator'",
    "subprocess",
    "os.system",
    "get_torch_device",
    "get_device_type",
    "get_device_id",
    "get_dist_interface",
    "IS_CUDA_AVAILABLE",
    "IS_NPU_AVAILABLE",
    "IS_XPU_AVAILABLE",
    "is_nvidia_cuda_device",
    "is_torch_npu_available",
    "torch.cuda",
    "torch.npu",
    "torch_npu",
    "torch.xpu",
    ".cuda(",
    ".npu(",
    '"cuda"',
    "'cuda'",
    '"npu"',
    "'npu'",
    "nccl",
    "hccl",
    "torchrun",
    "mp.spawn",
    "spawn_with_rendezvous",
    "init_process_group",
    "torch.distributed",
    "parallel_state",
    "init_parallel_state",
    "fully_shard",
    "build_parallelize_model",
    "requires_sm",
    "get_device_capability",
    "device_count",
    "empty_cache",
    "synchronize",
    "triton",
    "flash_attn",
    "quack",
    "deep_gemm",
    "tilelang",
    "veomni.ops.kernels",
    "compare_multi_gpu",
    "run_distributed",
    "tests.e2e",
    "tests.precision",
)


def _is_test_module(path: Path) -> bool:
    return path.suffix == ".py" and (path.name.startswith("test_") or path.name.endswith("_test.py"))


def _ignored_rules_by_line(lines: list[str]) -> tuple[set[str], dict[int, set[str]]]:
    file_ignored: set[str] = set()
    line_ignored: dict[int, set[str]] = {}
    for idx, line in enumerate(lines, start=1):
        match = IGNORE_RE.search(line)
        if not match:
            continue
        rules = {item.strip() for item in match.group(1).split(",") if item.strip()}
        line_ignored[idx] = rules
        if line.lstrip().startswith("#"):
            file_ignored.update(rules)
    return file_ignored, line_ignored


def _is_sys_modules_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _is_sys_modules_string(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "sys.modules"


def _is_patch_dict_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "dict":
        base = func.value
        if isinstance(base, ast.Name) and base.id == "patch":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "patch":
            return True
    return False


def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _is_pytest_skip_call(node: ast.Call) -> bool:
    return _dotted_name(node.func) in {"pytest.skip", "unittest.skip"}


def _is_pytest_skipif_call(node: ast.Call) -> bool:
    return _dotted_name(node.func) in {"pytest.mark.skipif", "mark.skipif", "unittest.skipIf"}


def _is_env_lookup(node: ast.AST) -> bool:
    """Return True if ``node`` reads from ``os.environ`` or ``os.getenv``."""
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and _dotted_name(child.func) in {"os.getenv", "os.environ.get"}:
            return True
        if isinstance(child, ast.Subscript) and _dotted_name(child.value) == "os.environ":
            return True
    return False


def _collect_local_ckpt_env_vars(tree: ast.Module) -> set[str]:
    """Find module-level variables initialized from local checkpoint env vars."""
    local_vars: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if _is_env_lookup(stmt.value) and _expr_references_local_ckpt_env(stmt.value, set()):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        local_vars.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if _is_env_lookup(stmt.value) and _expr_references_local_ckpt_env(stmt.value, set()):
                if isinstance(stmt.target, ast.Name):
                    local_vars.add(stmt.target.id)
    return local_vars


def _expr_references_local_ckpt_env(node: ast.AST, env_bound_vars: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            if LOCAL_CKPT_ENV_RE.match(child.value):
                return True
        elif isinstance(child, ast.Name) and (child.id in env_bound_vars or LOCAL_CKPT_ENV_RE.match(child.id)):
            return True
    return False


def _expr_references_scripts_dir(node: ast.AST, assigned_exprs: dict[str, ast.AST]) -> bool:
    """Return True if a path expression targets the top-level ``scripts/`` directory."""
    visited: set[str] = set()

    def _check(expr: ast.AST) -> bool:
        for child in ast.walk(expr):
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                val = child.value.replace("\\", "/")
                if val == "scripts" or val.startswith("scripts/") or "/scripts/" in val or val.endswith("/scripts"):
                    return True
            elif isinstance(child, ast.Name) and child.id in assigned_exprs and child.id not in visited:
                visited.add(child.id)
                if _check(assigned_exprs[child.id]):
                    return True
        return False

    return _check(node)


def _collect_simple_assignments(tree: ast.AST) -> dict[str, ast.AST]:
    """Collect simple variable -> value bindings for lightweight path resolution."""
    bindings: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bindings[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                bindings[node.target.id] = node.value
    return bindings


def _has_test_definitions(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            return True
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            return True
    return False


def check_file(
    path: Path,
    *,
    repo_root: Path,
    check_unmarked_cpu: bool = True,
    allowed_lines: set[int] | None = None,
) -> list[Violation]:
    """Run static hygiene checks on a single Python file under ``tests/``."""
    try:
        rel_posix = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_posix = path.as_posix()

    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    file_ignored, line_ignored = _ignored_rules_by_line(lines)

    try:
        tree = ast.parse(source, filename=rel_posix)
    except SyntaxError:
        return []

    violations: list[Violation] = []

    def add(
        line: int,
        rule: str,
        message: str,
        *,
        end_line: int | None = None,
        respect_allowed_lines: bool = True,
    ) -> None:
        span_end = max(line, end_line or line)
        if rule in file_ignored:
            return
        if any(rule in line_ignored.get(ln, ()) for ln in range(line, span_end + 1)):
            return
        if respect_allowed_lines and allowed_lines is not None:
            if not any(ln in allowed_lines for ln in range(line, span_end + 1)):
                return
        violations.append(Violation(path=rel_posix, line=line, rule=rule, message=message))

    # 1. File-level check: pure-CPU test file missing LaunchSpec(device="cpu").
    if (
        check_unmarked_cpu
        and _is_test_module(path)
        and not rel_posix.startswith(UNMARKED_CPU_SKIP_PREFIXES)
        and _has_test_definitions(tree)
        and not any(token in source for token in ACCELERATOR_OR_LAUNCH_TOKENS)
    ):
        add(
            1,
            "unmarked-cpu-test",
            "Pure-CPU test file has no launch_plan marker and reserves an accelerator card by default; "
            'add `pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))` (tests/AGENTS.md).',
            respect_allowed_lines=False,
        )

    env_bound_vars = _collect_local_ckpt_env_vars(tree)
    assigned_exprs = _collect_simple_assignments(tree)

    for node in ast.walk(tree):
        end_line = getattr(node, "end_lineno", None)

        # 2. sys.modules mutation checks.
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and _is_sys_modules_expr(target.value):
                    add(
                        node.lineno,
                        "sys-modules-mutation",
                        "Do not mutate `sys.modules` in tests to stub imports (tests/AGENTS.md).",
                        end_line=end_line,
                    )
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Subscript) and _is_sys_modules_expr(node.target.value):
                add(
                    node.lineno,
                    "sys-modules-mutation",
                    "Do not mutate `sys.modules` in tests to stub imports (tests/AGENTS.md).",
                    end_line=end_line,
                )
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and _is_sys_modules_expr(target.value):
                    add(
                        node.lineno,
                        "sys-modules-mutation",
                        "Do not mutate `sys.modules` in tests to stub imports (tests/AGENTS.md).",
                        end_line=end_line,
                    )
        elif isinstance(node, ast.Call):
            func = node.func
            # sys.modules.setdefault / update / pop / popitem / clear
            if (
                isinstance(func, ast.Attribute)
                and func.attr in SYS_MODULES_MUTATION_METHODS
                and _is_sys_modules_expr(func.value)
            ):
                add(
                    node.lineno,
                    "sys-modules-mutation",
                    f"Do not mutate `sys.modules` via `.{func.attr}()` in tests (tests/AGENTS.md).",
                    end_line=end_line,
                )
            # monkeypatch.setitem(sys.modules, ...) / delitem(sys.modules, ...)
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in MONKEYPATCH_MUTATION_METHODS
                and node.args
                and _is_sys_modules_expr(node.args[0])
            ):
                add(
                    node.lineno,
                    "sys-modules-mutation",
                    f"Do not mutate `sys.modules` via `monkeypatch.{func.attr}()` in tests (tests/AGENTS.md).",
                    end_line=end_line,
                )
            # patch.dict(sys.modules, ...) or patch.dict("sys.modules", ...)
            elif (
                _is_patch_dict_call(node)
                and node.args
                and (_is_sys_modules_expr(node.args[0]) or _is_sys_modules_string(node.args[0]))
            ):
                add(
                    node.lineno,
                    "sys-modules-mutation",
                    "Do not mutate `sys.modules` via `patch.dict()` in tests (tests/AGENTS.md).",
                    end_line=end_line,
                )

            # 3. importlib.util.spec_from_file_location loading scripts/.
            if (isinstance(func, ast.Attribute) and func.attr == "spec_from_file_location") or (
                isinstance(func, ast.Name) and func.id == "spec_from_file_location"
            ):
                loc_arg = node.args[1] if len(node.args) >= 2 else None
                if loc_arg is None:
                    for kw in node.keywords:
                        if kw.arg == "location":
                            loc_arg = kw.value
                            break
                if loc_arg is not None and _expr_references_scripts_dir(loc_arg, assigned_exprs):
                    add(
                        node.lineno,
                        "importlib-scripts-load",
                        "Do not load standalone `scripts/` files via `spec_from_file_location` in unit tests; "
                        "move reusable logic into `veomni/` (tests/AGENTS.md).",
                        end_line=end_line,
                    )

            # 5a. Declarative @pytest.mark.skipif(...) referencing local checkpoint env vars.
            if _is_pytest_skipif_call(node):
                cond_args = list(node.args[:1]) + [kw.value for kw in node.keywords if kw.arg == "condition"]
                if any(_expr_references_local_ckpt_env(arg, env_bound_vars) for arg in cond_args):
                    add(
                        node.lineno,
                        "local-checkpoint-skip",
                        "Do not commit tests gated on local checkpoint env vars; "
                        "use synthetic configs under `tests/toy_config/` or `tests/models/tiny_configs.py` (tests/AGENTS.md).",
                        end_line=end_line,
                    )

        # 5b. Imperative `if not MY_MODEL_PATH: pytest.skip(...)`.
        if isinstance(node, ast.If) and _expr_references_local_ckpt_env(node.test, env_bound_vars):
            for body_stmt in node.body:
                for child in ast.walk(body_stmt):
                    if isinstance(child, ast.Call) and _is_pytest_skip_call(child):
                        add(
                            node.lineno,
                            "local-checkpoint-skip",
                            "Do not commit tests gated on local checkpoint env vars; "
                            "use synthetic configs under `tests/toy_config/` or `tests/models/tiny_configs.py` (tests/AGENTS.md).",
                            end_line=getattr(child, "end_lineno", None) or child.lineno,
                        )
                        break

        # 4. Private PyTorch/FSDP internals.
        if isinstance(node, ast.Attribute) and node.attr in PRIVATE_INTERNAL_NAMES:
            add(
                node.lineno,
                "private-framework-internals",
                f"Do not couple tests to private framework internal `{node.attr}` (tests/AGENTS.md).",
                end_line=end_line,
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if any(part in PRIVATE_INTERNAL_NAMES for part in alias.name.split(".")):
                    alias_line = getattr(alias, "lineno", node.lineno)
                    alias_end = getattr(alias, "end_lineno", end_line)
                    add(
                        alias_line,
                        "private-framework-internals",
                        f"Do not import private framework module `{alias.name}` in tests (tests/AGENTS.md).",
                        end_line=alias_end,
                    )
        elif isinstance(node, ast.ImportFrom):
            module_parts = (node.module or "").split(".")
            if any(part in PRIVATE_INTERNAL_NAMES for part in module_parts):
                add(
                    node.lineno,
                    "private-framework-internals",
                    f"Do not import private framework module `{node.module}` in tests (tests/AGENTS.md).",
                    end_line=end_line,
                )
            for alias in node.names:
                if alias.name in PRIVATE_INTERNAL_NAMES:
                    alias_line = getattr(alias, "lineno", node.lineno)
                    alias_end = getattr(alias, "end_lineno", end_line)
                    add(
                        alias_line,
                        "private-framework-internals",
                        f"Do not import private framework internal `{alias.name}` in tests (tests/AGENTS.md).",
                        end_line=alias_end,
                    )

    # Deduplicate identical (path, line, rule) reports while preserving order.
    deduped: list[Violation] = []
    seen: set[tuple[str, int, str]] = set()
    for item in sorted(violations, key=lambda v: (v.path, v.line, v.rule)):
        key = (item.path, item.line, item.rule)
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _git_changed_test_files(repo_root: Path, base_ref: str) -> list[tuple[str, str | None, Path]]:
    """Return ``(status, old_rel, new_path)`` for added/copied/modified/renamed files under ``tests/``."""
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "diff",
            "--name-status",
            "-M",
            "--diff-filter=ACMR",
            f"{base_ref}...HEAD",
            "--",
            "tests",
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    entries: list[tuple[str, str | None, Path]] = []
    for raw_line in result.stdout.splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        status = parts[0][0]
        if status in {"R", "C"} and len(parts) >= 3:
            old_rel, new_rel = parts[1], parts[2]
        else:
            old_rel, new_rel = None, parts[-1]
        if new_rel.endswith(".py"):
            entries.append((status, old_rel, repo_root / new_rel))
    return entries


def _git_added_lines(repo_root: Path, base_ref: str, rel_path: str, *, old_rel: str | None = None) -> set[int]:
    """Return 1-based new-file line numbers added/modified relative to ``base_ref``."""
    paths = [old_rel, rel_path] if old_rel else [rel_path]
    result = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "-U0", "-M", f"{base_ref}...HEAD", "--", *paths],
        capture_output=True,
        check=True,
        text=True,
    )
    added: set[int] = set()
    for line in result.stdout.splitlines():
        match = HUNK_NEW_RE.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count > 0:
            added.update(range(start, start + count))
    return added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="VeOmni repository root.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--diff-base", help="Git ref to diff against (checks added files fully and modified lines only)."
    )
    mode.add_argument("--files", nargs="+", type=Path, help="Explicit Python test files to check.")
    mode.add_argument("--all", action="store_true", help="Scan all Python files under tests/.")
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    violations: list[Violation] = []

    if args.diff_base:
        try:
            changed = _git_changed_test_files(repo_root, args.diff_base)
        except subprocess.CalledProcessError as exc:
            print(
                f"error: failed to compute git diff against {args.diff_base!r}: {exc.stderr.strip()}", file=sys.stderr
            )
            return 2

        for status, old_rel, path in changed:
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if status in {"A", "C"}:
                violations.extend(check_file(path, repo_root=repo_root, check_unmarked_cpu=True))
            else:
                added_lines = _git_added_lines(repo_root, args.diff_base, rel, old_rel=old_rel)
                if added_lines:
                    violations.extend(
                        check_file(
                            path,
                            repo_root=repo_root,
                            check_unmarked_cpu=False,
                            allowed_lines=added_lines,
                        )
                    )
    elif args.files:
        for file_path in args.files:
            resolved = file_path if file_path.is_absolute() else (repo_root / file_path)
            if resolved.is_file():
                violations.extend(check_file(resolved, repo_root=repo_root, check_unmarked_cpu=True))
    elif args.all:
        for path in sorted((repo_root / "tests").rglob("*.py")):
            violations.extend(check_file(path, repo_root=repo_root, check_unmarked_cpu=True))

    if violations:
        print("Test hygiene violations found (see tests/AGENTS.md):\n", file=sys.stderr)
        for item in violations:
            print(f"  {item.format()}", file=sys.stderr)
        print(
            "\nFix the violation, or if genuinely exceptional, annotate the line with "
            "`# test-hygiene: ignore[<rule>]` and explain why in a comment.",
            file=sys.stderr,
        )
        return 1

    print("Test hygiene check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
