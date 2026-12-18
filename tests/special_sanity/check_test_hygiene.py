#!/usr/bin/env python3
"""Diff-scoped static hygiene gate for VeOmni tests (see `tests/AGENTS.md`).

Checks newly added or modified test files under `tests/` without breaking
legacy suites on `main`:
  1. Newly added `tests/**/test_*.py` files (outside `tests/special_sanity/`)
     must declare `launch_plan` (`@pytest.mark.launch_plan(...)`, `pytestmark`,
     or `def ci_launch_plan(...)`) explicitly so pure-CPU tests do not silently
     reserve an accelerator card in CI.
  2. Test files must not load standalone offline scripts from `scripts/` via
     `importlib.util.spec_from_file_location`.
  3. Newly added test files must not mutate `sys.modules` to stub production
     imports.
  4. Newly added test files must not skip on hardcoded local-checkpoint paths
     or `LOCAL_*` / `MODEL_PATH` / `CKPT_PATH` environment variables unavailable
     in CI.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path


SKIP_LAUNCH_PLAN_PREFIXES = ("tests/special_sanity/",)
SKIP_HYGIENE_SELF_TESTS = frozenset({"tests/special_sanity/test_check_test_hygiene.py"})

LOCAL_SKIP_ENV_RE = re.compile(
    r"""\b(?:LOCAL_[A-Z0-9_]*(?:MODEL|CKPT|CHECKPOINT|TOKENIZER|WEIGHT|PATH|DIR)[A-Z0-9_]*|"""
    r"""[A-Z0-9_]*LOCAL_(?:MODEL|CKPT|CHECKPOINT|PATH)[A-Z0-9_]*|"""
    r"""(?:MODEL|CKPT|CHECKPOINT|TOKENIZER|WEIGHTS?)_PATH)\b"""
)
HARDCODED_LOCAL_PATH_RE = re.compile(r"""["'](?:/mnt/|/hdfs/|/opt/tiger/|/Users/|/home/[^/]+/)""")
SCRIPTS_PATH_RE = re.compile(r"""["'][^"']*\bscripts/[^"']*\.py["']""")


def _git_diff_files(repo_root: Path, base_ref: str) -> tuple[list[str], list[str]]:
    """Return `(added_files, modified_files)` relative to `base_ref` (plus untracked)."""
    added: list[str] = []
    modified: list[str] = []
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "diff",
            "--name-status",
            "--diff-filter=AMR",
            f"{base_ref}...HEAD",
            "--",
            "tests",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-status", "--diff-filter=AMR", base_ref, "--", "tests"],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip() or f"git diff against `{base_ref}` failed"
        raise RuntimeError(err)

    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0].strip()
        if status.startswith("R") and len(parts) >= 3:
            old_rel, new_rel = parts[1].strip(), parts[2].strip()
            if not _is_test_module(old_rel) and _is_test_module(new_rel):
                added.append(new_rel)
            else:
                modified.append(new_rel)
        elif status.startswith("A"):
            added.append(parts[-1].strip())
        elif status.startswith("M"):
            modified.append(parts[-1].strip())

    # Include working-tree staged/unstaged additions (expand untracked dirs with -uall)
    wt = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "-uall", "--", "tests"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in wt.stdout.splitlines():
        if len(line) < 4:
            continue
        xy = line[:2]
        rel = line[3:].strip()
        if " -> " in rel:
            old_rel, new_rel = (p.strip() for p in rel.split(" -> ", 1))
            if not _is_test_module(old_rel) and _is_test_module(new_rel):
                if new_rel not in added:
                    added.append(new_rel)
            elif new_rel not in added and new_rel not in modified:
                modified.append(new_rel)
            continue
        if "?" in xy or "A" in xy:
            if rel not in added:
                added.append(rel)
        elif "M" in xy and rel not in added and rel not in modified:
            modified.append(rel)

    return sorted(set(added)), sorted(set(modified))


def _is_test_module(rel_path: str) -> bool:
    p = Path(rel_path)
    return rel_path.startswith("tests/") and p.suffix == ".py" and p.name.startswith("test_")


def _has_launch_plan_declaration(tree: ast.AST) -> bool:
    """Return True if the AST declares an explicit launch_plan mark or ci_launch_plan hook."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "ci_launch_plan":
            return True
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "launch_plan":
                return True
            if isinstance(func, ast.Name) and func.id == "launch_plan":
                return True
    return False


def _has_sys_modules_mutation(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            val = node.value
            if isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
                if val.value.id == "sys" and val.attr == "modules":
                    return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # monkeypatch.setitem(sys.modules, ...) or sys.modules.setdefault/update/pop(...)
            if node.func.attr in {"setitem", "delitem"} and node.args:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.Attribute)
                    and isinstance(arg0.value, ast.Name)
                    and arg0.value.id == "sys"
                    and arg0.attr == "modules"
                ):
                    return True
            if (
                node.func.attr in {"setdefault", "update", "pop"}
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "sys"
                and node.func.value.attr == "modules"
            ):
                return True
    return False


def _loads_scripts_via_importlib(text: str) -> bool:
    if "spec_from_file_location" not in text:
        return False
    return bool(SCRIPTS_PATH_RE.search(text) or re.search(r"""["']scripts["']""", text))


def _has_local_checkpoint_skip(text: str) -> bool:
    if "skip" not in text.lower():
        return False
    if LOCAL_SKIP_ENV_RE.search(text):
        return True
    for line in text.splitlines():
        if ("skip" in line.lower() or "MODEL" in line or "CKPT" in line) and HARDCODED_LOCAL_PATH_RE.search(line):
            return True
    return False


def check_file(repo_root: Path, rel_path: str, *, is_new: bool) -> list[str]:
    if not _is_test_module(rel_path) or rel_path in SKIP_HYGIENE_SELF_TESTS:
        return []
    full_path = repo_root / rel_path
    if not full_path.is_file():
        return []

    text = full_path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []

    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        return [f"{rel_path}:{exc.lineno}: syntax error: {exc.msg}"]

    if _loads_scripts_via_importlib(text):
        errors.append(
            f"{rel_path}: loads a standalone `scripts/` file via `importlib.util.spec_from_file_location`. "
            "Move reusable logic into `veomni/` instead of importing offline scripts in `tests/` (see `tests/AGENTS.md`)."
        )

    if is_new:
        if not any(rel_path.startswith(pfx) for pfx in SKIP_LAUNCH_PLAN_PREFIXES):
            if not _has_launch_plan_declaration(tree):
                errors.append(
                    f"{rel_path}: new test file does not declare `launch_plan` / `ci_launch_plan`. "
                    "Unmarked tests reserve 1 accelerator card by default; add module-level "
                    "`pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device='cpu'))` for pure-CPU tests "
                    "or an explicit accelerator `LaunchSpec` (see `tests/AGENTS.md`)."
                )
        if _has_sys_modules_mutation(tree):
            errors.append(
                f"{rel_path}: mutates `sys.modules` to stub imports in a new test file. "
                "Exercise real VeOmni modules instead of fake-module stubs (see `tests/AGENTS.md`)."
            )
        if _has_local_checkpoint_skip(text):
            errors.append(
                f"{rel_path}: skips tests based on a local checkpoint path or `LOCAL_*`/`MODEL_PATH` env var unavailable in CI. "
                "Use tiny synthetic configs (`tests/toy_config/`, `tests/models/tiny_configs.py`) instead (see `tests/AGENTS.md`)."
            )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        default="origin/main",
        help="Git base ref to diff against (default: origin/main)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional explicit test file paths to check as new files (bypasses git diff)",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()

    errors: list[str] = []
    if args.files:
        for raw in args.files:
            rel = Path(raw).as_posix().lstrip("./")
            errors.extend(check_file(repo_root, rel, is_new=True))
    else:
        try:
            added, modified = _git_diff_files(repo_root, args.base)
        except RuntimeError as exc:
            print(f"error: failed to diff against {args.base}: {exc}", file=sys.stderr)
            return 2
        for rel in added:
            errors.extend(check_file(repo_root, rel, is_new=True))
        for rel in modified:
            errors.extend(check_file(repo_root, rel, is_new=False))

    if errors:
        print("Test hygiene check failed (see tests/AGENTS.md):\n", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Test hygiene check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
