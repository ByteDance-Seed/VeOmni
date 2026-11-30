#!/usr/bin/env python3
"""Mechanical preflight for a SeedOmni model addition or change.

Every check here corresponds to a defect class that reached review on the
Qwen3-Omni (#1496), Cosmos3 (#1463) and Janus (#1449) ports: a launcher that
cannot parse, a config path that points at a directory that does not exist, a
graph that names a module the modules file does not load, a doc command that
cannot run, a ``#L`` anchor that lands on the wrong symbol.

Run it from the repo root, with the project venv active::

    python .agents/skills/veomni-seed-omni/scripts/preflight.py \
        --configs configs/seed_omni/Acme/acme_7b --docs docs/seed_omni/models/acme.md

Exit status is 0 only when every check passes. Fix and re-run before asking for
review; a green run here is the floor, not a substitute for the semantic checks
in ``references/validation.md``.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]

# Launcher fields that name other YAML/JSON files. Values may be a string or a
# ``scenario -> path`` mapping (``infer_graph``).
LAUNCHER_PATH_FIELDS = (
    ("model", "model_config", "modules"),
    ("data", "train_path"),
    ("data", "eval_path"),
)

# Directories the device-API gate scans.
DEVICE_API_DIRS = ("veomni", "tasks", "tests")


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.checks = 0

    def ok(self, label: str) -> None:
        self.checks += 1
        print(f"  PASS  {label}")

    def fail(self, label: str, detail: str) -> None:
        self.checks += 1
        self.failures.append(f"{label}: {detail}")
        print(f"  FAIL  {label}\n        {detail}")

    def warn(self, label: str, detail: str) -> None:
        """Something the tool cannot decide. Printed, does not fail the run."""
        self.checks += 1
        self.warnings.append(f"{label}: {detail}")
        print(f"  CHECK  {label}\n        {detail}")

    def section(self, title: str) -> None:
        print(f"\n== {title}")


def _dig(mapping: Any, keys: tuple[str, ...]) -> Any:
    for key in keys:
        if not isinstance(mapping, dict) or key not in mapping:
            return None
        mapping = mapping[key]
    return mapping


def _graph_paths(launcher: dict) -> dict[str, str]:
    """Every graph YAML a launcher names, keyed by a human label."""
    found: dict[str, str] = {}
    model_config = _dig(launcher, ("model", "model_config")) or {}

    train_graph = model_config.get("train_graph")
    if isinstance(train_graph, str):
        found["model.model_config.train_graph"] = train_graph
    elif isinstance(train_graph, dict):
        found.update({f"train_graph[{k}]": v for k, v in train_graph.items()})

    infer_graph = model_config.get("infer_graph")
    if isinstance(infer_graph, str):
        found["model.model_config.infer_graph"] = infer_graph
    elif isinstance(infer_graph, dict):
        found.update({f"model.model_config.infer_graph[{k}]": v for k, v in infer_graph.items()})
    return found


# --------------------------------------------------------------------------- #
# 1. Launcher parsing
# --------------------------------------------------------------------------- #


def check_launchers(report: Report, launchers: list[Path]) -> dict[str, dict]:
    """Parse each launcher through the real CLI parser.

    This is the check that would have caught the `gated_mlp_implementation`
    schema error in the Cosmos3 recipes: the parser rejects an unknown key
    before any model is built, so it runs on a CPU-only machine.
    """
    import yaml

    report.section("launcher parsing (parse_omni_args)")
    from veomni.arguments.omni_arguments_types import OmniArguments
    from veomni.arguments.omni_parser import parse_omni_args

    parsed: dict[str, dict] = {}
    for launcher in launchers:
        label = str(launcher.relative_to(REPO_ROOT))
        saved_argv = sys.argv
        sys.argv = ["preflight", str(launcher)]
        try:
            with redirect_stdout(io.StringIO()):
                parse_omni_args(OmniArguments, preload_path_fields=("model.model_config.modules",))
        except Exception as exc:  # noqa: BLE001 - report anything the CLI raises
            report.fail(label, f"{type(exc).__name__}: {exc}")
            continue
        finally:
            sys.argv = saved_argv

        parsed[label] = yaml.safe_load(launcher.read_text(encoding="utf-8")) or {}
        report.ok(f"{label} parses")
    return parsed


# --------------------------------------------------------------------------- #
# 2. Referenced-path existence
# --------------------------------------------------------------------------- #


def check_paths(report: Report, launchers: dict[str, dict]) -> None:
    """Every *config* file a launcher names must exist.

    Only paths under ``configs/`` are required: a launcher that points at
    another launcher, modules file or graph must resolve, because a typo there
    is a broken recipe. ``data.train_path`` and ``model.model_path`` are runtime
    inputs -- shipped configs use placeholders -- so their existence is not
    asserted here.

    This catches the `run_smoke.sh` class of defect: five CONFIG paths pointing
    at directories absent from the revision, so every phase failed before it
    exercised a model.
    """
    report.section("referenced config paths exist")
    for label, config in launchers.items():
        referenced: dict[str, str] = {}
        for field in LAUNCHER_PATH_FIELDS:
            value = _dig(config, field)
            if isinstance(value, str):
                referenced[".".join(field)] = value
        referenced.update(_graph_paths(config))

        for name, path in referenced.items():
            target = (REPO_ROOT / path).resolve()
            is_config = path.startswith("configs/") or "/configs/" in path
            if not is_config:
                report.ok(f"{label}: {name} -> {path} (runtime path, not checked)")
                continue
            if target.exists():
                report.ok(f"{label}: {name} -> {path}")
            else:
                report.fail(f"{label}: {name}", f"missing config path {path}")

        modules = _dig(config, ("model", "model_config", "modules"))
        if isinstance(modules, str):
            _check_module_entries(report, label, modules)


def _check_module_entries(report: Report, launcher_label: str, modules_path: str) -> None:
    """Each module entry needs a ``model_path`` and a known ``fsdp_mode``."""
    import yaml

    path = (REPO_ROOT / modules_path).resolve()
    if not path.is_file():
        return
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(entries, dict) or not entries:
        report.fail(f"{launcher_label}: modules file", f"{modules_path} declares no modules")
        return
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            report.fail(f"{launcher_label}: module {name}", f"{modules_path} entry is not a mapping")
            continue
        mode = _dig(entry, ("accelerator", "fsdp_config", "fsdp_mode"))
        if mode is not None and mode not in ("fsdp2", "ddp", "eager"):
            report.fail(f"{launcher_label}: module {name}", f"unknown fsdp_mode {mode!r}")
    report.ok(f"{launcher_label}: {len(entries)} module entries in {modules_path}")


# --------------------------------------------------------------------------- #
# 3. Graph / modules coherence
# --------------------------------------------------------------------------- #


def check_graphs(report: Report, launchers: dict[str, dict]) -> None:
    """Build each graph and require every endpoint names a loaded module.

    Catches two defects from the review record: a graph whose endpoint names a
    module the modules file does not load (the thinker-only recipe pointing at a
    graph that needs the talker and codec), and a generation graph that declares
    a reserved ``done`` state.

    A training-only launcher (``training_task: offline_embedding`` and friends)
    loads a subset of the modules on purpose, so its inference graphs are
    skipped: the inference launcher is the one that has to load them.
    """
    import yaml

    from veomni.models.seed_omni.graphs.generation_graph import GenerationGraph
    from veomni.models.seed_omni.graphs.training_graph import TrainingGraph

    report.section("graph <-> modules coherence")
    for label, config in launchers.items():
        modules_path = _dig(config, ("model", "model_config", "modules"))
        if not isinstance(modules_path, str):
            continue
        modules_file = (REPO_ROOT / modules_path).resolve()
        if not modules_file.is_file():
            continue
        loaded = set((yaml.safe_load(modules_file.read_text(encoding="utf-8")) or {}).keys())

        training_task = _dig(config, ("train", "training_task"))
        offline = training_task is not None and training_task.startswith("offline_")
        has_infer_block = _dig(config, ("infer",)) is not None

        for name, path in _graph_paths(config).items():
            if name.startswith("model.model_config.infer_graph") and (offline or not has_infer_block):
                report.ok(f"{label}: {name} skipped (training-only launcher)")
                continue

            graph_file = (REPO_ROOT / path).resolve()
            if not graph_file.is_file():
                continue

            payload = yaml.safe_load(graph_file.read_text(encoding="utf-8")) or {}
            is_fsm = isinstance(payload, dict) and {"initial", "states"} <= set(payload)
            if is_fsm:
                try:
                    graph = GenerationGraph(payload)
                except Exception as exc:  # noqa: BLE001
                    report.fail(f"{label}: {name}", f"{path} is not a valid FSM: {exc}")
                    continue
                nodes = list(graph.iter_nodes({}))
            else:
                edges = payload
                if isinstance(edges, dict):
                    edges = next(iter(edges.values()), [])
                try:
                    graph = TrainingGraph(edges)
                except Exception as exc:  # noqa: BLE001
                    report.fail(f"{label}: {name}", f"{path} is not a valid DAG: {exc}")
                    continue
                nodes = list(graph.iter_nodes())

            named = {node.module for node in nodes}
            unknown = sorted(named - loaded)
            if unknown:
                report.fail(
                    f"{label}: {name}",
                    f"{path} names modules not loaded by {modules_path}: {unknown}; loaded: {sorted(loaded)}",
                )
            else:
                report.ok(f"{label}: {name} covers {len(named)} modules")


# --------------------------------------------------------------------------- #
# 4. Doc anchors
# --------------------------------------------------------------------------- #


_ANCHOR = re.compile(r"\]\(([^)\s]+?)#L(\d+)\)")


def check_doc_anchors(report: Report, docs: list[Path]) -> None:
    """``#L<n>`` links must land inside the target file.

    Reviewers caught these anchors drifting three times on one page -- once
    onto a mask-validation error. A full symbol check needs the AST; this
    catches the out-of-range half mechanically.
    """
    report.section("doc #L anchors")
    for doc in docs:
        if not doc.is_file():
            report.fail("doc", f"{doc} does not exist")
            continue
        text = doc.read_text(encoding="utf-8")
        anchors = _ANCHOR.findall(text)
        if not anchors:
            report.ok(f"{doc.relative_to(REPO_ROOT)}: no #L anchors")
            continue
        bad = 0
        for target, line in anchors:
            resolved = (doc.parent / target).resolve()
            if not resolved.is_file():
                report.fail(f"{doc.relative_to(REPO_ROOT)}", f"anchor target missing: {target}")
                bad += 1
                continue
            total = len(resolved.read_text(encoding="utf-8", errors="replace").splitlines())
            if int(line) > total:
                report.fail(
                    f"{doc.relative_to(REPO_ROOT)}",
                    f"{target}#L{line} is past EOF ({total} lines)",
                )
                bad += 1
        if not bad:
            report.ok(f"{doc.relative_to(REPO_ROOT)}: {len(anchors)} anchors in range")


# --------------------------------------------------------------------------- #
# 5. CI gates that reject the change regardless of the code
# --------------------------------------------------------------------------- #


def check_ci_gates(report: Report) -> None:
    """Run the two scanners whose failure is invisible locally."""
    report.section("CI gates (device-api, agent doc paths)")

    device = REPO_ROOT / "tests" / "special_sanity" / "check_device_api_usage.py"
    if device.is_file():
        for directory in DEVICE_API_DIRS:
            if not (REPO_ROOT / directory).is_dir():
                continue
            result = subprocess.run(
                [sys.executable, str(device), "-d", directory],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                report.ok(f"device-api({directory})")
            else:
                detail = (result.stdout + result.stderr).strip().splitlines()[-6:]
                report.fail(f"device-api({directory})", "\n        ".join(detail))
    else:
        report.fail("device-api", "tests/special_sanity/check_device_api_usage.py is missing")

    agent_docs = REPO_ROOT / "scripts" / "ci" / "docs" / "check_agent_doc_paths.py"
    if agent_docs.is_file():
        result = subprocess.run([sys.executable, str(agent_docs)], cwd=REPO_ROOT, capture_output=True, text=True)
        if result.returncode == 0:
            report.ok("agent-doc-paths")
        else:
            detail = (result.stdout + result.stderr).strip().splitlines()[-8:]
            report.fail("agent-doc-paths", "\n        ".join(detail))


# --------------------------------------------------------------------------- #
# 6. Test-file hygiene
# --------------------------------------------------------------------------- #


# A test that cannot fail verifies nothing. These are the shapes that reached
# review: a detached state_dict read for gradients, a source-string assertion,
# and a file-wide CPU lease hiding accelerator cases.
_FILE_WIDE_CPU = re.compile(r"pytestmark\s*=\s*pytest\.mark\.launch_plan\(\s*provider=LaunchSpec\(\s*device=\"cpu\"")

# Code that only has meaning on an accelerator. A file-wide CPU lease beside any
# of these hides the case: a CPU lease makes the device query false, so the case
# skips on the runner it was written for. A pure-tensor file (a checkpoint
# round trip, a chat template) is a legitimate file-wide CPU lease and must not
# be flagged.
_ACCELERATOR_HINT = re.compile(
    r"chunk_loss|liger_kernel|flash_attn|veomni_flash_attention|triton|"
    r"IS_CUDA_AVAILABLE|IS_NPU_AVAILABLE|runner_device_count"
)

# Modules are built under ``init_empty_weights()``, so a load without
# ``assign=True`` is a silent no-op that still passes ``strict=True``. Only the
# converter files are checked: a module's own loader may legitimately load onto
# materialized parameters.


def _detached_grad_loop(source: str) -> bool:
    """True when ``.grad`` is read off tensors that came from ``state_dict()``.

    ``state_dict()`` returns detached values, so ``v.grad`` is always ``None``
    and any comparison over them passes vacuously. Walks the AST so a real
    ``named_parameters()`` gradient check is not flagged.

    Tracks iteration variables as well (``for k, v in sd.items()``), because
    that is how the vacuous comparison is usually written.
    """
    tree = ast.parse(source)
    for func in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        # Fixed point: ``sd = model.state_dict()`` taints ``sd``; iterating it
        # taints the loop variables; those can be iterated again.
        tainted: set[str] = set()
        for _ in range(4):
            grew = False
            for node in ast.walk(func):
                if isinstance(node, ast.Assign):
                    calls_state_dict = any(
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "state_dict"
                        for sub in ast.walk(node.value)
                    )
                    if calls_state_dict:
                        for target in node.targets:
                            if isinstance(target, ast.Name) and target.id not in tainted:
                                tainted.add(target.id)
                                grew = True
                elif isinstance(node, ast.For) and _iterates_tainted(node.iter, tainted):
                    for target in ast.walk(node.target):
                        if isinstance(target, ast.Name) and target.id not in tainted:
                            tainted.add(target.id)
                            grew = True
            if not grew:
                break

        if not tainted:
            continue

        for node in ast.walk(func):
            if not isinstance(node, ast.Attribute) or node.attr != "grad":
                continue
            if any(isinstance(sub, ast.Name) and sub.id in tainted for sub in ast.walk(node)):
                return True
    return False


def _iterates_tainted(iter_node: ast.expr, tainted: set[str]) -> bool:
    """True if ``iter_node`` reads tainted names (``sd.items()``, ``sd[k]``)."""
    for sub in ast.walk(iter_node):
        if isinstance(sub, ast.Name) and sub.id in tainted:
            return True
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id in tainted:
            return True
    return False


def check_converter_assign(report: Report, paths: list[Path]) -> None:
    """Flag ``load_state_dict`` without ``assign=True`` in a conversion script."""
    report.section("converter meta-init loads")
    converters = [p for p in paths if p.name.startswith("convert") and p.suffix == ".py"]
    if not converters:
        report.ok("no converter files given")
        return
    for converter in converters:
        if not converter.is_file():
            report.fail("converter", f"{converter} does not exist")
            continue
        source = converter.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            report.fail(f"{converter.relative_to(REPO_ROOT)}", f"does not parse: {exc}")
            continue

        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "load_state_dict":
                continue
            has_assign = any(kw.arg == "assign" for kw in node.keywords) or any(
                isinstance(arg, ast.Starred) for arg in node.args
            )
            if not has_assign:
                offenders.append(f"line {node.lineno}: load_state_dict(...) with no assign=True")

        if offenders:
            report.fail(
                f"{converter.relative_to(REPO_ROOT)}",
                "loads onto meta params are a silent no-op without assign=True:\n        "
                + "\n        ".join(sorted(offenders)),
            )
        else:
            report.ok(f"{converter.relative_to(REPO_ROOT)}")


def check_test_hygiene(report: Report, tests: list[Path]) -> None:
    """Flag test shapes that pass without asserting the fix."""
    report.section("test hygiene")
    if not tests:
        report.ok("no test paths given")
        return
    for test in tests:
        if not test.is_file():
            report.fail("test", f"{test} does not exist")
            continue
        source = test.read_text(encoding="utf-8")
        try:
            ast.parse(source)
        except SyntaxError as exc:
            report.fail(f"{test.relative_to(REPO_ROOT)}", f"does not parse: {exc}")
            continue

        problems = []
        if re.search(r"inspect\.getsource", source):
            problems.append("source-string assertion instead of behavioural load")
        if _detached_grad_loop(source):
            problems.append("gradients read off state_dict() (always detached)")

        if problems:
            report.fail(f"{test.relative_to(REPO_ROOT)}", "; ".join(sorted(set(problems))))
        elif _FILE_WIDE_CPU.search(source) and _ACCELERATOR_HINT.search(source):
            # Not decidable mechanically: naming a fused kernel to assert a
            # config plumbed through is legitimate on CPU. Naming it *and*
            # executing it is what skips. Confirm by hand that every case this
            # file gates on a real device claims an accelerator lease.
            report.warn(
                f"{test.relative_to(REPO_ROOT)}",
                "file-wide CPU lease beside accelerator-only code — confirm the cases that "
                "execute it claim an accelerator lease, or they will skip on the runner",
            )
        else:
            report.ok(f"{test.relative_to(REPO_ROOT)}")


def _is_launcher(path: Path) -> bool:
    """A launcher declares ``model:`` and either ``data:`` or ``train:``.

    Discovered by shape rather than by filename: a family names its entry
    points ``base.yaml``, ``online.yaml``, ``offline_training.yaml``, and
    matching only ``base*`` silently skips half a family's recipes.
    """
    if path.suffix not in (".yaml", ".yml"):
        return False
    if not path.is_file():
        return False
    import yaml

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return False
    return isinstance(payload, dict) and "model" in payload and ({"data", "train"} & set(payload))


def discover_launchers(entries: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for entry in entries:
        resolved = (REPO_ROOT / entry).resolve() if not entry.is_absolute() else entry
        if resolved.is_dir():
            found.update(p for p in resolved.rglob("*.yaml") if _is_launcher(p))
        elif resolved.is_file():
            found.add(resolved)
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, nargs="*", default=[], help="config dir(s) or launcher YAML(s)")
    parser.add_argument("--tests", type=Path, nargs="*", default=[], help="test file(s) for this change")
    parser.add_argument("--docs", type=Path, nargs="*", default=[], help="doc page(s) for this model")
    parser.add_argument(
        "--converters",
        type=Path,
        nargs="*",
        default=[],
        help="conversion script(s), e.g. modules/<family>/convert_model.py",
    )
    parser.add_argument("--skip-ci-gates", action="store_true", help="skip the subprocess scanners")
    args = parser.parse_args()

    launchers: list[Path] = []

    def _expand(entry: Path, suffix: str) -> list[Path]:
        resolved = (REPO_ROOT / entry).resolve() if not entry.is_absolute() else entry
        if resolved.is_dir():
            return sorted(p for p in resolved.rglob(f"*{suffix}") if p.is_file())
        return [resolved]

    launchers = discover_launchers(args.configs)

    report = Report()
    if launchers:
        parsed = check_launchers(report, launchers)
        check_paths(report, parsed)
        check_graphs(report, parsed)
    else:
        report.ok("no --configs given")

    tests: list[Path] = []
    for entry in args.tests:
        tests.extend(_expand(entry, ".py"))

    converters: list[Path] = []
    for entry in args.converters:
        converters.extend(_expand(entry, ".py"))

    docs: list[Path] = []
    for entry in args.docs:
        docs.extend(_expand(entry, ".md"))

    check_doc_anchors(report, docs)
    check_test_hygiene(report, tests)
    check_converter_assign(report, converters)

    if not args.skip_ci_gates:
        check_ci_gates(report)

    print(f"\n{report.checks} checks, {len(report.failures)} failure(s), {len(report.warnings)} to check by hand")
    for warning in report.warnings:
        print(f"  ? {warning}")
    if report.failures:
        for failure in report.failures:
            print(f"  - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
