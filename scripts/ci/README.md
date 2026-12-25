# CI tooling

Run these commands from the repository root.

## Accelerator tests

GPU and NPU unit/e2e suites share one entry point:

```sh
uv run --frozen python -m scripts.ci.accelerator --backend cuda --suite unit --include-conditional
uv run --frozen python -m scripts.ci.accelerator --backend cuda --suite e2e
uv run --frozen python -m scripts.ci.accelerator --backend npu --suite unit
uv run --frozen python -m scripts.ci.accelerator --backend npu --suite e2e
```

See the [accelerator README](accelerator/README.md) for suite selection, launch plans, device isolation and result artifacts. Tests already covered by a manifest's collection scope are collected automatically. Register new scopes in the corresponding GPU or NPU suite.

## Documentation checks

```sh
python scripts/ci/docs/check_doc_task_paths.py
python scripts/ci/docs/check_agent_doc_paths.py
```

The first check verifies task paths in documentation shell examples. The second
checks repository paths and skill references in agent documentation. Both use
the repository root by default and accept `--repo-root` for another checkout.

## Test hygiene check

```sh
python3 scripts/ci/check_test_hygiene.py --diff-base origin/main
```

Checks newly added/modified `tests/**/*.py` files against objective rules in
`tests/AGENTS.md` (`unmarked-cpu-test`, `sys-modules-mutation`,
`importlib-scripts-load`, `private-framework-internals`,
`local-checkpoint-skip`). Enforced on CPU-only CI by
`.github/workflows/check_test_hygiene.yml`.

## Layout

- `docs/`: documentation validation scripts.
- `check_test_hygiene.py`: diff-scoped AST check for `tests/AGENTS.md` rules.
- `accelerator/`: shared GPU/NPU test tooling; see its
  [module layout](accelerator/README.md#module-layout).
- `tests/ci/`, at the repository root: CPU tests for CI tooling, collected by
  both accelerator suite manifests.
