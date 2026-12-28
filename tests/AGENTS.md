# VeOmni Test Guidelines

> **Precedence:** These rules override legacy patterns in existing `tests/` files.
> Do **not** copy-paste 1,000-line peer test suites, duplicated inline fake models,
> or legacy `SimpleNamespace`/`MagicMock` scaffolding when adding or updating tests.

CI capacity (especially GPU and Ascend NPU) is shared and limited. Every test is
code that must be maintained and scheduled; it has to earn its place.

## 1. Minimal by Default & Reuse First

- **Do not add tests by default.** Skip new tests for straightforward config or
  argument wiring, thin wrappers, logging/telemetry plumbing, routine refactors,
  docs, or small fixes already covered by existing CI. State `No new unit test
  needed (<reason>)` in the PR's `### Test` section.
- **One regression test is enough for a bug fix.** Add one concise test that
  fails without the fix and passes with it, inside the nearest existing test file.
- **Extend, keep diffs proportional, and avoid Cartesian-product bloat.** Prefer
  adding a representative `@pytest.mark.parametrize` row to an existing file over
  creating a new file, without multiplying full `dtype x shape x layout x backend`
  cross-products on GPU/NPU CI. When a new/edited test file grows beyond ~350
  lines or dwarfs the production change, cut scope or extract shared helpers
  (e.g., a single family `conftest.py` instead of repeating `tiny_*_config()` across
  sibling files). Never clone per-edge-case `pytest.raises` functions for states
  impossible in synchronous single-threaded per-rank training.
- **Reuse existing shared helpers before writing new fixtures:**
  - Tiny model configs & fixtures: `tests/toy_config/`, `tests/models/tiny_configs.py`, `tests/models/conftest.py`, `tests/tools/model_fixtures.py`
  - Op tolerances & utilities: `tests/ops/utils.py`, `tests/ops/tol.py`
  - Distributed launch, HF round-trip & data helpers: `tests/tools/launch_utils.py`, `tests/tools/hf_export_roundtrip.py`, `tests/tools/comparison_utils.py`, `tests/tools/data_generators.py`

## 2. Test Real Contracts, Not Hollow Mocks or Offline Scripts

- **Exercise real VeOmni entrypoints.** Validate `configs/` and argument changes
  through `parse_args` / `parse_omni_args` (`veomni/arguments/parser.py`,
  `veomni/arguments/omni_parser.py`), never bare `yaml.safe_load()` dict checks.
- **No hollow mocks, fake-module stubs, or private internals.** Never replace
  the kernel, model block, or checkpoint path under test with `SimpleNamespace`,
  `MagicMock`, or `monkeypatch` while claiming numerical or integration coverage
  (lightweight CPU-only protocol/argument recorders marked `LaunchSpec(device="cpu")`
  are acceptable when testing dispatch wiring). Do not mutate `sys.modules` to
  stub imports, assert private PyTorch/Transformers internals (`_fsdp_state`,
  `_get_fsdp_state`, `Tensor._make_subclass`), or write `inspect.getsource` / AST
  meta-tests (outside existing policy checks like `tests/ops/base/test_op_documentation.py`).
- **Do not test standalone offline scripts from `tests/`.** Never use
  `importlib.util.spec_from_file_location` to load `scripts/` into unit tests.
  Reusable logic belongs in `veomni/`; throwaway conversion utilities do not
  need permanent CI tests.

## 3. Hardware, Skip & CI Scheduling Discipline

- **Default module-level `LaunchSpec(device="cpu")`, override per-test for accelerators.**
  Unmarked tests under `tests/` reserve **one accelerator card** by default
  (`scripts/ci/accelerator/README.md`). Set module-level
  `pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))` on
  pure-CPU **and mixed** test files, and override only tests that actually allocate
  GPU/NPU tensors with `@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))`
  (or `nproc=N`; `item.get_closest_marker("launch_plan")` in
  `scripts/ci/accelerator/pytest_plugin.py` honors function-level overrides).
  For new multi-rank launches, use `tests/tools/launch_utils.py` (`spawn_with_rendezvous`)
  rather than hand-rolled `mp.spawn` + `file://`.
- **No permanent local-checkpoint skips.** Never commit tests that `pytest.skip`
  on hardcoded local paths or `LOCAL_*` / `MODEL_PATH` environment variables
  unavailable in CI. Use tiny synthetic configs (`tests/toy_config/`,
  `tests/models/tiny_configs.py`) instead.
- **Guard optional packages and device vendors cleanly.** Pair capability checks
  (`requires_sm90`, `get_device_capability`) with `pytest.importorskip` /
  availability helpers (`veomni/utils/device.py`) and explicit ROCm/NPU guards
  (`IS_NPU_AVAILABLE`, never `not IS_CUDA_AVAILABLE`).
- **Suite manifests (`scripts/ci/accelerator/suites/gpu.json`,
  `scripts/ci/accelerator/suites/npu.json`).** Keep opt-in or default-disabled
  features `"conditional": true` with path triggers and `--include-conditional`;
  never add per-file `pytest` steps in `.github/workflows/`.

See `.agents/skills/veomni-pr-review/references/doc-ci-anti-bloat.md` for full Docs/CI
audit rules.
