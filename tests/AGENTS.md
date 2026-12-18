# VeOmni Test Guidelines

CI capacity (especially GPU and Ascend NPU) is shared and limited. Every test is
code that must be maintained and scheduled; it has to earn its place.

## 1. Minimal by Default

- **Do not add tests by default.** Skip new tests for straightforward config or
  argument wiring, thin wrappers, logging/telemetry plumbing, routine refactors,
  docs, or small fixes already covered by existing CI. State `No new unit test
  needed (<reason>)` in the PR's `### Test` section.
- **One regression test is enough for a bug fix.** Add a concise test that fails
  without the fix and passes with it, inside the nearest existing test file.
- **Extend before adding.** Prefer adding one `@pytest.mark.parametrize` row or
  reusing an existing fixture (`tests/toy_config/`, `tests/models/tiny_configs.py`,
  nearby `conftest.py`) over creating a new test file. If the test diff dwarfs
  the production change (or a new/edited test file grows beyond ~350 lines), cut
  scope or extract shared helpers into a suite `conftest.py` instead of
  copy-pasting inline fake models, tokenizers, or alignment harnesses.
- **Do not clone micro-tests for speculative edge cases.** Fold valid boundary
  inputs into a single `@pytest.mark.parametrize` table. Never add defensive
  `pytest.raises` tests for states impossible in VeOmni's synchronous
  single-threaded per-rank runtime.

## 2. Test Real Contracts, Not Mocks or Scripts

- **Exercise real VeOmni entrypoints.** Validate `configs/` and argument changes
  through `parse_args` / `parse_omni_args` (`veomni/arguments/parser.py`,
  `veomni/arguments/omni_parser.py`), never bare `yaml.safe_load()` dict checks.
- **No fake-module stubs or kernel-bypass mocks.** Do not inject fake modules
  into `sys.modules`, replace the kernel/model/checkpoint under test with
  `SimpleNamespace` or `MagicMock`, assert on private PyTorch/Transformers
  internals (`_fsdp_state`, `_get_fsdp_state`, `Tensor._make_subclass`), or
  write `inspect.getsource` / AST meta-tests (outside existing repo policy checks
  such as `tests/ops/base/test_op_documentation.py`).
- **Do not test standalone offline scripts from `tests/`.** Never use
  `importlib.util.spec_from_file_location` to load `scripts/` into unit tests.
  Reusable logic belongs in `veomni/`; throwaway conversion utilities do not
  need permanent CI tests.

## 3. Hardware, Skip & CI Scheduling Discipline

- **Declare `launch_plan` explicitly on every new test file.** Unmarked tests
  under `tests/` reserve **one accelerator card** by default
  (`scripts/ci/accelerator/README.md`). Pure-CPU tests MUST set module-level
  `pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))`
  (never mark tests that allocate CUDA/NPU tensors as CPU-only).
- **No permanent local-checkpoint skips.** Never commit tests that `pytest.skip`
  on hardcoded local paths or `LOCAL_*` / `MODEL_PATH` environment variables
  unavailable in CI. Use tiny synthetic configs (`tests/toy_config/`,
  `tests/models/tiny_configs.py`) or run one-off local parity scripts manually
  without checking them into `tests/`.
- **Guard optional packages and device vendors cleanly.** Pair capability checks
  (`requires_sm90`, `get_device_capability`) with `pytest.importorskip` /
  availability helpers (`veomni/utils/device.py`) and explicit ROCm/NPU guards
  (`IS_NPU_AVAILABLE`, never `not IS_CUDA_AVAILABLE`).
- **Suite manifests (`scripts/ci/accelerator/suites/gpu.json`,
  `scripts/ci/accelerator/suites/npu.json`).** Keep opt-in or default-disabled
  features `"conditional": true` with path triggers and `--include-conditional`;
  never add per-file `pytest` steps in `.github/workflows/`.
- **Verify hygiene locally before committing:**
  ```bash
  python3 tests/special_sanity/check_test_hygiene.py --base origin/main
  ```

See `.agents/skills/veomni-pr/references/doc-ci-anti-bloat.md` for the full PR
audit rubric.
