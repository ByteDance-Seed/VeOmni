# Docs, Unit-Test Substance, CI Scheduling & Anti-Bloat Audit Rules

Reference rubric for `/veomni-pr-review` (including `/veomni-pr-submit` pre-PR gates) and automated PR reviewers. For test authoring rules, reusable helper inventory, and anti-bloat scope guidelines, treat `tests/AGENTS.md` as the primary single source of truth; audit **what the diff actually tests, schedules, configures, and documents** rather than judging by raw line-count ratios alone.

## 1. Test Necessity, Unit-Test Substance & Hardware Guards

- **Test necessity first (default: do NOT add new tests unless justified)**:
  - Do **not** add new test files or unit tests for straightforward config/argument wiring, thin wrappers, logging/telemetry plumbing, routine refactors, docs, or small bugfixes already covered by existing tests/CI. In `### Test`, simply state `No new unit test needed (<reason>)` and list the existing checks run.
  - Only add or extend tests when protecting a **non-obvious invariant or high-blast-radius failure mode** (distributed FSDP2/SP/EP/CP collectives & sharding, custom kernel numerical accuracy, checkpoint save/resume compatibility, or a subtle regression bug existing CI would miss). Even then, prefer adding **one concise `@pytest.mark.parametrize` case to an existing test file** over creating a new file.
- **Exercise real runtime entrypoints, not static dict/AST shells**:
  - Changes to `configs/` presets or `veomni/arguments/` must be validated through `veomni/arguments/parser.py` (`parse_args`, `_instantiate_recursive` on `VeOmniArguments` / `ModelArguments` / `TrainingArguments`) or `veomni/arguments/omni_parser.py` (`parse_omni_args`, `OmniArguments` `__post_init__`), not bare `yaml.safe_load()` key assertions that miss startup validation crashes.
  - Do not `monkeypatch` or `MagicMock` away the kernel, attention path, model block, or checkpoint routine under test while claiming numerical or integration coverage.
  - Delete meta-tests that parse test helper ASTs or inspect source strings without validating a production contract (preserve required repo architecture/documentation policy checks such as `tests/ops/base/test_op_documentation.py`), test trivial symbol exports, fake modules via `sys.modules` injection, or only test another test helper's `pytest.skip`.
- **Assert public contracts, never private framework internals**:
  - Assert observable VeOmni invariants (`ParallelState`, tensor outputs/gradients, `OpEntry` dispatch, exported state dicts, registered hooks).
  - Do not import or assert on private PyTorch / Transformers internals such as `torch.distributed.fsdp._fsdp_state`, `_get_fsdp_state`, `Tensor._make_subclass` fake device overrides, or private module attributes that break across minor upgrades.
- **Complete hardware, vendor & optional-dependency guards**:
  - Pair GPU architecture checks (`requires_sm90`, `get_torch_device().get_device_capability`) with `pytest.importorskip(...)`, `OpEntry` requirement markers, or availability helpers (`is_quack_package_available`, `is_quack_gemm_available`, `is_flash_attn_2_available`) whenever optional kernel packages (`tilelang`, `quack`, `deep_gemm`, `flash_attn`, `torchao`, `magi_attention`) are required.
  - Guard NVIDIA-only low-precision paths (e.g. FP8/FP4 CUDA kernels) on AMD ROCm via `is_nvidia_cuda_device` / `get_rocm_gcn_arch` (`veomni/utils/device.py`) or `torch.version.hip is not None` when ROCm lacks the kernel.
  - Gate Ascend NPU branches with `IS_NPU_AVAILABLE` from `veomni/utils/device.py` — **never** `not IS_CUDA_AVAILABLE` as an NPU proxy (`@pytest.mark.skipif(not IS_CUDA_AVAILABLE, ...)` for CUDA-only test skips is fine).
  - In the PR `### Test` section, report the actual accelerator SKU used; never claim numerical validation for paths that skipped on that SKU (e.g. SM90/SM100 kernels run on SM80 A100).

## 2. CI Cost, Suite Scheduling & Test Anti-Bloat

- **Accelerator lease discipline (`scripts/ci/accelerator/README.md`)**:
  - Every unmarked test under `tests/` reserves **one accelerator card** by default. Mark tests that do **not** use an accelerator (pure-CPU config, argument, registry, collator, or CPU-only mocked tests — never tests that allocate CUDA/NPU tensors) with `pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))` (`scripts/ci/accelerator/launch_plan.py`).
  - Multi-card `LaunchSpec(nproc=..., device="accelerator")` carries a 60-second scheduler weight and reserves exclusive cards. Reuse `tests/toy_config/` fixtures and extend existing distributed tests before adding new multi-card files.
  - **Prevent test-file fragmentation & redundant process launches**: do not split a single feature across many small sibling files in the same `tests/<subdir>/` directory (e.g., 4+ new files for one feature) or repeatedly call `mp.spawn` / launch separate distributed process groups across micro-tests. Consolidate related unit tests into cohesive module files, reuse process groups where possible, and collapse defensive `pytest.raises` / parameter-validation functions into a single `@pytest.mark.parametrize` table.
  - **Suite manifest gating (`scripts/ci/accelerator/suites/{gpu,npu}.json`)**: register new test files outside collected directories in `gpu.json`/`npu.json`, and keep opt-in / default-disabled features **`"conditional": true`** paired with both a workflow path trigger and a selection flag (`--include-conditional`, since the runner excludes conditional suites by default) rather than adding `"conditional": false` unconditional multi-card E2E runs or duplicate baseline matrix combinations. Never add per-file `pytest` steps or ad-hoc `.venv` mutations (`uv pip install`) inside `.github/workflows/` (except documented NPU workflow steps installing `triton-ascend` after `uv sync` while it remains outside `uv.lock`).
- **Bot / CodeRabbit triage discipline**:
  - Treat automated bot review comments critically. Do **not** clone 80-line model or distributed test functions per minor edge case to satisfy bot suggestions.
  - Fold valid boundary inputs into an existing `@pytest.mark.parametrize` table, and push back on speculative checks impossible in VeOmni's synchronous single-threaded per-rank runtime.

## 3. Documentation & Config Parity

- **Required `docs/` updates**:
  - New or renamed fields in `veomni/arguments/arguments_types.py` or `veomni/arguments/omni_arguments_types.py` -> update `docs/usage/arguments.md` (and feature doc such as `docs/usage/ops.md`, `docs/usage/parallelism.md`, or `docs/usage/checkpoint.md`).
  - New Sphinx pages under `docs/` -> register in `docs/index.md` toctrees (`docs/` builds cleanly in `.github/workflows/check_docs.yml`).
  - Moved or renamed `tasks/` scripts -> update shell examples in `docs/` and pass `python3 scripts/ci/docs/check_doc_task_paths.py`.
- **Config preset invariants (`configs/`)**:
  - Verify YAML presets obey touched `CONTRACT.md` rules (e.g. `fsdp_scope` vs `extra_parallel_only` in `veomni/distributed/CONTRACT.md`, default attention backend compatibility, valid dataclass field names).
- **Anti-duplication & version/link accuracy**:
  - Keep shared Docker, `uv sync`, and environment setup steps in a single canonical section (`docs/get_started/installation/install.md` or hardware overview) and link to it instead of duplicating multi-hundred-line templates across per-device guides.
  - Verify relative Markdown links resolve from the file's directory depth and ensure documented package/image versions match `pyproject.toml` and `docker/`.
