# VeOmni PR Review Checklist

Only report items actually violated by the diff. Skip formatting, import ordering, and mechanical checks already covered by `check_pr_lint.yml`, `device_api_check.yml`, `check_doc_task_paths.yml`, and `check_test_hygiene.yml`.

## 1. Necessity, Ownership & Minimalism

- [ ] **Real problem & root cause:** Does the PR describe or demonstrate a real failure/need on `main`? Is it fixing the root cause rather than adding a flag or fallback around a bug?
- [ ] **Right layer & no duplication:** Does an equivalent helper, op, config field, or fixture already exist in `veomni/` or `tests/`? Should a generic upstream issue live in `transformers`/`torch` instead?
- [ ] **Proportional scope:** Are unrelated renames, formatting churn, or extra knobs mixed into the diff?
- [ ] **No defensive runtime bloat:** Flag thread locks, asyncio guards, epoch tokens, cross-rank preflight hash/pickle collectives, or tensor-cloning guards around trusted internal hooks that cannot trigger in synchronous single-threaded per-rank training.

## 2. Distributed & Cross-Modality Correctness

Check against `veomni/distributed/CONTRACT.md` and `veomni/data/CONTRACT.md`:

- [ ] **Parallelism composition:** Does the change hold across FSDP2, Ulysses SP, CP, EP/ExtraParallel, and DDP+SP? Are `ParallelState` / mesh scopes respected without leaking across steps or ranks?
- [ ] **Collective symmetry & deadlocks:** Do all ranks enter every collective in the same order with matching shapes/dtypes, including variable-length packed batches and empty-expert / empty-modality ranks?
- [ ] **Cross-modality & composed trainers:** Do edits in `veomni/trainer/base.py` or `veomni/data/data_collator.py` stay compatible with text, VLM, DiT, RL, and composed trainers (`TextDPOTrainer`, `DiTTrainer`, which override `forward_backward_step()`)?
- [ ] **Checkpointing & resume:** Does DCP save/load, HF export round-trip, or step/dataloader resume preserve parameter names, sharding, and optimizer state?

## 3. Models, Ops & Multi-Backend Parity

Check against `veomni/models/CONTRACT.md` and `veomni/ops/CONTRACT.md`:

- [ ] **Standalone HF modeling:** HF-derived models live in a single `veomni/models/transformers/<m>/modeling_<m>.py` with `# Upstream-Module:` and `# Base-Transformers-Version:` headers and instance-local `VeomniOp` handles; never split into `_gpu`/`_npu` files.
- [ ] **Meta init & sync-free forwards:** Model init works on `meta` device; training forwards avoid implicit host-device syncs (`.item()`, `.tolist()`, `.cpu()`, data-dependent Python control flow on GPU/NPU tensors).
- [ ] **Op registration & guards:** New ops register cleanly through `OP_REGISTRY` / `OpEntry` with accurate platform requirements. Optional packages (`flash_attn`, `quack`, `deep_gemm`, `tilelang`, `torchao`, `magi_attention`) are guarded cleanly.
- [ ] **GPU / ROCm / Ascend NPU parity:** Device calls go through `veomni/utils/device.py`. NPU branches use `IS_NPU_AVAILABLE` (never `not IS_CUDA_AVAILABLE`). NVIDIA-only FP8/FP4/SM90+ paths guard AMD ROCm (`is_nvidia_cuda_device` / `get_rocm_gcn_arch`).

## 4. Tests & CI Cost

Check against `tests/AGENTS.md` and `.agents/skills/veomni-pr-review/references/doc-ci-anti-bloat.md`:

- [ ] **Test necessity (do NOT request tests by default):** Challenge unnecessary new test files or micro-tests added for simple config wiring, logging, wrappers, or refactors already covered by CI.
- [ ] **Proportionality & reuse:** Prefer one concise `@pytest.mark.parametrize` case in an existing file over creating a new file or cloning multi-hundred-line fixtures; reuse `tests/toy_config/`, `tests/models/tiny_configs.py`, `tests/models/conftest.py`, `tests/ops/{utils,tol}.py`, and `tests/tools/`.
- [ ] **Real contracts, no banned patterns:** Reject bare `yaml.safe_load()` config tests (use `parse_args` / `parse_omni_args`), hollow mocks replacing the kernel/model under test, `sys.modules` stubs, `importlib.util.spec_from_file_location` loading `scripts/`, private framework internals (`_fsdp_state`, `_get_fsdp_state`, `Tensor._make_subclass`), and local-checkpoint `pytest.skip` dead weight.
- [ ] **CI scheduling & manifests:** Pure-CPU and mixed test files set module-level `LaunchSpec(device="cpu")` with per-test accelerator overrides. Opt-in features stay `"conditional": true` in `scripts/ci/accelerator/suites/gpu.json` and `scripts/ci/accelerator/suites/npu.json`; no per-file `pytest` steps in `.github/workflows/`.
- [ ] **Honest `### Test` reporting:** Reported SKU matches what actually ran (never claim numerical coverage for SM90/SM100 or NPU paths that skipped on the reported host).

## 5. Docs, Configs & PR Hygiene

- [ ] **Docs parity:** Public CLI/argument changes in `veomni/arguments/` update `docs/usage/arguments.md` (and relevant feature docs); new Sphinx docs register in `docs/index.md`; relative doc links resolve and documented package/image versions match `pyproject.toml` and `docker/`.
- [ ] **Config preset validity:** `configs/` presets use valid dataclass fields and obey `CONTRACT.md` defaults/constraints.
- [ ] **Language & metadata:** All code comments and docstrings are in English; PR title matches `.github/workflows/check_pr_title.yml`.
