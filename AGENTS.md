# VeOmni Agent Guide

VeOmni is a modular distributed training framework for multi-modality models (text, vision, audio, diffusion, omni) across GPUs and Ascend NPUs (Python `>=3.11, <3.13`, `transformers==5.27.0`, FSDP2).

## Setup & Commands

Choose exactly one accelerator-specific sync command, then activate the venv.
For an existing ROCm `.venv` with source-built flash-attn or aiter, use
`uv sync --inexact --extra rocm --dev` instead so the sync preserves them.

```bash
uv sync --extra gpu --dev                              # NVIDIA GPU
uv sync --extra rocm --dev                             # AMD ROCm (gfx942 / gfx950)
source .venv/bin/activate
make style && make quality && make check-agent-docs     # ruff + doc path checks (CPU-only)
python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
pytest tests/<mod>/                                     # module tests (tests/{models,ops,data,checkpoints,ci}/ run in CI)
```

## Core Principles

- **Cross-Modality Awareness**: Shared changes (`veomni/trainer/base.py`, `veomni/data/data_collator.py`, `veomni/distributed/`) affect text, VLM, DiT, and RL trainers. Composed trainers (`TextDPOTrainer`, `DiTTrainer`) override `forward_backward_step()`.
- **Standalone HF Modeling**: HF-derived models live in a single `veomni/models/transformers/<m>/modeling_<m>.py` with `# Upstream-Module:` and `# Base-Transformers-Version:` headers and instance-local `VeomniOp` handles. Never split into `_gpu`/`_npu` files; gate rare NPU branches with `IS_NPU_AVAILABLE` (never `not IS_CUDA_AVAILABLE`).
- **Minimal, Proportional Changes**: Keep edits native Python and proportional to real runtime invariants. Do not add speculative locks, preflight collectives, or synthetic defensive bloat for scenarios impossible in synchronous single-threaded per-rank training.
- **Tests Must Earn Their CI Cost (`tests/AGENTS.md`)**: Read `tests/AGENTS.md` before planning, creating, or editing any test. Do **not** add new test files or unit tests by default for wiring, config plumbing, logging, or refactors already covered by CI. Prefer extending an existing test or `@pytest.mark.parametrize` table over creating new files; keep test diffs proportional to the code change; declare `LaunchSpec(device="cpu")` by default on pure-CPU and mixed test files; never commit `sys.modules` stubs, `importlib` script tests, or local-checkpoint `pytest.skip` dead weight.
- **Commit & PR Rules**: Run `make quality`, `make check-agent-docs`, and `python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests` before every commit. All comments/docstrings must be in English. PR titles use `[{modules}] {type}: {description}` (modules/types in `.github/workflows/check_pr_title.yml`). Commit messages describe the change only — no assistant mentions or `Co-Authored-By` trailers.

## Domain Contracts (Read on Demand)

- `tests/AGENTS.md` — test necessity, anti-bloat budget, `LaunchSpec` hardware discipline, mock/skip bans
- `veomni/models/CONTRACT.md` — model registration, `VeOmniPreTrainedModel` hooks, meta init, sync-free forwards, model CI
- `veomni/ops/CONTRACT.md` — `OP_REGISTRY`, `OpEntry`, `VeomniOp`, QAT, FlexAttention, RoPE, device guards
- `veomni/distributed/CONTRACT.md` — FSDP2, `ParallelState` scoping, Ulysses SP, DDP+SP, EP/ExtraParallel, DCP
- `veomni/data/CONTRACT.md` — `MainCollator` 3-stage pipeline, packing, `dyn_bsz_count_mode`, multimodal metadata precompute, DiT
- `.agents/knowledge/veomni-seed-omni.md` — SeedOmni V2 runtime, graphs, and SP/FSDP/DDP/resume constraints

## Skills

| Task | Skill |
|------|-------|
| Add/migrate model or adapt GPU model to Ascend NPU | `/veomni-new-model` |
| Add/optimize op or kernel (GPU Triton/QuACK or Ascend NPU) | `/veomni-new-op` |
| Profile traces, MFU/HFU, throughput, or memory bottlenecks | `/veomni-profile` |
| Pre-PR static checks, review gate & open/update PR | `/veomni-pr-submit` |
| Maintainer-style PR or branch code review (read-only) | `/veomni-pr-review` |
| Update `uv`, `torch`, `transformers`, or lockfile / Docker pins | `/veomni-dep-update` |
| Add/modify SeedOmni V2 modules, mixins, or training/infer graphs | `/veomni-seed-omni` |
