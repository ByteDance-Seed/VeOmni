---
name: veomni-dep-update
description: "Update VeOmni dependencies managed by uv: bump uv, torch/CUDA, ROCm, Ascend NPU/torch-npu, transformers, or optional extras (magi/float8/hyper), audit Docker/CI pins, and regenerate uv.lock."
---

# VeOmni Dependency Update Workflow

Read `pyproject.toml` as the single source of truth before editing any version pin.

## Reference Routing

| Update Type | Reference |
|---|---|
| `uv` version bumps, extras/conflicts, and `uv.lock` regeneration | `references/uv-and-lockfile.md` |
| `torch` / CUDA / attention wheels (`FA2/3/4`, `FlashMLA`, `DeepGEMM`, `magi`, `float8`) | `references/torch-cuda.md` |
| AMD ROCm (`rocm` extra, AMD wheels, ROCm Docker image) | `references/rocm.md` |
| Ascend NPU (`torch-npu`, CANN Dockerfiles, `npu` / `npu_aarch64` / `hyper`) | `references/ascend-npu.md` |
| `transformers` version bumps (`transformers-stable` group) | `references/transformers.md` |

## Workflow

1. **Audit current pins first**:
   ```bash
   rg -n "astral-sh/uv:|torch==|torch-npu==|transformers==" pyproject.toml docker/ .github/workflows/
   ```
   Every Dockerfile under `docker/` is standalone and hand-maintained — never assume one file updates the rest.
2. **Apply coordinated edits** following the target reference above:
   - Keep every `ghcr.io/astral-sh/uv:<ver>` pin inside `[tool.uv].required-version` and aligned across all uv-based Dockerfiles.
   - Keep `torch` pins aligned across `[project.optional-dependencies]`, `[tool.uv].override-dependencies` (`extra == '...'` markers are load-bearing!), `[tool.uv.sources]`, and matching Dockerfiles.
   - Keep `transformers` aligned between `[dependency-groups].transformers-stable` and active Dockerfiles.
3. **Regenerate lockfile & verify** (use the platform extra matching your target stack, since `gpu`, `rocm`, `npu`, and `npu_aarch64` conflict):
   ```bash
   uv lock
   uv sync --extra gpu --dev          # CUDA updates
   uv sync --extra rocm --dev         # ROCm updates
   # Or use --extra npu / --extra npu_aarch64 on Ascend.
   git diff --stat uv.lock
   make quality
   pytest tests/models/transformers/test_generated_modeling_imports.py tests/ops/base/
   ```
   Always commit `pyproject.toml` and `uv.lock` together (Docker and CI run `uv sync --locked` / `--frozen`).
