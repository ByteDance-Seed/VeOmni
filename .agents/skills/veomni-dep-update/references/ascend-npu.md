# Updating Ascend NPU Stack (`torch-npu` & Dockerfiles)

- `npu` (x86_64) and `npu_aarch64` (ARM, omits `torchcodec`) are mutually exclusive extras in `pyproject.toml` (conflicting with `gpu` and `magi`).
- Optional `--extra hyper` combines with `npu` or `npu_aarch64` for HyperParallel.
- Keep `torch` and `torch-npu` aligned across:
  1. `[project.optional-dependencies].{npu,npu_aarch64}` (`torch==...+cpu` on x86_64, `torch==...` on aarch64, `torch-npu==...`)
  2. `[tool.uv].override-dependencies` (`extra == 'npu'` and `extra == 'npu_aarch64'`)
  3. `docker/ascend/Dockerfile.ascend_*_torch_npu*` (`torch-npu==...` post-releases must match the `major.minor.patch` base release in `pyproject.toml`)
  4. `.github/workflows/npu_unit_tests.yml` and `.github/workflows/npu_e2e_test.yml` base images and `triton` / `triton-ascend` installs.

Verify all Ascend Dockerfiles under `docker/ascend/` stay synchronized with `pyproject.toml`.
