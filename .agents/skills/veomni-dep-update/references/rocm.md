# Updating the ROCm Stack

`pyproject.toml` is the source of truth. The `rocm` extra targets Linux x86_64
with gfx942/gfx950 and is mutually exclusive with `gpu`, `npu`, and
`npu_aarch64`.

## Coordinated Pins

Update all of these together for a ROCm release:

- `[project.optional-dependencies].rocm`: torch, torchvision, torchaudio,
  triton, `rocm`, `rocm-sdk-*`, and the gfx942/gfx950 device wheels.
- `[tool.uv].override-dependencies`: every `extra == 'rocm'` torch-family pin.
- `[tool.uv.sources]`: direct URLs for torch, torchvision, torchaudio, and the
  CPU torchcodec wheel; AMD-index entries for the runtime wheels.
- `[[tool.uv.dependency-metadata]]`: static metadata for the sdist-only `rocm`
  package, whose setup code otherwise probes the build machine's GPU.
- `docker/rocm/Dockerfile.ROCm7.14`: flash-attn and aiter source revisions
  compatible with the selected torch ABI.

Use AMD's release index
`https://repo.amd.com/rocm/whl-multi-arch/`. Do not lock the pruned nightly
index.

## Regenerate and Validate

```bash
uv lock
uv sync --extra rocm --dev
```

Rebuild `docker/rocm/Dockerfile.ROCm7.14` and run the affected ROCm tests.
`uv sync --locked` verifies every extra and downloads direct-URL wheels that
are not installed, so the ROCm Dockerfile intentionally uses `--frozen`.

The image builds flash-attn and aiter outside `uv.lock`; an exact sync removes
them. To re-sync an existing image environment while preserving those builds:

```bash
uv sync --active --inexact --frozen --extra rocm --dev
```

`--active` targets the image's `/app/.venv`, and `--inexact` preserves the
source-built packages.
