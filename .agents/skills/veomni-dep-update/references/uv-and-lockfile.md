# Updating `uv` & Regenerating `uv.lock`

## `uv` Version Pins

- `pyproject.toml` -> `[tool.uv].required-version` declares an allowed range (e.g., `">=0.9.8,<0.13"`).
- Every uv-based Dockerfile under `docker/` pins a concrete image tag (`COPY --from=ghcr.io/astral-sh/uv:<ver>`). All uv-based Dockerfiles must use the **same** concrete version inside `required-version`.
- Audit all Dockerfiles with `rg -n "astral-sh/uv:" docker/`.

## Common Commands

```bash
uv sync --extra gpu --dev                          # NVIDIA GPU
uv sync --extra gpu --extra magi --dev             # NVIDIA GPU + MagiAttention (SM100+)
uv sync --extra gpu --extra float8 --dev           # NVIDIA GPU + torchao
uv sync --extra rocm --dev                         # AMD ROCm (gfx942 / gfx950)
uv sync --extra npu --dev                          # Ascend NPU x86_64
uv sync --extra npu_aarch64 --dev                  # Ascend NPU aarch64
uv lock                                            # regenerate uv.lock after pyproject.toml edits
uv sync --locked --all-packages --extra gpu --dev  # CI / Docker verification mode
```

Always commit `pyproject.toml` and `uv.lock` together. If `uv lock` fails, inspect `[tool.uv].conflicts`, `override-dependencies` extra markers, and direct wheel URLs in `[tool.uv.sources]`.
