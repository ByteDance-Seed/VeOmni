# Updating `torch` / CUDA & Attention Wheels

GPU `torch` versions are pinned in **four** coordinated places in `pyproject.toml`:

1. `[project.optional-dependencies].gpu` (`torch==...`, `torchvision`, `torchaudio`, `torchcodec`, `nvidia-*`)
2. `[tool.uv].override-dependencies` (entries with `extra == 'gpu'` markers — removing the marker breaks PyPI resolution)
3. `[tool.uv.sources].torch` (direct cp311/cp312 x86_64/aarch64 wheel URLs from `download.pytorch.org/whl/`)
4. Any Dockerfiles pinning `torch==` directly (check with `rg -n "torch==" docker/`)

## Attention & Optional Kernel Compatibility

Check `[tool.uv.sources]` before bumping `torch`, Python, or CUDA:

- **Prebuilt ABI wheels** (`flash-attn` x86_64 cp311/cp312, `flash-attn-3` abi3, `flash-mla`, `deep-gemm`): pinned to exact torch+CUDA+ABI URLs; update all arch/Python URLs together.
- **Pure-Python PyPI wheels** (`flash-attn-4`, `flash-qla`, `tile-kernels`): `flash-qla` and `tile-kernels` must agree on `[tool.uv].override-dependencies` `tilelang==...` — bump them as a set.
- **Optional `--extra magi`** (SM100+ source builds: `magi-attention`, `create-block-mask-cuda`, `flash-attn-cute`, `magi-to-hstu-cuda`): uses `[[tool.uv.dependency-metadata]]`, `[tool.uv.extra-build-dependencies]`, and `[tool.uv.extra-build-variables]` (no `--no-build-isolation`). Omitted from default GPU CI.
- **Optional `--extra float8`**: pins `torchao` (kept out of `gpu` because it conflicts with `peft`'s torchao integration).

Always run `uv lock && uv sync --extra gpu --dev` and `make quality` after edits.
