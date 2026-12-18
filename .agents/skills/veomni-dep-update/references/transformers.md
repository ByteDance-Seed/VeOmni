# Updating `transformers`

- `transformers` is pinned in `pyproject.toml` under `[dependency-groups].transformers-stable` (included in `[tool.uv].default-groups` so `uv sync` installs it automatically).
- Keep `[project.dependencies]` free of a hard `transformers==` pin so downstream pip users are not forced onto a single patch release.

## Steps

1. Update `transformers==X.Y.Z` in `pyproject.toml` (`[dependency-groups].transformers-stable`).
2. Update `transformers==X.Y.Z` in active Dockerfiles under `docker/` (`rg -n "transformers==" docker/`).
3. Regenerate lockfile and sync:
   ```bash
   uv lock
   uv sync --extra gpu --dev
   ```
4. Audit standalone `veomni/models/transformers/*/modeling_*.py` files for upstream API shifts; update `# Base-Transformers-Version:` headers on files synced to the new upstream version.
5. Verify with `make quality`, `pytest tests/models/`, and `pytest tests/e2e/` (GPU).
