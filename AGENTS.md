# VeOmni Development Guide

**VeOmni** is a modular distributed training framework for multi-modality models (text, vision, audio, diffusion, omni) across heterogeneous accelerators.
- Python `>=3.11, <3.13` | `transformers==5.16.1`
- **Language**: Match user's language in chat; all code comments and docstrings must be in English.

## Context Loading

Read on session start:
- `.agents/knowledge/constraints.md` — cross-cutting hard constraints (and index to on-demand topic docs)
- `.agents/knowledge/architecture.md` — module map, runtime hierarchy, core flows, test/CI map

## Working Principles

- **Minimal & Proportional**: Keep changes small and aligned with VeOmni's actual runtime contract — no speculative defensive scaffolding or synthetic edge-case tests. One logical change per commit.
- **Restrained Docs**: Do **not** modify or add files under `docs/` unless the user explicitly asks or a public CLI/YAML/API contract changes. Keep internal rationale in code docstrings or PR descriptions (and `.agents/knowledge/` only for recurring cross-PR traps).
- **Stop When Stuck**: After 3+ failed approaches, stop patching symptoms, summarize findings, and ask the user.

## Commit & PR Flow

1. Run focused tests and `make quality` (`ruff check` + `ruff format --check`) before every commit. When touching `.agents/` or `docs/`, also run `make check-agent-docs` or `python3 scripts/ci/docs/check_doc_task_paths.py`.
2. **Commit messages** describe the change, not the assistant/agent (no `Co-Authored-By` trailers).
3. **PR title**: `[{modules}] {type}: {description}` (prepend `[BREAKING]` if breaking; authoritative list in `.github/workflows/check_pr_title.yml`).
4. **Pre-PR review gate**: Run `/veomni-review` once over the branch diff before opening a PR (and before substantive updates — not per commit): `pass` → proceed; `fix` (clear local bug/bloat/constraint issue) → fix and proceed; `block` (architectural/breaking/unverified risk) → report and wait.

## Skills

Skills live in `.agents/skills/<name>/SKILL.md` (auto-discovered from `description` or invoked via `/skill-name`):

| Task | Skill |
|---|---|
| Pre-PR code review gate | `/veomni-review` |
| Add new model, update `modeling_<m>.py`, or migrate GPU model to NPU | `/veomni-new-model` |
| Add / modify SeedOmni module or graph | `/veomni-seed-omni` |
| Add / optimize kernel in `veomni/ops/` | `/veomni-new-op` |
| Update `uv` / `torch` / `transformers` / lockfile | `/veomni-uv-update` |
| Create or update a pull request | `/create-pr` |
