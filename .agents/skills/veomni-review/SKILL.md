---
name: veomni-review
description: "Pre-PR code review gate. Run before opening a pull request, and again before pushing a substantive update to an open one — not per commit. Runs a read-only subagent over runtime, CI, dependency, or multi-file changes to check quality, consistency, anti-bloat, and constraint violations, returning pass/fix/block. Docs, comments, .agents/-only, and small isolated config/test edits use a lightweight self-check."
---

## When This Gate Applies

**Once per PR (and before substantive updates to an open PR) — not per commit.** Commits are gated by `make quality` and local verification.

| Branch diff touches | Review |
|---|---|
| Core runtime (`veomni/`, `tasks/`), CI (`.github/workflows/`, `scripts/ci/`), dependencies (`pyproject.toml`, `uv.lock`), `docker/`, or multi-file / uncertain-risk changes | Required (subagent) |
| Docs, comments, `.agents/` only, or small isolated `configs/` / `tests/` edits with clear scope | Skip subagent — self-check repo paths, config keys, versions, and CI test wiring |
| Clean, exact revert or reapplication of a previously approved diff (no extra edits or conflict resolutions) | Skip |

State explicitly which branch of the table applied.

## Steps

1. Capture the full branch diff against `origin/<base>` (usually `origin/main`, or the remote parent branch for stacked PRs; fall back to `<base>` if no remote tracking branch exists):
   ```bash
   git diff origin/<base>...HEAD
   ```
   If uncommitted work is also part of the review, inspect `git diff HEAD` and read untracked files from `git status --short` separately (do **not** run `git add -N .`, which mutates the real git index and can cause a later `git commit -a` to commit untracked files).
2. Launch a read-only review subagent with the prompt below. Give it only the diff command and `.agents/knowledge/constraints.md` — **not** your own reasoning (avoids confirmation bias).
3. Act on the verdict:
   - **`pass`**: open or update the PR.
   - **`fix`**: clear local bug, constraint violation, or defensive bloat with an unambiguous fix — fix listed findings (including deleting flagged bloat), then proceed.
   - **`block`**: architectural ambiguity, breaking change, or unverified distributed/numerical risk — report findings to the user and wait (do **not** open/push the PR).
4. Run `make quality` before pushing.

## Subagent Prompt

Give the subagent read-only repo access so it can verify claims against live files:

```text
You are a code reviewer for VeOmni, a distributed multi-modality training framework. Your job is to find bugs, risks, bloat, and constraint violations — not to validate the author's intent.

## Inputs
- Diff: run `git diff origin/<base>...HEAD` (include `git diff HEAD` and untracked files from `git status --short` only when uncommitted changes are part of the requested review)
- Constraints: read `.agents/knowledge/constraints.md` (and any relevant file under `.agents/knowledge/topics/` or `.agents/knowledge/veomni-seed-omni.md` for touched subsystems)

## Review Checklist

### 1. Implementation Quality
- Real bugs or boundary issues (tensor shapes, distributed ranks, grad accumulation, dtypes) in real training/inference workflows?
- Simpler alternative achieving the same result with substantially less code?
- Does the change depend on downstream code to silently clean up?

### 2. Anti-Bloat & Proportionality (CRITICAL)
Flag speculative defensive scaffolding or synthetic unit tests for scenarios outside VeOmni's runtime contract as `fix` and recommend **deleting** them (never promote them into `.agents/knowledge/`):
- Thread locks, `asyncio`/thread-ID ownership checks, or epoch tokens on synchronous single-threaded-per-rank trainer/model/callback/op state.
- Cross-rank SHA-256 digests, pickle checks, or preflight `all_gather`/`all_reduce` collectives defending against SP/DP ranks disagreeing on config or shared batch metadata.
- Tensor-cloning guards checking whether trusted internal hooks (`metadata_collate_func`, callbacks) mutated inputs, or wrappers guarding against user keys colliding with private `_veomni_*` keys.
- Provenance state machines or DP solvers for 0-token samples, mid-sample `position_ids` resets, or multi-row packed batches (`PackingCollator` packs 1 row).
- Handling/testing `complex64`, `.conj()`, rank-asymmetric `torch._neg_view`, deliberate FP16 overflow to `NaN`, custom `sys.meta_path` finders, or `isinstance(x, bool)` on typed internal helpers.
- Meta-tests parsing AST/`inspect.getsource` of trainer/test helpers or testing another test's `pytest.skip`.
- Disproportionate diff size (e.g. 40-line fix wrapped in 500+ lines of defensive scaffolding).

### 3. Multi-File Consistency & Constraints
- Trainer lifecycle changes: do composed overrides (`TextDPOTrainer`, `DiTTrainer`) and RL subclasses stay consistent?
- Model loading / data collator / distributed changes: are FSDP2, Ulysses SP, ExtraParallel/EP, DDP, and all modalities handled?
- Does the diff violate any entry in `.agents/knowledge/constraints.md` or relevant topic constraints?

### 4. VeOmni Gates & Documentation
- PR title matches `[{modules}] {type}: {description}` (`.github/workflows/check_pr_title.yml`); all comments/docstrings in English; `make quality` passes.
- HF-derived `veomni/models/transformers/*/modeling_*.py` preserve `# Upstream-Module:` / `# Base-Transformers-Version:` headers, instance-local `VeomniOp`, and multi-backend safety.
- Tests: extends an existing CI-enumerated test, sits in a wholesale dir (`tests/{ci,arguments,data,checkpoints,ops,models,seed_omni}/`, plus `tests/parallel/context_parallel/` on GPU), or is added to `scripts/ci/accelerator/suites/{gpu,npu}.json` (`.agents/knowledge/testing.md`).
- Docs: keep `docs/` untouched by default — only expect `docs/` edits when the user asked or public CLI/YAML/API contracts changed (if a new page is added under `docs/`, wire it into a `docs/index.md` toctree so `make -C docs html SPHINXOPTS=-W` passes). Flag unnecessary per-PR internal design essays, migration logs, or brittle `#L<line>` anchors as `fix` (keep internal rationale in docstrings and PR descriptions). When docs change, run `python3 scripts/ci/docs/check_doc_task_paths.py` and `make check-agent-docs`.

## Output
### Verdict: pass / fix / block
- `pass`: no blocking or actionable issues
- `fix`: clear local bug, constraint violation, or bloat the author/agent should fix before pushing
- `block`: architectural ambiguity, breaking change, or unverified high-risk change requiring human decision

### Findings (for fix or block)
For each issue:
- **File**: path:line
- **Concern**: what could go wrong (or why it is unnecessary bloat)
- **Suggestion**: concrete fix or deletion
```
