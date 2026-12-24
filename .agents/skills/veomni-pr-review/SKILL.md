---
name: veomni-pr-review
description: "Maintainer-style PR review for VeOmni: question necessity and CONTRACT.md boundaries first, push for minimal changes and tests/AGENTS.md anti-bloat, then verify distributed, multi-backend, and numerical correctness. Use when reviewing a PR number/URL or local branch."
---

# VeOmni PR Review

Review PRs like a VeOmni maintainer: first decide whether the change belongs in VeOmni in this form, then whether it is minimal and proportional, then whether it is correct across modalities and backends.

## Usage Modes

- **No argument**: ask whether to review a PR (`<PR# or URL>`) or the local branch (`branch`).
- **PR mode (`/veomni-pr-review <PR# or URL>`)**: inspect metadata, diff, and discussion via `gh pr view <N> --json title,body,author,baseRefName,headRefName,files,additions,deletions,commits`, `gh pr diff <N>`, and `gh api` (`issues/<N>/comments`, `pulls/<N>/reviews`, `pulls/<N>/comments`). Print locally; never post to GitHub unless explicitly asked.
- **Local branch mode (`/veomni-pr-review branch`)**: inspect `git diff --stat <base>...HEAD`, `git diff <base>...HEAD`, and `git log <base>..HEAD` (default `<base>` is `origin/main`). Also invoked as the read-only subagent gate by `/veomni-pr`.
- **Re-review mode**: review every commit since the previous full review; list prior P0/P1 findings concisely as resolved or still open, and add only newly introduced problems.

## Review Philosophy

1. **Question necessity & layer first.** What fails on `main` today? Is this fixing the root cause or a symptom? Does it belong in VeOmni or upstream (`transformers`, `torch`, kernel packages)?
2. **Minimal by default.** Challenge every new flag, config knob, helper, wrapper, and file. Flag speculative locks, asyncio checks, preflight collectives, or defensive scaffolding for states impossible in synchronous single-threaded per-rank training.
3. **Only report real problems (P0 / P1).** No praise, no diff narration, no style/formatting nits already enforced by `check_pr_lint.yml` or `device_api_check.yml`. Every finding names `file:line`, the problem, its consequence, and the smallest fix.
4. **Tests must earn their CI cost (`tests/AGENTS.md`).** Do **not** ask for tests by default. Only request a concise regression test when a real invariant is unguarded (prefer extending an existing file). Flag hollow mocks, `sys.modules` stubs, `importlib` script loads, private FSDP internals, local-checkpoint skips, and unmarked pure-CPU tests missing `LaunchSpec(device="cpu")`.
5. **Investigate, don't guess.** Read callers, sibling implementations, and the touched domain contracts. Label claims you could not verify (e.g. GPU/NPU execution or numerical parity) as *unverified*.
6. **Cross-modality & multi-backend lens.** Shared edits (`veomni/trainer/base.py`, `veomni/data/data_collator.py`, `veomni/distributed/`) must hold across text, VLM, DiT, RL, composed trainers (`TextDPOTrainer`, `DiTTrainer`), and GPU/ROCm/Ascend NPU (`IS_NPU_AVAILABLE`, never `not IS_CUDA_AVAILABLE`).

## Review Workflow

1. **Context & contracts**: group changed files (logic, mechanical, tests, configs, docs) and load only the relevant SSOT docs:
   - Always: `AGENTS.md`, `references/review-checklist.md`
   - When `tests/`, `.github/workflows/`, `scripts/ci/`, `configs/`, or `docs/` change: `tests/AGENTS.md` and `.agents/skills/veomni-pr/references/doc-ci-anti-bloat.md`
   - By touched domain: `veomni/models/CONTRACT.md`, `veomni/ops/CONTRACT.md`, `veomni/distributed/CONTRACT.md`, `veomni/data/CONTRACT.md`, or `.agents/knowledge/veomni-seed-omni.md`
2. **Necessity & design gate**: evaluate problem reality, ownership, existing counterparts, and smallest alternative before line-level review. If the PR solves the wrong layer or duplicates an existing mechanism, lead with that verdict and skip polishing code that will be rewritten.
3. **Deep line review**: check every logic hunk against `references/review-checklist.md`, verify unaddressed maintainer comments on open PRs, and separate blocking P0/P1 issues from open questions.

## Output Format

```markdown
### Verdict: Approve | Request changes | Needs discussion
<1-2 sentence summary with a concrete input -> behavior example for non-trivial changes>

### Blocking Findings (P0 / P1)
1. **[P0|P1] `path/to/file.py:42`** — <problem>. <consequence>. **Fix:** <smallest concrete fix>.

### Questions / Unverified
- <maintainer decision needed, or hardware/numerical path not locally verified>
```

Use `Approve` only when zero P0/P1 findings remain. Omit empty sections.
