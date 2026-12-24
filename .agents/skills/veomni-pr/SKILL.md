---
name: veomni-pr
description: "Pre-PR subagent code review gate + PR creation/update. Audits branch diffs against touched CONTRACT.md files and doc/CI/test anti-bloat rules, checks PR title format, drafts .pr-drafts/, and runs gh pr create/edit."
---

# Pre-PR Review Gate & Pull Request Workflow

Run once per PR (and before substantive updates to an open PR — not per commit).

## Step 1: Pre-flight & Static Checks

1. Confirm you are not on `main` (`git branch --show-current`) and have commits ahead of `<base>` (`git log <base>..HEAD --oneline`).
2. If uncommitted changes exist, ask the user once whether to commit them first.
3. Run static checks and confirm zero errors:
   ```bash
   make quality && make check-agent-docs
   python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
   ```
4. Determine affected modules & change type from `.github/workflows/check_pr_title.yml` (`[{modules}] {type}: {description}`).

## Step 2: Fresh-Subagent Code Review Gate

- **Required** when `<base>...HEAD` touches `veomni/`, `tasks/`, `tests/`, `.github/workflows/`, `scripts/ci/`, `Makefile`, `pyproject.toml`, `uv.lock`, `docker/`, `configs/`, or multi-file / `>50`-line `docs/` changes.
- **Skip subagent (self-check only)** for single-file typo/comment edits in `docs/`, Markdown-only `.agents/` tweaks, or clean exact reverts; state why in the summary.

Launch a **fresh read-only subagent** given ONLY `git diff <base>...HEAD`, `tests/AGENTS.md`, `.agents/skills/veomni-pr/references/doc-ci-anti-bloat.md`, and the `CONTRACT.md` file(s) for touched directories (`veomni/{models,ops,distributed,data}/CONTRACT.md` or `.agents/knowledge/veomni-seed-omni.md`) — never pass your own reasoning.

### Subagent Review Prompt

```text
You are reviewing a VeOmni PR diff. Find real bugs, contract violations, hollow/bloated tests, CI waste, and doc/config drift.
Read `git diff <base>...HEAD`, `tests/AGENTS.md`, `.agents/skills/veomni-pr/references/doc-ci-anti-bloat.md`, and touched `CONTRACT.md` files:
1. Real bugs & multi-file consistency: tensor shapes, FSDP2/SP/EP/DDP paths, composed trainers (TextDPOTrainer/DiTTrainer override forward_backward_step), English comments.
2. Runtime Anti-Bloat (CRITICAL — flag as `needs-attention` for DELETION):
   - Thread locks, asyncio checks, epoch tokens, or cross-rank SHA-256/pickle preflight collectives on synchronous per-rank state.
   - Tensor-cloning mutation guards around trusted internal hooks, 0-token/complex64/hostile-import solvers, or oversized defensive scaffolding.
3. Test Necessity, Substance, Guards & CI Cost (`tests/AGENTS.md` & `references/doc-ci-anti-bloat.md`):
   - **Necessity first**: flag unnecessary new test files/cases added for straightforward wiring, config plumbing, logging, refactors, or fixes already covered by existing CI for deletion; only keep concise tests protecting non-obvious distributed/numerical/checkpoint/regression invariants (prefer extending existing files).
   - Reject shallow `yaml.safe_load()`-only config tests, tests that `monkeypatch` away the target kernel/model while claiming coverage, AST/skip meta-tests, and coupling to private PyTorch/FSDP internals (`_fsdp_state`, `_make_subclass`).
   - Require `LaunchSpec(device="cpu")` on non-accelerator tests, dual capability + optional-package (`importorskip`/ROCm) guards, `IS_NPU_AVAILABLE` for NPU branches (never `not IS_CUDA_AVAILABLE` as an NPU proxy), and suite manifest wiring (`scripts/ci/accelerator/suites/`).
   - Trim bot/CodeRabbit-induced duplicate `test_*` functions into existing `@pytest.mark.parametrize` cases.
4. Docs & Config Parity: public CLI/config/op/model changes update `docs/` and `docs/index.md`; `configs/` presets obey `CONTRACT.md`; no copy-pasted multi-file doc boilerplate, broken relative links, or `pyproject.toml`/`docker/` version drift.
Output: Verdict (`safe` / `needs-attention` / `risky`) + Findings (`file:line`, concern, concrete fix).
```

| Verdict | Action |
|---|---|
| `safe` | Proceed to Step 3 |
| `needs-attention` | Fix findings (and delete flagged bloat), re-run Step 1 checks, then proceed |
| `risky` | Report findings to user, do NOT open/update PR, wait for instructions |

## Step 3: Draft `.pr-drafts/` & Open / Update PR

1. Read `.github/PULL_REQUEST_TEMPLATE.md` directly (do not reconstruct from memory) and fill every section; under `### Test`, either state `No new unit test needed (<reason>)` together with the existing checks run when existing checks suffice, or list exact test commands, hardware SKU actually exercised (noting any skipped capability gates), and suite manifest coverage.
2. Create `.pr-drafts/` (`mkdir -p .pr-drafts`) and write the draft to `.pr-drafts/<pr-number>.md` (existing PR) or `.pr-drafts/<encoded-branch>.md` (new PR, URL-encoding `/` as `%2F` via `${branch//\//%2F}` so `feat/x` and `feat-x` never collide, and checking that no existing draft is overwritten): line 1 = PR title, line 2 = blank, lines 3+ = body.
3. Push and open/update via `gh`:
   ```bash
   git push -u origin HEAD
   tail -n +3 .pr-drafts/<name>.md > /tmp/pr-body.md
   gh pr create --base <base> --title "<title>" --body-file /tmp/pr-body.md   # or: gh pr edit <num> ...
   ```
   Rename `.pr-drafts/<encoded-branch>.md` to `.pr-drafts/<pr-number>.md` after creation and output both the PR URL and draft path.
