---
name: veomni-pr
description: "Pre-PR subagent code review gate + PR creation/update. Reviews the branch diff against touched CONTRACT.md files (catching bugs and AI defensive bloat), checks PR title rules, drafts .pr-drafts/, and runs gh pr create/edit."
---

# Pre-PR Review Gate & Pull Request Workflow

Run once per PR (and before substantive updates to an open PR — not per commit).

## Step 1: Pre-flight & Lint

1. Confirm you are not on `main` (`git branch --show-current`) and have commits ahead of `<base>` (`git log <base>..HEAD --oneline`).
2. If uncommitted changes exist, ask the user once whether to commit them first.
3. Run `make quality && make check-agent-docs` and confirm zero errors.
4. Determine affected modules & change type from `.github/workflows/check_pr_title.yml` (`[{modules}] {type}: {description}`).

## Step 2: Fresh-Subagent Code Review Gate

- **Required** when `<base>...HEAD` touches Python under `veomni/`, `tasks/`, `tests/`, or `.github/workflows/`, `pyproject.toml`, `uv.lock`, `docker/`, `configs/`.
- **Skip subagent (self-check only)** for docs/comments/`.agents/`-only diffs or clean exact reverts; state why in the summary.

Launch a **fresh read-only subagent** given ONLY `git diff <base>...HEAD` and the `CONTRACT.md` file(s) for touched directories (`veomni/{models,ops,distributed,data}/CONTRACT.md` or `.agents/knowledge/veomni-seed-omni.md`) — never pass your own reasoning.

### Subagent Review Prompt

```text
You are reviewing a VeOmni PR diff. Find real bugs, contract violations, and defensive bloat.
Run `git diff <base>...HEAD` and read the relevant CONTRACT.md files. Check:
1. Real bugs & multi-file consistency: tensor shapes, FSDP2/SP/EP/DDP paths, composed trainers (TextDPOTrainer/DiTTrainer override forward_backward_step), English comments, tests wired into CI manifests.
2. Anti-Bloat & Proportionality (CRITICAL): flag as `needs-attention` for DELETION any speculative machinery or synthetic tests for scenarios impossible in VeOmni's synchronous single-threaded per-rank runtime:
   - Thread locks, asyncio task checks, or epoch tokens on synchronous trainer/callback/op state.
   - Cross-rank SHA-256/pickle preflight collectives checking that SP/DP ranks share config/batch metadata.
   - Tensor-cloning mutation guards around trusted internal hooks (e.g. metadata_collate_func).
   - Solvers for 0-token samples, complex64/conjugate/rank-asymmetric _neg_view, hostile sys.meta_path, or bool-as-int checks on typed dataclass fields.
   - Meta-tests parsing test helper ASTs or testing another test's pytest.skip.
   - Oversized defensive scaffolding disproportionate to the core fix.
3. Docs & CI: public API / config / extension-point changes update docs/ and docs/index.md toctrees; `make quality && make check-agent-docs` passes.
Output: Verdict (`safe` / `needs-attention` / `risky`) + Findings (`file:line`, concern, concrete fix).
```

| Verdict | Action |
|---|---|
| `safe` | Proceed to Step 3 |
| `needs-attention` | Fix findings (and delete flagged bloat), re-run `make quality && make check-agent-docs`, then proceed |
| `risky` | Report findings to user, do NOT open/update PR, wait for instructions |

## Step 3: Draft `.pr-drafts/` & Open / Update PR

1. Read `.github/PULL_REQUEST_TEMPLATE.md` directly (do not reconstruct from memory) and fill every section, including exact test commands and results under `### Test`.
2. Create `.pr-drafts/` (`mkdir -p .pr-drafts`) and write the draft to `.pr-drafts/<pr-number>.md` (existing PR) or `.pr-drafts/<encoded-branch>.md` (new PR, URL-encoding `/` as `%2F` via `${branch//\//%2F}` so `feat/x` and `feat-x` never collide, and checking that no existing draft is overwritten): line 1 = PR title, line 2 = blank, lines 3+ = body.
3. Push and open/update via `gh`:
   ```bash
   git push -u origin HEAD
   tail -n +3 .pr-drafts/<name>.md > /tmp/pr-body.md
   gh pr create --base <base> --title "<title>" --body-file /tmp/pr-body.md   # or: gh pr edit <num> ...
   ```
   Rename `.pr-drafts/<encoded-branch>.md` to `.pr-drafts/<pr-number>.md` after creation and output both the PR URL and draft path.
