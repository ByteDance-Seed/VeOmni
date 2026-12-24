---
name: veomni-pr-submit
description: "Author-side PR submission workflow: run static checks, invoke the /veomni-pr-review fresh-subagent gate, draft .pr-drafts/, and run gh pr create/edit. Use when opening or updating a pull request (for read-only review of a PR or branch, use /veomni-pr-review)."
---

# Pull Request Workflow

Run once per PR (and before substantive updates to an open PR — not per commit).

## Step 1: Pre-flight & Static Checks

1. Confirm you are not on `main` (`git branch --show-current`) and have commits ahead of `<base>` (`git log <base>..HEAD --oneline`).
2. If uncommitted changes exist, ask the user once whether to commit them first.
3. Run static checks and confirm zero errors:
   ```bash
   make quality && make check-agent-docs
   python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
   python3 scripts/ci/check_test_hygiene.py --diff-base <base>
   ```
4. Determine affected modules & change type from `.github/workflows/check_pr_title.yml` (`[{modules}] {type}: {description}`).

## Step 2: Fresh-Subagent Code Review Gate (`/veomni-pr-review`)

- **Required** when `<base>...HEAD` touches `veomni/`, `tasks/`, `tests/`, `.github/workflows/`, `scripts/ci/`, `Makefile`, `pyproject.toml`, `uv.lock`, `docker/`, `configs/`, or multi-file / `>50`-line `docs/` changes.
- **Skip subagent (self-check only)** for single-file typo/comment edits in `docs/`, Markdown-only `.agents/` tweaks, or clean exact reverts; state why in the summary.

Launch a **fresh read-only subagent** to run `/veomni-pr-review` in `branch` mode against `<base>...HEAD` (reading `.agents/skills/veomni-pr-review/SKILL.md`, `.agents/skills/veomni-pr-review/references/review-checklist.md`, `.agents/skills/veomni-pr-review/references/doc-ci-anti-bloat.md`, `tests/AGENTS.md`, and touched `CONTRACT.md` files) — never pass your own reasoning.

| Verdict | Action |
|---|---|
| `Approve` | Proceed to Step 3 |
| `Request changes` | Fix blocking P0/P1 findings (and delete flagged bloat), re-run Step 1 checks, then proceed |
| `Needs discussion` | Report findings and open questions to user, do NOT open/update PR, wait for instructions |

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
