# VeOmni Agent Skills

Reusable workflow definitions for AI coding agents working on VeOmni, following the [Agent Skills](https://agentskills.io) open standard.

## Available Skills

| Skill | Purpose |
|---|---|
| `veomni-new-model` | Integrate new models (LLM, MoE, VLM, DiT) & adapt GPU models to Ascend NPU |
| `veomni-new-op` | Add/optimize GPU (Triton/QuACK) or Ascend NPU ops in `veomni/ops/kernels/` |
| `veomni-profile` | Profile training, analyze Chrome traces (interval union), MFU, and memory bottlenecks |
| `veomni-pr` | Fresh-subagent pre-PR review gate (including anti-bloat check) + `gh pr` workflow |
| `veomni-pr-review` | Maintainer-style PR or local branch review against `CONTRACT.md` and `tests/AGENTS.md` |
| `veomni-dep-update` | Update `uv`, `torch`/CUDA, Ascend NPU, `transformers`, Docker pins, and `uv.lock` |
| `veomni-seed-omni` | SeedOmni V2 composed modules, mixins, and training/generation graphs |

## Structure & Conventions

- Each skill lives in `.agents/skills/<skill-name>/SKILL.md` with YAML frontmatter (`name` matching folder name, `description`).
- Keep `SKILL.md` concise (`<= 85` lines) and place conditional details in `references/` or deterministic tools in `scripts/`.
- Validate skill references and repo paths in active agent docs with `make check-agent-docs` (excludes frozen `.agents/skills/veomni-seed-omni/`, `.agents/knowledge/veomni-seed-omni.md`, and Python source comments).
- See [`AGENTS.md`](../../AGENTS.md) for the top-level routing table.
