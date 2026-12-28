# .agents/ — Shared Agent Configuration

Reusable skills and domain knowledge for AI coding agents working on VeOmni. Follows the [Agent Skills](https://agentskills.io) open standard.

## Structure

```
.agents/
├── skills/                  # Workflow definitions (folder + SKILL.md)
│   ├── veomni-new-model/    # New model integration & GPU-to-NPU model adaptation
│   ├── veomni-new-op/       # New GPU/NPU ops & kernels under veomni/ops/
│   ├── veomni-profile/      # Profiling, traces, MFU/HFU, and bottleneck analysis
│   ├── veomni-pr-submit/    # Pre-PR checks, review gate & gh PR creation/update
│   ├── veomni-pr-review/    # Read-only PR & branch code review rubric + anti-bloat rules
│   ├── veomni-dep-update/   # uv, torch/CUDA, Ascend NPU, and transformers updates
│   └── veomni-seed-omni/    # SeedOmni V2 modules, graphs, and runtime
├── knowledge/
│   └── veomni-seed-omni.md  # SeedOmni V2 architecture & hard constraints
├── setup_agent.sh           # Symlink bootstrap for tools requiring .<agent>/
└── README.md
```

Domain invariants for the core packages live next to the code they govern:
- `veomni/models/CONTRACT.md`
- `veomni/ops/CONTRACT.md`
- `veomni/distributed/CONTRACT.md`
- `veomni/data/CONTRACT.md`

## Quick Start

For tools that expect a tool-specific dotfile directory:

```bash
bash .agents/setup_agent.sh <agent-name>
```

## Verification

Run `make check-agent-docs` (`python3 scripts/ci/docs/check_agent_doc_paths.py`) to verify repo paths and `/skill-name` references across `AGENTS.md`, `.agents/`, `.cursor/rules/`, and `veomni/*/CONTRACT.md` (frozen SeedOmni docs under `.agents/{skills/veomni-seed-omni,knowledge/veomni-seed-omni.md}` and Python source comments are excluded). Use `<angle brackets>` for placeholders.
