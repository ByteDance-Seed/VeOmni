---
name: veomni-seed-omni
description: "SeedOmni development guidance for Open-VeOmni. Use when adding or modifying `veomni/models/seed_omni/` modules, Omni modules, module mixins, CPU preprocessors, conversation carrier handling, training or generation graph YAML, SeedOmni split-checkpoint scripts, per-module accelerators, distributed/eager Omni inference, or SeedOmni validation. Triggers include: port a new omni model family to SeedOmni, new OmniModule, modify SeedOmni module, wire graph, update `training_graph` or `generation_graph`, split SeedOmni checkpoint, add Preprocessor, change conversation_list flow, configure per-module FSDP2/DDP/emb/ep, or debug SeedOmni train/infer graph behavior."
---

# SeedOmni Skill

Use this file as a routing entrypoint and load only the references needed for the task.

## First Checks

1. Confirm the task touches SeedOmni (`veomni/models/seed_omni/`, `configs/seed_omni/`, SeedOmni data/collator, checkpoint splitting, or module registration).
2. Treat current source and live configs as the source of truth (`fake_model`, Janus, Qwen3/Qwen3-VL/Qwen3-Omni, BAGEL, Cosmos3).
3. Load the smallest applicable reference set from the table below.

## Routing

| Task | Read |
|---|---|
| **Add a new model family end to end** | `references/new-model-playbook.md`, then the phase references below |
| Architecture, runtime hierarchy, and hard constraints | `.agents/knowledge/veomni-seed-omni.md`, `references/source-of-truth.md` |
| Data flow, `conversation_list`, CPU preprocessors, dummy items, chat templates | `references/data-flow.md` |
| Module mixins, hooks, losses, config/ops, IDE stubs | `references/module-contract.md` |
| Training DAG or generation FSM YAML and launcher configs | `references/graph-runtime.md`, then matching `templates/*.yaml` |
| Per-module FSDP2/DDP/SP/CP/EP and distributed/eager inference | `references/per-module-parallel.md`, `templates/modules_infer_*.template.yaml` |
| `OmniHFLayout` and split-checkpoint conversion | `references/checkpoint-splitting.md` |
| Validation, parity tests, and CI gates | `references/validation.md` |

## Mechanical Preflight

Before running full tests or opening a PR, run the CPU-only static/structural checker:

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py \
    --configs configs/seed_omni/<Family>/<variant> \
    --docs docs/seed_omni/models/<family>.md \
    --tests tests/seed_omni/modules/<family> \
    --converters veomni/models/seed_omni/modules/<family>
```

Each flag accepts files or directories. It checks launcher argument parsing, config path existence, graph↔modules coherence, converter `assign=True`, test hygiene, doc `#L` anchor bounds, and the repo's device-API and agent-doc-path scanners. Non-zero exit indicates a failure; `CHECK` lines are manual advisories. See `references/validation.md` for runtime and numerical parity checks.

## Core Invariants

- Samples use `{"conversation_list": [...]}`. `seedomni_transform` runs ordered CPU preprocessors (`OmniProcessor`) per sample in the Dataset stage; `SeedOmniCollator` groups them into a micro-batch.
- `ModulePreprocessorBase` is shared by training and inference (Dataset stage in training; once before FSM in inference).
- Modules communicate by mutating and returning `{"conversation_list": ...}`.
- Training graphs are flat edge lists (`module[.method]`, virtual sink `to: end`), executed in topological order.
- Generation graphs are FSMs (`initial` + `states`; `done` is framework-injected; `default` transition last). **Each endpoint runs at most once per state body** — express a second pass as a separate state.
- Store tokenizers, processors, and extractors inside the owning module's subfolder via `attach_module_assets`.

## Templates & Sibling Skills

- `templates/*.yaml` are skeletons; compare against live configs before committing.
- Use `/veomni-new-model` first when adding a standalone HF model under `veomni/models/transformers/`.
- Use `/veomni-seed-omni` to wrap it as SeedOmni modules and wire Omni graphs.
- Use `/veomni-develop` for framework work outside SeedOmni.
