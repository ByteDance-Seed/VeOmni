---
name: veomni-seed-omni
description: "SeedOmni development guidance for Open-VeOmni. Use when adding or modifying `veomni/models/seed_omni/` modules, Omni modules, module mixins, CPU preprocessors, conversation carrier handling, training or generation graph YAML, SeedOmni split-checkpoint scripts, per-module accelerators, distributed/eager Omni inference, or SeedOmni validation. Triggers include: port a new omni model family to SeedOmni, new OmniModule, modify SeedOmni module, wire graph, update `training_graph` or `generation_graph`, split SeedOmni checkpoint, add Preprocessor, change conversation_list flow, configure per-module FSDP2/DDP/emb/ep, or debug SeedOmni train/infer graph behavior."
---

# SeedOmni Skill

Use this file as a routing entrypoint and load the references matching the task
from the routing table below.

## First Checks

1. Confirm the task touches SeedOmni:
   - Source code under `veomni/models/seed_omni/`.
   - Configs under `configs/seed_omni/`.
   - SeedOmni data collation or `conversation_list` preprocessing.
   - SeedOmni checkpoint splitting or module registration.
2. Treat current code as the source of truth (graph/module source and live
   configs).
3. Choose the smallest applicable reference set from the routing table below.
4. Use live `fake_model`, Janus, and Qwen modules as implementation maps.

## Routing

| Task | Read |
|---|---|
| **Port a new model family end to end** | `references/new-model-playbook.md`, then the per-phase references below |
| **Before opening a PR, or fixing review findings** | `references/review-defect-taxonomy.md` — start here |
| Understand SeedOmni architecture, runtime hierarchy, and hard constraints | `.agents/knowledge/veomni-seed-omni.md`, `references/source-of-truth.md` |
| Change data flow, `conversation_list`, CPU preprocessing, dummy items, or raw request preprocessing | `references/data-flow.md` |
| Add or modify a module mixin/model/config/processor | `references/module-contract.md` |
| Edit training graph or generation FSM YAML | `references/graph-runtime.md`, then the matching `templates/*.yaml` |
| Add a new model config layout | `references/graph-runtime.md`, `templates/base.template.yaml`, `templates/modules_train.template.yaml` |
| Add distributed/eager inference module config | `references/per-module-parallel.md`, `templates/modules_infer_eager.template.yaml`, `templates/modules_infer_fsdp.template.yaml` |
| Update split-checkpoint conversion | `references/checkpoint-splitting.md` (pass `--converters` to preflight) |
| Validate a SeedOmni change | `references/validation.md` |

## Phase order at a glance

For a new family, the work runs `module → convert → data → graphs → parallelism →
train → infer → docs → review`. `references/new-model-playbook.md` is the
detailed version; the ordering hazards worth knowing before you start are that
the graph YAML must exist before the first conversion (or be passed explicitly),
and that the SP parity test belongs in the same commit as the SP branch.

## The mechanical gate

Run this before asking for review. It is cheap, needs no accelerator, and every
check on it corresponds to a defect that reached review on a recent port:

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py \
    --configs configs/seed_omni/<Family>/<variant> \
    --docs docs/seed_omni/models/<family>.md \
    --tests tests/seed_omni/modules/<family> \
    --converters veomni/models/seed_omni/modules/<family>
```

Every flag takes a file or a directory. It parses each launcher through the
real CLI parser, verifies the config paths it references, builds every training
DAG and generation FSM to cross-check endpoints against the modules file,
range-checks doc `#L` anchors, flags test shapes that cannot fail or that cannot
run on their intended device, requires `assign=True` on every converter
`load_state_dict`, and runs the device-API and agent-doc-path CI scanners.

Exit status is 0 only when nothing failed. Some checks it cannot decide
mechanically are printed as `CHECK` lines — an advisory, not a failure. Read
them; they are the cases where the tool saw the shape of a known defect but not
enough to convict.

A green run is the floor, not the whole gate:
`references/review-defect-taxonomy.md` covers the semantic checks it cannot do
(SP parity, mutation checks, whether a doc command actually runs).

## Current Baseline

- Entry-time samples use `{"conversation_list": [...]}`. `seedomni_transform`
  runs ordered module CPU preprocessors (`OmniProcessor`) per sample in the
  Dataset stage, and `SeedOmniCollator` groups preprocessed samples into a
  micro-batch before GPU forward.
- `ModulePreprocessorBase` is a core data-flow contract, shared by training and
  inference. Training runs it inside `data_transform` (`seedomni_transform`);
  inference runs it once before the FSM.
- Modules communicate by mutating and returning the shared `conversation_list`
  carrier.
- Training graphs are flat edge lists over `module[.method]` endpoints.
  `to: end` is the virtual sink. Execution order is derived by topo sort.
- Generation graphs are FSMs. Each state body is an ordered inline edge list.
  `done` is framework-injected; use `module_signal` and `default` transitions.
  **Each endpoint runs at most once per state body**, so a repeated
  `module.method` in one body is silently dropped — express a second pass as a
  separate state.
- Store tokenizers, processors, and other assets in the owning module's
  subfolder.

## Templates

Templates under `templates/` are skeletons, not authoritative examples. Use them
to start a new config file, then compare against the live configs listed in
`references/module-contract.md`.

## Sibling Skills

- Use `veomni-new-model` first when adding a new HuggingFace model family under
  `veomni/models/transformers/`.
- Use this skill after that model exists, when wrapping it as SeedOmni
  modules or wiring it into Omni graphs.
- Use `veomni-develop` for unrelated framework work outside SeedOmni.
