---
name: veomni-seed-omni
description: "SeedOmni development guidance for Open-VeOmni. Use when adding or modifying `veomni/models/seed_omni/` modules, Omni modules, module mixins, CPU preprocessors, conversation carrier handling, training or generation graph YAML, SeedOmni split-checkpoint scripts, per-module accelerators, distributed/eager Omni inference, or SeedOmni validation. Triggers include: port a new omni model family to SeedOmni, new OmniModule, modify SeedOmni module, wire graph, update `training_graph` or `generation_graph`, split SeedOmni checkpoint, add Preprocessor, change conversation_list flow, configure per-module FSDP2/DDP/emb/ep, or debug SeedOmni train/infer graph behavior."
---

# SeedOmni Skill

Use this file as a routing entrypoint and load only the references needed for the task.

## First Checks

1. Confirm the task touches SeedOmni (`veomni/models/seed_omni/`, `configs/seed_omni/`, SeedOmni data/collator, checkpoint splitting, or module registration).
2. Treat current source and live configs as the source of truth (`fake_model`, Janus, Qwen3/Qwen3-VL/Qwen3-Omni, BAGEL, Cosmos3, DeepSeek-V4.1).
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

## Core Invariants

- Samples use `{"conversation_list": [...]}`. `seedomni_transform` runs ordered CPU preprocessors (`OmniProcessor`) per sample in the Dataset stage; `SeedOmniCollator` groups them into a micro-batch.
- `ModulePreprocessorBase` is shared by training and inference (Dataset stage in training; once before FSM in inference).
- **Two-channel inter-module handoff**: per-item modality payloads live on `ConversationItem` (`conversation_list`); cross-module auxiliary activations and FSM step state pass as explicit `batch` keys (`post_forward` → `pre_forward`, using distinct keys per consumer on fan-out so each consumer clears its own key to `None`) and explicit FSM `ctx` keys (`generate*` kwargs/return dicts). Do **not** create a `carrier.py` side-channel or stash batch/step state on `conversation_list[0][0].meta`.
- **Single compute path**: every compute module's `generate()` (and custom FSM endpoints) must delegate through `self.forward(...)` (or `self.encode()`/`self.decode()` on `TextEncoder`), never bypassing it to call inner submodules directly.
- **Zero implicit host-device syncs**: compute sequence lengths, geometric metadata, and supervision counts on CPU before `.to(device, non_blocking=True)`; never read device tensors back to Python in hooks or loss branching.
- Training graphs are flat edge lists (`module[.method]`, virtual sink `to: end`), executed in topological order.
- Generation graphs are FSMs (`initial` + `states`; `done` is framework-injected; when a state declares a `default` transition it must be last, while signal-only wait states may omit `default`). **Each endpoint runs at most once per state body** — express a second pass as a separate state.
- Store tokenizers, processors, and extractors inside the owning module's subfolder via `attach_module_assets`.

## Templates & Sibling Skills

- `templates/*.yaml` are skeletons; compare against live configs before committing.
- Use `/veomni-new-model` first when adding a standalone HF model under `veomni/models/transformers/`.
- Use `/veomni-new-op` when a model needs new or missing kernels instead of writing inline kernel wrappers or workarounds.
- Use `/veomni-seed-omni` to wrap it as SeedOmni modules and wire Omni graphs.
- Use `/veomni-pr` for the pre-PR subagent review gate and PR creation/update.
