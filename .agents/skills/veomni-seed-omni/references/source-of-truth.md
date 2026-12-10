# Source Of Truth

Trust these files in priority order before editing SeedOmni.

## Core Runtime

- `veomni/models/seed_omni/mixins/`
  - `base_mixin.py` — shared assets and hook registry.
  - `training_module_mixin.py` — `pre_forward`, `post_forward`, training dispatch.
  - `inference_module_mixin.py` — live `reset_*` / `finalize` hooks (FSM drivers
    call generation endpoints directly).
  - `metric_meter_mixin.py` — optional per-module FLOPs meter.
- `veomni/models/seed_omni/modules/**/modeling.py` — the module class: weights, `forward` / `generate`, training hooks, optional `InferenceMixin`.
- `veomni/models/seed_omni/modules/**/packed.py` — optional packed-graph mixin (Qwen3-VL only).
- `veomni/models/seed_omni/graphs/`
  - `base.py` — endpoint parsing and common graph schema.
  - `training_graph.py` — training DAG execution and `conversation_list` merge.
  - `generation_graph.py` — inference FSM execution, routing, transitions.
- `veomni/models/seed_omni/modeling_omni.py` — module construction, graph build, train/infer entrypoints.
- `veomni/data/seed_omni/seedomni_transform.py` — builds `conversation_list` and runs ordered CPU preprocessors (`OmniProcessor`).
- `veomni/data/seed_omni/collator.py` — `SeedOmniCollator`.

## Live Examples

- `veomni/models/seed_omni/modules/fake_model/` and `configs/seed_omni/fake_model/` — minimal multi-module stand-in.
- `veomni/models/seed_omni/modules/<family>/` and `configs/seed_omni/<Family>/<variant>/` — full families (Janus, Qwen3, Qwen3-VL, Qwen3-Omni, BAGEL, Cosmos3, DeepSeek-V4.1). Use `deepseek_v41` as the live reference for multi-module LLM + n-gram/PLE + standalone MTP + multi-loss `count_loss_tokens`.

## Docs & Contracts

- `docs/seed_omni/design/architecture.md` — module split, carrier, graphs, file map.
- `docs/seed_omni/distributed/per_module_parallelism.md` — per-module FSDP2/DDP/eager/`emb`/`ep`, clipping.
- `docs/seed_omni/distributed/sequence_parallel.md` — unified `dp_size`, Ulysses/CP invariants.
- `docs/seed_omni/mixins/loss_tokens.md` — `_loss_tokens` and multi-loss `count_loss_tokens` contract.
- `docs/seed_omni/design/media.md` — video/audio reading and saving.
- `docs/seed_omni/usage/` — `data_format.md`, `training_and_inference.md`, `adding_a_model.md`, `hf_layout.md`.
- `veomni/models/CONTRACT.md`, `veomni/ops/CONTRACT.md`, `veomni/distributed/CONTRACT.md` — framework-wide model, op, and parallelism contracts.

## Skill Resources

- `references/new-model-playbook.md` — end-to-end checklist for adding a new model family.
- `references/*.md` — domain contracts (data flow, modules, graphs, parallelism, checkpoint splitting, validation).
- `templates/*.yaml` — config skeletons (compare against live configs before committing).
