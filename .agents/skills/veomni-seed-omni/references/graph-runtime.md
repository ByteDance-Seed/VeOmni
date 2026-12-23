# Graph Runtime And YAML

Read this before editing `configs/seed_omni/**` graph, module, or launcher files.

## Config Layout

```text
configs/seed_omni/<Model>/<variant>/
├── data.yaml                        # shared across >=2 tasks
├── train/                           # one folder per task
│   ├── base.yaml
│   ├── modules_train.yaml
│   └── graph_train.yaml
├── packed/                          # optional second task
│   ├── base.yaml
│   ├── modules_train.yaml
│   └── graph_train.yaml
└── infer/                           # inference fragments shared across tasks
    ├── modules_infer_eager.yaml
    ├── modules_infer_fsdp.yaml
    ├── graph_infer.yaml
    └── graph_infer_<scenario>.yaml
```

Each task folder holds its launcher and task-only fragments; shared fragments
move up to `infer/` or the model root. **A graph file *is* its graph** — the
payload sits at top level with no wrapper key.

## Training Graph

Flat edge list at the top level:

```yaml
- { from: vision_encoder, to: backbone }
- { from: text_encoder.encode, to: backbone }
- { from: backbone, to: text_encoder.decode }
- { from: text_encoder.decode, to: end }
```

- Endpoints are `module[.method]` strings (bare module names use the default method).
- Active nodes are derived from edge endpoints; every sink needs `to: end`.
- Topological sort determines execution order; `conversation_list` carries
  per-item payloads while auxiliary cross-module state flows via explicit
  `batch` dict keys (`post_forward` → `pre_forward`, cleared to `None` after
  consumption; use distinct keys per consumer on fan-out).

## Generation Graph

FSM with `initial:` and `states:` at top level:

- `states.<state>.body` is an ordered inline edge list.
- Transitions match `module_signal` strings
  (`veomni/models/seed_omni/graphs/generation_graph.py`): `default` is optional
  for signal-only wait states, and must be last when present.
- `done` is injected automatically by the framework (do not declare a `done` state).
- **Each endpoint runs at most once per state body**: `GenerationGraph.iter_nodes`
  deduplicates by canonical `module.method`. Express a second pass over the same
  endpoint as a separate state (or distinct endpoint method).
- **Body order is execution order**: list producer/prep nodes before the
  consumer that reads their outputs; pass FSM step state through explicit `ctx`
  kwargs/return keys (`ctx.update(out)`), and assert node order in tests.
- Do not ship FSM scenarios that no available checkpoint or workflow can execute.

One file declares one scenario; `model.model_config.infer_graph` maps scenario
names to files and `infer_type` selects the active one:

```yaml
model:
  model_config:
    infer_graph:
      infer_gen: configs/seed_omni/<Model>/<variant>/infer/graph_infer_gen.yaml
      infer_und: configs/seed_omni/<Model>/<variant>/infer/graph_infer_und.yaml
    infer_type: infer_gen
```

## Recipe Consistency Rules

- **Match `infer_type` and `modules` YAML**: every node in the active graph must
  be loaded by the paired `modules.yaml`. When switching `infer_type`, switch
  `model.model_config.modules` to match (in both configs and docs).
- **Override inherited checkpoint flags explicitly**: omitting a key in a
  module's `model_config` preserves whatever value was saved in the checkpoint.
  Explicitly set flags (e.g. `add_speech_system_prompt: false`,
  `collect_thinker_states: false`) in every recipe that must not inherit them.
- **Verify step budgets**: ensure `save_steps` and `max_steps` are reachable and
  that offline-embedding configs do not silently truncate dataset passes.
- Verify every launcher parses cleanly through `parse_omni_args(OmniArguments)`
  and that all referenced `configs/` paths and graph endpoints resolve.

## Graphs In Checkpoints

`OmniConfig` stores all scenarios so exported checkpoints are not locked to the
active one:

- `training_graphs` / `train_type` / `training_graph` (read-only active DAG)
- `generation_graphs` / `infer_type` / `generation_graph` (read-only active FSM)

Sidecars at `<checkpoint>/generation_graph.yaml` and `<checkpoint>/training_graph.yaml`
store the scenario map with no wrapper key (a single training DAG uses key `default`).

## Module Config & Templates

Module YAMLs map module names to model paths and optional per-module training or
accelerator settings; `model_type` comes from each module's `config.json`.

Skeletons in `templates/`:
- `base.template.yaml`
- `modules_train.template.yaml`
- `modules_infer_eager.template.yaml`
- `modules_infer_fsdp.template.yaml`
- `graph_train.template.yaml`
- `graph_infer.template.yaml`

Compare copied templates against a live family config for current field names.
