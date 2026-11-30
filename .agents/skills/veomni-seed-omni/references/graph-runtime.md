# Graph Runtime And YAML

Read this before editing `configs/seed_omni/**` graph or module files.

## File Split

Typical layout:

```text
configs/seed_omni/<Model>/<variant>/
├── data.yaml                        # only if two or more tasks share it
├── train/                           # one folder per task; the folder name
│   ├── base.yaml                    # absorbs the task SUFFIX only -- the
│   ├── modules_train.yaml           # graph_train / modules_train prefixes
│   └── graph_train.yaml             # stay, so a file still says what it is
├── packed/                          # a second task, same three files
│   ├── base.yaml                    # (was base_packed.yaml)
│   ├── modules_train.yaml           # (was modules_train_packed.yaml)
│   └── graph_train.yaml             # (was graph_train_packed.yaml)
└── infer/                           # inference fragments shared across tasks
    ├── modules_infer_eager.yaml
    ├── modules_infer_fsdp.yaml
    ├── graph_infer.yaml
    └── graph_infer_<scenario>.yaml
```

Each task folder holds its launcher plus the fragments only that task uses. A
fragment two or more tasks share moves up — to `infer/` for inference graphs and
module overrides, or to the model root for `configs/seed_omni/<Model>/<variant>/data.yaml`. A task whose inference
graph is its own alone keeps it inside its own folder.

`base.yaml` points to module and graph files. **A graph file *is* its graph** —
the payload sits at the file top level with no wrapper key.

## Training Graph

Training graph YAML is a flat edge list at the top level:

```yaml
- { from: vision_encoder, to: backbone }
- { from: text_encoder.encode, to: backbone }
- { from: backbone, to: text_encoder.decode }
- { from: text_encoder.decode, to: end }
```

Rules:

- Endpoints are `module[.method]` strings.
- Bare module names use the framework default method.
- Active nodes are derived from edge endpoints.
- Every sink needs an outgoing edge to `end`.
- Topological sort determines execution order.
- Edges declare dependency order. Data flows through the shared carrier.

## Generation Graph

Generation graph YAML is an FSM, with `initial:` and `states:` at the file top
level:

- `states.<state>.body` is an ordered inline edge list.
- State transitions use `module_signal` or `default`.
- `default` must be the last transition.
- `done` is injected automatically by the framework.
- Module code emits semantic `module_signal` strings (such as `text_done` or
  `image_complete`) to drive state transitions.

One authoring file declares one scenario. `model.model_config.infer_graph` maps every
scenario name to its file, and `model.model_config.infer_type` picks the active one:

```yaml
model:
  model_config:
    infer_graph:
      infer_gen: configs/seed_omni/<Model>/<variant>/infer/graph_infer_gen.yaml
      infer_und: configs/seed_omni/<Model>/<variant>/infer/graph_infer_und.yaml
    infer_type: infer_gen
```

### Two rules that cost review rounds

**An endpoint runs at most once per state body.** `GenerationGraph.iter_nodes`
de-duplicates by canonical `module.method` name, so writing `janus_llama` twice
in one body leaves the second occurrence silently unexecuted — on Janus that made
`text_ar` sample from a raw embedding with CFG off, and the second `janus_llama`
intended to consume the final VQ token simply never ran. If a scenario needs a
second pass over the same endpoint, give it its own state. Two P1 findings
confirmed the interleaved graph was not salvageable this way, and it was deleted
rather than patched again — a scenario no available checkpoint can drive is not
worth scaffolding.

**Body order is execution order, not just topology.** A body listing the
backbone before the node that prepares its inputs runs the backbone on stale
hidden states. On Janus this made `text_ar` run `[llama.generate,
text_encoder.generate]`; the fix reversed it to match `infer_und`.

Check both when you add a state, and assert them in a test over
`iter_nodes` — for example "every AR state samples before running the backbone
again".

## Recipes must load the modules their graphs name

`infer_type` and the `modules` file are independent knobs, and nothing forces
them to agree: a speech command pointing at `thinker_only/modules.yaml` (which
omits Talker and Codec) fails validation because `audio_output` needs both. Give
each scenario its own `modules.yaml` pair and switch **both** `infer_type` and
`model.model_config.modules` together, in the doc as well as the recipe.

A second trap lives in module `model_config` blocks: **omitting a field
preserves the value stored in the checkpoint.** A text-only recipe built from a
checkpoint exported by the talker recipe inherits
`add_speech_system_prompt: true` and `collect_thinker_states: true`, silently
injecting a speech persona and retaining unused traces. State such flags
explicitly in every recipe that must not inherit them.

Run `.agents/skills/veomni-seed-omni/scripts/preflight.py` to check the
graph↔modules half of this mechanically.

## Generation Graphs In A Checkpoint

`OmniConfig` stores **every** scenario, not just the active one, so an exported
checkpoint is not locked to the scenario it was exported under:

- `config.training_graphs` — `{train_type: dag}`, all training DAGs.
- `config.train_type` — the active training scenario (unset means the first declared).
- `config.training_graph` — read-only property returning the active DAG.
- `config.generation_graphs` — `{infer_type: fsm_spec}`, all generation FSMs.
- `config.infer_type` — the active generation scenario (unset means the first declared).
- `config.generation_graph` — read-only property returning the active FSM.

The checkpoint sidecar `<checkpoint>/generation_graph.yaml` is that map — no
wrapping key, since the filename is the identity:

```yaml
infer_gen: {initial: ..., states: {...}}
infer_und: {initial: ..., states: {...}}
```

The `<checkpoint>/training_graph.yaml` sidecar is the same map idea, keyed by ``train_type`` (a lone DAG
uses the name ``default``):

```yaml
default:
- {from: fake_module_a, to: fake_module_b}
- {from: fake_module_b, to: end}
```

## Module Config

Module files map module names to model paths and optional per-module training or
accelerator settings; `model_type` is read from each module's checkpoint
`config.json`.

## Templates

Use:

- `templates/base.template.yaml`
- `templates/modules_train.template.yaml`
- `templates/modules_infer_eager.template.yaml`
- `templates/modules_infer_fsdp.template.yaml`
- `templates/graph_train.template.yaml`
- `templates/graph_infer.template.yaml`

After copying a template, compare against the live Janus config for exact field
names used on the current branch.
