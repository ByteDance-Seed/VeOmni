# SeedOmni Architecture

SeedOmni (`veomni/models/seed_omni/`) is VeOmni's composable, graph-driven
runtime for multi-modal models. This page explains how the pieces fit together:
the module split, the data carrier, the two graph views, and how a training step
and a generation request walk them. For running a model see
[Training and Inference](../usage/training_and_inference.md); for adding one see
[Adding a Model](../usage/adding_a_model.md).

## 1. What SeedOmni is

SeedOmni is a **model-agnostic runtime**. `OmniModel` builds independent
sub-models (each a HuggingFace `PreTrainedModel`), walks a **graph** declared in
YAML by calling one module per node, threads a single shared **conversation
list** through those calls, and sums the scalar `_loss` returned by each
training node. Model-specific logic (how to embed an image, when to emit a
boundary token, how to decode a VQ grid) lives inside the modules.

```mermaid
flowchart LR
    YAML[("YAML config<br/>modules<br/>training_graph / generation_graphs")] --> CFG[OmniConfig]
    CFG --> TR[OmniTrainer<br/><i>build + wrap each module</i>]
    TR --> OM[OmniModel<br/><i>graph runtime</i>]
    OM --> M1[janus_siglip]
    OM --> M2[janus_vqvae]
    OM --> M3[janus_text_encoder]
    OM --> M4[janus_llama]
    classDef f fill:#eef,stroke:#669
    class YAML,CFG f
```

Every module also owns its own training unit. `OmniModuleRuntime` builds,
parallelizes, loads, freezes, optimizes and checkpoints one module on its own
`ParallelState`, so one job can freeze the ViT, EP-shard the LLM and DDP the VAE.
`OmniModelRuntime` composes the `OmniModuleRuntime`s around one `OmniModel`, and
`OmniTrainer` is a thin orchestrator: distributed init, dataloader, train loop
and callbacks.

## 2. Building blocks

### 2.1 One class per module

Every module is defined once, in `modeling.py`:

```python
# modeling.py: weights, forward, the FSM generate() endpoint, and the
# training-graph hooks all on the same class.
class InferenceMixin:
    """FSM generate(), the analog of HF's GenerationMixin."""

    def reset_local_inference_state(self) -> None: ...
    def reset_global_inference_state(self) -> None: ...

    def generate(self, conversation_list=None, generation_kwargs=None, **kwargs):
        ...  # one FSM inference step (sample / embed): CFG cache, etc.

class TrainingMixin(TrainingModuleMixin):
    """Training-graph hooks the VeOmni runtime dispatches to."""

    @pre_forward("forward")
    def forward_pre(self, conversation_list=None, **kwargs): ...
    @post_forward("forward")
    def forward_post(self, **outputs): ...

class JanusLlama(TrainingMixin, BaseMixin, InferenceMixin, PretrainedOmniModule):
    def forward(self, ...): ...
```

Standalone HuggingFace behavior (weights, `forward`, `generate`,
`AutoModel.from_pretrained`) and the VeOmni graph-runtime hooks (FSDP dummy
inputs, sequence-parallel slicing, per-module metric metering, training
`pre_forward` / `post_forward`) are the same object. The graph resolves hooks
with `getattr`, so a module that never appears in a training graph simply never
has them invoked — there is no second class, and no second registry.

`OMNI_MODEL_REGISTRY` maps each `model_type` to that single class, so
`OmniModel.from_pretrained` (eager inference) and `OmniModuleRuntime` (training and
distributed inference) build the same type.

**Why one class.** The earlier design kept a pure-HF `modeling.py` class plus an
`accelerated/` subclass. In practice the modules needed VeOmni imports anyway
(17 of 33 `modeling.py` files imported `veomni.distributed` / `veomni.ops` /
`veomni.lora` at module scope — 18 imported some `veomni.*`), the subclass was a
`pass` shell for 28 of 33 modules, and every module had to be kept in step
across two classes and two registry entries. The separation bought nothing at
that point.

**List `InferenceMixin` before `PretrainedOmniModule`.** `PretrainedOmniModule`
provides default no-op `reset_local_inference_state` /
`reset_global_inference_state` / `finalize` methods for modules without
inference state, so placing `InferenceMixin` first in the base list ensures the
module's implementations take precedence in the MRO.

Training-graph hooks on the module class, all optional with safe defaults (the
runtime resolves each with `getattr`, so a module that omits one just runs its
endpoint bare):

| Hook | When | Purpose |
|------|------|---------|
| `forward(**kwargs)` | training | the node's main compute; may return one `_loss` |
| `pre_forward(method, **kwargs)` | training | prepare inputs (the conversation list, or packed tensors for a packed graph's `pack_*` nodes — Qwen3-VL only) |
| `post_forward(method, **outputs)` | training | write results back (the conversation list, or the packed graph's batch keys / losses) |
| `freeze_model()` | build | freeze a parameter subset |
| `post_parallelize_model()` | build | adjust wrapped parameter storage after parallelization (and initial HF weight loading on a fresh start) and before optimizer construction (runs after per-module wrap in `OmniModuleRuntime._build_parallelized_model` and on the deferred composed-wrap path in `build_after_omni_model_wrap` during training; not invoked during eager inference or distributed inference under `fsdp_scope='model'`), e.g., reapplying a frozen storage dtype after mixed-precision FP32 upcasting. On a full non-LoRA resume, trainable modules skip the initial HF load so the hook runs before DCP restore; it must not depend on loaded weight values (which DCP restore overwrites) |
| `configure_optimizer(optimizer)` | build | adjust the module's param groups or register step hooks, right after the optimizer is built and before the lr scheduler and any checkpoint load. **May change the param-group count**, which is part of the optimizer-state key space: a checkpoint is only resumable under the same hook. Full contract: [Optimizer Hook](../mixins/configure_optimizer.md) |
| `get_parallel_plan()` | build | per-module FSDP / SP plan |
| `get_assets()` | save | processors / tokenizers to checkpoint |
| `dummy_inputs(...)` | training | zero placeholders that keep FSDP aligned |
| `metric_meter_set_seqlens(...)` | training | optional per-module token and FLOPs meter, see [Metric Meter](../mixins/metric_meter.md) |

Inference hooks on the same class, used with no VeOmni graph:

| Hook | When | Purpose |
|------|------|---------|
| `generate(conversation_list, generation_kwargs, **kwargs)` | inference | one FSM step (sample / embed) |
| `reset_local_inference_state()` / `reset_global_inference_state()` | inference | clear per-request / per-generation FSM state |
| `finalize(*, ctx)` | inference | flush buffered output when `max_new_tokens` is hit |

CPU input preparation is a separate picklable worker class, not a mixin: a
native class points `preprocessor_class` at a
[Module CPU Preprocessor](../mixins/module_preprocessor.md)
(`ModulePreprocessorBase`, run per sample by `OmniProcessor` in `seedomni_transform`
during training for worker-side CPU input preparation, `_omni_token_len` tagging,
and FSDP dummy anchors, and once per request with `inference=True` before the
generation FSM during inference). Optional capabilities are mixins on the module
class, each with its own page:
[Metric Meter](../mixins/metric_meter.md) (per-module tokens and theoretical
FLOPs; `OmniModel` has no single `model_type` to estimate FLOPs on),
[Offline Encoding](../mixins/offline_encoding.md) (cache a module's encoder
output once and train from the cache), and
[Optimizer Hook](../mixins/configure_optimizer.md) (adjust the module's param
groups or register step hooks once its optimizer is built).

### 2.2 `ConversationItem`: the data carrier (`utils/conversation.py`)

A single mutable list of `ConversationItem` objects is threaded through every
module call:

```python
@dataclass
class ConversationItem:
    type: str       # "text" | "image" | "video" | "audio" | "output"
    value: Any      # raw content -> embedding tensor -> hidden state (mutated in place)
    role: str       # "system" | "user" | "assistant"
    is_dummy: bool  # FSDP placeholder, see below
    meta: dict      # data tags (``_img_tag``) + per-module baggage: labels, attention_mask, ...
```

- Training carries a **batch**: `list[list[ConversationItem]]`.
- Inference carries **one request**: `list[ConversationItem]`.

The processor and collator finalize the list structure (including dummy rows and
packing layout) before the training graph runs, and graph nodes mutate
`ConversationItem` fields in place so updates propagate through `fsdp_scope:
model`'s root pre-forward.

`value` has a lifecycle; modules overwrite it as data flows downstream:

```mermaid
flowchart LR
    A["raw<br/>(str / PIL / pixels)"] -->|encoder| B["embedding<br/>(L, D)"]
    B -->|backbone| C["hidden state<br/>(L, D)"]
    C -->|decode head| D["loss / sampled token"]
```

Modules select items by `type`, `role`, and `meta` tags (for example `_img_tag`
= `"und"` / `"gen"` / `"edit"`), so the same data works across module
combinations. The on-disk schema and transform are in
[Data Format](../usage/data_format.md).

An `is_dummy=True` item is a zero-tensor placeholder appended per sample during
dataset-stage CPU preparation (`seedomni_transform` via `OmniProcessor`) when a
sample lacks a modality. It keeps the `role` and tags of the items it stands in
for so the encoder processes real and placeholder rows with one filter, and the
backbone folds a `+ value.mean() * 0.0` anchor to keep FSDP gradient reductions
aligned across ranks.

### 2.3 Two graph views (`graphs/`)

Both views are lists of edges (`{from, to}`) whose endpoints are
`module[.method]` strings. A bare endpoint uses the view's default method
(`forward` for training, `generate` for inference); a dotted `module.method`
uses that method verbatim. A node's canonical identity is `"<module>.<method>"`.

- **`TrainingGraph`** (`graphs/training_graph.py`) is a **DAG**.
  Active nodes are derived from the edge endpoints and executed once per forward
  in topological order.
- **`GenerationGraph`** (`graphs/generation_graph.py`) is a **finite-state
  machine**. Each `state.body` is a list of inline `{from, to}` edges;
  `transitions` pick the next state by `module_signal` (written into `ctx` by a
  module) or `default`. Module and method resolution happens at the start of
  `OmniModel.generate`, allowing partial-module training runs (such as offline
  encoding) to preserve the checkpoint's generation graph.

### 2.4 `OmniModel`: the graph runtime (`modeling_omni.py`)

`OmniModel` holds the modules as direct attributes (parameter FQNs are
`<module>.<rest>`), the `TrainingGraph`, and the optional `GenerationGraph`s.

**Loss protocol:** each module returns at most one scalar `_loss`, already
token-mean-reduced over its own micro-batch, and `OmniModel.forward` sums them
so each module's token count weights its own loss.

## 3. Training flow

The default Janus `training_graph`
(`configs/seed_omni/Janus/janus/train/graph_train.yaml`):

```mermaid
flowchart LR
    data[("conversation_list<br/>(batch)")] -.-> S[janus_siglip]
    data -.-> V[janus_vqvae.encode]
    data -.-> T[janus_text_encoder.encode]
    S --> L[janus_llama]
    V --> L
    T --> L
    L --> TD[janus_text_encoder.decode]
    L --> VD[janus_vqvae.decode]
    TD --> E((end))
    VD --> E
```

Before the GPU graph runs, `seedomni_transform` executes `OmniProcessor` per
sample in DataLoader workers to apply the chat template, tokenize `text` items
(populating `meta.labels` and `meta._omni_token_len`), normalize/patchify media,
and append per-sample `is_dummy=True` placeholders for any missing modality.
What each node then does to the shared carrier in the GPU training graph:

1. **`janus_siglip`** replaces user `image` items' normalized pixels with SigLIP
   patch embeddings.
2. **`janus_vqvae.encode`** replaces assistant `image` items with VQ embeddings
   and stores `meta.janus_vqvae_labels`.
3. **`janus_text_encoder.encode`** embeds the pre-tokenized `text` items through
   the word-token embedding (`wte`).
4. **`janus_llama`** concatenates every non-dummy item's embedding into one
   packed `bs=1` sequence, runs the LLaMA backbone (no `wte`, no `lm_head`) and
   writes the hidden state back onto each item's `value`.
5. **`janus_text_encoder.decode`** / **`janus_vqvae.decode`** read hidden states
   and labels off the carrier and each return one `_loss`.

The loop, simplified from `OmniModel.forward` and `TrainingGraph.iter_nodes`
(which mirror `OmniModel.generate` and `GenerationGraph.iter_nodes`):

```python
# OmniModel.forward imports nothing from VeOmni, so the modeling stays portable.
training_graph.reset()
for node in training_graph.iter_nodes():
    # run_node is the `node_runner` the runtime passed, else the modeling's own
    # eager `_run_train_node`. VeOmni passes TrainNodeRunner, which delegates to
    # execute_train_node: unwrap the sub-module, scope its ParallelState,
    # pre_forward -> call (through the FSDP/DDP wrapper) -> post_forward, then
    # merge conversation_list + _loss back into the shared batch.
    run_node(self.get_module(node.module), node, batch)
    loss = batch.pop("_loss", None)          # -> self._losses[node.name]
    ...
total_loss = sum(self._losses.values())
```

**Dummy forward (training):** to keep FSDP collectives aligned across ranks,
every active training node runs on every micro-batch; when a sample lacks a
modality, its dataset-stage CPU preprocessor appends a per-sample
`is_dummy=True` placeholder (or the module falls back to `dummy_inputs()`) so
the encoder still executes forward and the backbone anchors the dummy output
(§2.2). During inference, modules may `return {}` to skip an edge.

With Ulysses enabled, each module slices the replicated sample inside its own
`pre_forward` and all-gathers in its `post_forward`; see
[Sequence Parallelism](../distributed/sequence_parallel.md).

## 4. Generation flow

`OmniModel.generate(request, trace, generation_kwargs)` loops: run the current
state's body, drain any one-shot `generated` payloads, then take the first
matching transition until reaching the `done` state or
`generation_kwargs["max_new_tokens"]` (default 2048). `OmniInferencer` calls
`reset()` at request boundaries.

The same modules back several FSMs, selected by `model.model_config.infer_type`
(a key into the `model.model_config.infer_graph` map, each value one
`infer/graph_infer*.yaml`). For Janus:

**Understanding (`infer/graph_infer_und.yaml`, I2T / VQA):**

```mermaid
stateDiagram-v2
    [*] --> prompt_encode
    prompt_encode --> done: text_done
    prompt_encode --> text_ar: default
    text_ar --> text_ar: (sample next token)
    text_ar --> done: text_done
```

The text encoder's `generate` samples a token each step and emits the
`text_done` signal when it hits `</s>`.

**Generation (`infer/graph_infer_gen.yaml`, T2I):**

```mermaid
stateDiagram-v2
    [*] --> prompt_encode
    prompt_encode --> image_vq_start: default
    image_vq_start --> image_vq: default
    image_vq --> image_vq_end: image_complete
    image_vq_end --> done: default
```

`image_vq_start` emits `<begin_of_image>`; `image_vq` loops backbone ->
`vqvae.generate` for 576 VQ steps and emits `image_complete` when the grid is
full; `image_vq_end` emits `<end_of_image>`.

**Interleave (`infer/graph_infer_interleave.yaml`):** the model decides
mid-stream whether to open an image span (`start_image_gen` on a sampled
`<boi>`), so `text_ar` and `image_vq` transition into each other instead of
straight to `done`.

## 5. File map

Paths are relative to `veomni/models/seed_omni/` unless they start with
`veomni/`, `tasks/` or `configs/`.

| Path | Responsibility |
|------|----------------|
| `configuration_omni.py` | `OmniConfig`: plain `PretrainedConfig`, checkpoint read/write only |
| `modeling_omni.py` | `OmniModel`: train DAG, infer FSM, loss sum |
| `processing_omni.py` | `OmniProcessor`: runs each module's preprocessor on a request |
| `graphs/base.py` | shared `NodeDef` / `EdgeDef` / `END` |
| `graphs/training_graph.py` | DAG view (topological forward order) |
| `graphs/generation_graph.py` | FSM view (states, transitions, signals) |
| `mixins/base_mixin.py` | shared assets, `_omni_hook_name` registry |
| `mixins/training_module_mixin.py` | `pre_forward` / `post_forward` dispatch |
| `mixins/inference_module_mixin.py` | `reset_*` / `finalize` hooks |
| `mixins/metric_meter_mixin.py` | `MetricMeterMixin`: optional per-module tokens and FLOPs |
| `mixins/offline_encoding_mixin.py` | `OfflineEncodingMixin`: optional encoder cache |
| `modules/module_modeling_base.py` | `PretrainedOmniModule`: base of every module class, with no-op inference-state defaults |
| `modules/module_configuration_base.py` | `OmniModuleConfig`: per-module HF descriptor |
| `modules/<family>/<sub>/` | per module: `configuration.py`, `modeling.py` (the class: weights, `forward` / `generate`, training hooks), optional `processing.py`, optional `packed.py` |
| `utils/conversation.py` | `ConversationItem` and carrier helpers |
| `utils/convert_registry.py` | HF -> split-checkpoint conversion registry |
| `utils/checkpoint.py` | `OmniModuleCheckpointManager`: per-module DCP / HF / LoRA |
| `utils/offline_cache.py` | offline-cache writer and reader |
| `omni_model_runtime.py` | `OmniModelRuntime`: composed graph execution over one `OmniModel` |
| `omni_module_runtime.py` | `OmniModuleRuntime(VeOmniModelRuntime)`: per-module wrap, optimizer, checkpoint |
| `utils/executor.py` | `TrainNodeRunner`, `execute_train_node` / `execute_generation_node` |
| `utils/dispatch.py` | unwrap FSDP / DDP / LoRA wrappers, `call_graph_endpoint` |
| `utils/modules.py` | `load_omni_module`, `save_module_subdirectory` |
| `veomni/arguments/omni_model_arguments.py` | `OmniModelRuntimeArguments` (`.to_hf_config()` -> `OmniConfig`), `OmniModuleRuntimeArguments` |
| `veomni/arguments/omni_arguments_types.py` | launcher schema (`OmniArguments`) and YAML merge into the runtime args |
| `veomni/data/seed_omni/` | transform, preprocessors and `SeedOmniCollator` |
| `veomni/trainer/omni/omni_trainer.py` | `OmniTrainer`: build the runtime, drive the loop |
| `veomni/trainer/omni/omni_inferencer.py` | `OmniInferencer`: request loop, `reset` + `finalize` |
| `tasks/omni/train_omni.py` | training launch |
| `tasks/omni/infer_omni.py` | VeOmni inference launch: YAML -> `OmniModel` or `OmniModelRuntime` |
| `tasks/omni/infer_omni_native.py` | native HF launch: `OmniModel.from_pretrained` + `generate` |
| `configs/seed_omni/<model>/<task>/` | per task: `base.yaml`, `modules_train.yaml`, `graph_train.yaml`; shared: `infer/`, `data.yaml` |
