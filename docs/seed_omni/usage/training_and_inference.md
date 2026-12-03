# SeedOmni Training and Inference

This page covers the workflow every SeedOmni model shares: config layout,
checkpoint conversion, training, resume, inference, and the graph debugging
tools; the concepts behind them are in
[Architecture](../design/architecture.md).

> **Note:** The in-tree runnable stand-in config and modules live under
> `configs/seed_omni/fake_model/` (`veomni/models/seed_omni/modules/fake_model/`).
> The `Janus` / `Qwen` / `Bagel` family paths in the examples below are the real
> family configs.

## 1. Config layout

Each model has one folder per task under `configs/seed_omni/<model>/<task>/`
(`train/`, `packed/`, `offline_cache/`, ...), holding that task's launcher and
the fragments only it uses. Anything two or more tasks share moves up to
`infer/` or, for `data.yaml`, to the model root.

| File | Role |
|------|------|
| `<task>/base.yaml` | Launcher: `model.*` (split-checkpoint root, module and graph paths, `model.accelerator`, `model.optimizer`), `data.*`, `train.*` and the `infer` block. Training and inference take the same file. |
| `<task>/modules_train.yaml` | Per-module training overrides (`model` / `train` / `accelerator` keys per module). |
| `<task>/graph_train.yaml` | The `training_graph`: a flat list of `{from, to}` edges whose endpoints are `module[.method]` strings. |
| `infer/modules_infer_*.yaml` | Per-module inference overrides (for example all-eager vs distributed). |
| `infer/graph_infer*.yaml` | One `generation_graph` (FSM) per scenario, mapped under `model.model_config.infer_graph`. |
| `data.yaml` | Data sources, see [Data Format](data_format.md). |

`model.model_config` points at the layout files:

```yaml
model:
  model_path: /path/to/split-checkpoint
  model_config:
    modules: configs/seed_omni/Janus/janus/train/modules_train.yaml
    train_graph: configs/seed_omni/Janus/janus/train/graph_train.yaml
    infer_graph:
      infer_gen: configs/seed_omni/Janus/janus/infer/graph_infer_gen.yaml
      infer_und: configs/seed_omni/Janus/janus/infer/graph_infer_und.yaml
    infer_type: infer_und
  accelerator: { ... }   # global default for every module
  optimizer: { ... }
```

`OmniConfig` loads **all** `infer_graph` entries into `generation_graphs`, and
`infer_type` selects the active one, so an exported checkpoint keeps serving
every scenario.

`infer_graph` is optional for training. A model with no sampler yet leaves it
(and `infer_type`) out: training and export run without a generation graph, and
inference, or `OmniModel.generate`, says that one is missing.

### How a module's arguments are resolved

`build_omni_module_runtime_args` (`veomni/arguments/omni_arguments_types.py`)
deep-merges each module's arguments from these layers, weakest first:

1. the launcher's global `model:` block (including `model.accelerator`);
2. the checkpoint's per-module entry (kernels, `model_config`, and an
   `accelerator` overlay if the entry carries one);
3. for inference only, an `fsdp_mode: eager` default;
4. the module's block in the `modules` YAML.

The `modules` YAML decides the module *set*: only modules it names are built.
Single keys can be overridden on the CLI with
`--model.model_config.modules.<module>.<key> <value>`, for example
`--model.model_config.modules.janus_llama.accelerator.fsdp_config.fsdp_mode eager`.

## 2. Convert the checkpoint

SeedOmni trains from a **split checkpoint**: a root `config.json` plus graph
sidecars, and one self-contained subfolder per module (`config.json`, weights,
processor and tokenizer files). The converter reads `model_type` from the
upstream HF `config.json` and dispatches to the family converter registered in
`modules/<family>/convert_model.py`:

```bash
python scripts/seed_omni/convert_model.py \
  --model_path /path/to/hf/Janus-1.3B \
  --output_dir /path/to/seed_omni/Janus-1.3B
```

The `output_dir` becomes `model.model_path` in `base.yaml`.

### 2.1 Load an upstream checkpoint directly

A family that registers an HF layout (`OMNI_HF_LAYOUT_REGISTRY` — for example
`qwen3` and `qwen3_vl`) skips the convert: `model.model_path` (or
`OmniModel.from_pretrained` / `OmniProcessor.from_pretrained`) can name the
upstream HF checkpoint. Detection is by the root `config.json`'s `model_type`:
`omni` is a split checkpoint, a type with a registered layout loads through it,
and any other type is an error.

- **Load.** Each process writes a weight-free view of the split checkpoint (module
  configs, tokenizer / processors, root config and graphs) to a temp directory
  and records it as `model.seed_omni_model_path`; `model.model_path` stays the
  upstream root. Configs and preprocessors read the view like any split root.
  Module weights are read from the upstream checkpoint at weight-load time:
  each HF key is renamed onto the module that owns it, and keys owned by other
  modules are skipped without being read. This works for training (FSDP2, DDP,
  rank-0 broadcast, `fsdp_scope: model`) and for eager and distributed
  inference.
- **Save.** The HF export (`save_hf_weights`) is one checkpoint in the upstream
  layout under `global_step_N/hf_ckpt/`: the same keys, dtypes, shard files and
  non-weight files as the source, so it loads wherever the source does
  (`transformers`, or `model.model_path` again). Tensors of frozen modules and
  of LoRA bases are copied from the source; LoRA adapters still export per
  module. DCP checkpoints and resume stay per module.
- **Requirements.** Direct HF loading applies when all active modules come from
  that single upstream checkpoint with their default `model_path` (the module
  name); both standard loading and `extra_parallel_stream_load` are supported. Direct HF
  export (`save_hf_weights`) is supported when module tensor converters preserve
  upstream parameter names and shapes (or declare `export_state`); if a model composes
  multiple source checkpoints or adds new parameters, convert to a split checkpoint first.

The offline convert of such a family goes through the same layout, so a split
checkpoint and the direct load hold identical module weights. To add a layout
for a family, see [Upstream Checkpoint Layout](hf_layout.md).

## 3. Train

`train.sh` is the thin `torchrun` launcher (it detects the GPU / NPU count and
handles single- or multi-node runs):

```bash
# In-tree stand-in config:
bash train.sh tasks/omni/train_omni.py configs/seed_omni/fake_model/train/base.yaml

# Janus family config:
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Janus/janus/train/base.yaml
```

Common overrides:

- `--train.global_batch_size` / `--train.micro_batch_size`: global vs per-step
  micro batch.
- `--train.loss_reduction`: how a gradient-accumulation window is averaged
  (`sample_mean`, default, averages micro-batches equally; `token_mean` scales
  each micro-batch's backward by the loss node's group-reduced `_loss_tokens`
  count and divides the accumulated gradients by the window's total tokens so
  long samples are not diluted by short ones; supported for single-loss graphs
  whose loss node emits `_loss_tokens` — see
  [Loss Token Count Contract](../mixins/loss_tokens.md)).
- `--data.max_seq_len`: packed sequence length.
- `--train.checkpoint.output_dir`: run root; DCP checkpoints land in
  `<output_dir>/checkpoints/`.
- `--train.checkpoint.save_steps` / `--train.checkpoint.hf_save_steps`: DCP / HF
  save cadence.
- `--train.wandb.enable false`: disable wandb for quick runs.
- `--model.accelerator.fsdp_config.fsdp_mode`: the global FSDP mode.

When `clip_grad_norm()` produces a non-finite norm (`NaN` or `Inf`),
`OmniTrainer` logs a rank-0 warning and skips `optimizer.step()` for that step
to protect model weights while still advancing the LR scheduler and zeroing
gradients.

### Parallelism

Each module may carry its own `accelerator` block in the `modules` YAML (FSDP2,
DDP, an `emb` or `ep` extra parallel group), for example a vocabulary-sharded
text encoder:

```yaml
# modules_train.yaml
janus_text_encoder:
  accelerator:
    extra_parallel_sizes: [4]
    extra_parallel_names: ["emb"]
    extra_parallel_placement_innermost: [false]
```

All distributed modules share one `dp_size` (and therefore one unified
`sp_size = cp_size * ulysses_size`), while each module may choose Ulysses SP or
Context Parallelism; see
[Per-Module Parallelism](../distributed/per_module_parallelism.md) and
[Sequence & Context Parallelism](../distributed/sequence_parallel.md). Keep
`TORCH_DISTRIBUTED_DEBUG` unset (or `OFF`) on FSDP2 runs so coalesced
all-gather remains available for tied heads.

## 4. Resume

Each save writes per-module DCP shards plus the per-rank job state (global step,
dataloader position, RNG state) under `<output_dir>/checkpoints/global_step_N/`.
Resume by pointing `load_path` at that directory:

```bash
bash train.sh tasks/omni/train_omni.py \
  configs/seed_omni/Janus/janus/train/base.yaml \
  --train.checkpoint.load_path outputs/janus_1.3b_omni_sft/checkpoints/global_step_500
```

The checkpoint layout is described in [Checkpointing](../../usage/checkpoint.md).

## 5. Inference

SeedOmni has two inference launches. Both walk the same generation FSM
(`OmniModel.generate`); they differ in how the composed model is built.

```mermaid
flowchart TB
    subgraph native["Native HF"]
      N1["OmniModel.from_pretrained(split ckpt)"] --> N2["OMNI_MODEL_REGISTRY<br/>modules/*/modeling.py"]
      N2 --> N3["OmniModel.generate"]
    end
    subgraph inferencer["VeOmni Inferencer"]
      I1["OmniInferencer + launcher YAML"] --> I2{any module not eager?}
      I2 -->|no: all eager| I3["OmniModel.from_pretrained<br/>same native classes"]
      I2 -->|yes: FSDP2 / DDP / EP| I4["OmniModelRuntime<br/>one ModuleRuntime per module"]
      I4 --> I5["OMNI_ACCELERATED_MODEL_REGISTRY<br/>modules/*/accelerated/accelerated.py"]
      I3 --> I6["OmniModel.generate"]
      I5 --> I6
    end
```

| | Native HF | VeOmni Inferencer |
|--|-----------|-------------------|
| CLI | `python tasks/omni/infer_omni_native.py` | `python tasks/omni/infer_omni.py <base.yaml>` (distributed: `bash train.sh ...`) |
| Handle | `OmniModel` | all eager: `OmniModel`; any FSDP2 / DDP / extra-parallel module: `OmniModelRuntime` |
| Module class | `modeling.py` via `OMNI_MODEL_REGISTRY` | eager modules: native `modeling.py`; distributed modules: `accelerated/accelerated.py` |
| Config | checkpoint `config.json` + `--infer_type` | `base.yaml` (graphs, per-module `accelerator` overlays, `--infer.*`) |
| When to use | single-process HF-style load, no VeOmni launcher | YAML graphs, processor pipeline, FSDP2 / DDP / vocab-parallel inference |

`generate()` always lives on the native `modeling.py`, so an all-eager Inferencer
run builds the same object a native user gets from `OmniModel.from_pretrained`;
the launcher only projects the YAML onto `OmniConfig` first. When the checkpoint
declares `generation_kwargs` defaults, `infer.generation_kwargs` overrides them
per key rather than replacing the bag.

Inference does not use sequence or context parallelism: keep `ulysses_size` and
`cp_size` at 1 on every module. The generation loop decodes one token at a time
on each rank, so there is no sequence to slice, and a module asked to generate
under `sp_size > 1` refuses rather than answering with wrong tokens. Passing a
training `base.yaml` to the Inferencer is fine — its parallel sizes are simply
not applied. See [Sequence & Context Parallelism §6](../distributed/sequence_parallel.md#6-limitations-and-future-work).

**Native HF:**

```python
from veomni.models.seed_omni import OmniModel, OmniProcessor

model = OmniModel.from_pretrained(checkpoint_root, device_map="auto").eval()
processor = OmniProcessor.from_pretrained(checkpoint_root)
inputs = processor(text="Describe this image.", images=["/path/to/image.jpg"])
model.reset()
generated = model.generate(inputs, generation_kwargs={"max_new_tokens": 128})
```

```bash
python tasks/omni/infer_omni_native.py \
    --model_path /path/to/split-ckpt \
    --infer_type infer_und \
    --prompt "Describe this image." \
    --image /path/to/image.jpg
```

**VeOmni Inferencer:** the training `base.yaml`, with an inference `modules` file:

```bash
# all eager (single process)
python tasks/omni/infer_omni.py \
    configs/seed_omni/Janus/janus/train/base.yaml \
    --model.model_config.modules configs/seed_omni/Janus/janus/infer/modules_infer_eager.yaml \
    --model.model_config.infer_type infer_und \
    --infer.prompt "Describe this image." \
    --infer.images /path/to/image.jpg \
    --infer.output_dir janus_out

# any FSDP2 / DDP / extra-parallel module
bash train.sh tasks/omni/infer_omni.py \
    configs/seed_omni/Janus/janus/train/base.yaml \
    --model.model_config.modules configs/seed_omni/Janus/janus/infer/modules_infer_fsdp.yaml \
    --model.model_config.infer_type infer_gen \
    --infer.prompt "A cat on a windowsill"
```

### Inferring from a trained checkpoint

Training writes the root `config.json` and graph sidecars once under
`<output_dir>/model_assets/` and each trainable module's HF weights under
`<output_dir>/checkpoints/global_step_N/hf_ckpt/<module>/` (fully frozen modules
have no checkpoint manager and remain in the original split checkpoint). Link
the root files, each trained module's step export, and any frozen module's
original subfolder into a flat root and pass it as `--model.model_path`:

```bash
ORIG=/path/to/seed_omni/Janus-1.3B
OUT=outputs/janus_1.3b_omni_sft
STEP="$OUT/checkpoints/global_step_20"
ASM="$OUT/infer_ckpt/global_step_20"
mkdir -p "$ASM"
for f in config.json training_graph.yaml generation_graph.yaml; do
  [ -f "$OUT/model_assets/$f" ] && ln -sfn "$(realpath "$OUT/model_assets/$f")" "$ASM/$f"
done
for m in janus_siglip janus_vqvae janus_text_encoder janus_llama; do
  if [ -d "$STEP/hf_ckpt/$m" ]; then
    ln -sfn "$(realpath "$STEP/hf_ckpt/$m")" "$ASM/$m"
  else
    ln -sfn "$(realpath "$ORIG/$m")" "$ASM/$m"
  fi
done
```

### Diffusion language models (dLLM)

The dLLM families generate by denoising rather than by decoding left to right, so
their FSM shape and their budgets differ from a causal LM's. Four families are
wired, in two groups:

| Family | Algorithm | FSM shape | Budget that matters |
|---|---|---|---|
| `llada`, `llada_moe` | Mask predictor: start with the whole answer masked, commit the most confident positions each pass | one state (`llada_text_encoder -> llada_llm / llada_moe_llm`) looping until `text_done` | `diffusion_steps` (passes inside the text encoder) |
| `llada_v` | Same, with `llada_v_vision` projecting images once, `llada_text_encoder` staying purely text-only, and `llada_v_llm` splicing the cached image embeddings into text embeddings on **every** pass and stripping them before returning to `llada_text_encoder` | two states: `prompt_encode` (`llada_v_vision`) then `diffuse` (`llada_text_encoder -> llada_v_llm` looping until `text_done`) | `diffusion_steps` (plus 1 pass for `prompt_encode`) |
| `diffusion_gemma` | Block diffusion: prefill the prompt into a KV cache, denoise a whole canvas, re-encode it back into the cache | two states: `prompt_encode` (`text_encoder -> vision -> llm`) then `diffuse` (`text_encoder -> llm` looping until `text_done`) | `num_steps` and `max_blocks` (`max_new_tokens >= num_steps * max_blocks + 2`) |

Two budgets are easy to confuse. `infer.generation_kwargs.max_new_tokens` bounds
**FSM steps**, not tokens, and an exhausted budget calls the module's `finalize`,
which emits a truncated answer instead of none. For the mask predictors it must be
at least `diffusion_steps` plus the pass that lays out the prompt; for
`diffusion_gemma` it must cover all denoising passes across blocks (`num_steps * max_blocks + 2`).

```bash
# Mask predictor (LLaDA-8B); llada_moe is the same with its own config path.
python tasks/omni/infer_omni.py configs/seed_omni/Llada/llada_8b/infer/base.yaml \
    --model.model_path /path/to/LLaDA-8B-Instruct-veomni \
    --infer.prompt "What is the capital of France? Answer in one sentence."

# Block diffusion; single process, because the sampler drives the KV cache itself.
python tasks/omni/infer_omni.py configs/seed_omni/DiffusionGemma/diffusion_gemma_26b/infer/base.yaml \
    --model.model_path /path/to/diffusiongemma-26B-A4B-it \
    --infer.prompt "What is the capital of France? Answer in one sentence."
```

**`diffusion_gemma` cannot run under expert parallelism.** Its sampler
(`block_autoregressive_generate`) reaches into `model.model.encoder` and owns the KV
cache across canvases, which bypasses both the FSDP2 root pre-forward hook and the
expert-parallel dispatch; under `ep_size > 1` the router's global expert index lands
on a tensor holding only the local shard. Run it single-process with an explicit
`device_map` — accelerate's `infer_auto_device_map` cannot size a model whose encoder
and decoder share every transformer weight, and the shared weights make
`to_empty(device=<accelerator>)` allocate them twice.

## 6. Debugging the graph

### Graph profiler

`train.graph_profile.*` records the execution path and, optionally, per-node
timing and memory. It is separate from `train.profile.*`, which owns PyTorch
profiler traces.

```yaml
train:
  graph_profile:
    enable_wall_time: true    # append wall_ms=...
    enable_cuda_events: true  # append cuda_ms=...
    enable_memory: true       # append peak_allocated_gb / peak_reserved_gb
    train_start_step: 1       # training only: record global steps 1-10
    train_end_step: 10
```

Inference always writes the graph path to `<output_dir>/<infer_type>/trace.txt`;
the `enable_*` switches only add fields to the node lines. Training writes rank-0
traces under `train.checkpoint.output_dir/graph_trace` only when a detail switch
is enabled.
