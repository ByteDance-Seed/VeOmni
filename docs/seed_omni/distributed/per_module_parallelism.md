# SeedOmni Per-Module Parallelism

A SeedOmni job composes modules that differ by orders of magnitude in size: a
few-million-parameter VAE or vision tower, a vocabulary-sized text encoder, a
multi-billion-parameter backbone. Each module therefore chooses its own data
parallel wrap and its own extra parallel groups, while the job as a whole shares
one world, one data stream and one `dp_size` (so one unified
`sp_size = cp_size * ulysses_size = world_size // dp_size` with
`pp_size = tp_size = 1`, where each module picks either Ulysses SP or Context
Parallelism). This page covers
what a module may choose, what it must share, and how the runtime keeps the
modules apart. SP and CP have their own page: [Sequence & Context Parallelism](sequence_parallel.md).

## 1. What a module can choose

A module's choices live in its block of the `modules` YAML, under
`accelerator:`. Anything a module does not set falls back to the global
`model.accelerator` (see
[How a module's arguments are resolved](../usage/training_and_inference.md#how-a-modules-arguments-are-resolved)).

| Choice | YAML (inside the module's `accelerator:`) | Typical module |
|---|---|---|
| FSDP2 (default) | `fsdp_config.fsdp_mode: fsdp2` | Backbones and every module large enough that sharding pays for its communication |
| DDP | `fsdp_config.fsdp_mode: ddp`, usually with `init_device: cuda` and `broadcast_model_weights_from_rank0: false` (module level, outside `accelerator:`) | Small encoders, where a full replica per rank is cheaper than FSDP2 all-gathers |
| Eager (inference only) | `fsdp_config.fsdp_mode: eager` | A single-process replica with no mesh; rejected for training |
| Embedding parallel | `extra_parallel_names: ["emb"]`, `extra_parallel_sizes: [N]`, `extra_parallel_placement_innermost: [false]` | A vocabulary-sharded text encoder; see [Sharded Embedding](../../key_features/sharded_embedding.md). A dimension with no scalar of its own is set through these three lists, which are paired by position — write all three |
| Expert parallel | `accelerator.ep_size: N` | A MoE backbone. For `ep`, **prefer `ep_size` over the lists**. `AcceleratorConfig.resolved_extra_parallel` leaves the raw fields untouched and folds `("ep", ep_size, ep_outside)` in on demand only when `"ep"` is absent from `extra_parallel_names`. When the global config sets `ep_size`, a module inherits it and opts out with `ep_size: 1`. If the global config instead places `"ep"` explicitly in `extra_parallel_names` / `extra_parallel_sizes` / `extra_parallel_placement_innermost`, that explicit list entry takes precedence over `ep_size`, so a module must also override or remove the matching `"ep"` entry across all three position-paired lists. Writing only `extra_parallel_sizes: [N]` desynchronises the three lists |
| Sequence / Context parallel | `ulysses_size: U`, `cp_size: C` (one axis `> 1` per module, with `U * C = W / dp_size` and `pp_size = tp_size = 1` across all modules) | Ulysses SP on encoders/ViT, CP on long-context backbones |
| Gradient checkpointing | `gradient_checkpointing.enable: false` | Off for cheap modules (text encoders, VAE, flow connector) |

A module that holds nothing a dimension shards — a vision tower under a
backbone's `ep`, say — has to switch that dimension off in its own block. A
module with no parallel plan cannot be built under an enabled mesh, so the build
raises.

For `ep`, set `ep_size: 1` when the global config sets `ep_size`; if the global
config also (or instead) placed `"ep"` explicitly in `extra_parallel_names`,
remove or override `"ep"` across `extra_parallel_names`, `extra_parallel_sizes`,
and `extra_parallel_placement_innermost` as well, keeping all three lists the
same length. For any other dimension, remove its entries from all three lists.
`AcceleratorConfig.resolved_extra_parallel` folds `ep_size` in on demand only
when `"ep"` is absent from `extra_parallel_names`, so:

- if the global config used `ep_size: N`, clearing the lists alone still leaves
  `ep_size` inherited and `"ep"` is folded back in on demand;
- if the global config listed `"ep"` explicitly in `extra_parallel_names` /
  `extra_parallel_sizes`, setting `ep_size: 1` alone still resolves the inherited
  list width.

The build's error message names the dimensions it saw enabled.


Children can inherit `expert_weight_fp8_all_gather: true` from the global accelerator.
It enables FP8 transport only for experts whose actual `veomni_moe.impl` is
`deepgemm`. A child without matching experts silently skips FP8 registration
and its compatibility checks, including when the child uses DDP, FP16 or CPU
offload. Selected experts still undergo all shape, device and FSDP checks.
The same selection rule applies to standalone models and the composed
`fsdp_scope: model` wrap; no separate scope flag is needed.
See [DeepGEMM FP8 transport](../../design/deepgemm_moe.md#optional-fp8-parameter-all-gather).

For dense torchao MXFP8 rows, `mxfp8_all_gather` follows the wrap owner.
Set it on the child when the child owns its FSDP2 wrap. When the top-level
accelerator wraps the composed model under `fsdp_scope: model`, its setting
applies to the whole wrap and conflicting child overrides raise an error. See [dense MXFP8 transport](../../usage/low_precision_training.md#optional-fsdp2-allgather).

During inference, both per-module (`fsdp_scope: module`) and composed
(`fsdp_scope: model`) FSDP2 wraps disable `mxfp8_all_gather` and use ordinary
AllGather. Per-module wraps also load BF16 weights directly. Selected MXFP8
operators still run.

Two per-module properties are not accelerator settings but change how the
module is wrapped and saved:

- **Frozen modules.** A module decides which of its parameters train (for
  example `model_config.freeze: true` on the Qwen3-VL vision tower in the
  visual-instruction-tuning recipe, or a LoRA config that matches nothing in
  that module). A module with no trainable parameters gets no optimizer, no
  lr scheduler and no checkpoint manager, and it loads its released HF weights
  on resume because no DCP checkpoint will restore it.
- **Offline-cache readers.** A module that reads precomputed outputs from an
  offline cache is built with `requires_grad_(False)`; see
  [Offline Encoding](../mixins/offline_encoding.md).

## 2. What the job shares

- **The world.** The trainer initializes the process group once; every module
  builds its mesh over the full world.
- **The data stream.** `OmniTrainer` builds one dataloader, under the job's
  `base` parallel state derived from `model.accelerator`. Every module consumes
  the same micro-batch, so the data-parallel layout of the loader is the job's,
  not any module's.
- **The `dp_size` (and unified `sp_size = cp_size * ulysses_size`).** With
  `pp_size = tp_size = 1`, every distributed module and the top-level
  `model.accelerator` must resolve to the same
  `dp_size = world_size // (cp_size * ulysses_size)`. Within that shared
  `sp_size`, each module may independently choose Ulysses SP (`ulysses_size = S, cp_size = 1`)
  or Context Parallelism (`cp_size = S, ulysses_size = 1`); combining
  `cp_size > 1` and `ulysses_size > 1` on a single module is not supported yet.
  `build_omni_model_runtime_args` validates that all distributed modules and
  `model.accelerator` share the same `dp_size`;
  see [Sequence & Context Parallelism](sequence_parallel.md#2-why-all-modules-share-one-dp_size).
- **The step.** One `loss.backward()` runs over the whole graph, followed by
  one optimizer step per module; gradient accumulation and the global batch are
  job-level settings.

## 3. How the runtime keeps modules apart

**One `ParallelState` per module.** `OmniModuleRuntime.setup()` calls
`init_parallel_state_from_config(mesh_accelerator, module_name)`, which builds
the module's device mesh and process groups and registers them under the module
name. States are cached by topology, so modules whose resolved accelerator
matches share one object, and the job's own state is registered as `base`.

**Scoped execution.** Each module's forward runs inside
`OmniModelRuntime.module_context(name)`, and the module's optimizer build,
gradient clipping and gradient-checkpoint recompute enter
`use_parallel_state(name)` themselves. SP, DP and extra parallel process groups
are resolved from the current `ParallelState` rather than from globals, so
attention all-to-alls, expert dispatch and vocabulary-parallel collectives all
reach the module's own groups without per-module bookkeeping.

**Gradient clipping.** `veomni_omni_module_clip_grad_norm` reduces each module's
norm over the groups its wrap requires:

- FSDP2: the local shard's p-th power sum, all-reduced over `fsdp_group`;
- FSDP2 with an extra parallel group: non-extra-parallel parameters over
  `fsdp_group`, extra-parallel parameters over that group's FSDP mesh and then
  the group itself;
- DDP without SP: the local sum, since DDP already all-reduced the gradients;
- DDP with SP: gradients are first averaged over `fsdp_group`, which includes
  the SP ranks (constraint 7a in `.agents/knowledge/constraints.md`).

`model.optimizer.grad_clip_scope` selects `per_module` (each module clipped to
`max_grad_norm` on its own, the default) or `global` (one coefficient for all
modules). See [Arguments](../../usage/arguments.md).

**Checkpoints.** Each trainable module saves its own DCP shards and its own HF
weights under `hf_ckpt/<module>/`; see
[Checkpointing](../../usage/checkpoint.md). A run loaded from an upstream HF
checkpoint instead exports one flat `hf_ckpt/` in that checkpoint's layout
([Upstream Checkpoint Layout](../usage/hf_layout.md)).

**One FSDP2 tree instead.** `--model.accelerator.fsdp_config.fsdp_scope model`
wraps the composed `OmniModel` once instead of each module. The mesh, init device
and wrap settings come from the top-level FSDP2/DDP accelerator, the wrap
targets are each child's `_no_split_modules` scoped as `{child}.{ClassName}`,
and leftover parameters unshard in `OmniModel.forward()`.

## 4. Recipes in the repository

| Recipe | Module | Training wrap | Notes |
|---|---|---|---|
| Janus 1.3B | `janus_siglip` | DDP | `init_device: cuda` |
| | `janus_vqvae` | FSDP2 | eager attention, no gradient checkpointing; the codec is frozen by the module |
| | `janus_text_encoder` | FSDP2 + `emb` 4 | no gradient checkpointing |
| | `janus_llama` | FSDP2 | |
| Qwen3 0.6B | `qwen3_text_encoder`, `qwen3_llm` | FSDP2 | text encoder without gradient checkpointing |
| Qwen3-30B-A3B | `qwen3_text_encoder` | FSDP2 | |
| | `qwen3_moe_llm` | FSDP2 + `ep` 4 | |
| Qwen3-VL 2B | `qwen3vl_vision`, `qwen3vl_text_encoder`, `qwen3vl_llm` | FSDP2 | text encoder without gradient checkpointing |
| BAGEL 7B MoT | all five modules | FSDP2 | VAE, text encoder and flow connector without gradient checkpointing |

The `modules_train.yaml` beside each recipe's `base.yaml` under
`configs/seed_omni/` is the source of truth.

## 5. Inference

Inference resolves each module's wrap the same way, with eager as the default
for modules that set nothing. A launch where every module is eager runs as one
process; a launch with any FSDP2, DDP or extra-parallel module needs `torchrun`
(`bash train.sh`). Under `torchrun`, eager replicas pin to each rank's local device. Recipes that
support both keep two files, `infer/modules_infer_eager.yaml` and
`infer/modules_infer_fsdp.yaml`.
The launch commands are in
[Training and Inference](../usage/training_and_inference.md#5-inference).
