# VeOmni Architecture Overview

This document describes VeOmni's architecture for AI coding agents. Read this to understand where code lives and how components interact.

`veomni/utils/flops_meter.py` registers optional model-specific FLOPs metadata
callbacks for the shared `EnvironMeter`. The meter accumulates their results,
passes model-specific fields to the selected counter through `model_metadata`,
and handles DP reduction and per-step reset. DiT
models without a model-specific callback use the default latent-based callback;
HF models retain their existing metadata path without a callback. See
`docs/design/flops_metadata_callback.md` for the extension contract.

## Module Map

```
veomni/
├── arguments/          CLI argument parsing (VeOmniArguments dataclass)
├── checkpoint/         DCP-based distributed checkpoint save/load
├── data/               Data pipeline: datasets, collators, transforms, dynamic batching
│   ├── multimodal/     Vision, audio, video preprocessing and chat templates
│   ├── diffusion/      Diffusion model data loading
│   └── seed_omni/      SeedOmni preprocessing, transform, and collator
├── distributed/        All parallelism strategies
│   ├── parallel_state.py   init_parallel_state_from_config(), ParallelState, mesh setup
│   ├── torch_parallelize.py  build_parallelize_model(), parallelize_model_fsdp2()
│   ├── parallel_plan.py    ParallelPlan for ExtraParallel (EP, embedding shard)
│   ├── async_offload.py    Async activation offload (SwapTensor, OffloadManager, async_save_on_cpu)
│   ├── emb_parallel/   ShardedEmbedding: vocab rows over the emb group, all-to-all lookup, tied projection
│   ├── hccl_premul_sum.py  Idempotent HCCL PREMUL_SUM collective compatibility patch
│   ├── fsdp2/          FSDP2 (composable fully_shard), gradient clipping
│   ├── moe/            MoE expert parallelism: token routing, all-to-all, EPGroupGemm
│   ├── context_parallel/  DeepSeek-V4 sparse-attention CP: window sharding and collectives
│   └── sequence_parallel/  Ulysses SP: all-to-all head/seq exchange, async variants
├── models/      Model loading, standalone HF-derived modeling, and kernel-aware modules
│   ├── auto.py         High-level API: build_foundation_model, build_tokenizer, build_processor
│   ├── registry.py     Import-time model/config/processor registries
│   ├── model_runtime.py  VeOmniModelRuntime: the model-bound half of a job
│   │                   (build, freeze/LoRA, parallelize, optimizer,
│   │                   lr-scheduler, grad clip, its own ParallelState)
│   ├── checkpoint/     Weight I/O, tensor conversion, and ModelCheckpointManager
│   ├── transformers/   Model classes/configs with instance-local VeomniOp handles
│   ├── diffusers/      Diffusion model families
│   ├── seed_omni/      SeedOmni V2 composed model: config/modeling/processing,
│   │                   train/generation graphs, and per-module bases
│   ├── utils/          Modeling-side attention helpers and non-VeomniOp MoE fallbacks
│   └── loss_utils/     Model-facing CE, load-balancing, and chunked-loss policy
├── optim/              Optimizer and LR scheduler construction
│   ├── optimizer.py    build_optimizer() factory + MultiOptimizer wrapper.
│   │                   For optimizer.type=="muon" splits params Muon vs AdamW
│   │                   and (under FSDP+EP) further by ExtraParallel mesh, so
│   │                   the resulting MultiOptimizer holds up to four
│   │                   sub-optimizers: muon_<para>, muon_non_extra_parallel,
│   │                   <para>, non_extra_parallel.
│   ├── muon.py         DistributedMuon: DTensor-aware Muon for 2D dense and
│   │                   3D MoE expert weights, plus the batched_newton_schulz
│   │                   primitive (Keller-Jordan quintic NS over the trailing
│   │                   two dims; 2D path is byte-equivalent to
│   │                   torch.optim._muon._zeropower_via_newtonschulz, 3D path
│   │                   uses baddbmm so each slice keeps the same fused
│   │                   arithmetic). Per-param classifier picks one of
│   │                   {local, fsdp_gather_2d, moe_local_3d, moe_gather_3d};
│   │                   Shard(0) experts run locally with zero comm (opt-in
│   │                   via OptimizerConfig.muon_expert_zero_comm), Shard(d>0)
│   │                   experts go through one all-to-all-gather over the
│   │                   ep_fsdp mesh. With state_offload='cpu' it streams
│   │                   momentum through HostStateMixin.
│   ├── host_state.py   HostStateMixin: host buffers, copy streams, batch
│   │                   budget and deferred free shared by the offloaded
│   │                   optimizers.
│   ├── swap_adamw.py   SwapAdamW: AdamW whose moment states live on host
│   │                   memory (pinned by default; pageable when disabled or a
│   │                   pinned allocation fails) and stream to the device in
│   │                   budget-sized batches; per param group under FSDP+EP
│   │                   (MultiOptimizer leaves). DCP reads/writes the host
│   │                   buffers directly.
│   └── lr_scheduler.py LR scheduler construction
├── ops/                Tensor-native op registry and implementations
│   ├── registry.py     OP_REGISTRY, OpEntry, register_op, resolve_op, VeomniOp
│   ├── platform/       GPU/NPU/MLU availability requirements
│   ├── install.py      Idempotent process-wide attention integration
│   ├── batch_invariant/  Scoped deterministic ATen patch
│   ├── layout/         Tensor layout helpers outside the op registry
│   ├── qat/            Fake-quantization primitives called by the qat rows
│   │                   (DeepSeek-V4 FP8/FP4 TileLang)
│   └── kernels/        Registered per-op/variant eager and optimized rows
│                       (a model-specific variant sits in a model-named
│                        subpackage, e.g. kv_round/deepseek_v4)
├── lora/               LoRA / PEFT injection: linear + MoE-expert adapters,
│                       DCP + HF-adapter save/load, target mapping
├── schedulers/         LR scheduler implementations (flow matching)
├── trainer/            Training loop implementations
│   ├── base.py         BaseTrainer (ABC): VeOmniModelRuntime + the job-bound
│   │                   half (distributed init, data pipeline, loop, callbacks)
│   ├── text_trainer.py TextTrainer: LLM SFT training
│   ├── vlm_trainer.py  VLMTrainer: vision-language model training
│   ├── dit_trainer.py  DitTrainer: diffusion transformer training
│   ├── text_dpo_trainer.py  DPO training for text models
│   ├── base_rl_trainer.py   Base RL trainer for RLHF
│   ├── omni/           SeedOmni orchestrators (not BaseTrainer subclasses):
│   │                   OmniTrainer drives OmniModelRuntime's per-module
│   │                   ModuleRuntimes; OmniInferencer runs the infer graph
│   │                   (eager, or FSDP/DDP via the runtime). Launched by
│   │                   tasks/omni/{train,infer}_omni.py
│   └── callbacks/      Training callbacks (checkpoint, evaluate, trace, etc.;
│                       omni_callbacks/ holds the step metrics and graph
│                       profile callbacks)
└── utils/              Shared utilities (logging, device, constants, helpers)
```

### FlexAttention package

Flex is a package under `veomni/ops/kernels/attention/standard/flex/`: `__init__.py` owns dispatch/Ulysses, `_inputs.py` owns input handling, `_fa4.py` owns compiled execution, and `_fa4_sm90_compat.py` owns the pinned bounds shim. The mask builder remains in `attention/mask/flex.py`.

## Optional HyperParallel Integration

FSDP/HSDP and Muon are selected independently:

```yaml
model:
  accelerator:
    fsdp_config:
      fsdp_mode: hyper_fsdp2
  optimizer:
    type: hyper_muon
```

Text and VLM trainers load the adapter before model construction; native jobs
do not require HyperParallel. Normal trainer teardown removes the patch.
The supported training entry points are the Text and VLM trainers.

## Optional FSDPTurbo Integration

FSDPTurbo replaces `fully_shard` with `fine_grained_fully_shard` while preserving
native `FSDPModule` and `DTensor` semantics:

```yaml
model:
  accelerator:
    fsdp_config:
      fsdp_mode: turbo_fsdp2
```

Text and VLM trainers activate `fsdp_turbo.integration.veomni` before model
construction and remove the patch during `destroy_distributed()`.

## Trainer Hierarchy

A training job splits in two. `VeOmniModelRuntime` (`veomni/models/model_runtime.py`) owns everything bound to *one* model; `BaseTrainer` *holds* one as `trainer.model` and adds everything bound to the *job*, of which there is exactly one. A single-model job is one runtime inside one trainer; a composed omni model is many runtimes under one orchestrator, which is why the trainer composes the runtime rather than inheriting it — `OmniTrainer` holds several and could not inherit them all.

`trainer.model` is therefore the runtime, not the raw module. It forwards unshadowed `nn.Module` APIs (`.parameters()`, `.config`) via `__getattr__` and forwards `trainer.model(**batch)` via `__call__`, so most call sites read unchanged; the real `nn.Module` is at `trainer.model.model`. Code that needs a genuine module — anything doing `isinstance`, or handing it to `fully_shard` / DCP — must go through the runtime's own methods instead of unwrapping at the call site.

What a trainer holds:

```
BaseTrainer (ABC)                     job: data, train_step, loop, callbacks
└── .model: VeOmniModelRuntime        one model: build, freeze/LoRA, parallelize,
    ├── .model: nn.Module             optimizer, lr-scheduler, clip, ParallelState
    └── .checkpoint:                  DCP / HF / LoRA save-load + directory layout
        ModelCheckpointManager
```

What holds a `BaseTrainer`:

```
TextTrainer / VLMTrainer / DiTTrainer / TextDPOTrainer  compose `self.base`
BaseRLTrainer (ABC)  subclasses BaseTrainer
├── (text RL)           -> tasks/train_text_rl.py
└── (VLM RL)            -> tasks/train_vlm_rl.py
```

`VeOmniModelRuntime` contributes the model-bound half. `setup()` only registers this model's mesh. `__init__` then wraps the mesh-dependent build in `use_parallel_state(self.model_name)`:
- `_build_model()` -> meta-init through the registry-aware loader
- `_freeze_model_module()` / `_setup_lora()` -> trainable surface
- `_build_parallelized_model()` -> FSDP2/DDP wrap + weight load
- `_build_optimizer()` -> optimization

then, outside that scope (these do not need ambient groups):
- `_build_model_assets()` -> the preprocessor this model reads inputs through, the `model_assets` sidecars an export writes beside its weights, and `chat_template` when the job named one
- `build_checkpoint()` -> a `ModelCheckpointManager` that reads `runtime.parallel_state` (by-name lookup) on every access, not the ambient mesh — construction sits outside the with-block, so ambient is still `"base"`

and past construction:
- `_build_lr_scheduler(total_steps)` -> left to the trainer, since `total_steps` is only known once the dataset is built
- `clip_grad_norm()` -> gradient clipping under this model's mesh
- `load()` / `save_dcp()` / `save_hf_or_lora()` -> what this model persists, delegated to the `ModelCheckpointManager` at `checkpoint` (`veomni/models/checkpoint/manager.py`), which owns how: DCP load/save, HF and LoRA export, and the directory layout for all three

Which preprocessor a model gets follows from what the checkpoint holds, not from a declaration: `_build_model_assets` always calls `build_processor`, since `AutoProcessor` falls back to `AutoTokenizer` when a repository has no processor to offer. If a real `ProcessorMixin` comes back, `processor` is set and `tokenizer` is taken from inside it (never loaded twice, so the object the data pipeline reads through is the object exported); otherwise only `tokenizer` is set. `processor is not None` is therefore the job's signal that a model sees more than text. `DiTModelRuntime` overrides this to load neither. A path with no preprocessor to load warns rather than raises — a toy config exercising the loop on synthetic batches has none and never asks for one.

The same method assembles `model_assets`, the sidecars an export writes beside the weights: the config always, plus whatever preprocessor loaded. Caching the list is safe because nothing replaces or rewrites those objects afterwards. This mirrors SeedOmni V2's `OmniModuleRuntime._build_model_assets`. It also builds `chat_template` when this model named one (`model.chat_template`), because the template is the third thing a model needs before it can read text: the tokenizer says how a string becomes ids, the processor how pixels do, and the template how a *conversation* becomes a training sample — including the assistant-only label mask no jinja can express. A trainer therefore never assembles one; it reads `model.chat_template` the way it reads `model.tokenizer`, and always forwards it to `build_data_transform` (transforms take `**kwargs`, so one that has no use for it ignores it). The field defaults to `None`: a config asks for a template by naming one and otherwise gets none (plaintext with no conversation to lay out, or a Qwen-Omni job that formats through its processor). A model that loaded no preprocessor (a DiT over latents) warns and leaves it unset rather than failing a build with no use for one.

The template is not in `model_assets` and is not written onto the tokenizer: it is a data-layout choice, so an export keeps the checkpoint's jinja.

`model.processor_config` is forwarded as kwargs to `build_processor` the way `model_config` overrides the architecture. Pixel budgets belong in `data.mm_configs`, which resizes before the processor sees the image.

So `self.model = self._build_model_runtime()` *is* the model build — a trainer never resequences those steps from outside, and needs no `use_parallel_state` scope around anything that follows. A model whose build differs subclasses the runtime and overrides the step that differs: `VLMModelRuntime` (encoder-aware build, tower freezing, separate ViT lr), `DiTModelRuntime` (frozen condition model; nothing to parallelize on an embedding-only run), and `DPOReferenceModelRuntime` (frozen eval replica under `"reference"`; init only builds the module, never optimizer / checkpoint). `TextDPOTrainer` owns both handles as `policy_model` (ParallelState `"policy"`) and `reference_model`. Callbacks bind to the DPO trainer; `.model` is the policy. The frozen reference always copies `model`; a custom reference-model config is not supported. Each is returned from `_build_policy_model_runtime()` / `_build_reference_model_runtime()`.

It is usable on its own, with no trainer at all (see `tests/models/test_model_runtime.py`). Construction takes this model's *own* arguments (`ModelArguments`), the `ParallelState` name to register under, and the job-wide `TrainingArguments` it still needs for checkpoint paths and the resume decision. Nothing has to find itself inside a larger config: a job composing several models hands each one its own slice, so a single-model trainer and a multi-module omni model share one build sequence.

Checkpointing is split three ways; `OmniTrainer` uses the same `CheckpointCallback`, with `OmniModelRuntime` fanning each call out to its module runtimes:

- **When** — `CheckpointCallback` (`veomni/trainer/callbacks/checkpoint_callback.py`). It owns the every-N-steps/epochs cadence for DCP, HF/LoRA, and the one-shot tokenizer/config sidecars, and calls nothing but the trainer / model handles.
- **What** — `BaseTrainer.load()` / `save_dcp()` / `save_hf_or_lora()` / `save_model_assets()`, one line each, fanning out to `self.model.<same name>()`. A trainer holding a second model (a DPO reference, a distillation teacher) extends the fan-out here without the callbacks learning about it.
- **How** — `VeOmniModelRuntime` forwards to its `ModelCheckpointManager`, which owns the *ordering* (drain async saves, `empty_cache` around the DCP write, barrier, then export) — the part previously duplicated between the V1 callbacks and V2's per-module manager. The base's paths stop at the step directory; a multi-module model's subclass (`OmniModuleCheckpointManager`) overrides the path methods and `_checkpointer_kwargs()` to nest every artifact one level deeper under its module name via `veomni/checkpoint/layout.py`.

Only this model's lr_scheduler travels with the DCP write (the checkpointer pickles the runtime's `extra_state` into a per-rank `model/<module>/extra_state/extra_state_rank_{R}.pt`). Weights and optimizer are two DCP directories (`model/ckpt/`, `model/optimizer/`). Job-level state — the dataloader cursor, the rng, the meters — belongs to `GlobalStateCallback` (`veomni/trainer/callbacks/global_state_callback.py`) as `loader/rank_{N}.pt` and `extra_state/rank_{N}.pt`, because with several models in one job there is one such record but N model checkpoints. That callback also writes the step's `checkpoint_manifest.json`. Only this layout is read: a checkpoint from an older VeOmni does not resume. On-disk layout: `docs/usage/checkpoint.md`.

Those cursor files are written **per rank**, where V2 writes a single rank-0 `trainer_state.pt`. The cursor is rank-local by construction (all in `veomni/data/dataset.py`): `_shard_iterable` wraps iterable datasets in a `ShardedIterableDataset` on `dp_rank`, `WeightedMultiSourceDataset.__iter__` filters on `_global_sample_idx % dp_size == dp_rank`, and `build_energon_dataset` passes `dp_rank` to its `WorkerConfig`. Restoring one rank's cursor everywhere makes every rank resume on rank 0's shard — replaying that slice and skipping the rest. Only the map-style path is rank-agnostic, which is why the single-file version looks correct until an iterable dataset resumes.

`BaseTrainer` adds the job-bound half:
- `_build_dataloader()` -> data pipeline setup
- `train_step()` -> single training step (forward + backward + update)
- `training_loop()` -> main loop with callbacks

Subclasses override specific methods (e.g., `compute_loss()`, custom data transforms) rather than the entire training loop. Note that `TextTrainer`, `VLMTrainer`, `DiTTrainer` and `TextDPOTrainer` *compose* a `BaseTrainer` in `self.base` rather than subclassing it, and drive the build steps one at a time (constraint 24).

**Checkpointing**: `CheckpointCallback` owns cadence for DCP, HF/LoRA, and the one-shot tokenizer/config sidecars; `GlobalStateCallback` owns the job cursor; `BaseTrainer.load` / `save_dcp` / `save_hf_or_lora` / `save_model_assets` fan out to the model handle; `ModelCheckpointManager` (`veomni/models/checkpoint/manager.py`) owns DCP / HF / LoRA I/O, drain-async, `empty_cache`, barrier, and directory layout. The scheduler rides in each rank's `model/<module>/extra_state/extra_state_rank_{R}.pt`; the job cursor is `loader/rank_{N}.pt` plus `extra_state/rank_{N}.pt`. On-disk layout: `docs/usage/checkpoint.md`.

**Parallel-state scoping**: `BaseTrainer._setup(args)` registers `"base"` via `init_parallel_state_from_config` before seed/determinism — it is a staticmethod because everything it does is job-level and runs before any model exists. A model then derives its own mesh in `VeOmniModelRuntime.setup()`; `VeOmniModelRuntime.__init__` scopes the mesh-dependent build to that mesh, so the trainer's remaining build steps need no scope of their own. Run time is **per-op**: `forward_backward_step` wraps `use_parallel_state(self.model.parallel_state)` around forward, postforward, and backward so none of them hard-code `"base"` (DPO wraps policy vs reference itself). `clip_grad_norm()` still wraps itself. The `parallel_state` property is a by-name registry lookup, never a stored state object, so the registry stays the single source of truth. See `.agents/knowledge/constraints.md` §7 and `docs/design/local_parallel_state.md`.

## Data Flow

```
YAML Config -> VeOmniArguments -> Trainer
                                    │
                    ┌───────────────┼───────────────┐
                    v               v               v
         _build_model_runtime()  _build_dataloader()  _build_lr_scheduler()
                    │               │               │
                    v               v               v
              VeOmniModelRuntime  Dataset +     Runtime.lr_scheduler
              (build/freeze/      Collator      (needs train_steps)
               parallelize/opt)
                    │               │               │
                    v               v               v
              FSDP2 wrap      Dynamic Batch     Runtime.clip_grad_norm()
                              + Data Transform
                    │               │               │
                    └───────────────┼───────────────┘
                                    v
                            training_loop()
                            (with callbacks)
```

## Model Loading Flow

1. `models.build_foundation_model()` binds the supplied `ops_implementation` onto the model `PretrainedConfig` (`config.ops_config`).
2. Read `config.json` -> select a registered config or a cached HF schema adapter -> initialize a real `VeOmniPretrainedConfig` tree. Native HF config classes are never monkey-patched.
3. Determine the model class via `MODELING_REGISTRY` (keyed by `model_type`); an unregistered model fails explicitly unless `MODELING_BACKEND=hf` selects the upstream class.
4. Instantiate model on meta device (`init_empty_weights()`)
5. Generated and handwritten execution models use `VeOmniPreTrainedModel` to adapt raw HF config inputs and validate final ops before HF initialization. Construct instance-local `VeomniOp` handles from `self.config.ops_config`. The composed `OmniModel` uses HF container initialization: root ops are inheritance defaults and effective module selections are validated by the module loaders and constructors.
6. Load weights (`load_model_weights()` or `rank0_load_and_broadcast_weights()`)
7. Apply parallelization (`build_parallelize_model()`)

`ops_implementation` is the only stored attention selection. Public and private
HF attention accessors delegate to it; private HF initialization writes affect
only that config, while explicit scalar/public writes propagate recursively.
`OmniConfig` and `OmniModuleConfig` share `VeOmniPretrainedConfig`.
Its `__init_subclass__` adapts declared `sub_configs` recursively without changing
native HF schemas. Handwritten HF extensions inherit the VeOmni base and native
schema directly; the cooperative constructor forwards fields along that MRO.
For HF modeling, the loader copies adapter configs back to native HF types before
AutoModel dispatch. See `docs/design/module_config.md` for lifecycle contracts.

Config loading merges dictionaries before constructing and validating the final
`OpsImplementationConfig`. The resolved instance is cached per config and refreshed
after dictionary changes; runtime caches are excluded from exports. Child default
resets use `null` markers in saved ops diffs to block parent inheritance on reload.

Modeling passes `config.ops_config.<field>` directly to `VeomniOp`. The attention
`eager` row forwards to `veomni_eager`
(`veomni/ops/kernels/attention/standard/eager.py`). On NPU, unweighted RMSNorm supports only `eager`; explicit
`torch_npu`/`npu` is rejected rather than remapped across variants.

MiniMax M3 sparse layers call two packed operators in sequence.
`minimax_sparse_indexer` selects key blocks per KV group and
`minimax_sparse_attention` consumes those indices. Both padded attention
backends build the token mask per KV group before applying PyTorch eager or
Ascend fused attention.

The public configuration field remains `model.ops_implementation`. Trainer and
inference entry points pass it to the model builder as
`ops_implementation`; changing the config field would break existing CLI
and YAML inputs.

## DiT Fixed Microbatches

`DiTTrainer` honors `train.micro_batch_size` and keeps `dyn_bsz=false`.
`DiTDataCollator` produces dict-of-lists microbatches; the existing
`get_condition` / `process_condition` / model-forward path is unchanged.
Models return sample-mean scalar losses, and the trainer divides by the number
of accumulation microbatches. Packing and SP/CP handling remain model-owned.
Offline embedding allows multiple samples but keeps one microbatch per step.
See `docs/usage/dit_microbatching.md`.

MiniMax H3 prepares samples independently in `process_condition` and concatenates
multi-sample inputs inside its model forward. Its layouts contain no 64-row tail;
DiT/refiner attention boundaries and timestep indices remain sample-local.
Single-sample Ulysses padding stays inside the DiT forward. Packed batches return
ordinary sample-mean scalar losses and per-sample prediction lists, without a
Trainer packing API; samples may differ in target geometry. See
`docs/examples/minimax_h3.md` for the model-specific support limits.

MiniMax H3-Image uses the same model-owned fixed-microbatch contract for T2I
and editing. Its image layout packs independent DiT/refiner attention segments,
offsets timestep indices, and retains each sample's selected PDD head. The loss
is the mean of weighted target-only sample losses; reference rows are excluded.
Online encoders remain sample-local, while offline caches may mix target
geometries. Image Ulysses SP and dynamic token-budget scheduling remain unsupported.
See `docs/examples/minimax_h3_image.md`.

## Parallelization Flow

VeOmni uses FSDP2 exclusively.

1. `init_parallel_state_from_config()` -> global `DeviceMesh` with named dims (`dp_shard`, `ulysses`, `cp`, etc.) + per-ExtraParallel submeshes (`[ep × ep_fsdp]`)
2. Model-specific `parallel_plan.py` -> define EP/embedding weight sharding via `ParallelPlan`
3. `build_parallelize_model()` -> `parallelize_model_fsdp2()`:
   - `ParallelPlan.apply()` wraps EP/embedding params as DTensors on para mesh
   - `fully_shard()` on EP modules with `ep_fsdp` submesh (Shard(1) for hidden dim)
   - `fully_shard()` on each transformer block with `fsdp_mesh`
   - `fully_shard()` on root model
4. SP is orthogonal to FSDP2 — models call Ulysses all-to-all (`gather_seq_scatter_heads` / `gather_heads_scatter_seq`) around attention; the FSDP shard mesh fuses with SP mesh (`dp_shard_sp`)
5. EP token routing is in model MoE code + `moe_layer.py` using `ep_group` from `ParallelState`
   - `moe_experts/standard/deepgemm` uses the same dispatch with
     Hopper/Blackwell FP8 grouped forward/dgrad/wgrad in `ops/kernels/moe_experts/`.
     FSDP2 and EP communication retain their configured precision. Quantized
     weights are invocation-local; see `docs/design/deepgemm_moe.md`.
6. Qwen4-Exp PLE is a model-specific exception: its embedding tables remain
   persistent DTensors on the full `(ple_fsdp, ple)` mesh with placements
   `[Shard(1), Shard(0)]`. FSDP2 ignores those parameters, and PLE routes sparse
   lookup requests/results over the flattened 2D mesh. This does not enable
   general tensor parallelism; `tp_size` remains 1.
7. Qwen4-Exp can enable PLE and EP together. Its PLE tables and MoE expert
   tensors are disjoint `ParallelPlan` entries and use independent
   `(ple_fsdp, ple)` and `(ep_fsdp, ep)` mesh views; shared parameter ownership
   across enabled ExtraParallel dimensions is invalid.

## Config Structure

```
configs/
├── text/                   Text model training configs
│   └── <model>.yaml        (model_path, data, optimizer, parallelism, checkpoint)
├── multimodal/             Multimodal training configs
│   └── <model>/
│       └── <model>.yaml
├── dit/                    Diffusion model configs
│   └── <model>.yaml
├── seed_omni/              SeedOmni graph configs
│   └── <model>/            (graph_{train,infer}.yaml + train/, infer/ graph and modules configs)
└── model_configs/          Base model architecture configs
    └── <family>/
        └── <Model>.json    (HuggingFace-compatible config.json)
```

## Testing

```
tests/
├── ci/              CPU tests for CI planning, scheduling and launch validation
├── models/  Kernel-aware model loading, integration, and helper tests
├── ops/            Op registry contracts and per-family kernel tests
├── arguments/      Argument parsing and ops_implementation alias tests
├── seed_omni/      SeedOmni graph, runtime, trainer and e2e tests
├── data/           Data pipeline, collator, transform tests
├── parallel/       Distributed parallelism tests (ulysses, data balance)
├── distributed/    dummy forward, torch.compile, FSDP equivalence, grad ckpt
├── trainer/        Callback / trainer-unit tests (channel loss, step sync, DPO)
├── lora/           LoRA + MoE-LoRA unit, kernel-parity and trainer tests
├── optim/          Muon / optimizer param-group tests
├── checkpoints/    Checkpoint save/load tests
├── utils/          Utility function tests
├── e2e/            End-to-end training tests (require GPU)
├── special_sanity/ Standalone sanity scripts (e.g. device API usage check)
├── testdata/       Fixture assets used by tests
├── toy_config/     Minimal model configs for fast testing
├── train_scripts/  Python training entry scripts launched by tests/e2e/utils.py
└── tools/          Test utilities (launch_utils, common_utils)
```

### Test Commands by Change Area

| Change in | Test command |
|-----------|-------------|
| `veomni/models/` | `pytest tests/models/` |
| `veomni/ops/` | `pytest tests/ops/` |
| `veomni/data/` | `pytest tests/data/` |
| `veomni/distributed/` | `pytest tests/parallel/ tests/distributed/` |
| `veomni/checkpoint/` | `pytest tests/checkpoints/` |
| `veomni/utils/` | `pytest tests/utils/` |
| `veomni/trainer/` | `pytest tests/trainer/`, then `pytest tests/e2e/` for loop changes |
| `veomni/lora/` | `pytest tests/lora/` |
| `veomni/optim/` | `pytest tests/optim/` |
| Full regression | `pytest tests/` |

Distributed tests (`tests/parallel/`, `tests/distributed/`, `tests/e2e/`) may require multiple GPUs and use `torchrun` or `tests/tools/launch_utils.py`.

**A passing local run does not mean CI runs it.**
`scripts/ci/accelerator/suites/gpu.json` and `suites/npu.json` enumerate unit/e2e selections.
Both manifests collect `tests/ci`, `tests/data`, `tests/checkpoints`, `tests/models`, and
`tests/ops` as whole directories; GPU also collects
`tests/parallel/context_parallel`. Files outside directory selections need an
entry in the appropriate suite manifest. Both accelerator backends use
`scripts/ci/accelerator/runner.py`; launch plans reuse each case's actual
`nproc/world_size` configuration. Do not add manual device quotas or per-file
pytest workflow lines. See `.agents/knowledge/testing.md` before adding a test.

## Key Entry Points

| Task | Script | Trainer |
|------|--------|---------|
| Text SFT | `tasks/train_text.py` | `TextTrainer` |
| Text DPO | `tasks/train_text_dpo.py` | `TextDPOTrainer` |
| Text RL | `tasks/train_text_rl.py` | `BaseRLTrainer` |
| VLM SFT | `tasks/train_vlm.py` | `VLMTrainer` |
| VLM RL | `tasks/train_vlm_rl.py` | `BaseRLTrainer` |
| DiT | `tasks/train_dit.py` | `DitTrainer` |
| Inference (text) | `tasks/infer/infer_text.py` | N/A |
| Inference (VLM) | `tasks/infer/infer_qwen2_vl.py` | N/A |

### DeepGEMM FP8 expert parameter transport

`FSDPConfig.expert_weight_fp8_all_gather` flows through `VeOmniModelRuntime` and
`build_parallelize_model` into `parallelize_model_fsdp2`. After materialization,
`distributed/fsdp2/fp8_all_gather.py` attaches native FSDP pre/post all-gather
hooks to expert parameters selected by their actual DeepGEMM op handle.
Before wrapping, the builders resolve the flag against those same handles:
no matches means no FP8 hooks or FP8-specific compatibility checks, for all
model scopes. Selected experts still require BF16 FSDP2 without CPU offload
or compilation. Config parsing always validates the flag's boolean type.
The pre-hook quantizes local shards and separately gathers compact scales;
native FSDP gathers payloads. `FP8ExpertWeight` carries the results to
`GroupedLinear`, preserving BF16-facing autograd and high-precision master
shards. Native FSDP manages both payload and scale storage on reshard.
Synchronous activation offload skips the opaque weight container and leaves
that lifecycle to FSDP, while ordinary saved activations still offload.

`FSDPConfig.expert_fsdp_shard_dim` follows the same runtime path and optionally
overrides EP expert FSDP placement for either BF16 or FP8. Whole-expert
`Shard(0)` avoids hidden-dimension gather/scatter reordering; the selected
dimension is recorded in `SpecInfo` for DCP resharding. The shared EP combine
uses the registered `moe_unpermute` op with fused weighting/scatter on NVIDIA
GPUs and eager PyTorch on other devices, retaining FP32 accumulation.

Checkpoint planners live in `veomni/checkpoint/planner.py`; generic logical-row clipping and padded restore live in `row_crop.py`. Model-owned converters opt in with `checkpoint_row_counts()`, without checkpoint-layer imports of model packages. See `docs/design/qwen4_exp_ple_2d_parallelism.md` (Checkpoint row contract section).
