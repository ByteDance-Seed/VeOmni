# Checkpoint Layout, Async Save & HF Conversion

`train.checkpoint.output_dir` is the run root. Every per-step artifact lives under `output_dir/checkpoints/global_step_{N}/`, while model sidecars are written once to `output_dir/model_assets/`.

## On-Disk Layout

```
checkpoints/global_step_{N}/
├── checkpoint_manifest.json          # completion marker, written last by rank 0
├── model/[<module>/]
│   ├── ckpt/                         # weights (DCP)
│   ├── optimizer/                    # optimizer state (DCP)
│   └── extra_state/
│       └── extra_state_rank_{R}.pt   # per-rank lr_scheduler + runtime state
├── loader/rank_{R}.pt                # per-rank dataloader / sampler cursor
├── extra_state/rank_{R}.pt           # per-rank global_step, RNG, meters
├── hf_ckpt/[<module>/]               # full-model HF export (inference only)
└── lora_ckpt/[<module>/]             # LoRA adapter export (inference only)
```

- **Per-rank `loader/` & `extra_state/`**: iterable datasets shard by `dp_rank`, so every rank persists its own cursor, RNG, and scheduler state.
- **Split `ckpt/` vs `optimizer/`**: weights and optimizer state live in separate DCP directories so weights can be exported or archived independently.
- **Completion markers**: a step is complete only when `checkpoint_manifest.json` and `.metadata` inside every DCP directory are present. Automatic discovery (`train.checkpoint.load_path: auto`) calls `checkpoint_is_complete` to skip incomplete steps, whereas an explicit `load_path` does not run this check (if trainer state is missing, the run resumes weights only and logs a warning).
- **Multi-module jobs (SeedOmni)**: `model/`, `hf_ckpt/`, `lora_ckpt/`, and `model_assets/` nest one level deeper under `<module>/`; `loader/`, `extra_state/`, and `checkpoint_manifest.json` remain job-wide.

## Async Save & Resume

- Enable asynchronous DCP writes via `train.checkpoint.save_async: true` (in-flight saves are drained automatically before the next save or exit).
- Full DCP resume (`train.checkpoint.load_path` without LoRA) skips redundant HF base weight loading (`should_skip_hf_weight_load=True`). LoRA resume still loads frozen base weights from `model.model_path`.
- All ranks participate in DCP save/load collectives.

### Older checkpoints do not resume

Only the split layout above is supported for training resume; pre-split checkpoints from VeOmni 0.1.x / 0.2.x can still be converted offline to HuggingFace format with `scripts/merge_dcp_to_hf.py`.

### Resume constraints

All ranks must use the same checkpoint paths, save schedule and model/parallel
configuration. The trainer does not compare a copy of that shared configuration
on every rank. Some rank-local checkpoint and cursor operations coordinate
failures; this is not a guarantee for every I/O path.

With `train.checkpoint.manager: dcp`, `load_path: auto` discovers the newest
structurally complete step, including a model-only step without optimizer
state. Discovery does not prove that the step is valid for training resume.
A normal trainer resume requests the optimizer;
MultiOptimizer recovery rejects missing or unproven optimizer identity rather
than silently replacing its state. To start a separate weights-only run from a
full-model checkpoint, export verified model weights to HF format, check the
exported dtypes and layout, supply them as `model.model_path`, and leave
`load_path` unset with a new checkpoint output directory. LoRA requires its
base model and adapter separately. This starts new optimizer, scheduler and data
state rather than continuing the old run. If only BF16 model weights were
saved, exporting them as FP32 cannot recover the master's discarded low bits.

MultiOptimizer recovery also binds overlapping parameter and buffer storage
views, including their local shape, strides and relative offsets. A checkpoint
created before this storage-view proof existed is rejected for optimizer resume,
even when its target has no shared views; the old metadata cannot prove that the
source was also unshared. Use a separately verified migration or a new
weights-only run rather than silently assuming identical update behavior.
For supported nonempty model storage, this includes distinct tensor views that
share an allocation. It does not prove aliasing through independently imported
shared mappings, empty allocations or external accelerator storage. Recognized
file-backed model storage and externally mapped storage are not detected
reliably and must not be used for model aliases. Lazy conjugate/negative model
views are unsupported and must not be used. Quantized, non-strided and meta
model tensors are rejected.
File-backed optimizer moments are separate and are not restricted here.

DPO's `dpo_provenance_protocol` records the producer contract, objective and
recovery geometry; `dpo_position` contains `epoch`, `step_in_epoch` and
`epoch_complete`. Resume requires both fields and matching positions across
ranks; missing or incompatible state is rejected before training continues.
Trainer-state recovery currently supports the native mapping dataset, native
dataloader and standard stateful distributed sampler without persistent
workers, a custom loader generator, out-of-order workers or background prefetch.
Native DPO loaders take a worker snapshot at every source step, including
fixed-batch runs, because one optimizer step can consume uneven microbatches.
Other configurations can still be used for
fresh training where supported, but their trainer-state exact resume is
rejected. Set `data.resume_input_contract` and `data.resume_input_deterministic`
as described below; the trusted input manifest must also cover the immutable
DPO reference-model weights. This is a caller attestation; the trainer does not
hash those weights. The reference is rebuilt from `model.model_path`, and the
current trainer has no separate reference-model path. Starting a weights-only
run from an exported policy sets the reference to those policy weights and can
change the DPO objective; it is not an exact continuation. The saved dataset
fingerprint is checked as an additional guard, not as a substitute for the
manifest. Python, NumPy, and custom-component random states are not captured by
this callback; data and worker transforms must also be deterministic, since
worker torch RNG is not restored by this protocol. Recovery may temporarily copy
the buffered samples on the host. The native multi-worker recovery checks were
exercised with PyTorch 2.10 and torchdata
0.11; other versions require their own validation.

For native fixed-batch DPO on mapping datasets, `drop_last=False` includes a
short final batch. Its optimizer step can contain fewer nonempty microbatches
and is normalized by the actual pair count. The native distributed sampler may
repeat samples to equalize DP ranks when the data size is not divisible by DP;
the DPO microbatch collator does not add padding or replay.

For main-process dynamic batching in the text and VLM trainers, exact resume
requires either a native mapping dataset with an unchanged dataset fingerprint
and native stateful and batch samplers, or an attested replayable weighted
multi-source dataset as described below. Both require snapshots at every source
step, no custom data-loader generator, in-order workers and disabled background prefetch.
The checkpoint records the data/worker geometry, epoch length, source settings
and input-parallel settings. A changed or missing cursor, geometry, source
fingerprint or RNG state is rejected. Worker-mode batching and custom or other
iterable sources use separate paths and are not qualified by this contract.
Fixed-batch, worker-mode, custom and other iterable sources do not establish an
exact continuation guarantee; weighted loaders still enforce their provenance
and compatibility checks when restoring a cursor. MultiOptimizer recovery
continues to validate the optimizer generation and warns when the loader has no
verified exact data-resume contract. A cursor saved under the strict dynamic
contract cannot be restored through a different data path.
Custom weighted sources and loaders must implement the
[exact data-resume extension contract](exact_data_resume.md); merely exposing a
`state_dict()` does not establish that the data stream is reproducible.
Exact continuation starts after a completed optimizer step; step-zero cursors
are rejected because iterator initialization may advance CPU RNG.

When the model checkpoint manager provides strict MultiOptimizer generation
receipts, the trainer sidecar records that generation and recovery requires it
to match the optimizer checkpoint and step. Dynamic-batching cursor checks
alone do not establish optimizer-to-cursor identity for checkpoint managers
without this protocol. The built-in ``ModelCheckpointManager`` and
``DistributedCheckpointer`` record generation receipts for synchronous
``MultiOptimizer`` checkpoints, including Muon and EP configurations. A
same-output continuation is supported when the recorded step, generation and
other optimizer, scheduler and data identities all match. An unversioned or
otherwise ambiguous optimizer checkpoint requires a separately verified
migration; changing the output directory does not establish its identity.
Managers without this protocol must still provide the standard completion
manifest and DCP markers for optimizer continuation; custom checkpoint layouts
without that evidence are rejected. These checks alone do not establish
optimizer-to-cursor identity for such managers.

Set `data.resume_input_contract` to `sha256:<64 lowercase hex characters>`
before training, and set `data.resume_input_deterministic=true` only when the
input snapshot, tokenizer, chat template, processor, collator and transforms are
immutable and deterministic. The digest is a **caller attestation**, not a
hash that VeOmni independently computes from those inputs. It must identify a
trusted manifest covering those components and their code/configuration. The
same digest and settings are required on resume. A missing contract emits a
startup warning; training and export can proceed, but dynamic SFT trainer-state
resume is rejected because its cursor cannot be proven exact. This also applies
to weighted multi-source SFT: set the attestations before training if its
trainer-state checkpoint must be exactly resumable. For weighted HF streaming,
Omni trainer-state recovery also requires these fields: configure them before
the first training run, or recovery is rejected. This source check alone does not
establish exact recovery of the whole training trajectory. To start a new
data stream, load the model weights as a new run instead of resuming its trainer
state. Other trainer paths retain their own optimizer, checkpoint-provider and
data-codec checks.

For the attested weighted multi-source streaming path, each worker reconstructs
the original Hugging Face stream and rereads the rows that its source consumed
in the saved epoch. This reconstructs the shuffle buffer, which the Hugging Face
streaming cursor does not persist. It can substantially increase restart time
and source I/O; it does not add a source replay to each training step. The source
files and all transforms must be immutable and semantically stateless, including
no untracked RNG or mutable worker state. The fingerprint cannot independently
prove file contents: a caller-supplied manifest must identify the actual snapshot.
The native loader consumes file-backed sources supported by `get_data_files`;
platform-specific dataset identifiers must first be resolved to immutable files.
Switching loaders or materializing sources can change sampling and row order.
A cursor from another loader is not an exact native continuation: initialize a
new data stream from model weights or use a separately verified migration.
Saved source order, weights, seed, worker and DP geometry must match. Version-0
multi-source cursors lack that provenance and are rejected for exact resume; use
weights-only initialization or a separately verified producer-specific migration.

Distributed replay requires at least one worker on each rank that owns a loader,
in-order delivery and
a working Gloo control group. `data.resume_replay_timeout_seconds` limits each
worker response; rank coordination uses `(num_workers + 1)` times that value
plus 30 seconds, so the total wait can be much longer than the per-worker timeout.
The cold-resume and networking behavior must be validated for the exact data,
torchdata, hardware and multi-node configuration used for training. This SFT
contract does not establish DPO exact recovery for weighted streaming sources.
For fresh training, persistent workers support the built-in file-backed HF
sources. A custom source must explicitly provide the epoch-restart contract;
otherwise construction fails rather than risk reusing the previous epoch.

At a completed SFT epoch, in-order workers preserve the buffered samples and
start the next epoch with a fresh sampler. Persistent workers are supported at
this boundary only for the attested weighted replayable stream; persistent
mapping workers, stochastic transforms and independent worker RNG state are not
qualified. Legacy cursors without the saved geometry, source contract and phase
are rejected. No legacy migration tool is provided here: old releases differed
in step accounting and batching behavior, so migration requires a separately
verified producer-specific implementation. Starting a new data stream requires
a new training run rather than claiming exact continuation from that cursor.
Exhausted one-shot sources cannot be drained independently by each rank as a
distributed continuation; use a restartable source or coordinated exhaustion.
For safety, cursors written by the prior exhausted-source experiment with its
exhaustion flag set are rejected instead of reopening the source. This does
not coordinate ordinary input exhaustion across ranks.
With background prefetch enabled, exact resume of `drop_last=False` flush
batches assumes consumers do not mutate yielded microbatches; prefetch can
snapshot the cursor before such a mutation. Prefetching can also advance a
restarted source's CPU RNG ahead of the consumed cursor, so model RNG may
diverge after resume even when the text samples are deterministic. Validate
the loader and prefetch configuration used by a training profile.

When main-process dynamic batching emits padded micro-batches in single-process
SFT, padding is excluded from loss token counts, channel loss and auxiliary
metrics, and its model forward/backward is skipped. Distributed SFT main-process dynamic batching must use `drop_last=True` until tail
step counts can be coordinated across ranks. The native DPO loader is an exception:
it permits `drop_last=False`, forbids synthetic padding and implicit replay, and
rejects an incomplete or uncoordinated final step. All distributed loaders, including finite native
worker-based loaders, must coordinate fetch failures and EOF before entering
the trainer and avoid injecting padded micro-batches. DPO and Omni reject padded
micro-batches; custom data loaders must not inject padding into those objectives.
DiT also rejects marked padding.
The distributed padding guard adds one small collective before step-begin
callbacks. SFT propagates callback errors in its existing loss-token reduction;
DPO, Omni and DiT use a separate small error synchronization after callbacks.
SFT still counts valid loss tokens after step-begin callbacks, so callbacks can
adjust labels before the loss denominator is computed. Distributed training
rejects unequal microbatch counts across ranks. Step-begin callbacks must not
replace or reorder microbatches, or change the microbatch count, target-key
structure or padding flags. Callback-internal collectives must coordinate their
own failures; a failure before such a collective can still strand another rank.
If any rank has auxiliary target keys, their union is synchronized once per
step; missing targets contribute zero and keys are reduced in sorted order.
This includes MTP inputs; object-gather overhead on accelerators is unmeasured.
Environment-meter token and FLOP estimates likewise count useful batches only.
The main dynamic loader's configured `train_steps` limit is unchanged: a
normal SFT trainer does not consume extra flush batches beyond that limit, and a
restartable SFT source can be replayed to fill the requested number of steps.
DPO never implicitly replays a source to fill that limit.

For a `MultiOptimizer`, a completed checkpoint is not overwritten in place:
the save fails before changing its manifest or shards. When rewinding to an
earlier checkpoint, write the new run to a different output directory to avoid
colliding with checkpoints from the previous run. A same-step export can
reuse an existing checkpoint only when its model, optimizer and trainer state
have been proven to belong to the same completed save.
Trainer sidecars record the generation of each `MultiOptimizer` checkpoint.
An absent sidecar, a missing generation, or a trainer step/generation that
differs from the restored optimizer stops resume before training. An older
unversioned sidecar requires a verified migration or a fresh weights-only run;
it is not silently combined with a restored optimizer and scheduler. Matching
step and generation alone do not prove exact dataloader or RNG recovery.
For ordinary optimizers as well, resume fails if any rank is missing trainer
state or a required RNG state, or if a completed-step checkpoint lacks the
cursor for an active dataloader. This prevents restoring optimizer state while
restarting the data, random stream or step counter. Optimizer continuation also
requires a complete source manifest and matching step and world size, even when
saving to a different output directory. For ordinary optimizers, a legacy
manifest without `model_state` retains its documented model-state default; a
MultiOptimizer requires `model_state: true`. A checkpoint without the required
proof needs a verified migration. To start from weights only, use a model-only
load without an optimizer rather than a training checkpoint resume.
If a restored run has not established a same-step save receipt, an immediate
export to the already completed step fails rather than overwriting that DCP.

MultiOptimizer checkpoint identity records the versioned recipe and concrete
parameters of VeOmni's constant, linear and cosine schedules. Custom `LambdaLR`
schedules must register a stable name, version and all behavior-affecting JSON
parameters with `register_checkpoint_scheduler`; the caller must use the same
trusted deterministic implementation on resume. The recipe is an attestation,
not a sandbox or a proof about arbitrary Python code. Unregistered schedulers
and checkpoints carrying only the older callable-hash identity require a
verified migration or a new weights-only run. Scheduler step, optimizer group
identity and checkpoint generation remain checked independently.
See [custom scheduler checkpoint recipes](checkpoint_scheduler_recipes.md) for the registration contract and example.

```python
from veomni.optim.lr_scheduler import register_checkpoint_scheduler

register_checkpoint_scheduler(scheduler, name="my.schedule", version=1,
                              parameters={"warmup_steps": 100})
```

Optimizer class implementations, instance-level `state_dict` wrappers and
registered hooks are trusted to preserve parameter IDs, group mappings and
update semantics. A wrapper that changes the serialized mapping needs a
matching, validated restore implementation for exact continuation.

When epoch DCP saving is enabled, a step-scheduled HF/LoRA export first
schedules its DCP through the trainer checkpoint callback. The built-in
exporter already needs this DCP, so a later epoch save at the same step can
reuse it. A custom HF-only exporter will also receive a DCP save at that HF
step. Callers that save DCP outside the trainer callback must coordinate that
save with the trainer's cadence to avoid writing the same step twice.

When resuming a split-layout checkpoint with an ordinary Adam optimizer into
its original output directory, the trainer reuses an unchanged same-step
checkpoint only after validating the completed manifest, model and optimizer
load, RNG state and available data cursor. If those cannot be established, use
a different output directory. This guard does not prove optimizer group identity
or claim exact recovery for unproven optimizer formats.

## Converting DCP to HuggingFace Format

Use `scripts/merge_dcp_to_hf.py` to convert a `global_step_{N}` (or direct DCP) directory shard-by-shard to HuggingFace safetensors (floating tensors cast to `save_dtype`; integer/boolean buffers preserve their native dtype):

```bash
python scripts/merge_dcp_to_hf.py \
    --load-dir checkpoints/my_model/global_step_200 \
    --save-dir hf_models/my_model \
    --model-assets-dir pretrained_models/qwen3-8b \
    --shard-size 2000000000
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--load-dir` | Yes | - | `global_step_{N}` directory or direct DCP directory |
| `--save-dir` | No | `<load-dir>/hf_ckpt` | Output HuggingFace checkpoint directory |
| `--model-assets-dir` | No | `None` | Source config/tokenizer/processor directory (`output_dir/model_assets/<module>/` for multi-module runs) |
| `--shard-size` | No | `2000000000` | Maximum safetensors shard size in bytes |
| `--mode` | No | `auto` | `auto` (writes `adapter_model.safetensors` when PEFT LoRA keys exist, otherwise full sharded HF safetensors), `full`, or `lora` |
| `--adapter-config-path` | No | `None` | Path to `adapter_config.json` (e.g. `<load-dir>/lora_ckpt/adapter_config.json`), copied alongside `adapter_model.safetensors` in `lora` mode so the exported adapter loads as-is |

### Splitting Fused MoE Weights to Per-Expert HF Keys

VeOmni stores MoE experts in fused 3D `gate_up_proj` / `down_proj` tensors during training. To convert an exported fused HF checkpoint back to per-expert HF safetensors keys (`{prefix}.{i}.mlp.experts.{j}.{gate,up,down}_proj.weight`, supporting both flat `model.layers` checkpoints like Qwen3-MoE and nested `thinker.model.layers` checkpoints like Qwen3-Omni-MoE while preserving prefixes) for `from_pretrained()` or inference engines (vLLM / SGLang):

```bash
python scripts/moe_ckpt_merge/moe_split.py \
    --merge_hf_path <fused_hf_ckpt_dir> \
    --split_hf_path <per_expert_output_dir>
```

### Legacy FUSE export

The rank-0 legacy HF writer and DCP-based LoRA exporter first save each shard
in a unique temporary directory beside its destination. If safetensors reports an `ENOSYS` I/O
error, VeOmni retries by serializing one shard in the local temporary directory
and copying it sequentially to that destination-side directory before rename.
Set `TMPDIR` to a local filesystem with enough space for the largest shard; a
single tensor can exceed the configured shard size. A DCP-based LoRA export
writes one complete adapter file, so local staging must fit the whole adapter.
The destination must support
sequential writes and rename, and this fallback adds local I/O and can increase
export time. Using a memory-backed temporary directory also consumes host memory.
The temporary-file rename protects the staged shard, not the publication of
the entire multi-shard checkpoint or the adapter weights and config together.

## Versioned ExtraParallel layout

For SeedOmni, `extra_parallel_canonical_layout: true` is applied after each
module-scope wrap. Combined `fsdp_scope: model` and active ExtraParallel is not
supported with this option and fails before wrapping; use module scope. All
ranks participating in a module or model scope must use the same layout flag.

The versioned EP-outer tensor namespace is opt-in through
`SpecInfo.checkpoint_layout_v2`. Ordinary ExtraParallel saves also use canonical
EP-first shard coordinates and record per-tensor source layout. A versioned
plan must retain the original `global_shape` and use FSDP DTensor parameters. Every
non-persistent ExtraParallel shard in a checkpoint must use the canonical
layout: mixing legacy and canonical shards is rejected. The v2 tensor namespace
identifies canonical global values independently of source geometry, so DCP can
reshard a model checkpoint across supported FSDP shard axes. Use
`DistributedCheckpointer` for save and resume: it rejects ambiguous unversioned
expert layouts before copying model tensors unless the model-only source is
explicitly declared as described below. Migrating a legacy optimizer checkpoint
requires source layout information that has been verified. Canonical v2 optimizer save and resume use
the rank-local codec described below. The standard VeOmni HF export strips the
namespace.

New TP1/EP1 checkpoints also record no-EP provenance for expert tensors on the
standard VeOmni FSDP mesh. Model and optimizer restoration can use this source
record without a legacy declaration. The record is not inferred for custom
meshes, tensor parallelism, active EP, or older checkpoints missing provenance;
those cases retain the existing source-layout checks.

### Known legacy VeOmni model-only sources

An unversioned checkpoint does not record its producing EP/FSDP geometry. If
the caller has independently verified that **every expert tensor** came from
the legacy standard VeOmni TP1 implementation with expert axis 0 and FSDP
axis 1, they may explicitly declare `legacy_expert_source_layout="veomni_tp1_ep0_fsdp1"`
on `DistributedCheckpointer.load` or `dcp_to_torch_state_dict`. All ranks must
provide the same declaration. A legacy VeOmni TP1 source that used no expert
parallelism at all can instead be declared as `"veomni_tp1_no_ep"`. A missing
declaration keeps ambiguous sources
fail-closed. This is a trusted assertion about the source, not a conclusion drawn
from target geometry or the DCP chunks. In particular, do not declare this for
same-axis Muon/EP checkpoints or external TP-produced shards. An incorrect
assertion can silently permute experts. The declaration supports model-only
restore/export and is rejected when restoring an optimizer; it does not migrate
optimizer groups, moments, master weights or scheduler state. It does not load
directly into the canonical v2 namespace: export the verified legacy weights
and load them as model weights into the v2 target instead.
This also applies to old non-EP optimizer checkpoints: an unversioned,
FSDP-sharded expert bias or moment without source provenance can be rejected.
Neither source declaration authorizes optimizer-state migration.
When per-tensor source layout metadata is present, a recorded noncanonical
expert is always rejected. Missing metadata for one expert is not inferred
from the presence of metadata for another expert.

For CLI export, pass `--legacy-expert-source-layout veomni_tp1_ep0_fsdp1` to
`scripts/merge_dcp_to_hf.py` only after verifying the source. Use
`--save-dtype preserve` when the checkpoint contains FP32 tensors that must not
be rounded to BF16; the CLI retains its historical BF16 export default. This
preserves tensor dtypes on disk; consumers must configure their loader to avoid
subsequently casting the FP32 tensors.

The namespace marker alone does not prove that an ordinary or shared expert's
replicas were synchronized. Older v2 checkpoints whose planner metadata omits
an expert's source layout are rejected on resume and export; verify and migrate
them from their original training layout before use.
New v2 saves also reject expert layouts marked as unproven before publishing
DCP metadata.

The standard, non-v2 writer uses canonical EP-first coordinates for same-axis
EP/FSDP shards and records source expert layouts in DCP planner metadata.
Older readers may ignore that metadata and interpret these shards using the old
FSDP-first order; do not use them for these checkpoints without a verified
migration. Conversely, an old unversioned checkpoint with expert-only chunks
may not prove its source order even when resumed with the same topology. The
distributed reader rejects ambiguous sources for EP/FSDP as well as ordinary
FSDP or unsharded targets. An old expert-only FSDP checkpoint without layout
metadata also needs a verified source-layout migration, since it cannot be
distinguished safely from an old EP checkpoint.
For TP greater than one, `DistributedCheckpointer.save` currently rejects a
model containing non-scalar `experts` parameters, persistent buffers, or tensors
assigned to an EP shard by the model's parallel plan before writing. This is a
conservative restriction: it also covers frozen experts and custom layouts that
might otherwise be canonical. TP1 expert checkpoints and TP models without
expert tensors are unaffected. Training without a checkpoint save is unaffected.
Offline export also rejects unversioned expert-only chunks for stacked tensors
under an `experts` module when their source order cannot be established. Other
legacy tensor naming schemes may still need explicit source-layout verification
or migration before export.

New planner metadata records supported named ExtraParallel/FSDP meshes rather
than only `ep`. Ordinary FSDP expert shards are marked canonical only when the
actual TP1 runtime proves that every ExtraParallel dimension has size one, or
the model's applied plan and parameter aliases prove that the expert is not
sharded by any active ExtraParallel dimension.
An expert on the EP-complementary FSDP mesh is accepted only for trainable
shared-expert LoRA A/B parameters whose wrapper installs cross-EP gradient
synchronization; other parameters on that mesh remain unproven. A normal
single-process save assumes the caller supplied the complete model, not a
manually extracted expert shard. The singleton case is not a source-layout
proof for external, manually sharded tensors.
For a plain model tensor sharded on an ExtraParallel axis and replicated across
its FSDP/HSDP axes, all replicas at the same ExtraParallel coordinate must have
identical values; checkpoint serialization does not verify or synchronize them.
Plain optimizer shards on multiple such ranks require a rank-local state codec.
Older version-1 metadata may omit non-`ep` shards: an unrecorded expert tensor
is rejected unless its source layout can be verified and migrated. This also
rejects an indistinguishable old ordinary-FSDP expert tensor. Historical non-expert tensors
with unrecorded ExtraParallel axes require separate source-layout verification
before loading into a different mesh or offline export; their provenance cannot
be inferred from chunks alone, and not all such cases can be rejected
automatically when the target has no ExtraParallel mesh.

There is currently no general, verified migration utility for these ambiguous
legacy expert layouts. Preserve the original checkpoint and its training code,
rank-to-expert mapping, mesh, and optimizer configuration. A model-specific
migration needs to reconstruct both the global expert tensors and their matching
optimizer states from that provenance, compare every expert against an
independent reference, and save to a new location with the current writer. A
fresh-process restore and next-update comparison are required before resuming.
Without enough provenance to establish the mapping, do not resume or export the
ambiguous state as if it were canonical; start from independently verified
weights and a fresh optimizer instead. This describes necessary checks, not a
provided or generally validated migration procedure.

For ordinary TP/FSDP-only models, the writer may certify a strided same-axis
layout when the active runtime mesh and a unique source-model parameter owner
prove its provenance. Parameters with unknown ownership, unexpected meshes,
partial placements, or any active ExtraParallel dimension remain unproven.

All ranks in a checkpoint operation must use the same logical model and
checkpoint configuration, including the layout version and corresponding
sharding specifications. Normal rank-local shard contents and mesh coordinates
may differ. All ranks must use the same v2 flag, shard specifications, optimizer presence
and trainable-only selection. This is an input contract, not a proof of runtime
provenance or replica equality. Rank-local layout validation and I/O errors are
propagated to peers.

Raw `torch.distributed.checkpoint.load(..., planner=DefaultLoadPlanner(allow_partial_load=True))` is not a
supported migration API: it can return success without reading any tensor when
the namespaces differ. Replicated values must already agree across ranks.
## MultiOptimizer recovery identity

Optimizer authors can find the registration callbacks and precision/placement
contract in the [rank-local AdamW adapter guide](../design/rank_local_adamw_checkpoint_adapter.md).

**Breaking change relative to earlier VeOmni checkpoint behavior:**

- MultiOptimizer DCP save now requires `save_async: false`. Existing async
  MultiOptimizer jobs must switch to synchronous save before adopting this
  codec; model-only and ordinary-optimizer async paths remain separate.
- A MultiOptimizer checkpoint can only resume with the recorded owner, mesh,
  world size and optimizer layout. It cannot be restored across an EP/FSDP
  shard-axis or world-size change, even when model weights can be resharded.
  Preserve the original axis notation too: the current optimizer identity
  treats `Shard(0)` and `Shard(-2)`, or axis `1` and `-1`, as different even
  when they describe equivalent two-dimensional shards.
- Older MultiOptimizer checkpoints whose parameter-group and scheduler identity
  cannot be proven are rejected. The repository does not yet provide a
  validated general migration for these checkpoints. Continue with the
  original compatible runtime or use an explicitly accepted weights-only
  restart with new optimizer/scheduler state; that is not an exact continuation.

Supported CPU optimizer offload adapters are independent of asynchronous DCP
save and remain available with synchronous checkpointing. A future migration must preserve
owner-specific master weights, moments and step counters as well as optimizer
groups and scheduler state, and verify the next update against the source.

Direct `DistributedCheckpointer` calls containing a `MultiOptimizer` must include
`"_veomni_scheduler_object"` in the state, set to the supported live scheduler
or explicitly to `None` for runs without a scheduler. This declaration is a
trusted contract: a caller must not declare `None` when a scheduler is in use.
The framework checkpoint manager supplies the declaration and restores the
scheduler automatically. A direct `DistributedCheckpointer.load` caller must
apply the returned scheduler state to the live scheduler before continuing:

```python
state = {"model": model, "optimizer": optimizer, "extra_state": {},
         "_veomni_scheduler_object": scheduler}
DistributedCheckpointer.load(path, state)
scheduler.load_state_dict(state["extra_state"]["lr_scheduler"])
```

Unregistered schedulers are not supported by the proven resume codec.

Use `DistributedCheckpointer` for training checkpoints containing a
`MultiOptimizer`. The save is synchronous and requires a completed optimizer
step with no pending gradients. Setting `save_async: true` for a runtime whose
checkpoint uses `MultiOptimizer` is rejected before training begins. Its
identity records parameter ownership,
group structure, scheduler recipe and checkpoint generation. Loading rejects an
unversioned checkpoint, a changed optimizer layout, or a model/optimizer/sidecar
from different saves. An old checkpoint whose original group and scheduler
identity cannot be established needs a verified offline migration.

The generic codec supports AdamW, AnyPrecisionAdamW, SwapAdamW and DistributedMuon
without ExtraParallel when every checkpoint rank has the same logical parameter
inventory and replicated values already agree. For the ExtraParallel candidate,
optimizer state is stored under rank-specific keys and recovery requires the
identical rank-to-mesh mapping. This avoids merging distinct expert-owner steps
and uninitialized states, but increases checkpoint storage for replicated
optimizer shards and does not support elastic resharding. All ranks must use
the same trusted model and configuration, including optimizer leaf ordering.
Owner-specific freezing that removes a whole leaf from only some ranks is not
supported. Leaf names and order are not checked across ranks before checkpoint
collectives; divergent configurations can hang or produce an invalid checkpoint.
Replica values, trainability, dtype, shape and geometry
are trusted to be consistent across ranks. Source and target checkpoint layout
metadata are checked during restore; tensor bytes are not hashed for replica
consistency. Trainable-only MultiOptimizer checkpoints do hash each rank's local
frozen base parameters on save and load to verify the base identity. That may copy
device tensors to CPU and can add substantial time for a large frozen model.
Hooks, adapters and scheduler method wrappers are trusted: a wrapper must
preserve serializable scheduler state and implement the same learning-rate
behavior on both sides of a restore, and hooks must not mutate checkpoint
model, optimizer, or layout during a save/load call. A hook may transform the
serialized representation within the codec's supported inventory, dtypes, and
shapes, but exact continuation requires the restored optimizer state,
parameter-group bindings, and scheduler behavior to match; when necessary, a
matching load hook must undo the transformation. The persisted recipe does not
verify arbitrary hook or
wrapper code. MultiOptimizer asynchronous saves and detected unsupported layouts fail
closed. Synchronous staged
saves are supported.
The runtime assumes ranks use a consistent model configuration and compatible
replica geometries; saved source layout is validated on restore.
Group/state inventory and generation mismatches are rejected before model
copying. If an I/O or optimizer-application error occurs after model copying,
the load fails and clears its receipt but does not roll back in-memory objects;
discard and rebuild that runtime before retrying.
When a proven `MultiOptimizer` includes `SwapAdamW`, restore first reads its
moments into separate CPU buffers. Budget approximately one additional copy of
the saved SwapAdamW moment shards in host memory while loading, plus DCP's own
temporary storage. Those buffers are discarded after restore; they do not add
accelerator-resident optimizer state. A failed restore marks the optimizer
unusable until it is rebuilt. SwapAdamW stores its moments in the parameter
dtype and does not provide FP32 master weights; it is not equivalent to an
FP32-master optimizer. Its float32 checkpoint step is accepted only while the
integer step is exactly representable (at most 2**24).
For a standalone SwapAdamW, use `DistributedCheckpointer` when parameters may
be frozen during recovery: it restores saved optimizer history for frozen
parameters still owned by the optimizer before they are unfrozen. Source and
target parameter groups must match even for an owner with no saved moments; a mismatch
requires the original groups or a verified migration. If a frozen parameter has saved history, custom optimizer
load-state hooks and trainable-only model checkpoints are rejected; model hooks
see the original frozen flags. Raw DCP `OptimizerState` does not inspect checkpoint owner
metadata and can silently omit that history; it retains its original behavior.
`MultiOptimizer.state_dict()` returns a detached inspection snapshot for
supported leaves, but `load_state_dict()` alone cannot prove group/scheduler
identity and rejects restoration; use the proven DCP path instead.
The codec rejects tensor learning rates shared between groups. The saved alias
identity covers parameters and buffers, including nonpersistent buffer aliases.
Optimizer adapters and model serialization hooks are trusted to preserve their
state and semantics. Identity tracks repeated tensor objects and supported
nonempty shared-storage views as described above; separately imported shared
mappings remain outside the contract. The upstream and standalone VeOmni Qwen3
dynamic RoPE reset alias is permitted when its current and original tables match
a valid reconstruction; other reset aliases remain outside this contract.
Dynamic RoPE frequencies and cached maximum lengths are not checkpointed. If
the cache grew beyond its original context and has not reset, a fresh process
can compute different later outputs. MultiOptimizer checkpoints therefore
reject a non-reconstructible dynamic or longrope cache at save. With a dynamic
or longrope target, resume requires the exact saved current/reset frequency
bytes, shape, implementation and scaling to match the fresh target. The supported
Qwen3 classes accept an exact CPU-built table moved to the accelerator as well as
an exact table built on that accelerator; close-but-different tables are not
interchangeable. The byte-level contract replaces the earlier configuration-only
contract, so older dynamic or longrope checkpoints need a verified migration.
For Qwen3 dynamic RoPE, the proof also binds the rotary class identity.
Checkpoints produced with the generated Qwen3 model files require a verified
migration to resume with the standalone implementation.
Unversioned sources lack the source's RoPE configuration, including when the
target is static; the operator must independently verify source and target.
Matching the RoPE table alone does not establish whole-training determinism: the
runtime, hardware, topology, input and other checkpoint state must also match.
Saving an expanded cache is not
yet supported. Dynamic and longrope training may run without saving, but a
MultiOptimizer DCP save fails if its cache cannot be reconstructed; operators
should account for this when planning checkpoint cadence. Ordinary
static/default RoPE is unaffected. Disabling only `save_steps` does not disable
all saves: `save_epochs` defaults to 1 and `save_hf_weights` defaults to true.
Setting both intervals to 0 and `save_hf_weights` to false disables scheduled
DCP saves and the final HF export.

For unversioned expert checkpoints whose chunks divide the expert axis, the
saved offsets alone do not prove source order, even if another axis is also
sharded. Such known expert tensors require a verified migration with the
original training layout. Offline export can recognize VeOmni's standard
`experts` names; custom names require the operator to verify source layout.

Mutable optimizer options must not be shared between groups or optimizer
defaults: ordinary YAML `betas` are normalized to a tuple; custom shared lists,
dictionaries and tensor-valued learning rates require explicitly independent
copies. This avoids changing aliasing semantics on resume.
The model implementation and training program must also be the same trusted
version on save and resume; custom `state_dict`/`load_state_dict` overrides or
other user code can change training semantics outside this identity check.
Do not use raw DCP `OptimizerState` or `MultiOptimizer.load_state_dict` to
resume: they cannot establish scheduler and group provenance. The standalone
`MultiOptimizer.state_dict()` returns a snapshot and copies tensor states on
their current devices, which can temporarily require as much extra device
memory as the optimizer tensors themselves. That raw snapshot supports the
built-in AdamW, AnyPrecisionAdamW, SwapAdamW and DistributedMuon leaves, as well as
registered adapters. Custom serialization hooks and adapters must preserve state faithfully.
It does not prove the identity needed for raw restoration. Use the high-level
`DistributedCheckpointer` for save and restore; its save path avoids this copy.

For the base and DPO policy ExtraParallel runtimes, a versioned checkpoint's rank inventory is
used to temporarily include its previously owned frozen parameters while building
the optimizer. Their frozen flags are restored before the first forward and the
complete source group and scheduler identity is still checked on load. Frozen
parameters can be intentionally unfrozen after recovery. Unproven legacy
checkpoints and changed freeze configurations require verified migration.

- [Rank-local AdamW checkpoint adapters](../design/rank_local_adamw_checkpoint_adapter.md) — registration, ownership and save/load contract.
