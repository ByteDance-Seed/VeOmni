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

The separately namespaced EP-outer layout is opt-in through
`SpecInfo.checkpoint_layout_v2`. A plan enabling it must retain the original
`global_shape` and must use FSDP DTensor parameters. Every
non-persistent ExtraParallel shard in a checkpoint must use the canonical
layout: mixing legacy and canonical shards is rejected. For tensors whose
source layout has been proved, the v2 namespace represents canonical global
values independently of source geometry, so DCP can reshard a model checkpoint
across supported FSDP shard axes. Use
`DistributedCheckpointer` for save and resume: it rejects old/unversioned
layouts before copying model tensors. Migrating a legacy checkpoint requires
verified source layout information. Canonical v2 optimizer save and resume are
rejected until an owner-aware codec can preserve rank-specific optimizer
states; this opt-in therefore does not yet support resuming training. The
standard VeOmni HF export strips the namespace.

The namespace marker alone does not prove that an ordinary or shared expert's
replicas were synchronized. Older v2 checkpoints whose planner metadata omits
an expert's source layout are rejected on resume and export; verify and migrate
them from their original training layout before use.

The standard, non-v2 writer uses canonical EP-first coordinates for same-axis
EP/FSDP shards and records source expert layouts in DCP planner metadata.
Older readers may ignore that metadata and interpret these shards using the old
FSDP-first order; do not use them for these checkpoints without a verified
migration. Conversely, an old unversioned checkpoint with expert-only chunks
may not prove its source order even when resumed with the same topology. The
distributed reader rejects ambiguous sources for EP/FSDP as well as ordinary
FSDP or unsharded targets. An old expert-only FSDP checkpoint without layout
metadata also needs verified source-layout migration, since it cannot be
distinguished safely from an old EP checkpoint.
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
may differ. When any rank enables the canonical v2 layout, a preflight compares
the v2 flag, shard specifications, optimizer presence and trainable-only
selection before any checkpoint is modified. This is not a complete proof of
all runtime provenance or replica equality. Legacy-only configurations still
rely on agreement as an input contract. Rank-local layout validation errors are
propagated to peers.

Raw `torch.distributed.checkpoint.load(..., planner=DefaultLoadPlanner(allow_partial_load=True))` is not a
supported migration API: it can return success without reading any tensor when
the namespaces differ. Replicated values must already agree across ranks.
