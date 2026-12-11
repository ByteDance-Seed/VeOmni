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

When main-process dynamic batching emits padded micro-batches in single-process
SFT, padding is excluded from loss token counts, channel loss and auxiliary
metrics, and its model forward/backward is skipped. Distributed main-process
dynamic batching must use `drop_last=True` until tail step counts can be
coordinated across ranks. All distributed loaders, including finite native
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
normal trainer does not consume extra flush batches beyond that limit, and a
restartable source can be replayed to fill the requested number of steps.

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
