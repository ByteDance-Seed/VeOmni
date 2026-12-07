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
- **Completion markers**: a step is complete only when `checkpoint_manifest.json` and `.metadata` inside every DCP directory are present. Failed/incomplete steps are skipped on resume.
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
