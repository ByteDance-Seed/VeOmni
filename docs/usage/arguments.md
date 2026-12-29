# Arguments Reference

Training arguments are typed nested dataclasses defined in `veomni/arguments/arguments_types.py`. Root configs (`VeOmniArguments`, `VeOmniVLMArguments`, `VeOmniDiTArguments`) group options into three top-level sections: **`model`**, **`data`**, and **`train`**. Unknown keys are rejected at parse time.

Pass the YAML config as a **positional argument** followed by dotted CLI overrides:

```bash
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
    --train.global_batch_size=32 \
    --model.optimizer.lr=1e-5
```

## Example Structure

```yaml
model:
  model_path: Qwen/Qwen3-8B-Base
  ops_implementation:
    attn_implementation: flash_attention_2
  optimizer:
    type: adamw                  # adamw | adafactor | anyprecision_adamw | muon | hyper_muon
    lr: 1.0e-4
  accelerator:
    init_device: meta
    ulysses_size: 1
    ep_size: 1
    fsdp_config:
      fsdp_mode: fsdp2           # fsdp2 | ddp | hyper_fsdp2
      mixed_precision:
        enable: true
data:
  train_path: /path/to/dataset
  max_seq_len: 4096
train:
  global_batch_size: 8
  micro_batch_size: 1
  num_train_epochs: 1
  dyn_bsz: true
  dyn_bsz_count_mode: total      # total | effective
  checkpoint:
    manager: dcp
    output_dir: ./outputs
    save_steps: 500
    save_async: false
  profile:
    enable: false
    start_step: 5
    end_step: 10
    trace_dir: ./profile_output
  wandb:
    enable: false
    project: VeOmni
```

## Key Config Sections

- **`model` (`ModelArguments`, `VLMMModelArguments`, `DiTModelArguments`)**: `model_path`, `config_path`, `tokenizer_path`, `chat_template`, `ops_implementation` ([Op Selection](ops.md); its `compressor_implementation: eager | cann` selects the DeepSeek-V4.1 compressor), `lora_config`, `optimizer` (`OptimizerConfig`: `adamw`, `adafactor` via `DistributedAdafactor`, `anyprecision_adamw`, `muon`, `hyper_muon`; `state_offload: cpu` streams `adamw` and `muon` optimizer state from host buffers in free-memory-budgeted batches controlled by `state_offload_device_memory_fraction` and `state_offload_pin_memory`), and `accelerator` (`AcceleratorConfig`: `fsdp_config`, `offload_config`, `gradient_checkpointing`, `torch_compile`, `ulysses_size`, `ep_size`, `extra_parallel_names`).
- **`data` (`DataArguments`, plus subclasses `VLMMDataArguments` in `veomni/trainer/vlm_trainer.py` and `DiTDataArguments` in `veomni/trainer/dit_trainer.py`)**: `train_path`, `eval_path`, `data_type`, `source_name`, `max_seq_len`, `dyn_bsz_buffer_size`, `dataloader` (`num_workers`, `prefetch_factor`), and dataset transforms; `VLMMDataArguments` and `DiTDataArguments` additionally define `mm_configs` (rejected on base text `DataArguments`). SeedOmni jobs use standalone `OmniDataArguments` (`veomni/arguments/omni_arguments_types.py`: `train_path`, `data_type: seedomni | seedomni_cached`, `source_name`, `max_seq_len`, `dataloader`, `mm_configs`; no `eval_path`).
- **`train` (`TrainingArguments`)**: `global_batch_size`, `micro_batch_size`, `num_train_epochs`, `max_steps`, `dyn_bsz`, `dyn_bsz_count_mode`, `enable_full_determinism`, `seed`, `checkpoint` (`CheckpointConfig`), `profile` (`ProfileConfig`), `wandb` (`WandbConfig`), and `eval` settings.

### Single-rank runs

`fsdp_mode: fsdp2` with `init_device: meta` needs more than one rank: FSDP2 is applied only when `world_size > 1`, and nothing else materializes a meta-initialized model. A single-process run (`NPROC_PER_NODE=1`) therefore sets a configuration that works without the wrapper:

```yaml
model:
  accelerator:
    init_device: cuda # the accelerator device (cuda, npu, mlu or xpu)
    fsdp_config:
      fsdp_mode: ddp
      mixed_precision:
        enable: false
```

With mixed precision on and no FSDP2 wrap, the parameters stay float32 in the forward (the wrap's `MixedPrecisionPolicy` is what casts them back), which FlashAttention rejects. With it off, the model is built in BF16 and the optimizer updates those weights directly: there is no float32 master copy, unlike an FSDP2 run with mixed precision on (the default).

### Reproducibility

`train.enable_full_determinism: true` seeds Python, NumPy, PyTorch, and the accelerator, disables cuDNN autotuning, and sets `FLASH_ATTENTION_DETERMINISTIC=1` so `veomni/ops/kernels/attention/standard/flash.py` forwards `deterministic=True` to FlashAttention.

| Mode | Configuration | Behavior when an operator lacks a deterministic kernel |
| --- | --- | --- |
| Default | `train.enable_full_determinism: true` | Logs a warning (`warn_only=True`) and runs the nondeterministic kernel |
| Strict | `train.enable_full_determinism: true` + `VEOMNI_DETERMINISM_STRICT=1` (or `enable_full_determinism(seed, strict=True)`) | Raises or selects a deterministic kernel where one exists |

Explicit call-site arguments (`enable_full_determinism(seed, strict=...)` and `deterministic=` on attention calls) override environment variables. Strict mode does not narrow the SDPA backend list or eliminate atomic reductions in custom MoE/scatter kernels (`enable_batch_invariant_mode` controls batch-size invariance separately).

### MoEEPBalanceConfig

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enabled | `bool` | `False` | Enable temporary replicas for supported Qwen3.5-MoE expert-parallel training. |
| max_replicas_per_rank | `int` | `1` | Bound the number of temporary expert replicas per EP rank. |
| optimize_memory | `bool` | `False` | Use separate local and replica weights and a layer-local buffer pool. Requires `enabled=true`. |

Set these fields under `train.moe_ep_load_balance`. See the [supported training scope](../key_features/qwen3_5_moe_ep_load_balance.md#usage-and-scope).

### DPOConfig

`TextDPOTrainer` (`tasks/train_text_dpo.py`) adds top-level `dpo_config` (`DPOConfig` in `veomni/trainer/text_dpo_trainer.py`: `beta`, `loss_type`, `label_smoothing`, etc.), cloning a frozen reference runtime from `model`.

For complete general field lists and defaults, inspect `veomni/arguments/arguments_types.py` (and `veomni/trainer/text_dpo_trainer.py` for `DPOConfig`).

## Additional configuration

- Optimizer-managed state offload and selective ExtraParallel parameter CPU offload cannot be combined.

- `train.checkpoint.extra_parallel_canonical_layout` opts into the [canonical EP/PLE checkpoint layout](checkpoint.md#versioned-extraparallel-layout).

`dpo_config.explicit_segment_provenance` (default `true`) requires built-in DPO
segment metadata to distinguish one-token segments from padding. See the
[DPO guide](../examples/qwen3_dpo.md#experimental-explicit-segment-provenance)
for supported inputs, rank agreement, and checkpoint restrictions.

- `dpo_config.audited_unpadded_tokenizer_sha256` can name an explicitly audited fast tokenizer. For the audit and replay contract, see the [DPO producer guide](dpo_producer_contract.md).

- Standard AdamW state offload keeps moment and update precision tied to the parameter dtype. Use an explicit FP32-master optimizer when FP32 state is required.
