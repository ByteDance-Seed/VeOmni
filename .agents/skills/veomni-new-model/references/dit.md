# Diffusion Transformer (DiT) Reference

## Placement & Runtime

- Place DiT backbones and model-specific conditioning under `veomni/models/diffusers/<m>/`; reusable Transformers text encoders stay under `veomni/models/transformers/`.
- Register lazily in `veomni/models/diffusers/<m>/__init__.py` and add `<m>` to the explicit import list in `veomni/models/diffusers/__init__.py`.
- Use `DiTTrainer` and `DiTModelRuntime` (`veomni/trainer/dit_trainer.py`). Keep frozen condition models (text encoders, VAEs) distinct from the trainable DiT backbone.
- Handwritten constructors accepting `attn_implementation` must apply a non-`None` override to the owning config before kernel binding.

## Data, Microbatching & Loss

- `DiTTrainer` honors `train.micro_batch_size` with `dyn_bsz=false`; `DiTDataCollator` produces dict-of-lists microbatches.
- Models return `outputs.loss` as a `dict[str, Tensor]` of sample-mean scalar tensors (`DiTTrainer.postforward` iterates `.items()` and divides by `num_micro_steps`). Packing and SP/CP remain model-owned.
- For offline-cached latents/embeddings, record encoder revision, preprocessing settings, dtype, and shape so stale caches are rejected.
- Preserve exact source training objective (flow-matching velocity vs epsilon prediction, timestep sampling, noise schedule, CFG dropout).

## Initialization & RoPE Stability

- Implement zero-initialized output/modulation projections in `_init_weights` attached to parameter-bearing leaf modules so random-init survives meta materialization (`_to_empty_preserving_nonpersistent_buffers`).
- For fixed FP32 rotary tables under FSDP2 + gradient checkpointing, keep fixed constants outside FSDP BF16 input casting (or normalize saved tables to `q.dtype`) so checkpoint recomputation gradients match non-checkpointed gradients exactly.

## Validation

- Match identical noise and timesteps (not just seeds) when checking numerical parity against upstream reference code.
- Verify finite loss, trainable/frozen gradients, optimizer update, and fresh-process DCP resume with `bash train.sh tasks/train_dit.py configs/dit/<model>.yaml`.
