# Adding New Models

VeOmni supports HuggingFace-derived models (Dense LLMs, MoE, VLMs, Omni) under `veomni/models/transformers/<m>/` and Diffusion Transformers under `veomni/models/diffusers/<m>/`.

## 1. Standalone Modeling & Lazy Registration

- **Transformers models**: ship **one** self-contained `veomni/models/transformers/<m>/modeling_<m>.py` with upstream tracking headers:
  ```python
  # Upstream-Module: transformers.models.<m>.modeling_<m>
  # Base-Transformers-Version: 5.24.1
  ```
  Never split into separate `_gpu` and `_npu` files. Inherit `VeOmniPreTrainedModel` (`veomni/models/modeling_base.py`), bind instance-local `VeomniOp` handles from `self.config.ops_config`, and gate rare NPU-only branches explicitly with `IS_NPU_AVAILABLE` (never `not IS_CUDA_AVAILABLE`).
- **Lazy `__init__.py`**: register `MODEL_CONFIG_REGISTRY`, `MODELING_REGISTRY`, and `MODEL_PROCESSOR_REGISTRY` in `<m>/__init__.py` using loader functions so `import veomni.models` does not eagerly import `modeling_<m>.py`, and add `<m>` to the explicit import list in `veomni/models/{transformers,diffusers}/__init__.py`.
- **Hooks on `VeOmniPreTrainedModel`**: register `_create_checkpoint_tensor_converter`, `_convert_fqn_to_index_mapping`, and `_convert_lora_targets_to_parameters` for checkpoint conversion and LoRA mapping.
- **Diffusion models**: place trainable DiT backbones and conditioning under `veomni/models/diffusers/<m>/` and train with `tasks/train_dit.py` (`DiTTrainer`).

## 2. ExtraParallel, Multimodal Metadata & Checkpoints

- **ExtraParallel (MoE / Sharded Embedding)**: add `parallel_plan.py` returning a `ParallelPlan` from `get_parallel_plan()` only when sharding experts or vocab embeddings (FSDP2 wrapping is generic).
- **Checkpoint converter validation**: checkpoint tensor converters may implement optional `can_handle_tensor(name, tensor)` for content/dtype-based transforms and `validate_full_tensor(name, tensor)` to validate whole checkpoint tensors. Whole-tensor loaders (`load_model_weights`, `rank0_load_and_broadcast_weights`) call `validate_full_tensor` before conversion and ExtraParallel slicing; per-rank streamed loaders (`load_model_weights_ep_sharded`) validate their local slices separately and do not call this hook.
- **VLM / Omni metadata**: implement `get_metadata_collate_func()` (and `get_extra_collate_infos()` if audio/extra tensors exist) so ViT `cu_seqlens` and grid lists are precomputed on CPU dataloader workers with zero GPU->CPU syncs. Always keep a runtime fallback.

## 3. Verification Checklist

1. Run `make quality` and `make check-agent-docs`.
2. Add a tiny config in `tests/models/tiny_configs.py`, bump `_EXPECTED_HF_MODEL_COUNT` in `tests/models/transformers/test_generated_modeling_imports.py` (when adding an HF-derived `modeling_<m>.py`), add a registry test in `tests/models/base/test_auto_registry.py`, and add eager forward/backward parity tests under `tests/models/transformers/`.
3. Run model tests:
   ```bash
   pytest tests/models/transformers/test_generated_modeling_imports.py tests/models/base/test_auto_registry.py
   pytest tests/models/transformers/<family>/
   ```
4. Add a training YAML under `configs/{text,multimodal,dit}/`, run a short training + fresh-process DCP resume test, and extend `tests/e2e/test_e2e_parallel.py` (default 4-process matrix: dense `(SP1,EP1)/(SP2,EP1)`, MoE `(SP1,EP1)/(SP2,EP2)`).
