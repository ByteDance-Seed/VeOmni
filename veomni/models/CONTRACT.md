# Models Contract (`veomni/models/`)

Hard invariants for model discovery, HF-derived modeling, config ownership, initialization, and runtime integration.

## Registration & Lazy Imports

- Add new model subpackages to the explicit import list in `veomni/models/transformers/__init__.py` or `veomni/models/diffusers/__init__.py`.
- Subpackage `__init__.py` files register `MODEL_CONFIG_REGISTRY`, `MODELING_REGISTRY`, and `MODEL_PROCESSOR_REGISTRY` entries at import time, **without** eagerly importing heavy `modeling_*.py` modules at package top level (`import veomni.models` must stay fast and lazy).
- `config.json`'s `model_type` must match the registry key. `MODELING_BACKEND=hf` selects upstream HuggingFace classes; default `veomni` fails explicitly on unregistered types.

## Standalone HF Modeling (`veomni/models/transformers/<m>/modeling_<m>.py`)

- Every HF-derived family ships **one** self-contained `modeling_<m>.py` with `# Upstream-Module: transformers.models.<m>.modeling_<m>` and `# Base-Transformers-Version: 5.24.1` headers.
- Never split HF-derived models into `_gpu` / `_npu` files. Bind instance-local `VeomniOp` handles from `self.config.ops_config`; gate rare structural NPU differences explicitly with `IS_NPU_AVAILABLE` (never `not IS_CUDA_AVAILABLE`, which misclassifies ROCm/MLU/CPU).
- Target `transformers==5.24.1` (paired with `huggingface-hub>=1.31.0,<2.0`) only. Do not add new `is_transformers_version_greater_or_equal_to()` gates for versions `<= 5.24.1`.
- **5.23+ upstream shifts**:
  - Per-model `*CausalLMOutputWithPast` classes for `qwen2_vl` / `qwen2_5_vl` / `qwen3_vl` / `qwen3_vl_moe` / `qwen2_5_omni` / `qwen3_omni_moe` were replaced upstream by `Multimodal*CausalLMOutputWithPast` (without `rope_deltas`); import VeOmni's subclasses from `veomni/utils/model_outputs.py`, never from `transformers.models.<m>`.
  - `Qwen2_5OmniThinkerModel` / `Qwen3OmniMoeThinkerModel` hoist `audio_tower` / `visual` / `language_model` under `model.`; keep `_checkpoint_conversion_mapping` (excluding already-nested prefixes via negative lookahead) and `_convert_fqn_to_index_mapping` in sync so pre-5.23 flat and 5.23+ nested checkpoints round-trip cleanly.
  - Upstream 5.24.1 `Qwen2_5OmniRotaryEmbedding.compute_default_rope_parameters` and `DeepseekV3RotaryEmbedding.compute_default_rope_parameters` accept only `(config, **kwargs)` (passing a positional `device` raises `TypeError`), whereas VeOmni's overrides accept `device=None` and move tables explicitly. `GlmMoeDsa` and `DeepseekV3` keep `"gate.weight"` in `_keep_in_fp32_modules_strict` (and return their `TopkRouter` from `get_ignore_modules_in_mixed_precision()` so FSDP2 shards it in its own uniform-dtype unit).

## `VeOmniPreTrainedModel` Hooks (`veomni/models/modeling_base.py`)

Attach model checkpoint and LoRA hooks on `VeOmniPreTrainedModel` subclasses:

- `_create_checkpoint_tensor_converter`: staticmethod/callable factory for custom weight conversion (e.g., per-expert MoE fusion).
- `_convert_fqn_to_index_mapping`: converts per-expert HF safetensors index keys into fused model FQNs (`convert_per_expert_fqn_mapping_to_fused`) for weight filtering on save/export.
- `_convert_lora_targets_to_parameters`: maps LoRA target names to fused/3D parameter names.

## Config Ownership & Op Binding

- Custom configs inherit `VeOmniPretrainedConfig` (or `(VeOmniPretrainedConfig, HFConfig)` when extending an HF schema); call `super()` so `sub_configs` are adapted recursively. Native HF config classes are never globally monkey-patched.
- `ops_implementation` is the sole stored op/attention selection; `config.ops_config` is the validated cached `OpsImplementationConfig` (excluded from saved exports). Attention-free containers override `_check_and_adjust_attn_implementation` to return the canonical selection without preloading kernels.
- Do not import specific kernel implementation modules directly from `modeling_<m>.py`; dispatch through instance-local `VeomniOp` handles.

## Meta Init, Materialization & `VeOmniModelRuntime`

- `VeOmniModelRuntime` (`veomni/models/model_runtime.py`) owns model build, freeze/LoRA, parallelization, optimizer, LR scheduler, grad clipping, and `ModelCheckpointManager` (`veomni/models/checkpoint/manager.py`). `BaseTrainer.model` is the runtime; the raw `nn.Module` is `trainer.model.model`.
- Materialize meta models through `_to_empty_preserving_nonpersistent_buffers()`, never bare `to_empty()`, so non-persistent buffers (`inv_freq`, `embed_scale`, sinusoidal tables) are preserved.
- Implement special weight init in `_init_weights` attached to parameter-bearing leaf modules (Transformers v5 can skip parameterless containers during `init_weights()`).
- Full DCP resume (`train.checkpoint.load_path` without LoRA) sets `should_skip_hf_weight_load=True`; LoRA DCP still loads the HF base weights.

## Numerics, Sync Hygiene & Testing

- **MoE auxiliary loss**: do not attach Switch-style softmax `load_balancing_loss_func` to routers with non-softmax top-k semantics (e.g. sigmoid + bias routers like MiniMax M3).
- **Zero implicit host-device syncs**: precompute metadata in collators; `tests/models/transformers/test_model_forward_no_implicit_sync.py` is the regression ratchet.
- **Testing & CI**: GPU and NPU unit CI manifests collect `tests/models/` while excluding `test_generated_call_site_signatures.py` (run in `device-api-check` lint CI), and GPU unit CI additionally excludes `test_omni_fsdp.py` (covered by GPU e2e). Add tiny configs in `tests/models/tiny_configs.py`, update `_EXPECTED_HF_MODEL_COUNT` in `tests/models/transformers/test_generated_modeling_imports.py` when adding an HF modeling file, add registry tests in `tests/models/base/test_auto_registry.py`, and add eager forward/backward parity tests. `glm5_next` covers eager KDA/DSA + mHC VeomniOp (CausalLM text entry, EP plan + e2e with Ulysses SP; CP refused; Switch-style LB refused; packing/dyn_bsz multi-sample rejected at runtime when boundary metadata (`packed_sequence_slices` / `cu_seq_lens_q`) is provided), plus multimodal metadata / `dummy_forward` and inclusion in `test_models_patch` + the low-precision oracle.
