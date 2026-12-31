# Models Contract (`veomni/models/`)

Hard invariants for model discovery, HF-derived modeling, config ownership, initialization, and runtime integration.

## Registration & Lazy Imports

- Add new model subpackages to the explicit import list in `veomni/models/transformers/__init__.py` or `veomni/models/diffusers/__init__.py`.
- Subpackage `__init__.py` files register `MODEL_CONFIG_REGISTRY`, `MODELING_REGISTRY`, and `MODEL_PROCESSOR_REGISTRY` entries at import time, **without** eagerly importing heavy `modeling_*.py` modules at package top level (`import veomni.models` must stay fast and lazy).
- `config.json`'s `model_type` must match the registry key. `modeling_backend="hf"` selects upstream HuggingFace classes; default `"veomni"` fails explicitly on unregistered types.

## Standalone HF Modeling (`veomni/models/transformers/<m>/modeling_<m>.py`)

- Every HF-derived family ships **one** self-contained `modeling_<m>.py` with `# Upstream-Module: transformers.models.<m>.modeling_<m>` and `# Base-Transformers-Version: 5.27.0` headers.
- Never split HF-derived models into `_gpu` / `_npu` files. Bind instance-local `VeomniOp` handles from `self.config.ops_config`; gate rare structural NPU differences explicitly with `IS_NPU_AVAILABLE` (never `not IS_CUDA_AVAILABLE`, which misclassifies ROCm/MLU/CPU).
- Target `transformers==5.27.0` (paired with `huggingface-hub>=2.4.0,<3.0`) only. Do not add new `is_transformers_version_greater_or_equal_to()` gates for versions `<= 5.27.0`.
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
- Job arguments can prepare a model setup action with `_prepare_model_setup(model_args)` before `VeOmniModelRuntime.setup()`. The runtime calls the optional action once with the wrapped model, in its parallel state and before optimizer construction.
- Materialize meta models through `_to_empty_preserving_nonpersistent_buffers()`, never bare `to_empty()`, so non-persistent buffers (`inv_freq`, `embed_scale`, sinusoidal tables) are preserved.
- Implement special weight init in `_init_weights` attached to parameter-bearing leaf modules (Transformers v5 can skip parameterless containers during `init_weights()`).
- Full DCP resume (`train.checkpoint.load_path` without LoRA) sets `should_skip_hf_weight_load=True`; LoRA DCP still loads the HF base weights.

## Numerics, Sync Hygiene & Testing

- **MoE auxiliary loss**: do not attach Switch-style softmax `load_balancing_loss_func` to routers with non-softmax top-k semantics (e.g. sigmoid + bias routers like MiniMax M3).
- **Zero implicit host-device syncs**: precompute metadata in collators; `tests/models/transformers/test_model_forward_no_implicit_sync.py` is the regression ratchet.
- **Testing & CI**: GPU and NPU unit CI manifests collect `tests/models/` while excluding `test_generated_call_site_signatures.py` (run in `device-api-check` lint CI), and GPU unit CI additionally excludes `test_omni_fsdp.py` (covered by GPU e2e). Add tiny configs in `tests/models/tiny_configs.py`, update `_EXPECTED_HF_MODEL_COUNT` in `tests/models/transformers/test_generated_modeling_imports.py` when adding an HF modeling file, add registry tests in `tests/models/base/test_auto_registry.py`, and add eager forward/backward parity tests. `glm5_next` covers eager KDA/DSA + mHC VeomniOp (CausalLM text entry, EP plan + e2e with Ulysses SP; CP refused; Switch-style LB refused; packing/dyn_bsz multi-sample rejected at runtime when boundary metadata (`packed_sequence_slices` / `cu_seq_lens_q`) is provided), plus multimodal metadata / `dummy_forward` and inclusion in `test_models_patch` + the low-precision oracle.

## Discrete-Diffusion LMs (`veomni/models/seed_omni/modules/{llada,llada_moe,llada_v,llada2_uni,diffusion_gemma}/`)

- **Never move these under `veomni/models/transformers/` or a patchgen `generated/` tree.** DiffusionGemma and the LLaDA family are self-contained SeedOmni modules (one `modeling.py` per OmniModule). Bidirectional packed attention and MoE aux-loss helpers are inlined into `llada/llm/modeling.py` (imported and reused by `llada_moe/llm/modeling.py`); accelerator, optimizer, and chat template live on `model.*`.
- Comments in those modules, the dLLM kernels, and their tests say "constraint N" using the **source-numbered** list from the original DiffusionGemma work (24–46), not the VeOmni-wide numbers in these contract files. The load-bearing rules:
  - Self-conditioning Bernoulli: one draw per canvas via the module-owned CPU `torch.Generator` described below (source 24); the last canvas is EOS-filled, not PAD (source 25).
  - `compute_all_canvas_df_loss` averages inside one example; decoder-pass count must match across ranks; `flat_seq` is the only mode that lowers attention materialisation (source 26).
  - Corruption noise and self-conditioning draws run via module-owned CPU `torch.Generator` instances seeded per DP rank, checkpointed and restored through `OmniModuleRuntime`'s `rng_state_dict` / `load_rng_state_dict` hooks (matching `Cosmos3FlowConnector`). In LLaDA / LLaDA-MoE / LLaDA-V, the corruption generator lives on the trainable LLM module (`llada_llm` / `llada_moe_llm` / `llada_v_llm`) while `llada_text_encoder` only embeds tokens and projects logits, so LoRA runs that freeze the text encoder still persist the RNG stream across resume. Note: if whichever module owns the generator has no trainable parameters (fully frozen), `OmniModuleRuntime` skips building a checkpoint manager for it, so its generator state is not persisted across resume.
  - `attn_dg_prefix` refuses rather than downgrades under `flat_seq` / `flat_seq_pack` (under `flat_batch`, the decoder builds no canvas intervals and runs ordinary attention); FlashAttention is detected after both name rewrites (source 28).
  - `flex_attention` needs uncompiled BlockMasks, a raised Dynamo budget, and contiguous q/k/v; at the 26B recipe it is slower than sdpa, which stays the default (source 30–31). See `docs/seed_omni/models/diffusion_gemma.md`.
  - Packed encoder rows need `wide_varlen_attention`; `dyn_bsz` is refused without `canvas_batching: flat_seq_pack`; a sample costs `L + K*C`; images cannot pack; bf16 packed-vs-apart equivalence is not assertable (source 32–38).
  - Ulysses only under `flat_seq_pack` + `attn_dg_prefix`; collect on the `ulysses` mesh dimension, not the flattened `sp` (source 39).
  - LLaDA packed rows: count segments not rows, reduce aux loss after the per-sample division, SP via `reduce_sequence_parallel_loss` (source 46). `bidirectional_attention_mask` returns `None` for `veomni_flash_*` on packed or explicit-varlen inputs, while passing a 2D `attention_mask` through on unpacked inputs to preserve padding; sdpa/eager need `bidirectional_attention_mask` from `position_ids`, or a packed row attends across samples. Sequence parallelism is currently rejected by `llada_text_encoder.encode` (including LLaDA-V); vision towers default to sdpa (LLaDA-V also supports eager when explicitly requested).
