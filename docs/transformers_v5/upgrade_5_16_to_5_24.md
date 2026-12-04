# Upgrading the transformers pin: 5.16.1 → 5.24.1

The `transformers-stable` dependency group moved from `transformers==5.16.1` to
`transformers==5.24.1`. The driver was `muse_spark`, which first appears
upstream in 5.20.0 and is required for Muse Spark support; that alone would have
justified 5.20.2, and the repo chose 5.24.1 to stay on the newest stable release.

**5.23.0 is the breaking release in this range.** Everything before it is mostly
signature drift; the changes from 5.23.0 on restructure module trees and the
gradient-checkpointing boundary. Read the "5.23.0" section first.

## Final pin: 5.24.1

| Item | Value |
|---|---|
| transformers | `5.24.1` |
| huggingface-hub | `>=1.31.0,<2.0` (resolved 1.33.0) |
| tokenizers | unchanged (0.23.2 satisfies `>=0.23.1,<0.24.0`) |
| safetensors | unchanged (0.8.0 satisfies `>=0.8.0`) |
| torch | unchanged (2.11.0+cu130) |

The hub bound is narrower than transformers' own `>=1.31.0,<3.0` and is a
reproducibility choice, not a compatibility fix: hub 2.x works, it simply pulls
`httpx2` (the supported successor to `httpx`) and was not what this pin was
validated against. **pip-based Docker images bypass `uv.lock`**, so each of the
11 images that install transformers pins the hub bound explicitly. Compare the
two by file count, not by line count — three Ascend Dockerfiles also name the pin
in a comment:

```bash
grep -rln "transformers==5.24.1" docker/ | wc -l              # 11
grep -rln "huggingface-hub>=1.31.0,<2.0" docker/ | wc -l      # 11
```

## Version landmarks

Useful when deciding whether a narrower bump would do:

| Capability | First appears |
|---|---|
| `muse_spark` architecture | **5.20.0** (absent in 5.16–5.19) |
| `GradientCheckpointingLayer` wraps `forward` instead of `__call__` | **5.23.0** |
| Per-model `*CausalLMOutputWithPast` classes deleted | **5.23.0** |
| Thinker wrappers gain an intermediate `*ThinkerModel` | **5.23.0** |
| `past_key_values` → `cache` across outputs and forwards | 5.22.0 (deprecated, removed in 5.40) |
| Nested-package lookup in `use_kernel_func_from_hub_with_fallback` | **5.22.0** |

Two traps in the version list itself:
- **5.21.0 does not exist** as a GitHub tag; only 5.21.1 does.
- 5.20.2 uses `SubConfigSpec` for `sub_configs` while 5.22.2 and 5.24.1 reverted
  to plain config classes. `veomni/models/configuration_base.py` branches on
  `isinstance(value, type)`, which holds for 5.22+ and **fails for 5.20.x** —
  5.20.x is the least compatible of the candidates for this repo.

## Finding the drift

Measured baseline (CPU-only, before the GPU box was available). Both pass and
skip counts drift by a few between runs — collection depends on which optional
kernels are importable — so treat the **failure** counts as the signal:

| Suite | 5.16.1 | 5.24.1 before fixes | after fixes |
|---|---|---|---|
| `tests/models/` | 0 failed | 66 failed | 0 failed |
| `tests/seed_omni/` | 0 failed | 14 failed + 5 errors | 0 failed |
| `tests/ops/` | 0 failed | 1 failed + 1 error | 0 failed |

The naive count on 5.24.1 was 353 failures: a single import in
`veomni/utils/model_outputs.py` cascaded through every multimodal test. Fix that
first or every subsequent measurement is noise.

Two measurement notes worth reusing:
- Install the target transformers into a **separate directory and override
  `PYTHONPATH`** rather than mutating the venv. It makes before/after
  comparisons cheap and keeps the working tree clean.
- `tests/parallel/` and `tests/utils/` fail identically on 5.16.1 and 5.24.1 on
  a machine without a GPU (`RuntimeError: No NVIDIA driver`). The failure sets
  are byte-identical, so they are environment noise, not upgrade damage. Ignore
  them but do not silently drop them — verify the set is unchanged.

## 5.23.0: `GradientCheckpointingLayer` moved its checkpoint boundary

The most consequential change, and the only one that can degrade training
silently rather than fail a test.

```python
# transformers 5.24.1 modeling_layers.py
def __init_subclass__(cls, **kwargs):
    # We checkpoint `forward` instead of `__call__` so module hooks (e.g. FSDP2's) stay outside the checkpoint.
    # Otherwise they would run a second time when the backward pass recomputes the layer.
    forward = cls.forward
    ...
    cls.forward = forward_with_checkpointing
```

Measured with one `forward_pre_hook` on a checkpointed layer:

| Version | hook calls | recompute visible to module hooks |
|---|---|---|
| 5.16.1 | 1 → **2** after backward | **True** |
| 5.24.1 | 1 → 1 after backward | **False** |

**VeOmni's activation offload still works.** `veomni/distributed/async_offload.py`
patches `__call__`, which remains *outside* the new boundary, so
`async_save_on_cpu` still wraps the checkpointed call and captures its inputs.
Constraint 6a holds; the design comment in `async_offload.py` and
`test_async_offload_context_stays_outside_the_gradient_checkpoint_boundary` now
pin the observable half of that — the offload context packs the layer's hidden
states, and the layer really is recomputed on backward.

What that test cannot show, and the docstring says so: `_NoopSaveInputs` inside
the checkpoint and the leaf `Linear` both save the same tensor, so a packed
`(4, 8)` is recorded whether the offload context sits inside or outside the
boundary. The nesting is structural (`__call__` wraps `forward`'s checkpoint
wrapper); the memory consequence is measured by
`test_async_offload_accelerator_gradient_parity_and_peak_memory` instead.

**What did break** were tests that observed recomputation through a hook on the
checkpointed module. Two files were affected (`test_minimax_h3_packing.py` and
`test_minimax_h3_image.py`, four hooks in total). The fix is to hook a module
*inside* the block — MiniMax H3 uses `blocks[i].adaln_proj` — which still sees
the replay.

## 5.23.0: output classes and thinker module trees

### Deleted `*CausalLMOutputWithPast` classes

qwen2_vl, qwen2_5_vl, qwen3_vl, qwen2_5_omni and qwen3_omni_moe lost their
per-model output dataclasses in favour of generic `Multimodal*OutputWithPast`
bases. None of the generic bases carry `rope_deltas`.
`veomni/utils/model_outputs.py` now defines these five classes locally (plus
`Qwen3VLMoeCausalLMOutputWithPast`, whose upstream class survives but was
re-parented onto a base without `rope_deltas`). Import them from there, never
from `transformers.models.<m>`. Defining them in that module rather than each
modeling file keeps the import acyclic and preserves the `WithLogProbs` mixin
subclasses unchanged.

### Intermediate `*ThinkerModel`

`audio_tower` / `visual` / `language_model` moved out of
`Qwen2_5OmniThinkerForConditionalGeneration` and
`Qwen3OmniMoeThinkerForConditionalGeneration` into a new `*ThinkerModel`, so
parameter names became `model.<tower>.*` and `model.language_model.*`.

Upstream does describe this rename, in `transformers/conversion_mapping.py`
(`PrefixChange(prefix_to_remove="thinker")` plus
`WeightRenaming(r"^model(?!\.(language_model|visual|audio_tower))", "model.language_model")`
for `Qwen2_5OmniThinkerForConditionalGeneration`), but that lives in HF's own
loader and never runs on VeOmni's `load_model_weights` path. VeOmni therefore
adds `_checkpoint_conversion_mapping` to apply the same rename itself.

Its last entry is deliberately a catch-all rather than one pattern per backbone
child. Enumerating `layers.` / `embed_tokens.` / `norm.` covers today's three
children and silently drops any child a future transformers adds, which is the
same class of bug the enumerated form was introduced to fix.

The lookahead must exclude **all three** already-nested names, not just
`language_model` — at the outer level:

```
r"^thinker\.model\.(?!language_model\.|audio_tower\.|visual\.)": "thinker.model.language_model."
```

and at the thinker level, where there is no `thinker.` prefix:

```
r"^model\.(?!language_model\.|audio_tower\.|visual\.)": "model.language_model."
```

`_convert_weight_key` applies the first matching pattern without checking whether
the key is already in the new spelling, so a lookahead that forgets a tower
rewrites it (`thinker.model.audio_tower.*` → `thinker.model.language_model.audio_tower.*`),
which matches no parameter and is dropped with a log line. A checkpoint written by
this very version then reloads its towers at random. Both spellings are pinned by
tests: `..._hf_export_keeps_every_released_key` for the old one and
`..._conversion_mapping_leaves_current_keys_alone` for the new one.

**That mapping belongs on the outer `*ForConditionalGeneration`, not the thinker.**
The outer class is what `build_foundation_model()` instantiates and what
`load_model_weights()` receives, and its keys carry the `thinker.` prefix; a
mapping declared only on the thinker class never fires. `weights.py` logs missing
keys rather than raising, so getting this wrong loads a mostly-random model
silently. `veomni/models/checkpoint/weights.py` applies the mapping through
`_convert_weight_key`, which takes the first matching pattern.

`rope_deltas` moved onto the inner model; the outer class exposes it as a
property that tolerates being touched before `self.model` exists, because
`nn.Module.__setattr__` can reach it during construction.

### Vision rotary became a `(cos, sin)` pair

`Qwen2_5_VisionRotaryEmbedding` used to return raw angles that attention turned
into `cos`/`sin`; it now returns the pair directly, with the `cat([freq, freq])`
duplication already applied. Verified numerically equivalent before the change
(same `inv_freq`, same output shape, bit-exact tables) — only *where* the math
happens moved. The encoder's window permutation and SP slicing now map over both
tables.

The deprecated `rot_pos_emb` helper keeps returning raw angles so its contract is
unchanged.

### Processor kwargs moved to top level

`seconds_per_chunk`, `position_id_per_seconds` and `use_audio_in_video` are now
top-level processor kwargs; passing them inside `videos_kwargs` is deprecated and
removed in 5.29. Both omni processors accept either location and fall back to the
documented defaults.

## Other contract changes

| Change | VeOmni response |
|---|---|
| GLM-MoE-DSA `layer_types` value `deepseek_sparse_attention` → `indexed_attention` | mask mapping key updated to match the new config default |
| `GlmMoeDsaPreTrainedModel` and `DeepseekV3PreTrainedModel` added `"gate.weight"` to `_keep_in_fp32_modules_strict` (and `dtype=torch.float32` on `TopkRouter` weights) | ported to both modeling files; `GlmMoeDsaIndexer.forward` also keeps `weights` in FP32 on the `eager` backend (preserving `q.dtype` for cuDNN), restoring bitwise parity in `test_low_precision_oracle.py` |
| `MiniMaxM3VL3DRotaryEmbedding` split into `MiniMaxM3VLRotaryEmbedding` + `MiniMaxM3VLVisionRotaryEmbedding` | tests rebuild the vision reference from a minimal config; the VeOmni class is unchanged and was verified bit-exact against it |
| `compute_default_rope_parameters` dropped its positional `device` | 45 references across 21 `modeling_*.py` files, but only one *calls* it positionally: bagel's rope override (`seed_omni/modules/bagel/qwen2_mot/modeling.py`), which now moves the table explicitly with `.to(device)`. The rest either define it, pass it as `rope_init_fn`, or call it by keyword |
| `KimiDynamicCache` base now reads `self.layers` from `Cache` properties | six properties (`is_sliding`, `is_linear`, `is_dummy`, `is_initialized`, `is_croppable`, `batch_size`) overridden from `layer_types` / flat lists, since this cache deliberately keeps flat per-layer lists and never calls the base `__init__` |
| `apply_multimodal_rotary_pos_emb` deleted | rope test rebuilds the reference from `Qwen2VLRotaryEmbedding`'s remix (`cat([m[i % 3] ...])`) + the generic `apply_rotary_pos_emb`, so it stays a parity check rather than a copied implementation |
| `ALL_ATTENTION_FUNCTIONS` dropped the `paged\|sdpa` entries | no VeOmni code path referenced them; `flash_attention_2/3/4`, `flex_attention`, `sdpa` and `paged\|eager` all remain in 5.24.1 |

### `mrope_section * 2` is repetition, not doubling

Worth stating explicitly because it is easy to get wrong when rebuilding the
mrope reference: the section tuple is **repeated**
(`(4, 2, 2)` → `(4, 2, 2, 4, 2, 2)`), not scaled element-wise
(`(8, 4, 4)`). The latter produces different chunk boundaries and a large
numeric mismatch that looks like a deeper bug.

## FLA becomes active for GatedDeltaNet (5.22.0)

transformers 5.22.0 added a second resolution step to
`use_kernel_func_from_hub_with_fallback`: after trying
`package.<internal_path>.<func>`, it now also imports `package.<internal_path>`
and does `getattr`. With `fla` installed, `torch_chunk_gated_delta_rule` now
binds `fla.ops.gated_delta_rule.chunk_gated_delta_rule`, where 5.16 silently kept
the torch reference (the root package does not export it).

This is a **behavior change, not just a test issue**: GatedDeltaNet models
execute a different kernel after the bump. On a machine without Triton, FLA
0.4.1 raises `AttributeError: module 'torch.cpu' has no attribute 'device'`.

Parity tests compare against the pure-torch reference rather than whatever the
environment happened to bind, so they run on CPU and accelerators alike:
`tests/tools/gdn_reference.py` exposes `torch_gdn_reference()` — the undecorated
implementation on `__wrapped__` — and `pin_hf_gdn_module_globals()`, which writes
it back into the modeling module's globals via `monkeypatch`. That indirection
matters: the layer's `forward` resolves the name from module globals on each
call, so assigning it on the *instance* pins nothing.

Verified on 8×H20 against the torch reference: the eager kernel matches to
1.5e-8, while the FLA binding differs by ~4e-4 at float32 (above
`EAGER_ATOL = 1e-6`, which is why comparing against it is not a parity test).
The GDN forward itself is therefore *not* bitwise against HF's torch path; the
`qwen3_5` / `qwen3_5_moe` parity tests use the documented 1e-6 close bound,
while their full-attention counterparts remain bitwise.

## Known follow-ups

- **GPU verification: done on 8×H20 (driver 535, CUDA 13.0, torch 2.11.0+cu130).**
  Covered: FLA vs torch parity for GatedDeltaNet, the activation-offload
  checkpoint-boundary test, `tests/parallel/`, `tests/distributed/`, the HF
  export/load round trip for both omni families on disk, and the offload peak
  memory comparison below. Still unverified: real multi-rank FSDP2 / SP / EP
  training runs.

  Activation offload peak allocated memory, 8 checkpointed blocks × hidden 512,
  512 tokens, bf16, measured identically on `main` (transformers 5.16.1) and on
  this branch (5.24.1):

  | checkpointing | no offload | offload | saved |
  |---|---|---|---|
  | off | 106.0 MiB | 38.5 MiB | 63.7% |
  | on | 38.5 MiB | 37.5 MiB | 2.6% |

  The two versions agree byte for byte, so the inward move of the checkpoint
  boundary did not change what offload holds. Note the shape of the result: once
  gradient checkpointing is on, activations are already gone and offload's
  remaining job is the checkpoint's own saved input, so the saving is small.
  A regression would push the "on" row back toward the 106 MiB line.
- **Test-order fragility (pre-existing).** Running `tests/ops/` and
  `tests/models/` in one pytest invocation can leave
  `torch.backends.cudnn` flags frozen via
  `torch.use_deterministic_algorithms`, which makes later
  `test_qwen_image_precision.py` setups error with "not allowed to set
  torch.backends.cudnn flags". It reproduces on 5.16.1 too, so it is not
  upgrade damage; it is recorded here because it will be seen during the
  upgrade verification and should not be misattributed.
- **`tests/data/` and `tests/lora/` carry 8 pre-existing failures** under this
  environment: 5 in `test_token_meter.py` (CUDA re-init in a forked subprocess),
  `tests/lora/test_dense_mlp_lora.py::test_mlp_lora_refuses_the_quantizing_row`
  (message text drifted from the asserted regex),
  `test_process_classification_example_whitespace_with_real_qwen3_tokenizer` and
  `test_vlm_data_process.py::test_vlm_processor_comparison[qwen3_5]`. All eight
  reproduce on `main` with transformers 5.16.1, so they are not upgrade damage.
  The 10 `test_qwen3_omni_offline_av` **errors** that *were* upgrade damage are
  fixed.
- **Thirteen more pre-existing failures**, each reproduced on `main` under 5.16.1
  rather than assumed: `tests/checkpoints/test_trainer_saveload.py` (7,
  `init_device` set without FSDP), `tests/utils/test_model_loader.py` (2, same
  cause), `tests/models/diffusers/test_minimax_h3_image.py` (3, FSDP2 assigning
  a CPU gradient to a CUDA tensor), and `tests/ops/kv_round/test_kv_round.py`
  (1, pre-existing tolerance drift on H20). None touch code this branch changes.

  Per-file totals for the full tree — the granularity CI uses, since it selects
  tests by workflow path rather than running everything in one process:

  | | count |
  |---|---|
  | test files | 314 |
  | passed | 6724 |
  | failed | 21 |
  | errors | 0 |
  | skipped | 366 |

  All 21 failures are the pre-existing ones listed above.
- **`tests/ops/attention/` (78 cases), `test_models_patch.py` and the
  `qwen_image_precision` / `hunyuanvideo15` suites pass individually and fail in
  one combined invocation.** This is the pre-existing order pollution described
  above, not upgrade damage; per-file runs are green.
- **Muse Spark support itself is not part of this change.** The pin makes
  `muse_spark` importable and the checkpoint loadable; wiring it into SeedOmni
  as split modules is separate work.
