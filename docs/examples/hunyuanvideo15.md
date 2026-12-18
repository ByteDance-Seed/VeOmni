# HunyuanVideo 1.5: native 480p T2V

This integration connects the native Tencent backbone and frozen conditions to
`tasks/train_dit.py`. Validation includes CPU structural/numerical checks,
GPU/NPU backbone tests, and a historical eight-rank, 100-step real-weight
Tom-and-Jerry training comparison. **Pretrained source numerical equivalence,
long-run convergence, and fresh-process checkpoint resume equivalence remain
unverified**. Real-data training requires the complete pretrained components.

## Implementation and boundary

- Source: [Tencent-Hunyuan/HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5),
  revision `60783e704160023913bee78f0b470036d393d4dfa`; VeOmni base `24d1ddf`.
- Backbone: 480p T2V base, 32 latent channels, 65 concatenated input channels,
  54 double-stream blocks, 8,326,608,160 parameters.
- Native parameter names/layouts are retained. The production meta-model has
  1793 matching state entries. No converter or checkpoint rename is needed
  based on this schema comparison. Official transformer weights have also been
  loaded for accelerator training; pretrained source output equivalence still
  requires separate verification.
- Dense PyTorch SDPA replaces the source's CUDA attention imports. The native
  `flash` config label selects dense SDPA here. Sparse/SSTA and sequence
  parallelism are rejected; use `ulysses_size: 1`.
  The backbone config owns its ops selection and defaults to `sdpa`.
  `model.ops_implementation.attn_implementation` accepts `sdpa`, `veomni_sdpa`,
  and the existing `eager` label; all use native dense SDPA. Other framework
  attention backends are rejected during construction. The frozen condition
  wrapper leaves attention selection to its individual encoders.
- Frozen native VAE, Qwen text encoder and Glyph ByT5 provide conditions.
  The Transformers encoders are reused without modifying their modeling code.
  T2V does not execute the vision encoder, but its backbone projection parameters
  remain present to preserve checkpoint compatibility.
- VAE posterior sampling, log-normal timestep sampling, shift 3, and velocity
  target `noise - latents` follow the source training path. The conditioning
  generator is captured by `DiTModelRuntime.extra_state()`.
- AdamW is an explicit VeOmni example choice, not a claim of reproducing the
  official Muon optimizer trajectory. Frozen text runs in fp16, VAE in fp32,
  and trainable inputs in bf16. `model.condition_model_cfg.condition_dtype`
  controls the returned training inputs (default `bfloat16`), independently of
  the frozen encoders' dtypes. The older condition-config `dtype` key remains
  an input alias. Python callers may pass either a string such as `"bfloat16"`
  or a `torch.dtype` such as `torch.bfloat16` to either key; configuration
  loading normalizes these values to strings for JSON serialization.
  Model mixed precision is owned by FSDP2.
  The unused T2V vision projection is frozen while retaining all checkpoint keys.
- Native block activation checkpointing is supported. FSDP2 uses the generic
  runtime; no ExtraParallel plan is introduced. The historical comparison used
  eight-rank FSDP2 with sequence parallelism disabled.
- This initial path supports online training. I2V, distillation, super-resolution,
  sparse attention, condition caches, and a generation pipeline are outside its
  validated scope. Do not use `offline_training` or `offline_embedding`.

The model family follows the two-model DiT layout:

```text
hunyuanvideo15/
  hunyuanvideo15_transformer/   # config, model, and native transformer modules
    native/byt5.py             # trainable ByT5Mapper projection
  hunyuanvideo15_condition/     # config, frozen model, and conditioning helpers
    native/                   # VAE, text encoder, and Glyph ByT5 loader
```

Each subpackage registers its own config and model at import time. The registry
keys remain `HunyuanVideo15Model` and `HunyuanVideo15ConditionModel`; module
relocation does not add a parameter prefix or change checkpoint tensor layouts.

## Required local assets

Use the native repository's checkpoint layout, not a Diffusers-converted model:

```text
HunyuanVideo-1.5/
  config.json
  transformer/480p_t2v/     # original config and full safetensors weights
  vae/                     # original config and full weights
  text_encoder/
    llm/                   # official Qwen encoder, tokenizer and configs
    byt5-small/            # base ByT5 model and tokenizer
    Glyph-SDXL-v2/
      assets/color_idx.json
      assets/multilingual_10-lang_idx.json
      checkpoints/byt5_model.pt
```

No component is automatically downloaded by this integration. Missing components
fail explicitly. The native glyph loader uses the source's documented
`module.text_tower.encoder.` extraction and strict encoder loading.
Unquoted captions get the source's zero ByT5 states and zero validity mask;
quoted strings are encoded, never silently discarded.

## Prepare Tom-and-Jerry

Download the original
[dataset](https://huggingface.co/datasets/Wild-Heart/Tom-and-Jerry-VideoGeneration-Dataset),
including `captions.txt`, `videos.txt`, and the referenced videos. Then, from
the VeOmni repository root:

```bash
python scripts/multimodal/convert_data/tom-and-jerry.py \
  --dataset_path "$DATASET_ROOT" \
  --output_dir "$PREPARED_DATA"
```

The existing converter writes Parquet shards with `prompt`, `video_bytes`, and
`source` columns. Each row contains the caption and video bytes consumed by the
existing Tom-and-Jerry preprocessor; no JSONL manifest or model-specific
converter is needed. Set `PREPARED_DATA` to the output directory (the example
config defaults to `Tom-and-Jerry-VideoGeneration-Dataset-parquet`).

The example reuses `dit_online` and the existing Tom-and-Jerry preprocessor.
It selects 33 frames with the existing uniform sampling rules, aligns to 4n+1,
resizes/crops to 480 x 832, and normalizes to [-1,1]. The example leaves
`video_min_pixels` and `video_max_pixels` unset so the decoder preserves spatial
resolution until this single aspect-preserving resize and center crop. The fixed frame limit
takes precedence over the fps budget; it does not restore motion absent from
the source video. Captions remain paired with their original videos.
These short clips are an integration workload, not a reproduction of a
long-video production training recipe.

## Training and resume

Activate the chosen VeOmni accelerator environment and its device runtime first.
Set `MODEL_ROOT`, `PREPARED_DATA`, `RUN_DIR`, and `NPROC_PER_NODE` for that
environment. Start with a topology that has enough memory for the full 8.33B model,
its optimizer, frozen encoders and video activations; a one-rank run is not a
promise that it fits one card. Dense attention is expensive at this resolution.
Device availability and memory must be checked before launch.

```bash
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  tasks/train_dit.py configs/dit/hunyuanvideo15_t2v.yaml \
  --model.model_path "$MODEL_ROOT/transformer/480p_t2v" \
  --model.condition_model_path "$MODEL_ROOT" \
  --data.train_path "$PREPARED_DATA" \
  --train.global_batch_size "${NPROC_PER_NODE:-1}" \
  --train.checkpoint.output_dir "$RUN_DIR"
```

> **Note.** `configs/dit/hunyuanvideo15_t2v.yaml` sets `fsdp_mode: fsdp2` with `init_device: meta`,
> which need more than one rank. With the default `NPROC_PER_NODE` of 1 the job has one rank and
> stops before training starts. A one-rank run repeats the same command, adding the settings from
> [Single-rank runs](../usage/arguments.md#single-rank-runs):

```bash
  --model.accelerator.init_device cuda \
  --model.accelerator.fsdp_config.fsdp_mode ddp \
  --model.accelerator.fsdp_config.mixed_precision.enable false
```

The example keeps sample order with `data.dataloader.shuffle: false`, runs four
steps and checkpoints every two steps. To check resume,
repeat the same command in a **new process**, adding:

```bash
--train.checkpoint.load_path "$RUN_DIR/checkpoints/global_step_2" \
--train.checkpoint.output_dir "$RESUMED_RUN_DIR"
```

Compare steps 3 and 4 against the uninterrupted run: batch identity, losses,
parameters, optimizer/scheduler, global step, rank-local data cursor and RNG.
Use [the checkpoint guide](../usage/checkpoint.md) for the runtime-owned layout.
A weight reload or a condition-generator unit test is not this trainer test.

## Verification and remaining evidence

Run the focused tests without downloading model weights. Accelerator cases run
on the available CUDA GPU or NPU and otherwise skip. They cover fp32/bf16,
activation checkpointing on/off, CPU output parity, finite nonzero gradients,
two AdamW updates, and condition-generator RNG replay. CUDA fp32 parity disables
TF32 in the test only to compare the same arithmetic precision:

```bash
PYTHONPATH=. python -m pytest -q \
  tests/models/diffusers/test_hunyuanvideo15.py \
  tests/data/test_hunyuanvideo15_data.py \
  tests/models/base/test_auto_registry.py -k hunyuanvideo15
make quality
```

For the optional source comparison, check out the pinned revision separately and
set `HUNYUANVIDEO15_SOURCE` to its root before the same test command. That test
loads the original modeling and attention function bodies, substitutes only
external launch/import plumbing, and uses the source's uncompiled dense
FlexAttention reference on CPU. No CUDA/SP execution is implied.

The focused suite passed 20 tests in 48.72 seconds, including the optional
source comparison and four NPU cases (fp32/bf16, activation checkpointing on/off).
Each NPU case checks CPU output parity, finite nonzero gradients, two AdamW
updates, and condition-generator RNG replay. CPU bf16 uses autocast for the
float32 timestep embedding. Nonzero test linear weights exercise attention and
gates; the native zero output initializer could otherwise hide numerical errors.
Production initialization is unchanged.

Review regression checks also compare broadcast key masks against pairwise
attention masks for both outputs and gradients, including invalid queries,
fully masked samples, using the SDPA math backend. This integration uses
bidirectional attention; its native attention helper has no causal mode.
The caller retains a `[B,1,1,L]`
key mask and zeroes invalid query outputs. On NPU, CANN requires the query
dimension, so the caller passes a `[B,1,L,L]` zero-stride `expand` view backed by
the same `B*L` mask elements. NPU fp32/bf16 tests verify this storage property
and CPU parity for outputs and gradients. This does not guarantee linear mask
storage inside the attention backend.

VAE regressions cover normal, exceptional and nested slicing/tiling contexts.
A real two-process CPU/Gloo test compares tiled decoding with serial decoding,
including idle ranks, uneven tile assignments, a batch of two, four output
channels, and fp32/bf16 autocast. Optional tile parallelism requires an initialized
VeOmni SP mesh; all SP ranks must call decode, and only SP rank zero receives
the reconstructed video.

On 2026-10-20, after the CANN mask-shape fix, the combined model/data/registry
suite passed 32 tests on NPU (74.23 seconds) and 30 on an A100 (15.76 seconds).
The source-reference and full-NPU opt-in tests were skipped on both hosts;
the two NPU-specific mask-view cases also skipped on CUDA. All four accelerator
precision/checkpointing cases passed on each backend. NPU-to-CPU maximum output
errors were 1.70e-4 in fp32 and 3.91e-3 in bf16. The earlier A100 review-fix run
measured 8.34e-7 in fp32 and 3.91e-3 in bf16. Both precisions on each backend
produced decreasing losses over two AdamW updates. The CPU-only model suite
previously passed 20 tests; its accelerator and opt-in cases skipped.

Before the latest review fixes, with upstream `3089331` and bidirectional attention, the focused suite passed
34 tests on NPU (two opt-in cases skipped), 32 on an A100 (four NPU-specific
or opt-in cases skipped), and 27 on CPU (nine accelerator or opt-in cases
skipped). Registration now uses `veomni.models.registry`, and
the registry check lives in `tests/models/base/test_auto_registry.py`.
This includes real two-rank FSDP2/BF16 checkpoint regressions on GPU/NPU and CPU
regressions for both RoPE table-dtype transitions. PR review subsequently exposed
gradient drift despite matching saved-tensor metadata: converting BF16-rounded
tables back to FP32 cannot recover their original values. Per-forward
`RotaryTables` leaves now keep the original FP32 constants outside FSDP input
casting, so both passes use identical values. The strengthened A100 and Ascend regressions
covers double- and single-stream blocks and compares predictions and every
gradient exactly (`rtol=0, atol=0`) with checkpointing disabled.

Random initialization with `init_device: meta` uses the adapter's native
`_init_weights` recipes on parameter-bearing leaves. These restore zero output,
modulation and condition embeddings, patch Xavier/zero-channel initialization,
timestep normal weights, and PyTorch defaults for other layers. Container-only
hooks are insufficient under Transformers 5.16. CPU regressions discard and
NaN-poison all constructor values before invoking the actual trainer
materialization path for both text projections and both block types. Existing
pretrained loading is checked tensor-for-tensor before any manual state reload.
Partial-checkpoint tests also preserve every supplied tensor while initializing
missing weights or biases according to the same native rules.

The latest review-fix run (2026-10-22) passed 26 focused CPU tests (nine
accelerator or opt-in skips), 31 focused A100 tests (four NPU or opt-in skips),
and 33 focused Atlas A3 training products tests (two opt-in skips). Both accelerator runs
include the exact two-rank gradient comparison. The NPU run verified commit
`593d28f` in an isolated snapshot on Computing-Lab container `80.5.27.194`,
using driver 26.2.rc1.b081 and the shared CANN 9.2.0 B020 runtime. These
environments used PyTorch 2.10.0 and Transformers 5.16.1 (the pin has since moved
to 5.24.1; these runs were not repeated). The pinned-source
comparison and full 8.33B NPU test were not enabled in this review-fix run.

An additional NPU probe materialized meta parameters directly onto the NPU for
both text projections and both block types. It verified native zero weights,
condition-channel zeros and RMSNorm ones, then completed two BF16 SGD updates
with finite gradients and changed output-projection weights for each projection.

The shared registry, gradient-checkpointing, DiT microbatch and resume suites
also passed 373 tests with one hardware-dependent skip. These shared tests do
not establish full pretrained HunyuanVideo trainer resume equivalence.

On Atlas A3 training products, the full 8.33B/54-layer backbone also completed bf16 forward,
backward and two SGD updates with activation checkpointing. Peak allocated tensor
memory was 31.07 GiB. Latents were only [1,32,2,4,4], text had 8 tokens and ByT5
had 4 tokens; weights and conditions were random. This does not establish memory
requirements for 480p video, full AdamW, frozen encoders or FSDP2 training.
The opt-in test needs at least 40 GiB free on the selected device:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 HUNYUANVIDEO15_FULL_NPU=1 PYTHONPATH=. \
  python -m pytest tests/models/diffusers/test_hunyuanvideo15.py -k full_backbone_npu -q -s
```

The validation environment used torch/torch-npu 2.10.0 and CANN 9.2.0 B020.
The test account initially lacked access to the device nodes; an authorized
process with their owning group resolved it. Check device-node permissions and
runtime initialization before treating an unavailable device as a model failure.

Evidence obtained during onboarding:

| Check | Result |
|---|---|
| Registry/config and current training YAML | Passed |
| Tiny model forward/backward and AdamW update | Passed, with and without activation checkpointing |
| Tiny strict model serialization/reload | Passed, including the VeOmni loader with a one-rank CPU Gloo group |
| Source tiny output / gradients | Max absolute error 0 / 1.46e-11, fp32, nonzero test weights; masked text and ByT5 included |
| NPU tiny CPU parity | Max output absolute error 1.70e-4 (fp32), 3.91e-3 (bf16); checkpointing on/off |
| NPU full backbone | Two bf16 SGD updates, finite nonzero gradients, changed parameters; 31.07 GiB peak allocated |
| Source production state schema | 1793 matching keys/shapes/dtypes on meta |
| Condition RNG/runtime hook | Next noise, timestep and target reproduce exactly |
| Native tiny VAE encode/reload | Passed; random initialization only |
| Real dataset preparation | 6092 aligned pairs; revision `fc9066b00cb690f44779c5202572b8e052b5cced2` |
| Real video decode/preprocess | Caption preserved; [1,3,33,480,832], range [-1,1] |
| Official pretrained transformer loading | Subsequently validated with the 8.33B/1793-tensor checkpoint on NPU; pretrained source numerical parity remains unverified |
| Real-data trainer run | Subsequently completed a deterministic 100-step, eight-rank BF16 comparison with Tom-and-Jerry and real weights on GPU/NPU; this establishes short-run execution, not convergence |
| Fresh-process DCP equivalence | Still pending; successful checkpoint writes and RNG-hook tests do not establish optimizer/data-cursor resume equivalence |
| Multi-device/kernel performance | Not benchmarked |

Source comparison tolerances are declared before execution: output
`atol=2e-5, rtol=2e-5`; gradients `atol=2e-5, rtol=2e-4`.
Reported relative error uses `abs(reference).clamp_min(1e-8)` as denominator.
The small random-weight comparison does not prove pretrained full-model parity.

NPU-to-CPU output tolerances are fp32 `atol=2e-4, rtol=2e-3` and bf16
`atol=1e-2, rtol=5e-2`. NPU gradient finiteness and updates are checked;
full-model pretrained numerical parity and optimizer resume remain unverified.

The deterministic 100-step comparison fixes input order, seed, VAE posterior
noise, diffusion noise and timestep, with cuDNN SDPA disabled in the external
GPU comparison harness. The loss and gradient-norm summary and the precision
plot are kept in the
[PR #1319](https://github.com/ByteDance-Seed/VeOmni/pull/1319) description rather
than duplicated here; they are the historical pre-review measurements, not a
rerun of the optimized mask. They show close loss trajectories and a remaining
gradient-norm difference; they do not establish gradient equivalence or long-run
convergence.

## Source provenance and licenses

The source-derived components retain their original Tencent headers and a
prominent VeOmni modification notice. The full
[Tencent Hunyuan Community License Agreement](../licenses/hunyuanvideo15/LICENSE.txt)
and [distribution and third-party notices](../licenses/hunyuanvideo15/NOTICE.txt)
live under `docs/licenses/hunyuanvideo15/` and are included as license files in
source distributions and wheels. They are retained in full because the upstream
agreement's distribution section requires a copy of the agreement and a Notice
text file. Moving them out of the model package does not relicense the native
code under the repository's Apache-2.0 license.

The source revision is `60783e704160023913bee78f0b470036d393d4dfa` in
[Tencent-Hunyuan/HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/tree/60783e704160023913bee78f0b470036d393d4dfa).
Paths in the right column are relative to `veomni/models/diffusers/hunyuanvideo15/`:

| Upstream source | VeOmni location |
| --- | --- |
| `hyvideo/models/transformers/hunyuanvideo_1_5_transformer.py` | `hunyuanvideo15_transformer/native/transformer.py` |
| `hyvideo/models/transformers/modules/{activation,norm,embed,posemb,mlp,modulate}_layers.py` and `token_refiner.py` | `hunyuanvideo15_transformer/native/modules/` |
| `hyvideo/models/text_encoders/__init__.py` | `hunyuanvideo15_condition/native/text_encoder.py` |
| `hyvideo/models/text_encoders/byT5/__init__.py` (`ByT5Mapper`) | `hunyuanvideo15_transformer/native/byt5.py` |
| `hyvideo/models/text_encoders/byT5/__init__.py` (frozen encoder loading) | `hunyuanvideo15_condition/native/glyph_encoder.py` |
| `hyvideo/models/autoencoders/hunyuanvideo_15_vae.py` | `hunyuanvideo15_condition/native/vae.py` |

The native transformer uses `nn.Module` while the VeOmni adapter owns HF metadata;
official parameter names are retained without a wrapper prefix. Source CUDA/SP,
LoRA and save/load wrappers are omitted. Dense SDPA uses broadcast key masks and
zeroed invalid queries. Blocks follow Transformers' `GradientCheckpointingLayer`
contract; per-forward `RotaryTables` preserve FP32 constants across FSDP2 casting
and recomputation, and native initialization is restored after meta materialization.
Standard tuple utilities replace `hyvideo.commons`. Frozen loading stays local,
and glyph checkpoints use `weights_only=True`. VAE imports use VeOmni parallel
state; the training example leaves tile parallelism disabled, while the optional
tile decoder uses current SP interfaces, rank-independent padding and restoring
slicing/tiling contexts. Formatting and unused imports follow repository style.
The adapter, condition orchestration and tests are VeOmni integration code;
dataset preparation reuses the existing repository converter.

The optional source-reference test executes pinned upstream bodies with external
import/launch dependencies isolated, comparing random-weight FP32 outputs and
gradients and the full meta parameter schema. This does not establish pretrained
source numerical equivalence or fresh-process trainer checkpoint equivalence.
