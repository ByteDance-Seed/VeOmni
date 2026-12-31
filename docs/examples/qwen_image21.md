# Qwen-Image 2.1 fine-tuning

This integration trains the base [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
7B diffusion transformer. Qwen3-VL and the RGBA VAE remain frozen. It supports
text-to-image and image-editing supervision, online encoding, and cached offline
training through `tasks/train_dit.py`. It is not a reproduction of an unpublished
Qwen training recipe, and does not implement reinforcement learning or Turbo distillation.

The native VeOmni DiT follows the
[DiffSynth-Studio Qwen-Image 2.1 architecture](https://github.com/modelscope/DiffSynth-Studio/blob/08fdc0da8f41426885d9432e9007e6e460a4c30d/diffsynth/models/qwen_image_21_dit.py).
Its single-stream blocks process the joint sequence and share one timestep
modulation projection. Frozen condition encoding calls Qwen3-VL and the RGBA
VAE directly, following the stages in the
[DiffSynth-Studio pipeline](https://github.com/modelscope/DiffSynth-Studio/blob/08fdc0da8f41426885d9432e9007e6e460a4c30d/diffsynth/pipelines/qwen_image_21.py).

## Environment and weights

The frozen RGBA encoder uses the single-frame path from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/blob/08fdc0da8f41426885d9432e9007e6e460a4c30d/diffsynth/models/qwen_image_21_vae.py) and reads the released VAE safetensors directly. The Parquet cache stores raw encoder moments as before. Diffusers 0.41 is only needed in a separate environment for optional upstream numerical comparisons.

The project pins Diffusers 0.37.0 and Transformers 5.24.1.

```bash
uv sync --extra npu_aarch64 --dev  # Ascend ARM; use npu for x86, gpu for NVIDIA
source .venv/bin/activate
```

On Ascend, first source the `set_env.sh` from your installed CANN toolkit.
Download the complete base snapshot and retain its directory layout:

```text
Qwen-Image-2.1/
  transformer/   # config.json and both safetensors shards
  text_encoder/  # Qwen3-VL weights and config
  processor/     # tokenizer, image processor and chat template
  vae/           # 4-channel RGBA VAE, 64-channel latents
  model_index.json
```

`model.model_path` points to `transformer/`; `model.config_path` points to its
`config.json` or the matching [7B model config](../../configs/model_configs/qwen_image21/qwen_image21_7b.json)
in VeOmni. `model.condition_model_path` points to the snapshot root. All
components must come from the same snapshot. The transformer keeps the upstream
parameter names and saves an upstream-compatible Diffusers transformer config.

Model type names follow `qwen_image`: `QwenImage21Transformer2DModel` for the
transformer and `QwenImage21ConditionModel` for the condition model. Python package
names remain `qwen_image21_transformer` and `qwen_image21_condition`. When reusing
older configs or checkpoints, update their `model_type` and any explicit
`condition_model_type` fields to these class names.

## Data

Use JSONL records with a prompt and a target image. Relative image paths are
resolved under `data.mm_configs.data_dir`:

```json
{"prompt": "A red paper boat on transparent background", "target_image": "boat.png"}
```

For editing, provide one or more reference images and the desired target:

```json
{"prompt": "Change the boat to blue", "source_images": ["red_boat.png"], "target_image": "blue_boat.png"}
```

Select `data.source_name: Qwen-Image-2.1-Edit` and
`model.condition_model_cfg.enable_edit: true` for edit data. Apply both settings
in the embedding and offline stages too. Text-to-image uses `Qwen-Image-2.1`
and `enable_edit: false`. A run uses one of these two data layouts.

Use `qwen_image21_online` to preserve alpha when loading files or encoded image
bytes. The condition model resizes and center-crops each target and reference
using the DiffSynth training dataset geometry. It then resizes the prepared
references with Lanczos to approximately the target area, rounding each dimension
to a multiple of 32. The released processor requires at least 65,536 reference
pixels (256 x 256 for a square), so small targets can have larger reference grids.
If the processor changes the reference token count after resizing, adjust the
reference aspect ratio or target resolution so the Qwen3-VL slots match the VAE.
The VAE receives RGBA, and Qwen3-VL receives references composited over white.
The prompt encoder masks excess user text before the forward pass and reads the
last layer before final normalization. It keeps the system and role tokens, the
reference labels and image slots, and the assistant suffix. A sample whose fixed
tokens already exceed the rotary position budget raises an error. If you set
`data.mm_configs.max_image_nums`, count every reference plus the target image.
As in DiffSynth, the encoder receives the original token positions and the
attention mask. Filtering the hidden states afterward preserves the reference
position encoding, so the encoder still processes the original input length.

## Online fine-tuning

The default uses the DiffSynth full-training example's dynamic resolution with
a 1,048,576-pixel cap. For a fixed 512 x 512 crop, set both `height` and `width`
under `model.condition_model_cfg` in the YAML.
Set `data.mm_configs.data_dir` to your image directory in the YAML. For online
training, adjust the remaining paths in this command.

```bash
MODEL=/path/to/Qwen-Image-2.1
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 NNODES=1 \
  bash train.sh tasks/train_dit.py configs/dit/qwen_image21_sft.yaml \
  --model.model_path "$MODEL/transformer" \
  --model.config_path "$MODEL/transformer/config.json" \
  --model.condition_model_path "$MODEL" \
  --data.train_path /path/to/train.jsonl
```

The example uses FSDP2, BF16 computation with FP32 gradient reduction, gradient
checkpointing, micro batch size 1, and global batch size 8. Both the frozen
encoders and training state consume accelerator memory in online mode.

### Attention LoRA

Use `configs/dit/qwen_image21_lora.yaml` in the online training command above
with `NPROC_PER_NODE=1` and without the eight-device visibility override.
The preset uses 512 x 512 text-to-image crops and trains adapters on the four
attention projections per DiT block; the base DiT, Qwen3-VL and VAE are frozen.
The single-device preset does not establish a minimum accelerator memory size.

Use `train.checkpoint.load_path` to resume training from a DCP step directory
with the original base model. The step's `lora_ckpt/` is an adapter-only
export, not a resumable optimizer checkpoint. To start from the exported
adapter, set `model.lora_config.lora_adapter` to that directory in the YAML.
See [LoRA fine-tuning](../key_features/lora.md) for checkpoint details.

### Text-to-image micro batches

Online and offline training automatically combine samples with matching target
grids into one DiT forward pass. Short prompts are right-padded with masked
keys. Each image keeps its original RoPE positions, timestep, noise and loss
weight. The cache format stays the same. BF16 rounding may differ from
per-sample execution.

For data-parallel training, set both `height` and `width` under
`model.condition_model_cfg` and use a micro batch size above one to batch
images. Dynamic resolution across data-parallel ranks keeps per-sample
execution so that every rank makes the same number of FSDP calls. Editing,
mixed grids and single samples also use the per-sample path.

## Sequence parallelism

The training examples default to complete sequences on each rank. For long
sequences, Qwen-Image 2.1 supports synchronous Ulysses SP. On eight devices,
add these overrides to the online or offline training command:

```bash
  --model.accelerator.ulysses_size 4 \
  --train.global_batch_size 2
```

As in Qwen-Image, the existing `ulysses_size` selects sequence-parallel execution.
Its default of 1 uses the complete sequence on each rank. Keep `cp_size` at its
default of 1; context parallelism is unsupported for this model.

The command processes two samples per micro step, each shared by four
sequence-parallel ranks. Global batch size must be divisible by
`micro_batch_size * dp_size`, where `dp_size = world_size / ulysses_size`.
Keep the global batch size at 8 to accumulate four micro batches per rank in
this example. The number of attention heads must be divisible by
`ulysses_size`.

The model slices the sequence before the Transformer blocks. As in Qwen-Image,
each Q/K/V tensor uses `[batch, sequence, heads, head_dim]` for Ulysses all-to-all,
then applies full-sequence RoPE. It reverses the exchange after attention and
gathers the hidden states, removing padding before the final normalization and
output projection. The target predictions feed the weighted loss. Qwen-Image 2.1
retains the DiffSynth single interleaved image/text stream and block-causal masks.
Each online sequence-parallel peer runs the frozen condition encoders
for its group's sample. Embedding can be run with the original topology
because the cached conditions store full samples.
Keep the same sequence-parallel group size when resuming a training checkpoint
so each group continues to share a noise and timestep stream. When changing
the group size, start a new run from the exported model weights.

## Embedding then offline training

Use `configs/dit/qwen_image21_embedding.yaml` with the same model and dataset
path overrides as above. This stage loads the frozen encoders without loading
the DiT or an optimizer. It writes Parquet shards under
`output/qwen_image21_embedding`; one epoch processes the dataset once. Set the
global batch size to match the chosen data-parallel launch size.

Then launch `configs/dit/qwen_image21_offline.yaml`, supplying the same three
model-path overrides and `--data.train_path output/qwen_image21_embedding`.
The offline preset uses a map-style dataset so all sequence-parallel ranks stop
at the last full global batch or at `train.max_steps` (100 by default), whichever
comes first.
This stage reads the VAE configuration for latent normalization and samples
new noise and a timestep each step. The framework saves both generators in the
checkpoint extra state for resumption.

Version 3 stores the prompt image mask as a host-side array so layout checks
do not copy it back from the accelerator. Version 2 tensor caches still load.
Regenerate them to avoid that transfer.

Each cache row identifies the frozen encoders, processor, latent
normalization and preprocessing settings that produced its VAE posterior, text
features, attention masks and reference layout. Before sampling, offline training
checks the cache versions, fingerprints and sample counts across the batch.
It then checks each row's tensor shapes, masks and reference layout immediately
before sampling that row's timestep and noise. If a later row fails validation,
earlier rows have already advanced both random generators. Reference images
may occupy adjacent slots, but text cannot split the slots of a single image.

Rerun embedding into a fresh directory when upgrading from version 1 or after
changing an encoder, processor, resolution, conditioning precision or edit mode.
Also regenerate the shards when you change the source examples or their order.

Hugging Face Hub snapshots use their immutable commit. For a local model
directory, you can compute the component file hashes once before launching
multiple ranks. Run this command against the full model directory and rerun it
after replacing component files:

```bash
python -m veomni.models.diffusers.qwen_image21.qwen_image21_condition.modeling_qwen_image21_condition "$MODEL"
```

The command recomputes all local component hashes and writes
`qwen_image21_condition_manifest.json` in the model root. At startup, the fast
path reuses a digest when file size and modification time in nanoseconds match.
It can miss a replacement that preserves both. For a mutable local snapshot,
set `force_rehash: true` under `model.condition_model_cfg` to read all component
files again without reading or updating the manifest. This requires a
complete local copy outside the Hub cache. A metadata-only directory cannot be
rehashed. Rerun the command above to refresh the manifest once instead.

For a shared local model, rank 0 computes the fingerprint at startup and
broadcasts it to all ranks. Without a manifest it reads every component file.
Each component directory present on disk replaces its old file list, so removed
shards no longer contribute to the fingerprint.

To run offline with only condition metadata, copy the manifest
and `vae/config.json` from the same snapshot to your offline condition model
directory, preserving the paths. The DiT weights are still supplied separately.
If you copy a complete Hub snapshot to a mutable local model directory, generate
a fresh local manifest there before embedding. A commit-only manifest identifies
the original Hub revision or its metadata-only offline copy.
Only load caches you produced or trust because the format serializes tensors with pickle.

## Training semantics and limits

- This integration uses the VAE posterior mode for targets and references.
  Training uses the DiffSynth Flow Matching schedule directly, with uniform
  index sampling from a default 1,000 steps, fixed exponential shift `mu=0.8`,
  terminal sigma 0.02, and normalized timestep loss weights. It rounds the
  sampled raw timestep to BF16, uses the nearest FP32 schedule point for sigma
  and loss weight, and divides the rounded time by 1,000 for the DiT.
  It samples noise in BCHW layout and computes `(1-sigma) * latent + sigma * noise`
  and the velocity `noise - latent` before packing. The loss applies the sampled
  weight to FP32 MSE on the BCHW target prediction, then averages per sample.
  For a tensor batch, pass a scalar or one weight per sample as `[B]` or `[B, 1]`.
- Reference latents stay clean and precede the noisy target. The official
  interleaving, causal text attention, and bidirectional attention within each
  image block are preserved. Reference and text positions receive no direct MSE.
- Fixed height and width must be positive multiples of 32. With both unset,
  each image keeps its aspect ratio up to resizing to fit `max_pixels` and
  rounding down to multiples of 32. Use fixed dimensions when an image would
  round down to a zero-width or zero-height crop. With a fixed crop, an extreme
  aspect ratio can require a much larger intermediate image. The loader rejects
  an intermediate larger than both 64 Mi pixels and the requested crop before
  allocating it. One latent token covers 16 x 16
  pixels: a 512 x 512 target contributes 1,024 tokens, in addition to prompt and
  reference-image tokens. VAE latent width is 64; DiT hidden width is 4,096.
- `max_sequence_length` in the condition config is an optional encoded-prompt
  limit. Exceeding it raises an error; it never truncates image slots. Generic
  `data.max_seq_len` does not resize images or truncate the DiT joint sequence.
- As in Diffusers, `causal_condition` selects the timestep for text and reference
  tokens. They use zero by default or the sampled timestep when set to `false`.
  Both settings keep the same block-causal attention layout.
- Supported attention selections are `eager`, `veomni_eager`, `sdpa`, and `veomni_sdpa`.
  The training YAMLs use `veomni_sdpa`, whose adapter selects a mask-compatible
  PyTorch backend for dense masks. To exercise native SDPA directly, pass
  `attn_implementation="sdpa"` when loading the transformer. Eager materializes
  attention scores. NPU rotary uses real positional tables.
- The training presets use `eager` for RoPE and RMSNorm. On Ascend, set
  `model.ops_implementation.rotary_pos_emb_implementation` to `torch_npu` to
  reuse one FP32 interleaved cos/sin pair across Q, K and all layers.
  Independently, `model.ops_implementation.rms_norm_implementation: torch_npu`
  fuses Q/K RMSNorm. The zero-centered text norm stays in FP32. Fused Q/K
  normalization can change BF16 rounding and gradients. Compare fixed-input
  predictions and gradients before enabling it for a training run.
- Tensor batches must share a layout. List samples are processed separately.

## Load a trained transformer

For full fine-tuning, with `train.checkpoint.save_hf_weights` enabled, the trainer writes the DiT in
Hugging Face layout. The default export contains `config.json` and `model.safetensors`
or `model.safetensors.index.json` with its shards. The loader also accepts
PyTorch binary exports and Diffusers variants. Use `dtype="auto"` to retain the
checkpoint precision. To use the trained DiT with the official Diffusers pipeline, export a
Diffusers `transformer/` component in the VeOmni training environment first.

```python
from veomni.models.diffusers.qwen_image21.qwen_image21_transformer.modeling_qwen_image21_transformer import (
    QwenImage21Transformer2DModel,
)

model = QwenImage21Transformer2DModel.from_pretrained(
    "/path/to/checkpoint-step/hf_ckpt", dtype="auto", attn_implementation="sdpa"
)
model.save_pretrained("/path/to/converted/transformer")
```

The component uses Diffusers' `diffusion_pytorch_model` filenames. Load the VAE,
processor and text encoder from the original base snapshot in the inference environment.

## Performance profiling

All three example YAMLs include a disabled `train.profile` section. Add
`--train.profile.enable true` to the training command to collect steps `[5, 7)`
(steps 5 and 6), with tensor shapes and memory statistics on rank 0. On Ascend,
the framework uses `torch_npu.profiler`; no model-code changes are required.
The SFT and offline traces are written under `output/qwen_image21_sft/profile`
and `output/qwen_image21_offline/profile`. Embedding writes its traces to
`output/qwen_image21_embedding_run/profile` so the offline data loader reads
only Parquet shards from `output/qwen_image21_embedding`. Run enough batches to reach step 7 so the
collection can finish. Set `--train.profile.rank0_only false` for all-rank
communication analysis; this increases overhead and output size. Profiling adds
overhead, so measure final throughput separately with profiling disabled.

## Validation

The regression tests use locally generated tiny components, without downloading
models:

```bash
pytest -q tests/models/diffusers/test_qwen_image21.py \
  tests/models/test_qwen_image21_training.py
```

With the pinned Diffusers 0.37.0, both SDPA paths compare target predictions and
selected input and parameter gradients against a fixed Diffusers 0.41.0 reference.
Installing 0.41.0 separately enables direct upstream comparisons. Tests also cover
strict checkpoint loading and save/reload, RGBA preprocessing, Qwen3-VL/VAE encoding,
cache and RNG restoration, and an optimizer step through the DiT trainer. The accelerator
cases are configured to compare single-device execution with two-device FSDP2
over two optimizer steps in FP32 and in BF16 with gradient checkpointing, using
plain FSDP2 and Ulysses SP. The four-process CPU case compares Ulysses SP
(`ulysses_size=2`, `dp_size=2`) against the unsharded model, with and without
gradient checkpointing, including padding, weighted loss, parameter gradients,
and updates. The four-process CPU test passed with the native Gloo collectives.
GPU and Ascend FSDP2 results for this revision require accelerator CI.

An independent CPU comparison against the pinned DiffSynth implementation
matched the BF16 condition features, clean and noisy latents, sampled time and
weight, prediction, weighted loss, and parameter gradients exactly on tiny
text-to-image and two-reference edit cases. Both cases used the same SDPA
backend, model weights, timestep index, and BCHW noise. The released BF16 VAE
also matched DiffSynth on 32 x 32 and 64 x 96 RGBA inputs.

### Historical GPU and Ascend results

Four online runs of VeOmni and DiffSynth on GPU and Ascend each completed 130
optimizer updates with frozen condition encoders and synchronized noise,
timesteps, and loss weights. The mean absolute per-step loss difference was
4.01e-5 between VeOmni and DiffSynth on GPU, 3.35e-5 between the two frameworks
on Ascend, and 9.27e-5 between VeOmni on GPU and VeOmni on Ascend.

These experiments used earlier revisions.
See the [pull request test section](https://github.com/ByteDance-Seed/VeOmni/pull/1529#test)
for the hardware validation status of the PR revision.

The native 7.115B DiT matches all 297 tensor names and shapes in the released
checkpoint. The earlier Diffusers-backed implementation also ran a 64 x 64
full-model smoke check on two Ascend 950DT devices (torch/torch-npu 2.10.0,
Diffusers 0.41.0, Transformers 5.16.1), including real Qwen3-VL/VAE encoding
for generation and editing and one AdamW update with FSDP2, BF16 computation,
and gradient checkpointing. Full-resolution throughput, memory requirements, and
image quality have yet to be measured.

If Ascend reports `EI0020` because its default HCCL port is occupied, set
`HCCL_NPU_SOCKET_PORT_RANGE=auto` in the launch environment, as described in the
[HCCL port documentation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/user_guide/hccl_env/HCCL_NPU_SOCKET_PORT_RANGE.md).
This was required for the validation host; it is separate from the model config.

For cross-framework comparisons, use the same weights, prepared sample, sampled
index, BCHW noise, dtype, and device backend. Set
`DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch` on the DiffSynth side to match VeOmni's
SDPA selection. VeOmni uses per-rank generators and FSDP2, so its seed identifies
a VeOmni run. Resume runs started with the previous preprocessing or timestep
rules on their original revision to preserve their training inputs.
