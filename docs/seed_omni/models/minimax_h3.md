# MiniMax-H3 (SeedOmni)

Training and inference for **MiniMax-H3** — both **Audio-Video** (T2VA, FL2VA,
Ref2VA with optional CFG-calibrated Flow Matching) and **Image** (T2I, I2I with
6-step PDD output heads) — as a SeedOmni graph model.

The checkpoint is split into a unified trainable DiT plus frozen, cacheable
encoders/decoders:

| Module | Holds | Role |
|--------|-------|------|
| `minimax_h3_text_encoder` | Qwen3-VL-32B (retained first 64 layers) + tokenizer/processor | Formats chat prompts (with keyframes/references when present) and extracts hidden-state prompt embeddings + `text_token_tags`. Frozen, cacheable |
| `minimax_h3_video_vae` | `MiniMaxH3VideoVAE` (4x16x16 spatio-temporal) | Encodes target videos/keyframes/reference videos to normalized latents and decodes generated video latents. Frozen, cacheable |
| `minimax_h3_audio_vae` | `MiniMaxH3AudioVAE` (32 kHz stereo, 40 Hz latent rate) | Encodes target/reference stereo audio and decodes generated audio latents (muxed with video on AV inference). Frozen, cacheable |
| `minimax_h3_image_vae` | `MiniMaxH3ImageVAE` (Flux2-compatible Image variant) | Encodes target and reference images and decodes generated image latents. Frozen, cacheable |
| `minimax_h3_dit` | Unified `MiniMaxH3DiT` (`audio_enabled=True` for AV, `False` + `num_pdd_heads=6` for Image) | Computes Flow Matching / CFG-calibrated training losses (`mse_video`, `mse_audio`, or `mse_image`) and runs the denoising FSM (`denoise_step`) |

Config dir: `configs/seed_omni/MiniMaxH3/` (`fl2va/` for AV and `image/` for Image).

| File | Role |
|------|------|
| `fl2va/train/online.yaml` | FL2VA online SFT (encoders + DiT in one step) |
| `fl2va/train/offline_embedding.yaml` | FL2VA Stage 1: pre-encode text + video/keyframe/audio latents |
| `fl2va/train/offline_training.yaml` | FL2VA Stage 2: train `minimax_h3_dit` from cached latents |
| `fl2va/train/ref2va_offline_embedding.yaml` | Ref2VA Stage 1: pre-encode text + paired unconditional prompt embeddings + ref/target latents |
| `fl2va/train/ref2va_cfg_offline.yaml` | Ref2VA Stage 2: CFG-calibrated Flow Matching + LoRA training on cached latents |
| `image/train/online.yaml` | Image T2I online SFT |
| `image/train/offline_embedding.yaml` | Image T2I Stage 1: pre-encode text + image latents |
| `image/train/offline_training.yaml` | Image T2I Stage 2: train `minimax_h3_dit` from cached latents |
| `image/train/i2i_online.yaml` | Image I2I online SFT (with reference image conditioning) |
| `image/train/i2i_offline_embedding.yaml` | Image I2I Stage 1: pre-encode text + target/reference image latents |
| `image/train/i2i_offline_training.yaml` | Image I2I Stage 2: packed multi-sample training on cached latents |
| `{fl2va,image}/train/modules_*.yaml` | Per-module training settings (task mode, freeze flags, CFG schedule, DiT config) |
| `{fl2va,image}/train/graph_*.yaml` | Training DAGs for online, offline embedding, and offline training |
| `fl2va/infer/{t2va,fl2va,ref2va}.yaml` | Single-process inference launchers for T2VA, FL2VA, and Ref2VA |
| `image/infer/{t2i,i2i}.yaml` | Single-process inference launchers for T2I and I2I (6-step PDD) |

### Task Parity with `train_omni.py` / `infer_omni.py`

All MiniMax-H3 training and inference workflows run through `tasks/omni/train_omni.py`
and `tasks/omni/infer_omni.py` by choosing the corresponding YAML:

| Task | Entrypoint | YAML |
|------|------------|------|
| FL2VA Stage 1 (cache) | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/fl2va/train/offline_embedding.yaml` |
| FL2VA Stage 2 (offline SFT) | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/fl2va/train/offline_training.yaml` |
| FL2VA Online SFT | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/fl2va/train/online.yaml` |
| Ref2VA Stage 1 (cache + uncond) | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/fl2va/train/ref2va_offline_embedding.yaml` |
| Ref2VA CFG-FM + LoRA SFT | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/fl2va/train/ref2va_cfg_offline.yaml` |
| Image T2I Stage 1 / Stage 2 / Online | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/image/train/{offline_embedding,offline_training,online}.yaml` |
| Image I2I Stage 1 / Stage 2 / Online | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/image/train/{i2i_offline_embedding,i2i_offline_training,i2i_online}.yaml` |
| AV Inference (T2VA / FL2VA / Ref2VA) | `tasks/omni/infer_omni.py` | `configs/seed_omni/MiniMaxH3/fl2va/infer/{t2va,fl2va,ref2va}.yaml` |
| Image Inference (T2I / I2I) | `tasks/omni/infer_omni.py` | `configs/seed_omni/MiniMaxH3/image/infer/{t2i,i2i}.yaml` |

---

## 1. Checkpoint & HF Layout

Point `model.model_path` directly at a Hugging Face release directory
(`MiniMax-H3-FL2VA`, `MiniMax-H3-T2VA`, `MiniMax-H3-Ref2VA`, or
`MiniMax-H3-Image`) — no offline conversion copy is required. The registered
layouts (`minimax_h3` and `minimax_h3_image`) auto-detect AV vs Image releases,
route `text_encoder/`, `vae/`, `audio_vae/`, and `transformer/` weights into the
corresponding OmniModules, verify parameter names and shapes, and export
standard HF shards back out with full PDD head / tensor-map fidelity.

```bash
# Optional: materialize a standalone SeedOmni split checkpoint
python scripts/seed_omni/convert_model.py \
  --model_path /path/to/MiniMax-H3-FL2VA \
  --output_dir /path/to/MiniMax-H3-FL2VA-omni
```

---

## 2. Data Preparation & Format

Use `scripts/seed_omni/prepare_minimax_h3_data.py` to convert WebDataset `.tar`
shards (such as `ngqtrung/full-modality-video-caption`) into a standardized
directory containing `videos/`, `metadata.jsonl`, and `metadata.csv`.

- **AV preprocessor (`data.source_name: minimax_h3_av`)**: reads JSONL/CSV rows
  with `prompt` (or `text`), `video`, optional `input_audio` (can point to the
  same `.mp4` for muxed audio tracks; preserve stereo with `mm_configs.audio_mono: false`),
  optional `keyframes`, and optional `references`.
- **Image preprocessor (`data.source_name: minimax_h3_image`)**: reads rows with
  `prompt` (or `text`), `image`, and optional `reference_images`.

---

## 3. Training

### Two-stage offline training (recommended for 8xH20)

Stage 1 caches Qwen3-VL-32B text embeddings + Video/Audio VAE latents so Stage 2
keeps only the trainable `minimax_h3_dit` in GPU memory:

```bash
# Stage 1: pre-encode latents and prompt embeddings
torchrun --nproc_per_node=8 tasks/omni/train_omni.py \
  configs/seed_omni/MiniMaxH3/fl2va/train/offline_embedding.yaml \
  --model.model_path /path/to/MiniMax-H3-FL2VA \
  --data.train_path /path/to/dataset/metadata.jsonl \
  --data.mm_configs.data_dir /path/to/dataset \
  --train.offline_cache_dir ./outputs/minimax_h3_cache

# Stage 2: FSDP2 + BF16 + non-reentrant GC training on the cache
torchrun --nproc_per_node=8 tasks/omni/train_omni.py \
  configs/seed_omni/MiniMaxH3/fl2va/train/offline_training.yaml \
  --model.model_path /path/to/MiniMax-H3-FL2VA \
  --data.train_path ./outputs/minimax_h3_cache \
  --train.checkpoint.output_dir ./outputs/minimax_h3_fl2va_sft
```

### Online training

```bash
torchrun --nproc_per_node=8 tasks/omni/train_omni.py \
  configs/seed_omni/MiniMaxH3/fl2va/train/online.yaml \
  --model.model_path /path/to/MiniMax-H3-FL2VA \
  --data.train_path /path/to/dataset/metadata.jsonl \
  --data.mm_configs.data_dir /path/to/dataset \
  --train.checkpoint.output_dir ./outputs/minimax_h3_fl2va_online
```

### Per-rank RNG state & bit-for-bit DCP resume

`MiniMaxH3DiTModule` draws all Flow Matching / PDD timesteps, latent noise, and
condition-noise augmentation from an explicit CPU `torch.Generator` seeded as
`seed + dp_rank` (so Ulysses SP peers stay synchronized while DP ranks draw
independent noise). It implements `rng_state_dict()` and `load_rng_state_dict()`,
so `OmniModuleRuntime` automatically persists the per-rank generator state inside
DCP `extra_state` and replays identical timestep/noise streams on checkpoint
resume. See [Module Extra State](../mixins/module_rng_state.md).

---

## 4. Inference

```bash
# FL2VA (audio-video generation with keyframes)
python tasks/omni/infer_omni.py \
  configs/seed_omni/MiniMaxH3/fl2va/infer/fl2va.yaml \
  --model.model_path /path/to/MiniMax-H3-FL2VA \
  --infer.output_dir ./outputs/infer_fl2va

# T2I / I2I (6-step PDD)
python tasks/omni/infer_omni.py \
  configs/seed_omni/MiniMaxH3/image/infer/t2i.yaml \
  --model.model_path /path/to/MiniMax-H3-Image \
  --infer.output_dir ./outputs/infer_t2i
```
