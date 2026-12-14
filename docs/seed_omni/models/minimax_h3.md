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

## Recipe Directory Layout

Configs under `configs/seed_omni/MiniMaxH3/` are organized by modality (`av/`,
`image/`), task (`fl2va/`, `ref2va/`, `t2va/`, `t2i/`, `i2i/`), and recipe
subfolder (each containing `base.yaml` and `modules.yaml`, sharing DAGs in
`graphs/`):

```text
configs/seed_omni/MiniMaxH3/
├── av/
│   ├── graphs/                          # Shared AV training & inference DAGs
│   ├── fl2va/
│   │   ├── offline_embedding/           # Stage 1 latent/embedding cache
│   │   ├── offline_training/            # Stage 2 cached DiT SFT
│   │   ├── online/                      # Single-stage online SFT
│   │   └── infer/                       # FL2VA inference
│   ├── ref2va/
│   │   ├── offline_embedding/           # Stage 1 cache (+ paired unconditional embeddings)
│   │   ├── cfg_lora_offline/            # Stage 2 CFG-calibrated FM + LoRA SFT
│   │   └── infer/                       # Ref2VA inference
│   └── t2va/
│       └── infer/                       # T2VA inference
└── image/
    ├── graphs/                          # Shared Image training & inference DAGs
    ├── t2i/
    │   ├── offline_embedding/
    │   ├── offline_training/
    │   ├── online/
    │   └── infer/
    └── i2i/
        ├── offline_embedding/
        ├── offline_training/
        ├── online/
        └── infer/
```

All MiniMax-H3 training and inference workflows run through `tasks/omni/train_omni.py`
and `tasks/omni/infer_omni.py` by choosing the corresponding recipe YAML:

| Task | Entrypoint | Recipe YAML |
|------|------------|-------------|
| FL2VA Stage 1 (cache) | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/av/fl2va/offline_embedding/base.yaml` |
| FL2VA Stage 2 (offline SFT) | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/av/fl2va/offline_training/base.yaml` |
| FL2VA Online SFT | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/av/fl2va/online/base.yaml` |
| Ref2VA Stage 1 (cache + uncond) | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/av/ref2va/offline_embedding/base.yaml` |
| Ref2VA CFG-FM + LoRA SFT | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/av/ref2va/cfg_lora_offline/base.yaml` |
| Image T2I Stage 1 / Stage 2 / Online | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/image/t2i/{offline_embedding,offline_training,online}/base.yaml` |
| Image I2I Stage 1 / Stage 2 / Online | `tasks/omni/train_omni.py` | `configs/seed_omni/MiniMaxH3/image/i2i/{offline_embedding,offline_training,online}/base.yaml` |
| AV Inference (T2VA / FL2VA / Ref2VA) | `tasks/omni/infer_omni.py` | `configs/seed_omni/MiniMaxH3/av/{t2va,fl2va,ref2va}/infer/base.yaml` |
| Image Inference (T2I / I2I) | `tasks/omni/infer_omni.py` | `configs/seed_omni/MiniMaxH3/image/{t2i,i2i}/infer/base.yaml` |

---

## 1. Checkpoint & HF Layout

Point `model.model_path` directly at a Hugging Face release directory
(`pretrained_models/MiniMax-H3-FL2VA`, `pretrained_models/MiniMax-H3-T2VA`,
`pretrained_models/MiniMax-H3-Ref2VA`, or `pretrained_models/MiniMax-H3-Image`)
— no offline conversion copy is required. The registered layouts (`minimax_h3`
and `minimax_h3_image`) auto-detect AV vs Image releases, route `text_encoder/`,
`vae/`, `audio_vae/`, and `transformer/` weights into the corresponding
OmniModules, verify parameter names and shapes, and export standard HF shards
back out with full PDD head (`pdd_fused_heads.safetensors`) fidelity.

```bash
# Optional: materialize a standalone SeedOmni split checkpoint
python scripts/seed_omni/convert_model.py \
  --model_path pretrained_models/MiniMax-H3-FL2VA \
  --output_dir pretrained_models/MiniMax-H3-FL2VA-omni
```

---

## 2. Data Preparation & Format

For a public audio-video SFT / demo dataset, use
`scripts/multimodal/convert_data/full_modality_video_caption.py` to download
and extract WebDataset `.tar` shards from
`ngqtrung/full-modality-video-caption` into `dataset/full_modality_video_caption/`
(producing `videos/`, `metadata.jsonl`, and `metadata.csv`):

```bash
python3 scripts/multimodal/convert_data/full_modality_video_caption.py \
  --output-dir dataset/full_modality_video_caption \
  --shards train-0000.tar train-0001.tar
```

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
  configs/seed_omni/MiniMaxH3/av/fl2va/offline_embedding/base.yaml \
  --model.model_path pretrained_models/MiniMax-H3-FL2VA \
  --data.train_path dataset/full_modality_video_caption/metadata.jsonl \
  --data.mm_configs.data_dir dataset/full_modality_video_caption \
  --train.offline_cache_dir outputs/minimax_h3_fl2va_cache

# Stage 2: FSDP2 + BF16 + non-reentrant GC training on the cache
torchrun --nproc_per_node=8 tasks/omni/train_omni.py \
  configs/seed_omni/MiniMaxH3/av/fl2va/offline_training/base.yaml \
  --model.model_path pretrained_models/MiniMax-H3-FL2VA \
  --data.train_path outputs/minimax_h3_fl2va_cache \
  --train.checkpoint.output_dir outputs/minimax_h3_fl2va_sft_offline
```

### Online training

```bash
torchrun --nproc_per_node=8 tasks/omni/train_omni.py \
  configs/seed_omni/MiniMaxH3/av/fl2va/online/base.yaml \
  --model.model_path pretrained_models/MiniMax-H3-FL2VA \
  --data.train_path dataset/full_modality_video_caption/metadata.jsonl \
  --data.mm_configs.data_dir dataset/full_modality_video_caption \
  --train.checkpoint.output_dir outputs/minimax_h3_fl2va_sft_online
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
  configs/seed_omni/MiniMaxH3/av/fl2va/infer/base.yaml \
  --model.model_path pretrained_models/MiniMax-H3-FL2VA \
  --infer.output_dir outputs/minimax_h3_fl2va_infer

# T2I / I2I (6-step PDD)
python tasks/omni/infer_omni.py \
  configs/seed_omni/MiniMaxH3/image/t2i/infer/base.yaml \
  --model.model_path pretrained_models/MiniMax-H3-Image \
  --infer.output_dir outputs/minimax_h3_image_t2i_infer
```
