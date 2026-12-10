# Multimodal Data Processing

This guide explains how VeOmni processes image and video inputs for vision-language model training, including resolution control, frame sampling, and the dynamic video pixel budget introduced for Qwen3-VL.

## Overview

The multimodal data pipeline lives in `veomni/data/multimodal/` and handles:

1. **Preprocessing** (`preprocess.py`) — converts raw data samples into a unified conversation format via the [Preprocessor Registry](../key_features/preprocessor_registry.md).

> **SeedOmni (Janus / Bagel):** uses `data_type: seedomni` and a flat
> chat JSON with `type="image"` routed by `role`. See
> [SeedOmni Data Format](../seed_omni/usage/data_format.md) for the full schema and
> I2T / T2I / interleave examples.
2. **Image processing** (`image_utils.py`) — loads images, resizes them to fit pixel budgets while preserving aspect ratio and ViT patch alignment.
3. **Video processing** (`video_utils.py`) — loads videos (via torchcodec), samples frames by FPS, resizes spatially, and optionally extracts audio.
4. **Transform** (`veomni/data/data_transform.py`) — orchestrates the above into tokenized model inputs with proper masking.

All processing parameters are configured through the `mm_configs` section in your YAML config.

## Per-message loss weights for Qwen-VL

For `sharegpt4v_sft` and `sharegpt4v_captioner_sft` samples consumed by the
Qwen2-VL or Qwen3-VL template, an assistant turn may set binary `loss_mask`
and a `loss_weight` between 0 and 1. For example:

```json
{"conversations": [
  {"from": "human", "value": "<image>Describe this image."},
  {"from": "gpt", "value": "A short response.", "loss_mask": 1, "loss_weight": 0.25},
  {"from": "gpt", "value": "Not supervised.", "loss_mask": 0}
], "images": ["image.jpg"], "source": "sharegpt4v_sft"}
```

The weight scales each supervised token's cross-entropy and the weighted mean
uses the sum of token weights. A zero mask excludes the turn. Missing weights
default to the binary mask. Fractional weights are currently supported only by the `qwen4_exp` VLM model and require
the `chunk_loss` cross entropy implementation. Other models reject weighted batches. Batches containing MTP labels are not supported. Other
multimodal preprocessors reject a supplied weight rather than discarding it.
Router auxiliary loss with fractional loss weights is not supported and is rejected.
Uncollated list-valued micro-batches, including the RL trainer path, reject
weighted loss; ordinary unweighted RL batches continue to use their normal path.
Channel loss remains an unweighted per-source CE metric; it does not represent
the weighted optimization objective.
An entire step with no supervised target mass is rejected before the optimizer
runs, avoiding momentum or weight decay without data supervision. Weighted DPO
is not supported and is rejected.
Distributed training also coordinates loader and validation failures before
forward: this standalone path adds one small world all-reduce per SFT step and
two per DPO step. Measure the effect on the target interconnect; the stacked
padding-safe path can reuse its existing preflight instead. In single-process
SFT, marked padding is excluded from the loss and metrics, and its model
forward/backward is skipped. Distributed loaders must not inject padded
micro-batches. Distributed main-process dynamic batching requires
`drop_last=True` until tail step counts can be coordinated. DPO, Omni and DiT
reject marked padding.

## Image Resolution Control

Images are resized by `smart_resize` to satisfy three constraints simultaneously:

| Parameter | Description |
|-----------|-------------|
| `image_min_pixels` | Minimum total pixels (H x W) after resize |
| `image_max_pixels` | Maximum total pixels (H x W) after resize |
| `scale_factor` | Align H and W to multiples of this (e.g., 28 for Qwen-VL ViT with patch_size=14, merge_size=2) |
| `max_ratio` | Maximum allowed aspect ratio (max_dim / min_dim) |

The resize preserves aspect ratio: it scales H and W by the same factor, then rounds to `scale_factor` multiples.

`mm_configs` sets the pixel budget and resizes before the processor. Set `scale_factor` to the model's patch alignment (28 for Qwen-VL) so the processor has nothing left to round.

**Example config:**
```yaml
data:
  mm_configs:
    image_max_pixels: 602112  # 28 * 28 * 768
    # image_min_pixels: 3136  # optional lower bound
```

### Image Input Formats

The `images` column of a sample accepts the formats produced by Hugging Face `datasets` table loaders:

- path strings — `"/data/imgs/a.jpg"` (also `http(s)://` URLs);
- raw encoded `bytes` — embedded PNG/JPEG bytes;
- decoded `PIL.Image.Image` objects — e.g. parquet-backed datasets with an `Image` feature;
- `datasets`-style dicts — `{"path": ..., "bytes": ...}` (embedded images) or `{"image": <PIL.Image.Image>}`.

For dicts, `path` is loaded first — falling back to the embedded `bytes` when
the path is an unavailable basename (how `datasets` stores embedded images) —
then `bytes` when no usable path was given, and `image` for dicts holding only
a decoded `PIL.Image.Image`. Every input is converted to RGB (`convert("RGB")`),
so RGBA/grayscale images train identically to RGB ones.

## Video Frame Sampling

Video processing has two stages: **temporal sampling** (selecting which frames to keep) and **spatial resize** (adjusting resolution per frame).

### Temporal Sampling Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `fps` | Target sampling FPS | 2.0 |
| `min_frames` | Minimum output frames | processor-derived (see below) |
| `max_frames` | Maximum output frames | None |
| `frame_factor` | Align frame count to multiples of this | None |
| `frame_factor_remainder` | Remainder for frame alignment (e.g., 1 for counts like 1, 5, 9, 13...) | 0 |

On the VLM transforms (`qwen_vl`, `minimax_m3_vl`), when `min_frames` is not set in
`mm_configs`, the video pipeline injects `min_frames = temporal_patch_size` from the
model's video processor. This pads clips shorter than the processor's temporal patch
grid with their last frame (e.g. a single-frame clip becomes 2 for Qwen-VL) instead
of crashing the processor. Valid frame counts are otherwise untouched: an explicit
`frames` value or an fps-derived count is sampled as-is, and the processor pads odd
counts itself during patchification. Override the floor with an explicit `min_frames`
(any video input) or `frames` (predecoded frame lists/arrays only — encoded
path/bytes videos are sampled by `fps` / `min_frames` / `max_frames`, and a `frames`
value is ignored on that path).

Frame sampling flow:
1. Compute target frame count: `nframes = total_frames / video_fps * fps`
2. Clamp to `[min_frames, max_frames]`
3. Align to `frame_factor` (round down)
4. Uniformly sample `nframes` indices from the video
5. Pad with last frame if `nframes > total_frames`

### Video Timing Metadata

`fps` in `mm_configs` is a **target sampling rate**. Frame limits, alignment,
rounding, and padding can change the actual intervals between selected frames.
For example, limiting a 15-second video to 16 frames at a target of 2 FPS still
selects frames across the whole video; it does not produce an 8-second clip.

`smart_video_nframes`, `fetch_videos_metadata`, and the `load_video*` wrappers
return metadata in the **source frame coordinate system**:

| Field | Meaning |
|-------|---------|
| `fps` | Source frame rate, before sampling |
| `total_num_frames` | Source frame count, before sampling |
| `frames_indices` | Source index of each output frame; padding repeats the last selected index |

Use `video.shape[0]` or `len(metadata["frames_indices"])` for the sampled frame
count. Callers that previously treated metadata `fps` as the output sampling
rate or `total_num_frames` as the sampled count must use these source semantics.
`fetch_videos` retains its `(videos, audios)` return format.

For paths/URLs and encoded video bytes, the decoder supplies the source FPS.
Pre-decoded dicts use `video_fps`; for compatibility, a `video` array dict defaults
to 30 FPS, while a `frames` bytes dict defaults to `mm_configs.fps` (2 FPS if
omitted). Bare PIL/bytes frame lists also use `mm_configs.fps` as their input
frame rate. To express a different source frame rate, wrap the frames in a dict
with `video_fps`. A bare frame list cannot recover timing lost during earlier
extraction, or represent irregular source timestamps.

The Qwen-VL transform calls the video processor with `do_sample_frames=False`:
VeOmni has already sampled the frames, and another sampling pass would overwrite
their source indices. The processor still performs its spatial preprocessing
and patch construction. Qwen3-VL/Qwen3.5 chat templates compute frame times as
`frames_indices / fps` and average the first/last frame times within each temporal
patch. This uses the source's average FPS; exact timing for variable-frame-rate
containers would require retaining decoder presentation timestamps separately.

The Qwen-Omni transform also forwards this metadata with `do_sample_frames=False`.
Its processors use Hugging Face `VideoMetadata.sampled_fps` to calculate
`video_second_per_grid = temporal_patch_size / sampled_fps` for audio/video token
interleaving and position precomputation. This accounts for frame-count limits
without adding fields to VeOmni metadata.

### Spatial Resize Parameters

| Parameter | Description |
|-----------|-------------|
| `video_min_pixels` | Minimum per-frame pixels (H x W) |
| `video_max_pixels` | Maximum per-frame pixels (H x W) |
| `scale_factor` | Align H and W to multiples of this |

**Example config:**
```yaml
data:
  mm_configs:
    video_max_pixels: 602112  # 28 * 28 * 768
    max_frames: 16
    fps: 2.0
```

## Dynamic Video Pixel Budget (`video_total_pixels`)

> Introduced for Qwen3-VL. This is a no-op for models that don't set it.

### Problem

With a fixed `video_max_pixels`, every frame gets the same maximum resolution regardless of how many frames there are. A 4-frame video and a 64-frame video would each have frames at the same resolution, causing long videos to produce far more visual tokens and potentially exceed the model's context window.

### Solution

`video_total_pixels` sets a **total pixel budget across all frames**. Before spatial resizing, the per-frame `video_max_pixels` is dynamically adjusted:

```
dynamic_max = video_total_pixels / nframes * temporal_merge_factor
dynamic_max = min(dynamic_max, video_max_pixels)       # don't exceed original cap
dynamic_max = max(dynamic_max, video_min_pixels * 1.05) # don't go below minimum
```

This mirrors the official `qwen-vl-utils` logic: more frames -> lower per-frame resolution, keeping total visual tokens predictable.

### How to Set `video_total_pixels`

The formula is:

```
video_total_pixels = max_seq_len * (patch_size * merge_size)^2 * budget_ratio
```

Where:
- `max_seq_len`: your training sequence length (e.g., 4096)
- `patch_size * merge_size`: ViT spatial granularity (14 * 2 = 28 for Qwen-VL family)
- `budget_ratio`: fraction of context reserved for visual tokens (0.9 = 90%)

**Example** (max_seq_len=4096):
```
4096 * 28^2 * 0.9 = 4096 * 784 * 0.9 ≈ 2,889,523
```

For inference-scale contexts (128K tokens):
```
128000 * 784 * 0.9 ≈ 90,316,800
```

### Config Example

```yaml
data:
  max_seq_len: 4096
  mm_configs:
    image_max_pixels: 602112
    video_max_pixels: 602112
    video_total_pixels: 2889523  # dynamic per-frame budget
    max_frames: 16
    fps: 2.0
    use_audio_in_video: false
```

### Behavior Summary

| Scenario | `video_total_pixels` absent | `video_total_pixels` present |
|----------|---------------------------|------------------------------|
| 4 frames | Each frame up to 602112 px | Each frame up to min(602112, 2889523/4*2) ≈ 602112 px |
| 16 frames | Each frame up to 602112 px | Each frame up to min(602112, 2889523/16*2) ≈ 361190 px |
| 64 frames | Each frame up to 602112 px | Each frame up to min(602112, 2889523/64*2) ≈ 90297 px |

With `video_total_pixels`, longer videos automatically get lower per-frame resolution to stay within the token budget.

## Checkpoint identity for metadata collator hooks

`SerializablePureCollatorHook` in `veomni.data.data_collator` wraps a model's
metadata hook with two declarations intended for checkpoint compatibility:

- `supports_rng_free_collation = True` declares that the wrapped hook derives
  its metadata without consuming random state or depending on mutable state.
- `checkpoint_collator_identity` is a stable, versioned string identifying
  the hook's collation semantics, such as `veomni:qwen4-exp-metadata-v1`.

Only the hook's author or maintainer should make the RNG-free declaration,
after auditing the function and its dependencies for deterministic output and
the absence of Python, NumPy, Torch, or other RNG consumption and mutable
external state. The hook may update the supplied batch with its derived
metadata; this does not imply that other transforms, the complete collator, or
the data source are RNG-free. Wrapping a callable does not check the claim.

Keep an identity stable for behavior-preserving refactors. Change its version
when the same batch and collation inputs can produce incompatible metadata,
for example after changing metadata layout, boundary semantics, or a
behavior-affecting configuration not otherwise captured in the identity. A
new identity identifies the changed behavior; it does not itself migrate or
validate an older checkpoint.

The wrapper and its `func` must be pickleable where DataLoader workers are
started or restored. Prefer an importable module-level function, keep its module
available to new processes, and test a pickle round trip; wrapping a closure,
lambda, or unpickleable captured object does not make it pickleable. Qwen3.5,
Qwen3.5-MoE, and Qwen4-Exp use these wrappers for their model-provided hooks on
both GPU and NPU paths.

`VLMTrainer._build_collate_fn` obtains the optional hook from
`model.get_metadata_collate_func()` and passes it to `MainCollator`. Without
sequence parallelism, `PackingCollator` invokes it after packing and passes
zero image/video SP-padding counts. With sequence parallelism,
`SequenceParallelCollator` invokes it after SP padding and slicing, passing
the actual padding counts for `pixel_values` and `pixel_values_videos`.
`sp_pad` maps those keys to the number of appended patch rows. The hook receives
`(batch, sp_pad)` and updates the batch in place.

The `cyclic_packed` loader's `_StatelessMainCollator` requires the RNG-free
declaring `SerializablePureCollatorHook` wrapper and incorporates the hook
identity into its checkpoint contract.
Other loaders may not consume these declarations. The markers are author
attestations, not a proof that the hook, its dependencies, or the data source
are pure; they do not by themselves establish exact training recovery.
See the [checkpoint guide](checkpoint.md) for the available save and restore
workflows.

## Audio Processing

When `use_audio_in_video: true`, audio is extracted from video files and resampled to the target sample rate (default 16kHz). Audio processing parameters:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `use_audio_in_video` | Whether to extract audio from videos | false |
| `sample_rate` | Target audio sample rate | 16000 |

## Full `mm_configs` Reference

```yaml
data:
  mm_configs:
    # Image
    image_min_pixels: 3136        # optional, min pixels per image
    image_max_pixels: 602112      # max pixels per image
    scale_factor: 28              # ViT patch alignment (patch_size * merge_size)
    max_ratio: 200                # max aspect ratio

    # Video - temporal
    fps: 2.0                      # target sampling FPS
    min_frames: 4                 # optional, minimum frames
    max_frames: 16                # maximum frames
    frame_factor: 2               # align frame count to multiples of this
    frame_factor_remainder: 0     # remainder for frame alignment

    # Video - spatial
    video_min_pixels: 3136        # optional, min pixels per frame
    video_max_pixels: 602112      # max pixels per frame
    video_total_pixels: 2889523   # optional, total pixel budget (Qwen3-VL)

    # Audio
    use_audio_in_video: false
    sample_rate: 16000
```

## LeRobot Episode Export

Export a LeRobot v3.0 dataset to episode-level Parquet for `build_dataset("mapping" | "iterable", ...)` using `scripts/multimodal/convert_data/lerobot_to_parquet.py` (run in a separate `lerobot==0.4.4` environment because LeRobot and VeOmni pin different `datasets` versions):

```bash
python scripts/multimodal/convert_data/lerobot_to_parquet.py \
    --repo-id hud-evals/datavendor-test-lerobot \
    --revision 508001e80f0907ef1d24755ea61db06e4a52450b \
    --root ./lerobot-source \
    --episodes 1 \
    --output episode-1.parquet
```

- **Default episode layout**: one row per episode keeping `state`, `action`, `index`, `frame_index`, `timestamp`, `task_index` (indexing `tasks`), and extra 1D `float32` `observations` aligned on the timestep axis (single-component vectors stored as 1-element lists). Video-backed RGB cameras record `{path, start, end}` windows in `videos` (paired with `video_keys`, relative to `--root`, half-open `[start, end)` seconds on the shared MP4 timeline); image-backed RGB cameras store PNG sequences under `images`.
- **Frame layout (`--layout frame`)**: one row per timestep with inline PNGs and original `observation.state` / `action` columns.

## Weighted supervision with custom templates

For text SFT examples containing message-level `loss_weight`, a custom template must
expose `supports_loss_weights = True` and handle the weights in
`encode_messages`. Otherwise [`process_conversation_example`](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/data/data_transform.py)
rejects the example before calling the template. The attribute can be inherited;
an overriding encoder must preserve the weight handling or set it to `False`.
When a fractional weight survives truncation on a supervised target, return
`loss_weights` alongside `input_ids`, `attention_mask`, and `labels`: it must contain one finite float per
token, aligned with `labels`, with values in `[0, 1]` (positive values must be
normal FP32 values). Apply the same truncation to all four fields. Use zero for
tokens excluded from supervision. For example, a three-token encoding could
return labels `[-100, -100, 12]` and weights `[0.0, 0.0, 0.5]`.
If all surviving target weights are binary, the template may instead encode
weight 0 as label `-100`, leave weight 1 supervised, and omit `loss_weights`;
the built-in ChatML template uses this optimization.

The data collator packs and pads the weights with the corresponding labels. The
training loss is `sum(weight * token_cross_entropy) / sum(weight)` over supervised
targets: a single target weighted `0.5` is therefore not a halved mean loss. An
entire step with zero supervised weight is rejected. An entirely unweighted step
uses normal supervision. In a mixed batch, samples without `loss_weights` receive
weight 1 for supervised labels and share the weighted denominator.

Any non-`None` `loss_weights` field currently requires the VeOmni `qwen4_exp`
VLM model and `chunk_loss`; it is not supported with DPO, MTP targets or router
auxiliary loss. See [per-message loss weights](multimodal_data_processing.md#per-message-loss-weights-for-qwen-vl)
for the supported configurations and other restrictions.
