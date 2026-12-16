# Cosmos3-Nano (SeedOmni)

VeOmni SFT for **Cosmos3-Nano**, starting from the released mid-trained checkpoint. Text-to-video trains the generation tower and flow connector without loading the action module. DROID policy and forward-dynamics SFT also train the action module. Pre-training, the mid-training action mixture, and RL are outside this checkout.

This is an independent implementation written from the released checkpoint layout. Cosmos3-Nano is released under OpenMDW-1.1. Check its terms before redistributing the weights.

The full checkpoint is split into five OmniModules:

| Module | Holds | Role |
|--------|-------|------|
| `cosmos3_text_encoder` | `embed_tokens`, `lm_head` (never trained), tokenizer | Tokenizes and embeds prompts; inference also embeds the negative prompt for CFG |
| `cosmos3_vae` | Wan2.2 `AutoencoderKLWan` | Encodes training clips to normalized latents and decodes generated latents to video. Frozen, cacheable |
| `cosmos3_mot` | the 36 decoder blocks of both towers, the final norms, the 3-D mRoPE | Runs the prompt and the noised latent through the joint two-pass attention |
| `cosmos3_flow_connector` | `proj_in`, `proj_out`, `time_embedder` | Samples noise and timesteps, embeds time for video and action, computes the video loss, combines CFG velocities and steps the schedulers |
| `cosmos3_action` | Per-domain `action_proj_in` and `action_proj_out`, shared `action_modality_embed` | Embeds actions and projects the MoT output to action velocities for the action loss or inference |

Both towers stay in `cosmos3_mot` because each block's two passes share one
attention softmax: the generation queries read the reasoner's keys of the same
block, so the blocks cannot be split between modules.

All three action inference modes use the same denoising sequence. The flow connector's `prepare_<mode>_query` prepares the sample and `cosmos3_action.embed` embeds the action. `cosmos3_mot.forward_policy` packs the conditional and negative prompts for CFG and unpacks the two output branches. `cosmos3_action.read_velocity` projects each branch using the sample's `domain_id`. The flow connector's `advance_<mode>` combines the velocities and advances the schedule.

Config dir: `configs/seed_omni/Cosmos3/cosmos3_nano/`.

| File | Role |
|------|------|
| `train/t2v/online_t2v.yaml` | Online text-to-video recipe: the VAE encodes inside the step. |
| `train/t2v/offline_embedding_t2v.yaml` | T2V stage 1 of 2: encode every clip into a latent cache (one clip per rank per step; when the clip count is not a multiple of the dp size, the sampler's padding encodes up to `dp_size - 1` clips twice). |
| `train/t2v/offline_training_t2v.yaml` | T2V stage 2 of 2: train on that cache. |
| `train/action/droid_wam.yaml` | DROID policy SFT. `mode` is `wam`. 32 joint steps plus the first-frame joint state, `success/` only. |
| `train/action/droid_forward_dynamics.yaml` | DROID forward-dynamics SFT. `mode` is `forward_dynamics`. |
| `train/t2v/modules_t2v.yaml` | Four T2V modules, omitting `cosmos3_action`. |
| `train/action/modules_droid.yaml` | All five modules for DROID. `sample_fps: 15`, `resolution: "480"`, `loss_scale: 10`. |
| `train/t2v/modules_offline_embedding_t2v.yaml` | The VAE alone, for T2V stage 1. |
| `train/t2v/graph_online_t2v.yaml` | T2V online DAG. |
| `train/action/graph_online_action.yaml` | Action online DAG with separate video and action losses after the MoT. |
| `train/t2v/graph_offline_training_t2v.yaml` | T2V stage 2 DAG. |
| `train/t2v/graph_offline_embedding_t2v.yaml` | T2V cache DAG. |
| `infer/t2v/graph_t2v.yaml` | Text-to-video generation FSM. |
| `infer/action/graph_wam.yaml` | WAM generation FSM. Latent frame 0 stays clean. Video and action share one UniPC schedule. |
| `infer/action/graph_forward_dynamics.yaml` | Forward-dynamics FSM. Latent frame 0 and the whole action stay clean. Only later video frames are denoised. |
| `infer/action/graph_inverse_dynamics.yaml` | Inverse-dynamics FSM. Every latent frame stays clean. Only the action is denoised. |
| `infer/t2v/modules_t2v.yaml` | Eager loading for the four T2V modules with gradient checkpointing disabled. |
| `infer/action/modules_wam.yaml` | Eager loading for all five modules with gradient checkpointing disabled. The VAE keeps a 17-frame, 15 fps window. |
| `infer/action/modules_forward_dynamics.yaml` | Same eager load. The VAE keeps a 61-frame, 15 fps clip. |
| `infer/action/modules_inverse_dynamics.yaml` | Same eager load. The VAE keeps a 17-frame, 15 fps clip. |
| `infer/t2v/t2v.yaml` | Single-process eager launcher for text-to-video. |
| `infer/action/wam.yaml` | Single-process eager launcher for the wam FSM. |
| `infer/action/forward_dynamics.yaml` | Single-process eager launcher for the forward-dynamics FSM. |
| `infer/action/inverse_dynamics.yaml` | Single-process eager launcher for the inverse-dynamics FSM. |

---

## 1. Checkpoint

Point `model.model_path` at the downloaded release. The recipes use
`pretrained_models/Cosmos3-Nano` directly: the layout reads weights from
`transformer/` and `vae/` and binds the tokenizer to the text encoder. No
converted copy of the weights is needed. Component-only snapshots without a
root config and the older `.../Cosmos3-Nano/transformer` path are also supported;
keep the sibling VAE and tokenizer with the transformer.

```bash
modelscope download --model nvidia/Cosmos3-Nano --local_dir pretrained_models/Cosmos3-Nano
# Optional: materialize a standalone SeedOmni split checkpoint using the same layout.
python scripts/seed_omni/convert_model.py \
  --model_path pretrained_models/Cosmos3-Nano \
  --output_dir pretrained_models/Cosmos3-Nano-omni
```

Full HF loading and conversion check parameter names and shapes and retain all five modules. The recipes select which modules to load. A source-layout HF export preserves tensors omitted by the recipe, including the action weights for T2V, as well as the unused vision encoder, audio projections and `action_pos_embed`.

You can use a new split checkpoint as `model.model_path`. Older split checkpoints and distributed checkpoints (DCP) that stored action weights in `cosmos3_flow_connector` are not migrated automatically. To start from the release, load the original HF checkpoint directly or convert it again.

Verify downloaded shard hashes against the checkpoint release: name and shape
checks cannot detect corrupted tensor values.

## 2. Trainable modules

By default the SFT recipes train the flow connector and the generation tower in the MoT (parameters matching `moe_gen`, `add_*_proj`, `to_add_out` or `norm_added_*` in `keys_to_select`). The DROID recipes also train `cosmos3_action`. The text encoder and VAE stay frozen.

`train_joint_reasoner: true` releases the reasoner too. Set it on both
`cosmos3_mot` (the reasoner blocks) and `cosmos3_text_encoder` (`embed_tokens`)
in `t2v/modules_t2v.yaml`. `lm_head` stays frozen either way: there is no
autoregressive loss. So do the reasoner parameters that never reach the loss,
because only the generation tower's output is decoded: the reasoner's final
`norm`, and in the last block `to_q`, `norm_q`, `to_out`,
`post_attention_layernorm` and `mlp` (its keys and values still feed the
generation pass). They would never get a gradient anyway, so freezing them
changes no update; it makes every trainable parameter reach the loss, which is
what DDP needs.

Joint training is a switch, not a tuned recipe. With the recipe's optimizer
settings, a 4-card smoke run's gradient norm went from 0.56 to 15.4 in two
steps, and the DiT-trainer port's joint run diverged from its third step. Lower
the learning rate before training both towers.

## 3. Data

`data.source_name: cosmos3_t2v` reads the open-source SFT JSONL dump, one
row per clip:

| Field | Meaning |
|---|---|
| `vision_path` | Clip path. A relative path is joined to `mm_configs.data_dir`; an absolute path or a `://` URI is used as is. |
| `t2w_windows[0].caption_json` | Preferred prompt, serialized verbatim. |
| `t2w_windows[0].caption`, then the row's `caption` | Fallback prompts. A blank value falls through; a row without `t2w_windows` uses its own `caption`. |

```json
{"vision_path": "videos/clip_0001.mp4",
 "t2w_windows": [{"caption_json": "A bridge at sunset."}]}
```

Only `t2w_windows[0]` is read, and the clip is not cropped to that window.

`train/action/droid_wam.yaml` and `train/action/droid_forward_dynamics.yaml` use `data.datasets_type: cosmos3_droid` to index every valid stride-1 window in the episode parquet shards. The builder returns a map-style dataset, so the distributed sampler shuffles and resumes by window. For older recipes, change `datasets_type` from `mapping` to `cosmos3_droid`. The shards do not need reconversion. Plain `mapping`, iterable and multisource loaders do not expand episodes.

`data.source_name: cosmos3_droid` selects the window preprocessor. Both indexing and preprocessing use `data.mm_configs.mode`, overridden by `data.mm_configs.modes.cosmos3_droid` when present. `wam` keeps `success/` episodes, builds a 32-step 8-D joint command, and prepends the joint state at the window's first frame, so the clip is 33 frames. `forward_dynamics` keeps both splits and builds the 16-step 10-D end-effector delta.

Both recipes use `modules_droid.yaml` (`sample_fps: 15`, `resolution: "480"`, `loss_scale: 10`). The preprocessor reads the full 640×360 schema and resolves relative mp4 paths against `data.train_path`. The VAE preprocessor stitches the wrist on top of the two exterior views.

Where each step of the data pipeline happens:

| Step | Where | Set by |
|---|---|---|
| CFG dropout: one prompt in ten becomes empty | dataset preprocessor, a per-sample draw | `mm_configs.cfg_dropout_rate`, `mm_configs.cfg_dropout_seed` |
| Decode every source frame | SeedOmni video loader | `mm_configs.fps: null`, no `max_frames` |
| Stitch video items that carry `_stitch_row` into one clip and drop the other camera items. A clip without that meta is unchanged | `cosmos3_vae` preprocessor | `_stitch_row`, `_stitch_col`, and `_stitch_size` or `_stitch_scale` on each camera item |
| Keep `duration * sample_fps` frames, aligned to `4k + 1` within `[min_frames, max_frames]`, as a fixed-stride prefix; pad short clips with the last frame. A decoded clip already at `sample_fps` and already `4k + 1` is kept whole, so a 33-frame or 17-frame action window stays that length. The mRoPE gets the kept frames' rate, source fps / stride | `cosmos3_vae` preprocessor | `cosmos3_vae.model_config` |
| Map to `[-1, 1]` and resize to a multiple of 32 (VAE stride 16 x patch 2) | `cosmos3_vae` preprocessor | — |
| Chat template with the generation prompt, truncate to 2048, append `[eos, <\|vision_start\|>]` | `cosmos3_text_encoder` preprocessor | `max_sequence_length` |

`dyn_bsz` prices a sample before batching from what the two preprocessors write:
the templated prompt's token count (before the two appended markers), plus the
clip's latent patches (counted on the frames before the resize) and three marker
tokens. That is the reference packer's count, `prompt + 1 + patches + 2`, so
`data.max_seq_len: 45056` packs the same way.

Because it counts before the resize, the price can differ from the resized
tensor's patch count by up to one patch row per axis. The packer still uses
`prompt + 1 + patches + 2`. Under
`train.dyn_bsz_count_mode: effective` the same estimate also feeds the
physical-token cap, so a micro-batch may exceed it by that margin
(`train.dyn_bsz_physical_overflow_ratio` is the allowance, and 1.5 by default).
The recipes keep the default `total` mode, which has no such cap.

The frame choice is the DiT port's; the mRoPE rate is the kept frames' rate,
source fps / stride (the reference's `original_fps / temporal_interval`), which
this port moved off the source rate. The VAE preprocessor refuses a clip the
loader has thinned, since it picks frames on the source timeline.

**Decode cost.** Because the VAE preprocessor picks frames on the source
timeline, the loader has to hand it every source frame: `mm_configs.max_frames`
cannot be used as a decode cap, since the shared loader thins a long clip by
`linspace`, which drops frames the prefix needs. Each DataLoader worker therefore
holds one whole decoded clip (`T x 3 x H x W` `uint8`) before the VAE
preprocessor keeps at most `max_frames` (117) of them: a 10 s, 30 fps, 720p clip
is 300 frames, about 830 MB. For a corpus of long or high-resolution clips, cut
the clips beforehand or budget worker memory for the longest one. An
out-of-memory there kills the worker during decoding, not in the VAE
preprocessor.

## 4. Training

Each recipe loads `pretrained_models/Cosmos3-Nano`. A finished run is not the checkpoint for the next recipe. The order below is the order to run them in this checkout, not a chain of weights.

| Order | Config | Dataset | What it trains |
| --- | --- | --- | --- |
| 1 | `train/t2v/online_t2v.yaml`, or the two-stage pair below | JSONL clips. The recipe ships `dataset/cosmos3-demo/video_dataset_file.jsonl`, with clips under `dataset/cosmos3-demo`. | Text-to-video. Optional, and not required before the action recipes. |
| 2 | `train/action/droid_wam.yaml` | `/mnt/hdfs/veomni/datasets/DROID_mini/seedomni` | DROID policy. `mode: wam`. 15 fps, resolution 480. Checkpoint `outputs/cosmos3_nano_droid_wam`. |
| 3 | `train/action/droid_forward_dynamics.yaml` | The same `DROID_mini` shards | DROID forward dynamics. `mode: forward_dynamics`. Checkpoint `outputs/cosmos3_nano_droid_forward_dynamics`. |

```bash
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/train/t2v/online_t2v.yaml
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/train/action/droid_wam.yaml
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/train/action/droid_forward_dynamics.yaml
```

`droid_wam.yaml` follows the DROID policy window: `success/` only, 32 joint steps, the first-frame joint state prepended, and vision `loss_scale` 10. `droid_forward_dynamics.yaml` follows the forward-dynamics window: both splits and a 16-step chunk. Both still train on `DROID_mini` rather than the full release.

In both DROID recipes, `cosmos3_text_encoder.encode` feeds the MoT directly. The VAE latents pass through `cosmos3_flow_connector.embed_policy` and `cosmos3_action.embed` before reaching the MoT. Its output feeds two terminal nodes: `cosmos3_flow_connector.decode_policy` computes the video loss and `cosmos3_action.decode` computes the action loss.

There is no inverse-dynamics SFT config, no RoboCasa config, and no `joint` SFT config. `joint` is the mid-training draw that picks one of the three modes per sample. RL is not part of this reproduction.

For text-to-video, point `data.train_path` at your JSONL and `mm_configs.data_dir` at the clip root in `t2v/online_t2v.yaml` and `t2v/offline_embedding_t2v.yaml`. The recipes ship `dataset/cosmos3-demo/`.

Two-stage training runs the VAE once instead of every step:

```bash
# Stage 1: builds the VAE only and writes prompt text + latent per sample.
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/train/t2v/offline_embedding_t2v.yaml
# Stage 2: the VAE stays on meta; prompts are tokenized as the cache is read.
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/train/t2v/offline_training_t2v.yaml
```

The cache holds each sample's prompt after CFG dropout. Whether a row is dropped
depends only on `cfg_dropout_seed`, its clip path and its prompt, so stage 1
drops the same prompts an online run with the same seed would, and so does a
resumed run. The same rows are dropped in every epoch; the recipes train one. The VAE frame settings decide what is in the cache,
which is why `t2v/modules_offline_embedding_t2v.yaml` repeats them. A cache written
before the kept-frame rate change stores the old rate, and stage 2 feeds that
cached rate to the mRoPE as it is: it never recomputes the rate from the clip.
Re-embed such a cache into a new directory (the writer refuses to overwrite
existing shards) and point `offline_training_t2v.yaml` at that directory.

The recipes keep `mixed_precision.enable: false`: weights are bf16 end to end,
like the reference's. The connector noises in fp32 (the bf16 VAE latents are
promoted first) and casts only at `proj_in`; the sigma, timestep and target tensors it
passes between its nodes stay fp32 because nothing casts the graph inputs. With
mixed precision on, FSDP would cast them to `param_dtype`.

The sigma / noise / clean-prefix stream comes from a CPU generator in the flow
connector, seeded `seed + dp_rank`, and is checkpointed per rank with that
module, so a resumed run continues the same stream; see
[Module Sampling State](../mixins/module_rng_state.md).

A run resumed from a checkpoint trains the same steps as an uninterrupted one,
bit for bit, in both the online and the offline-training recipe (measured on
4 cards, resuming at step 3 of 6). Both read a `mapping` dataset, whose sampler
cursor is saved exactly. Keep it: with `datasets_type: iterable` on more than
one dp rank the stream is wrapped in `ShardedIterableDataset`, which saves no
cursor, so a resumed run starts the data over.

## 5. Text-to-video inference

Run from the repository root with a complete checkpoint, including its VAE
and tokenizer. The launcher uses BF16 weights and FlashAttention 2 on one GPU.
Override `model.model_path` to select your local checkpoint:

```bash
python tasks/omni/infer_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/infer/t2v/t2v.yaml \
  --model.model_path pretrained_models/Cosmos3-Nano \
  --infer.prompt '<json caption>'
```

The default clip is 17 frames at 256x448, with 35 denoising steps, guidance 6,
24 fps and seed 0. A single H20 96 GB has also been verified with 25 frames at
480x832 using the released Karras schedule in the existing VeOmni environment
(PyTorch 2.11, Diffusers 0.37):

```bash
python tasks/omni/infer_omni.py configs/seed_omni/Cosmos3/cosmos3_nano/infer/t2v/t2v.yaml \
  --model.model_path pretrained_models/Cosmos3-Nano \
  --infer.prompt '<json caption>' \
  --infer.output_dir outputs/cosmos3_nano_t2v_480 \
  --infer.generation_kwargs.num_frames 25 \
  --infer.generation_kwargs.height 480 \
  --infer.generation_kwargs.width 832
```

Replace `<json caption>` with the JSON text training reads from `caption_json`.
The video is written to `<infer.output_dir>/t2v/generated_video_0.mp4`; the
default output directory is `outputs/cosmos3_nano_t2v`. Pixel sides must be
multiples of 32 and the frame count must be `4k+1`. A 720-class run uses
704x1280; 720 itself is not a legal pixel height.
The released VAE fixes spatial compression at 16 and temporal compression at 4;
incompatible `spatial_scale` or `temporal_scale` request overrides are rejected
before denoising.

The FSM runs `prompt_encode`, loops over `denoise_step`, then enters
`video_decode` when the flow connector signals `video_complete`.
`encode_prompt` embeds the prompt once, and embeds `negative_prompt` the same
way for CFG. Each denoise step reruns both towers: the generation queries and the
reasoner keys share a softmax, and this MoT has no KV cache. The flow connector
packs the two prompts as two samples, predicts the training velocity
`noise - clean`, combines them with `guidance_scale`, and steps the release
UniPC scheduler, preserving the checkpoint's Karras sigmas. `resolution` is not
read. `flow_shift` is forwarded into the scheduler config and does not change
the active Karras schedule: UniPC selects it before the shifted-flow branch.
The generation FSM, including the MoT forward, runs under `torch.no_grad`.
The VAE denormalizes the latent and decodes it
to a uint8 clip at `fps` (24), preserving that rate in the video metadata.
`num_inference_steps` must be from 1 through `num_train_timesteps` (1000). The
connector pins the UniPC begin index to 0 after `set_timesteps`, so a repeated
first timestep still finishes the last step. The connector rejects a fractional
`fps` before denoising. The shared video
writer requires the same whole-number rate and rejects a fractional one rather
than silently truncating it. RoPE
inverse frequencies and sinusoidal timestep frequencies stay FP32 across model
casts and materialization. Split-checkpoint loading rebuilds both tables in
`_init_weights`, because Transformers replaces non-persistent buffers without
calling `_apply`. A RoPE buffer left on another device is rebuilt and written
back on the next forward.

The CPU tests under `tests/seed_omni/modules/cosmos3/` cover the T2V FSM, CFG,
latent shapes, VAE denormalization, direct checkpoint loading, and frequency
precision across dtype casts and meta materialization. The inference tests also
exercise modules with different dtypes and independently placed MoT/connector
devices; the latter case requires an accelerator:

```bash
pytest tests/seed_omni/modules/cosmos3/ -q
```

## 6. What is not supported

- **Image-to-video, video-to-video, and audio** on the text-to-video launcher. Training can mask a clean latent prefix. `infer/t2v/t2v.yaml` does not. Action inference has its own launchers, and each sets `infer_type`. `infer/action/wam.yaml` keeps latent frame 0 clean and denoises the later video frames and the action together. `infer/action/forward_dynamics.yaml` keeps latent frame 0 and the whole action clean. `infer/action/inverse_dynamics.yaml` keeps every latent frame clean and denoises only the action. Those three launchers leave `data.train_path` empty. The argument builder still requires the field, and the request itself comes from `infer.videos` and `infer.prompt`.
- **Inverse-dynamics SFT, the mid-training `joint` mixture, RoboCasa, and RL.**
- **Reasoner text generation and the vision encoder.** `lm_head` is still unused.
- **Sequence parallelism.** The joint attention spans a whole sample, so every
  module runs with `ulysses_size: 1`; the MoT raises otherwise.
- **Several clips per sample.** One prompt, one clip, and at most one action.
- **Sparse-MoE feed-forwards and the autoregressive text loss.**
