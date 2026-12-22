# Qwen-Audio-3.1-Jev-Tiny

[Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) (`qwen-audio-jev`, `variant: tiny`)
is an audio decision model: given a recording, a question and candidate specifications it returns a structured
decision through three heads:

- **Choice** — select one option from 2–64 candidates.
- **Noul** — probability in `[0, 1]` that a proposition about the audio is true.
- **Score** — expected level over 2–10 ordered rating levels.

The model combines a Whisper-style log-mel frontend, a Qwen3-block audio encoder, an audio adaptor, a Qwen3.5 dense
text backbone (`Qwen3_5TextModel`) and three linear decision heads that read the hidden state at a trailing `<decide>`
token. It does not generate text.

## Supported Scope

VeOmni registers the model as `qwen_audio_jev` for the Hugging Face / ModelScope checkpoint layout:

- `QwenAudioJevConfig` (`veomni/models/transformers/qwen_audio_jev/configuration_qwen_audio_jev.py`) loads the released
  `config.json` (`variant: tiny`, nested `text_config`, `audio_config` dict) and keeps the original `audio_config` keys.
- `QwenAudioJevForAudioDecision` (`veomni/models/transformers/qwen_audio_jev/modeling_qwen_audio_jev.py`) reuses
  VeOmni's standalone `Qwen3_5TextModel` and `Qwen3DecoderLayer` / `Qwen3RMSNorm` building blocks, so every op goes
  through the shared `VeomniOp` handles (`rms_norm`, `gated_mlp`, `rope`, `attention`, and the Qwen3.5 GatedDeltaNet
  rows). Parameter names match the released checkpoint one-to-one (`language_model.*`, `audio_encoder.*`,
  `audio_adaptor.*`, `jev_decision_head.*`), so no conversion is needed on load or export.
- The audio encoder attention uses a block-causal mask that varlen FlashAttention cannot express, so it always runs on
  `sdpa`/`eager` even when `model.ops_implementation.attn_implementation` selects a FlashAttention backend for the
  text backbone.
- Only the **Tiny** variant is ported. The base variant (Qwen3.5-MoE backbone, 32-block audio encoder, adaptor layers)
  raises `NotImplementedError`.
- Sequence/context parallelism (`ulysses_size > 1`, `cp_size > 1`), streaming decision rows and `train.freeze_*`
  shortcuts are not supported yet; both the packed audio placeholder spans and the audio features are not sharded
  across SP ranks. Full fine-tuning and VeOmni LoRA work.
- Packed multi-segment micro batches need kernel-backed Qwen3.5 linear attention (`causal_conv1d` /
  `chunk_gated_delta_rule`); the eager GatedDeltaNet ops only support a single collated segment (for example
  `micro_batch_size: 1`) and raise on multi-segment rows.

## Data Format

The `qwen_audio_jev` data transform (`veomni/data/data_transform.py`) reads the upstream labelled Jev JSONL format,
so data prepared with the [Qwen-Audio-Jev tooling](https://github.com/QwenAudio/Qwen-Audio-Jev) trains directly:

```json
{"id":"dog-0001","task_id":"esc10","split":"train","request":{"task":"choice","question":"Which sound is most prominent in audio_0?","criteria":["chainsaw","dog","rain"],"audio":["audio/dog.wav"]},"target":"dog"}
```

- `request.task` is `choice`, `noul` or `score`. Choice `criteria` accepts a list of option names, a list of
  `{name, description}` records, or a JSON-encoded string; a raw `{name: description}` mapping is rejected because
  Arrow unifies object keys across JSONL rows before the transform sees them. Noul accepts `[0, 1]` or
  `{"true": ..., "false": ...}`; Score accepts 2–10 ordered level strings.
- `request.audio` holds one or two 16 kHz-friendly local audio paths. Relative paths resolve against
  `data.mm_configs.audio_root` (default: current working directory). Decoding uses `librosa`/`soundfile`; the
  released FunASR frontend uses FFmpeg, so resampled (non-16 kHz) clips can differ by resampling rounding.
- `split` must be `train` when present (validation/test rows are rejected by the training transform, matching the
  upstream trainer). `target` is validated against `request`.
- VeOmni loads JSONL through `datasets`/Arrow, which unifies the schema across all rows and files of one dataset load.
  Keep one task (and one `target` type) per dataset load: run one task per training run, or load different tasks from
  independently loaded dataset sources (e.g. separate entries in a multisource config), because separate files placed
  together under one `data.train_path` are still combined by a single `load_dataset` call and cast to one schema. The
  default `interleave` multisource type requires aligned schemas, so mixed-schema sources need
  `data.multisource_datasets_type: veomni_weighted_multisource` with `data.datasets_type: iterable`. For
  Choice requests, encode `criteria` as a list of names / `{name, description}` records or as a JSON-encoded string
  (both are parsed per row); a raw dict-form `criteria` is rejected because Arrow shares one key set across the load
  and fills keys missing from a row with `null` descriptions.
- The transform reproduces the upstream prompt exactly: system message `You are an audio decision model. Base each
  answer on the supplied audio.` plus the compact request JSON, then the user turn with
  `<|audio_start|><|FUNAUDIO:i|><|audio_end|>` spans tokenized into audio placeholder tokens and a trailing `<decide>`
  token. Mel features come from the checkpoint's `mel_filters.npz` (looked up next to the tokenizer or via
  `data.mm_configs.mel_filters_path`) with the upstream Whisper log-mel formula (400-point FFT, 160 hop, 128 mel
  bins).
- Long clips are split into `window_size`-frame windows (6000 by default) and encoded independently, matching the
  upstream encoder. Batched chunks are padded to the longest chunk in the micro batch; conv1 rows past each chunk's
  valid length are masked before conv2, so batched encoding matches encoding each clip on its own for every length.
  The trainer passes the model config's `window_size` and `frames_per_token = 4 * adaptor_downsample_rate` into the
  transform and rejects conflicting `data.mm_configs` overrides at setup, so placeholder counts and the encoder
  geometry cannot drift apart.

The model owns the packed layout through `get_extra_collate_infos()` and `get_metadata_collate_func()`: per sample
audio features are concatenated into padded encoder chunks on CPU dataloader workers, placeholder spans and decision
positions are shifted for packed rows (and stay at real sample ends when `train.pad_to_length` adds a padding tail),
and the forward pass reads no host-device synced metadata. `jev_labels`, `choice_labels`, `noul_labels`,
`score_labels` (inactive rows use `IGNORE_INDEX`) and the option/level counts drive the loss; the `labels` tensor
stays `IGNORE_INDEX` because there is no next-token objective.

## Loss

`qwen_audio_jev_decision_loss` matches the upstream `supervised_loss`: Choice uses cross-entropy over the first
`choice_counts` logits of each active row, Noul uses binary cross-entropy with logits, and Score preserves fractional
levels through adjacent-level interpolation. Every supervised question contributes one per-row loss (Choice/Noul/Score
rows are weighted equally, as in the upstream per-sample trainer). The model returns `outputs.loss = {"jev_loss":
loss}`, the sum of active per-row losses over the supervised-row count (`jev_labels`); VeOmni's `mean_global_loss`
normalizes it by the global supervised-question count across micro batches and DP ranks, so the optimizer step
optimizes the mean loss over all supervised questions. Detached per-head means are reported through
`outputs.aux_metrics` (`choice_loss`, `noul_loss`, `score_loss`) for diagnostics. Use the default
`train.dyn_bsz_count_mode: total`; the `effective` count mode reads `labels` and sees zero supervised tokens.

## Training Example (ESC-10)

Download the checkpoint (`Qwen-Audio-3.1-Jev-Tiny`) from Hugging Face or ModelScope and place it at
`Qwen-Audio-3.1-Jev-Tiny` in the repository root (or set `model.model_path` in the config to the directory where you
saved it). Prepare the upstream ESC-10 manifests (`train.jsonl`, `validation.jsonl`, `test.jsonl` plus `audio/`; see
the ESC-10 notebook in [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/finetune)) under
`data/esc10`. Then run:

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen_audio_jev/qwen_audio_jev_tiny_esc10.yaml
```

`configs/multimodal/qwen_audio_jev/qwen_audio_jev_tiny_esc10.yaml` sets `audio_root: data/esc10`,
`max_seq_len: 512`, `train_size: 32000` (tokens; with `dyn_bsz`, steps per epoch is
`ceil(train_size / (global_batch_size * max_seq_len))`), `dyn_bsz_buffer_size: 32`, and exports Hugging Face weights
(`checkpoint.save_hf_weights` defaults to true) to `outputs/qwen_audio_jev_tiny_esc10/checkpoints/global_step_*/hf_ckpt`.

Under FSDP2 mixed precision keep `accelerator.fsdp_config.mixed_precision.cast_forward_inputs: false` (set in that
config): the collator emits FP32 Score and Noul targets, and forward-input casting would round fractional targets such
as `2.999` to BF16 before the loss sees them. The model raises if a floating target arrives narrower than FP32; audio
features are still cast explicitly to the encoder weight dtype inside `encode_audio`.

On a single GPU (no multi-rank FSDP2 wrap) use `accelerator.fsdp_config.fsdp_mode: ddp`,
`init_device: cuda`, `mixed_precision.enable: false` (bfloat16 weights), and on hosts without a usable FlashAttention
build add:

```yaml
model:
  ops_implementation:
    attn_implementation: sdpa
```

The exported directory holds `config.json`, tokenizer files and the weights in the released key layout. The weights
are `model.safetensors`, or shard files plus `model.safetensors.index.json` when the source checkpoint is sharded. To
run the upstream inference SDK on it, copy `modeling_jev.py`, `configuration_jev.py`, `audio_jev.py` and
`mel_filters.npz` from the base checkpoint next to the exported weights, or load the tensors into the upstream
`JevForAudioDecision` with `strict=True`.

## Verification

- `tests/models/transformers/qwen/test_qwen_audio_jev.py` covers registry/config loading, forward/loss/gradient
  parity against a Transformers-module reference (including a BF16-unrepresentable FP32 Score target), packed
  micro-batch parity (including per-head means), padded audio batch parity, head-width validation, initialization,
  eager linear-attention collator handling (single segment allowed, multi-segment rejected), two-request fallback
  boundaries, the collate hook, and save/reload round-trip.
- `tests/models/transformers/qwen/test_qwen_audio_jev_accelerator.py` runs one mixed linear-attention case on the
  accelerator (host kernel causal conv with eager delta rule) through `MainCollator`, comparing the packed collated
  forward/backward and unpacked fallback against the kernel reference.
- `tests/data/test_qwen_audio_jev_data.py` checks the exact upstream prompt layout, Choice/Noul/Score targets,
  paired-audio spans, validation errors, and packed metadata construction.
