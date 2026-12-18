# SeedOmni Data Format

This guide describes the **on-disk conversation schema** used by SeedOmni
(`data_type: seedomni`) and the multisource preprocessors under
``veomni/data/seed_omni/preprocess``. Preprocessors normalize each dataset's
raw `conversations` column into a uniform `system` / `user` / `assistant` /
`tool` turn list so the same pipeline feeds understanding (I2T / V2T / A2T),
multimodal tool-use SFT, generation (T2I), and interleaved editing / UG
training.

## Pipeline overview

```
parquet row (conversations + images)
        │
        ▼  conv_preprocess(<source_name>, …)
        │  veomni/data/seed_omni/preprocess
        ▼
seedomni_transform.process_seedomni_example
        │  veomni/data/seed_omni/seedomni_transform.py
        ▼
raw_batch["conversation_list"]  →  OmniModel modules (SigLIP / VQVAE / …)
```

Set `data.data_type: seedomni` and point `data.train_path` at a multisource YAML
(see ``configs/seed_omni/Janus/data.yaml``). Each source's ``names`` entry
must match a key in ``SEED_OMNI_PREPROCESSOR_REGISTRY`` (or add your own
preprocessor under ``veomni/data/seed_omni/preprocess`` and import it from that package).

## On-disk row schema (parquet / jsonl)

Each training sample is one row:

| Column | Type | Description |
|--------|------|-------------|
| `source_name` | `str` | Preprocessor id, e.g. `imagenet1k`, `tulu-3-sft-mixture`, `sharegpt4v_cap_100k`, `cota_choice` |
| `conversations` | JSON bytes / list | Chat messages (see below) |
| `images` | `list[bytes]` | PNG/JPEG bytes, consumed **in conversation order** for every `{"type": "image"}` placeholder |
| `videos` | `list[bytes \| str \| {"path", "start", "end"}]` | Optional; paired in order with every `{"type": "video"}` placeholder. A dict reads `[start, end)` seconds from a shared file |
| `audios` | `list[bytes \| str]` | Optional; paired in order with every `{"type": "audio"}` placeholder |

Media bytes are **not** embedded inside `conversations`. Each media item is a
placeholder; `seedomni_transform` pairs them with `images[0]`, `images[1]`, …
in order, and likewise per modality.

- **Audio** is decoded at the clip's native sampling rate and recorded in
  `meta["audio_metadata"].sampling_rate` (both for standalone audio items and
  in-video audio tracks), so downstream modules can resample to their own target
  rates (e.g. 16 kHz for an audio tower, 24 kHz for a speech codec) while
  preserving wall-clock alignment for TMRoPE. `wav` / `flac` / `ogg` / `mp3`
  decode directly; `m4a` / `aac` / `wma` fall back to `audioread`. For raw
  waveform arrays without a container header, declare their native rate via
  `data.mm_configs.audio_sampling_rate`. Segment audio clips to fit the encoder
  window (e.g. ≤ 30 s for the Qwen3-Omni tower).
- **Video** is decoded and frame-sampled once in the data layer, recording the
  source clip's `fps`, frame count, and kept `frames_indices` in
  `meta["video_metadata"]` (query `frame_timestamps()` and `duration` on the
  metadata; see [Media](../design/media.md#3-timeline-rules)). A
  `{"path", "start", "end"}` ref reads that half-open window of a shared file;
  the recorded indices are relative to the window. For pre-decoded
  frame lists (PIL images or image bytes), declare the source capture rate via
  `data.mm_configs.frames_fps`.

## Normalized turn layout

Each preprocessor in `veomni/data/seed_omni/preprocess` converts a source row
into `(constructed, media_refs)`:

```python
constructed = [
    ["user", ("image", None, {"_img_tag": "und"}), ("text", "Describe this image in detail.")],
    ["assistant", ("text", "A cat on a sofa.")],
]
media_refs = {"image": ["<user_png_bytes>"]}
```

Rules:

- **Content types**: `text`, `image`, `video`, `audio`.
- **Text** carries the string in its tuple value `("text", "...")`.
- **Media** uses `None` as its tuple placeholder `("image", None[, meta])` and
  is paired positionally with `media_refs[type]` (`images`, `videos`, `audios`).
- **Input vs target** is determined by **`role`** (and optional `meta["_img_tag"]`):
  - `role in ("user", "tool")` + `type == "image"` (`_img_tag: "und"` / `"edit"`) → vision / context encoder input (`loss_mask=0`)
  - `role == "assistant"` + `type == "image"` (`_img_tag: "gen"`) → VQVAE / generation target
  - `role in ("user", "tool")` + `type == "audio"` → audio-encoder input (`loss_mask=0`)
  - `role == "assistant"` + `type == "audio"` → target speech for a talker
    module.

## Built-in source schemas

### 1. Understanding (I2T — `sharegpt4v_cap_100k` / `sharegpt4v_sft`)

ShareGPT-style `from` / `value` turns with `<image>` placeholders paired with
`images`:

```json
{
  "source_name": "sharegpt4v_cap_100k",
  "conversations": [
    {"from": "human", "value": "<image>Describe this image in detail."},
    {"from": "gpt", "value": "A cat on a sofa."}
  ],
  "images": ["<user_png_bytes>"]
}
```

(`llava_video` uses the same `from` / `value` layout with `<image>` or `<video>`
paired with `videos`; `voice_assistant` pairs `"from": "human"` turns with
`audios`; audio QA/MCQ sources `esc50_choice`, `cota_choice`, and their `_chat`
variants use the same `from` / `value` + `audios` layout with per-turn
`meta["thinking_mode"]` — `cota_choice` requires `reasoning_content` on the
`gpt` turn (forwarded to `meta["reasoning_content"]`), while `cota_choice_chat`
folds its `Summary:` into the natural-language answer text instead of metadata
— and can be prepared from raw parquets with
`scripts/multimodal/convert_data/audio_mcq_to_parquet.py` (override the default
`source_name` to a `_chat` variant via `names:` in the multisource `data.yaml`
or `source_name=...`); text-only
`tulu-3-sft-mixture` takes
`"conversations": {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`.)

### 2. Generation (T2I — `imagenet1k`)

Comma-separated class labels in `conversations` paired with the target image in
`images` (emits a `user` text prompt and an `assistant` image with
`_img_tag: "gen"`):

```json
{
  "source_name": "imagenet1k",
  "conversations": "Sydney Opera House, opera house",
  "images": ["<gen_png_bytes>"]
}
```

### 3. Interleaved source & target images (`seed_edit_p23_multi_turn`)

ShareGPT-style turns where `human` `<image>` marks a user source image
(`role="user"`, `_img_tag="edit"`) and `gpt` `<image>` marks an assistant target
image (`role="assistant"`, `_img_tag="gen"`):

```json
{
  "source_name": "seed_edit_p23_multi_turn",
  "conversations": [
    {"from": "human", "value": "<image>Make the sky sunset orange."},
    {"from": "gpt", "value": "<image>"}
  ],
  "images": ["<user_png_bytes>", "<gen_png_bytes>"]
}
```

`images[0]` pairs with the `human` source placeholder; `images[1]` pairs with
the `gpt` target placeholder.

### 4. Multimodal tool-use SFT (`multimodal_tool_sft` / `insight_doc_sft`)

Standard OpenAI-shaped messages with `system`, `user`, `assistant` (carrying
`tool_calls` and optional `reasoning_content`), and `tool` (carrying
`tool_call_id` and interleaved text/image blocks):

```json
{
  "source_name": "multimodal_tool_sft",
  "conversations": [
    {"role": "system", "content": "...", "tools": [{"type": "function", "function": {"name": "image_zoom_in_tool", "parameters": {}}}]},
    {"role": "user", "content": [{"type": "text", "text": "Image 0:"}, {"type": "image"}, {"type": "text", "text": "What is the JOB NO.?"}]},
    {"role": "assistant", "content": "I will zoom into the top-left corner.", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "image_zoom_in_tool", "arguments": "{\"img_idx\": 0, \"bbox_2d\": [38, 136, 507, 285]}"}}]},
    {"role": "tool", "tool_call_id": "call_0", "content": [{"type": "text", "text": "Image 1:"}, {"type": "image"}]},
    {"role": "assistant", "content": "The JOB NO. is 7301275."}
  ],
  "images": ["<raw_page_bytes>", "<cropped_zoom_bytes>"]
}
```

`images` stays a single ordered list paired positionally with every
`{"type": "image"}` block across `user` and `tool` turns. Use
`scripts/multimodal/convert_data/insight_doc_to_parquet.py` to convert
`m-Just/InSight-doc-SFT-18k` into this schema.

## After transform: `conversation_list`

`seedomni_transform` constructs a per-sample list of
:class:`~veomni.models.seed_omni.utils.conversation.ConversationItem` and runs
`OmniProcessor.preprocess(conversation_list)` in the Dataset stage (before
dynamic batching and `SeedOmniCollator`):

```python
ConversationItem(
    type="text" | "image" | "video" | "audio",
    value=torch.Tensor,  # token_ids for text; normalized patches/pixels/waveforms for media
    role="system" | "user" | "assistant" | "tool",
    is_dummy=False | True,  # per-sample FSDP anchor injected when a modality is absent
    meta={
        "_omni_token_len": int,  # token length contributed by this item (used by dyn_bsz)
        "labels": torch.Tensor,  # on text items (IGNORE_INDEX = -100 for masked spans)
        ...,
    },
)
```

`system` is a real role on the carrier, not something the data layer folds away,
because what a system turn means is the text encoder's decision:

| Encoder | A `system` item becomes |
|---------|-------------------------|
| DeepSeek-V4.1 | a real system block (an opening one, or a mid-conversation one that counts as a user turn for the assistant header) |
| Qwen3 / Qwen3-VL / Qwen3-Omni | `<\|im_start\|>system` in the ChatML stream |
| Janus | the text, with no marker — Janus' wire format has no system turn, so check the sample before relying on one |
| Bagel | dropped: its packing selects `exclude_roles=["system"]` |

`tulu-3-sft-mixture` still folds its single leading system message into the first
user turn rather than emitting a `system` row, because that is what its upstream
template does: a property of that source, not of the carrier.

Because `OmniProcessor` runs inside `seedomni_transform`, each sample already
carries `_omni_token_len`, `labels`, and any per-sample `is_dummy=True`
placeholders when it reaches `DynamicBatchingSizeDataset` / `TextBatchingStrategy`:

- `dyn_bsz_count_mode: total` (and `physical_token_cap` via `get_length_fn`) sums
  `meta["_omni_token_len"]` across **all** items in `conversation_list`,
  **including** `is_dummy=True` placeholders.
- `dyn_bsz_count_mode: effective` (`get_length_by_labels_fn`) skips
  `is_dummy=True` items and sums `(meta["labels"] != -100).sum()` on text items
  plus `meta["_omni_token_len"]` on `role == "assistant"` media items (`0` on
  non-`assistant` `user` / `tool` media items).

`SeedOmniCollator` then groups the selected per-sample dicts into a micro-batch
`{"conversation_list": [sample_0, sample_1, ...]}` for `OmniModel.forward`
(see [Architecture](../design/architecture.md#3-training-flow)).

## Multisource training

A family declares its data sources in its own `data.yaml` (Janus:
`configs/seed_omni/Janus/data.yaml`). Launch with:

```bash
# In-tree stand-in config:
bash train.sh tasks/omni/train_omni.py configs/seed_omni/fake_model/train/base.yaml

# Janus family config:
bash train.sh tasks/omni/train_omni.py configs/seed_omni/Janus/janus/train/base.yaml
```

See [Training and Inference](training_and_inference.md) for the full convert → train → resume → infer pipeline.

## Custom datasets

Add a module under `veomni/data/seed_omni/preprocess`, import it from that package's `__init__.py`, and return
`(constructed, media_refs)`, where `constructed` is the internal tuple form and
`media_refs` keys the sample's media refs **by the item type they pair with**:

```python
(
    [
        ["user", ("text", "..."), ("image", None), ("text", "...")],
        ["assistant", ("image", None), ("text", "...")],
    ],
    {"image": image_refs},   # one ref per ("image", None) entry, in order
)
```

A text-only sample returns `{}` for `media_refs`. Each modality key (`"image"`,
`"video"`, `"audio"`) is decoded through `MEDIA_FETCHERS`
(`veomni/data/seed_omni/utils/media.py`), which is shared with inference request
building (`OmniProcessor.__call__` → `fetch_media` → `build_conversation`) so
training and inference produce the same payload types and `item.meta` fields.

Register with `@SEED_OMNI_PREPROCESSOR_REGISTRY.register("your_source")`, set
`source_name: your_source` in the dataset config, route items by `role`, and
verify that the length of each `media_refs[modality]` list matches the number of
`(modality, None)` placeholders in `constructed` (see
`voice_assistant_preprocess`).
