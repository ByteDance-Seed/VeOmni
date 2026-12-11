# Data Flow

Read this for changes to `conversation_list`, CPU preprocessing, dummy items,
chat templates, raw data transforms, or request preprocessing.

## Pipeline

1. `seedomni_transform.py` builds `{"conversation_list": [ConversationItem, ...]}`
   from raw data and decoded media, then runs `OmniProcessor` (built from active
   graph modules in `OmniTrainer._build_data_transform`).
2. Preprocessors run serially in module declaration order on each sample,
   mutating `ConversationItem.value` and `meta` in place (including
   `_omni_token_len`, `labels`, and per-sample `is_dummy` anchors).
3. `SeedOmniCollator` groups per-sample dicts (after optional `dyn_bsz` batching)
   into `{"conversation_list": [[...], ...]}` plus aligned extra keys.
4. Module `pre_forward` selects items by `type`, `role`, and `meta` tags and
   moves tensors to the module device.
5. Module forward runs GPU work and returns a dict; `post_forward` writes
   outputs back to carrier items and returns `{"conversation_list": conversation}`
   (and optional scalar `"_loss"`).

## Preprocessor Contract

`ModulePreprocessorBase` lives in `veomni/models/seed_omni/modules/module_processing_base.py`
(`docs/seed_omni/mixins/module_preprocessor.md`).

- Implement `preprocess_conversations(conversation_list, inference=False, **kwargs)`
  mutating `ConversationItem.value` and `meta` in place.
- Keep preprocessors picklable, weight-free, and CPU-only (tokenizer, media
  processors, config values, special token IDs) so they run in DataLoader workers.
- Shared by training (per sample in `seedomni_transform`) and inference (once in
  `OmniInferencer` before the FSM).
- Use `inference=True` for inference-only behavior (skip FSDP dummy injection;
  append generation prompts). When `inference=False` and a modality is absent,
  append a per-sample `is_dummy=True` item with `_OMNI_TOKEN_LEN` set.
- Implement `bind_dummy_inputs()` on each media module's `ModulePreprocessorBase`
  subclass (`OmniProcessor` invokes it on the preprocessor, not the model class)
  and reject processor/config image-size mismatches early rather than failing
  deep in forward.

## Dynamic Batching (`dyn_bsz`) Contract

1. **Stamp `_OMNI_TOKEN_LEN` on every `ConversationItem`** (import from
   `veomni.models.seed_omni.utils.conversation`):
   - **Text encoders**: `TextEncoderChatTemplate.tokenize` / `merge_text_embeds`
     set `_OMNI_TOKEN_LEN` and `labels` automatically. Overrides (e.g.
     `BagelChatTemplate`) must set `_OMNI_TOKEN_LEN = int(token_ids.numel())`
     and `labels` (`IGNORE_INDEX = -100` for masked positions).
   - **Media / codec / VAE preprocessors**: set `_OMNI_TOKEN_LEN` on **both**
     real items and `is_dummy=True` placeholders to the exact token count the
     GPU hook emits into the sequence.
   - Derive token counts from module config (e.g. `vision_config.patch_size`,
     `vq_config.num_patches`) — never from permissive `getattr(processor, ..., 1)`
     fallbacks or fixed class constants that can diverge from the real grid.
2. **Inject `is_dummy=True` per sample, never per batch**:
   - `seedomni_transform` runs `OmniProcessor` per sample (`len(conversation_list) == 1`)
     before `dyn_bsz` packs micro-batches. Always loop `for sample in conversation_list:`
     and append the dummy to each sample missing that modality when `not inference`.
   - Keep all selected items (real + `is_dummy=True`) in the module's GPU
     `pre_forward` batch rather than dropping dummies when another sample has
     real media.
3. **Length computation (`veomni/data/dataset.py`)**:
   - `get_length_fn` (`count_mode="total"` and `physical_token_cap`): sums
     `_OMNI_TOKEN_LEN` over all items **including** `is_dummy=True`.
   - `get_length_by_labels_fn` (`count_mode="effective"`): skips `is_dummy=True`;
     sums `(labels != IGNORE_INDEX).sum()` for text, `_OMNI_TOKEN_LEN` for
     `role == "assistant"` media, and `0` for `role == "user"` media.

## Item Routing, Carrier vs `batch`/`ctx`, & Zero-Sync Metadata

- **Carrier vs `batch` / `ctx` ownership**:
  - Keep **per-item modality payloads and immutable CPU item metadata** on
    `ConversationItem` (`value`, `_OMNI_TOKEN_LEN`, `labels`, per-item CPU
    geometry/raw IDs).
  - Pass **cross-module auxiliary activations and handoff state** via explicit
    `batch` keys returned from `post_forward` and consumed as explicit kwargs in
    `pre_forward`, assigning a distinct key per consumer on fan-out edges so
    each consumer safely clears its own key to `None` in `post_forward`. Pass
    **FSM step state** via explicit `ctx` keys returned from and accepted by
    `generate*` endpoints. Do **not** create a `carrier.py` side-channel or
    stash batch/step-level state onto `conversation_list[0][0].meta`.
- **Zero-sync host metadata**:
  - Retain Python shape/length lists alongside device tensors whenever metadata,
    packing, or padding calculations need them — never bounce device tensors
    back to Python via `.tolist()` or `.item()`.
  - Keep per-item geometric metadata on CPU so downstream position-encoding
    builders read host values without D2H syncs.
  - Compute sequence lengths and supervised target counts on CPU **before**
    `.to(device, non_blocking=True)` and pass host counts into loss helpers so
    branch selection never synchronizes the accelerator.
- Filter by `iter_desired_items(..., types=, roles=, meta=)` using the same
  filter in CPU preprocessors and GPU hooks (`meta[_IMG_TAG_KEY]` = `"und"` /
  `"gen"` / `"edit"`). Use family-specific `meta` keys when splitting an item
  into internal phases.
- Dummy items set `is_dummy=True` and preserve the `role` and tags of real
  items; real-only filters check `not item.is_dummy`.
- **Read tail items after merge**: `maybe_merge_outputs` pops merged items, so
  read `conversation_list[-1]` *after* merging rather than mutating a cached
  reference to a dropped item.
- **Do not seal items a downstream node still consumes**: if flushing generated
  text renames `type` from `"output"` to `"text"`, avoid sealing on paths where
  a downstream node expects `type == "output"`.
- **Use producer-defined typed metadata**: e.g. read
  `meta[AUDIO_METADATA_KEY].sampling_rate` rather than ad-hoc string keys.

## Chat Template Invariants

- Validate chat templates at **token-ID and supervision-label level** against
  upstream's Jinja template using the checkpoint's actual `tokenizer.json`
  (rendered-string equality alone misses BPE boundary and special-token splits).
- Cover single-turn, multi-turn (verifying EOS/stop token placement and masking
  at turn boundaries), media-bearing turns, and generation prompts.
- Ensure inference generation prompts match training prefixes token-for-token
  (including any forced modality-start tokens such as `<begin_of_image>`).

## Training vs Inference

- Training keeps every active graph node participating via real-shaped dummy
  items when a modality is absent.
- Inference skips absent optional inputs; if a node generates a raw item mid-FSM,
  the consuming module preprocesses it on the fly in `generate`.
