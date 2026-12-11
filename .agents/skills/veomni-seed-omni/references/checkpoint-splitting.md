# Checkpoint Splitting

Read this when adding or updating SeedOmni split-checkpoint layouts or conversion scripts.

## Source Files

- `veomni/models/seed_omni/modules/fake_model/convert_model.py` (minimal template)
- `veomni/models/seed_omni/modules/<family>/convert_model.py`
- `veomni/models/seed_omni/modules/<family>/hf_layout.py`
- `veomni/models/seed_omni/utils/convert_registry.py` (`convert_checkpoint`,
  `attach_module_assets`, `load_family_graphs`)

## Prefer `OmniHFLayout`

When every module is a key-prefix slice of the upstream checkpoint, register an
`OmniHFLayout` in `modules/<family>/hf_layout.py` (`utils/hf_layout.py`). One
declaration provides offline conversion, direct upstream loading (training and
inference), and HF export. Put weight transforms beyond prefix renaming in the
module's checkpoint tensor converter (e.g. MoE expert packing on the wrapper),
list stored duplicates of tied weights in `tied_source_keys`, and use
`convert_model.py` when combining multiple sources, repacking tensors, or
generating assets. If a converter packs/reshapes tensors or converts from a quantized storage
dtype (e.g. fp8, packed int8), also declare `export_state` on
`OmniHFModuleLayout` to map tensors back to the source layout — without it,
`save_hf_source_checkpoint` raises when live keys, shapes, or quantized dtypes
differ from the source (plain casts among `float64`, `float32`, `bfloat16`, and
`float16` do not need `export_state`).

Validate layouts with a round trip: load the upstream root, export via
`save_hf_source_checkpoint`, and compare keys, dtypes, shards, and values
(`tests/seed_omni/model/test_hf_layout.py`).

## Converter Rules

- Register family converters in `OMNI_CONVERT_REGISTRY` under the upstream
  `model_type`. Return `{"modules": {name: module}, "training_graphs",
  "generation_graphs", "infer_type"}`. `convert_checkpoint` saves the full omni
  root via `OmniModel.save_pretrained`.
- Each module carries a unique `model_type` config; the subfolder name is the
  module name.
- Attach module-owned assets via `attach_module_assets` (tokenizer on text
  encoders; image/video/audio processors on encoders; codec processors on
  codecs). The binder and HF exporter read `_processor`; if a module also uses
  `_feature_extractor`, bind the same object under both names.
- Load default graphs from `configs/seed_omni/<Family>/...` via
  `load_family_graphs`, forwarding `training_graph` / `generation_graph` kwargs
  so CLI overrides still win.
- Partition monolithic checkpoint keys so each parameter belongs to one module
  (e.g. `embed_tokens.*` and `lm_head.*` to text encoder).
- Write safetensors to local disk first (requires seek/mmap), then copy to
  remote storage if needed.

## Weight Loading Invariants

1. **Match load target to key prefix.** `OmniHFLayout.route()` yields
   wrapper-relative keys (the attribute path from the module instance to the
   parameter):
   - If the wrapper holds `self.vision_tower`, keep the prefix and load into the
     wrapper (`vision`).
   - If the wrapper loads an inner child (`self.language_model`), strip the
     prefix explicitly and load into `llm.language_model`.
   - If the backbone replaces inner `embed_tokens` with `nn.Identity()`, route
     embedding keys to the text encoder first.

2. **Always pass `assign=True` under `init_empty_weights()`.** Converters
   instantiate modules on `meta`. Without `assign=True`, `load_state_dict`
   silently no-ops on `meta` parameters (only emitting a `UserWarning`) while
   `strict=True` still passes, producing an unloadable checkpoint.

   ```python
   with init_empty_weights():
       tgt = M()
   tgt.load_state_dict(sd, assign=True)  # required: replaces meta params
   ```

3. **Guard against silent unclaimed/mismatched keys on direct loads.**
   `veomni/models/checkpoint/weights.py` logs missing/unexpected keys at INFO
   and increments `HFSourceKeyConverter.skipped` silently without raising.
   Close both holes in `<Family>HFLayout`:
   - Override `route()` to raise on any unclaimed key outside an explicit
     `_UNUSED` prefix tuple:

     ```python
     class <Family>HFLayout(OmniHFLayout):
         def route(self, source_key):
             routed = super().route(source_key)
             if routed is None and not source_key.startswith(_UNUSED):
                 raise ValueError(f"<Family> has no route for checkpoint key {source_key!r}.")
             return routed
     ```

   - Override `validate_module_state(self, root, name, model)` (called before
     weight load while params may still be on `meta`) to compare expected vs
     actual module-relative keys and shapes and raise on mismatch. For an
     untied, unpacked module (such as `cosmos3/hf_layout.py`), a 1:1 check
     suffices:

     ```python
     def validate_module_state(self, root, name, model):
         expected = {k: tuple(t.shape) for k, t in model.state_dict().items()}
         actual = {
             routed[1]: shape
             for src_k, shape in <source key -> shape map>.items()
             if (routed := self.route(src_k)) is not None
             and routed[0] == name
             and not (src_k in self.tied_source_keys and routed[1] not in expected)
         }
         # If this module ties weights (e.g. lm_head.weight -> embed_tokens.weight)
         # and the checkpoint omits the tied head, drop that omitted tied key from
         # `expected` (when its tie target is present in `actual`) before comparing.
         if expected != actual:
             raise ValueError(
                 f"{name} weight mismatch: missing={sorted(expected.keys() - actual.keys())}, "
                 f"unexpected={sorted(actual.keys() - expected.keys())}, "
                 f"shape mismatch={sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])}"
             )
     ```

     When a module's checkpoint tensor converter packs or reshapes tensors
     (e.g. fusing per-expert weights), raw source keys and shapes will not match
     `model.state_dict()` directly — validate against the converter's target
     layout instead (or check source keys/shapes against the expected source
     layout and target keys/shapes against the module layout separately).

4. **Tie resolution & `tied_source_keys`.**
   - Decide `tie_word_embeddings` via one predicate shared by the layout and
     family converter, checking stored checkpoint tensors before the config
     (matching upstream `from_pretrained` behavior):
     - Tie when `lm_head.weight` is absent from the checkpoint (otherwise an
       independent head is randomly initialized).
     - Keep untied when a stored `lm_head.weight` differs from the embedding,
       even if the config sets `tie_word_embeddings: true`, so the stored head
       is preserved.
     - Otherwise (stored head equals embedding, or weights cannot be read),
       follow the config flag — respecting explicit `tie_word_embeddings: false`
       even when stored weights happen to match.
   - Leave `tied_source_keys` empty for untied models; populate it only when a
     tied checkpoint stores a duplicate copy of the weight.
   - Modules without an output head (e.g. vision encoders, VQVAEs) must set
     `tie_word_embeddings = False` so shared post-load tying does not call
     `get_output_embeddings()`.

5. **Dimension-padded sharded weights.**
   - When a module zero-pads a weight dimension at load time for parallel
     divisibility across ranks:
     - Implement the converter's padding and row-crop hooks
       (`is_dim0_zero_pad()`, `checkpoint_row_counts()`,
       `crop_hf_export_tensor()`) so streaming load and DCP training checkpoints
       (`veomni/checkpoint/row_crop.py` `RowCropSavePlanner`) stay consistent.
       Note that during direct-HF loading, `HFSourceKeyConverter` currently
       wraps the module's inner converter without forwarding
       `checkpoint_row_counts()`, so verify DCP row-cropping on the actual
       loading path (forwarding `checkpoint_row_counts()` if direct-HF DCP
       row-cropped saves are needed).
     - For source-layout HF export (`save_hf_source_checkpoint`), note that the
       exporter calls `dcp.save` with the default planner, which derives chunk
       offsets and sizes from each `DTensor`'s global shape and placements
       rather than from locally narrowed shard tensors. Do **not** locally
       narrow a padded `Shard(0)` `DTensor` in `export_state` — its shard sizes
       will disagree with the planner's offsets when `logical_rows` is not
       evenly divisible across ranks. Either emit tensors whose global
       shape/placements match the logical layout `dcp.save` derives, or raise
       in `export_state` when a **trained** table cannot be exported safely.
       When **every** tensor of the module remains unmodified relative to the
       source checkpoint (frozen throughout training from source), omit that
       module from the `modules` mapping passed to `save_hf_source_checkpoint`
       so the exporter carries its source tensors verbatim instead of invoking
       `export_state`; if a mixed module also holds trained weights, keep the
       module in `modules` and omit the frozen padded table from the dict
       `export_state` returns on every rank **only** when that table still
       matches the source checkpoint (otherwise export it safely or refuse
       export so prior training updates are not overwritten by source weights).
     - In `validate_module_state`, check logical-vs-padded dim bounds plus
       trailing shape equality.
     - In round-trip tests, choose uneven logical dimensions where
       `padded_rows > logical_rows` so padding and cropping actually execute
       (via `save_hf_source_checkpoint` where source-layout export is
       supported, or via the supported DCP/row-crop save path where trained
       source-layout export is intentionally refused), construct unpadded source
       fixtures **independently** of the export helper under test (never
       tautologically), and verify the saved row values and order (not just
       tensor shape).

6. **Safetensors vs `.bin` & upstream config aliases.**
   - `safe_open` cannot read PyTorch pickle `.bin` files. Either load `.bin`
     through `torch.load` or detect it up front with an actionable error naming
     conversion or `safe_serialization=True`. Note in docs that
     `save_hf_weights` export requires safetensors source weights.
   - If upstream checkpoints ship alias `model_type` names or custom
     remote-code tokenizer/processor schemas, normalize config fields in
     `hf_layout.py` and register all supported `model_type` keys cleanly.

## Validation

- Reload the converted root via `OmniModel.from_pretrained` and verify module
  names, graph scenarios, and `infer_type`.
- Load every routed bucket into the exact target object the converter uses and
  assert values match (do not rely on routing-only or source-string checks).
- Run at least one training or inference smoke test on the split checkpoint.
- If a full upstream-vs-split weight comparison could not be run (e.g.
  checkpoint unavailable locally), state that explicitly rather than marking it
  verified.
