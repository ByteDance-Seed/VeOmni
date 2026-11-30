# Checkpoint Splitting

Read this when updating SeedOmni split-checkpoint conversion scripts.

## Source Files

Use the live model conversion scripts as examples:

- `veomni/models/seed_omni/modules/fake_model/convert_model.py` (minimal template)
- `veomni/models/seed_omni/modules/<family>/convert_model.py`
- `veomni/models/seed_omni/modules/<family>/convert_<family>_weight_to_hf.py`
- `veomni/models/seed_omni/utils/convert_registry.py` (`convert_checkpoint`,
  `attach_module_assets`, `load_family_graphs`)

## Prefer an HF layout

When every module is a key-prefix slice of the upstream checkpoint, register an
`OmniHFLayout` in `modules/<family>/hf_layout.py` (machinery in
`utils/hf_layout.py`). One declaration gives the offline convert, the direct
load from the upstream root (training and inference), and the HF export in the
upstream layout. Put weight transforms beyond key-prefix renaming in the
module's checkpoint tensor converter, list stored duplicates of tied weights in
`tied_source_keys`, and use `convert_model.py` when combining multiple sources,
re-packing tensors, or generating assets.

Validate a layout with a round trip: load the upstream root, export with
`save_hf_source_checkpoint`, and compare keys, dtypes, shards and values
against the source (`tests/seed_omni/model/test_hf_layout.py`).

## Rules

- A family converter is registered in `OMNI_CONVERT_REGISTRY` under the upstream
  `model_type`, takes `(model_path, **kwargs)` and **returns**
  `{"modules": {name: module}, "training_graphs", "generation_graphs", "infer_type"}`.
  `convert_checkpoint` saves the result through `OmniModel.save_pretrained` so
  one run produces the full omni root (config, graph sidecars, module
  subfolders), and modules load through `OmniModel.from_pretrained`.
- Each module instance carries its unique `model_type` config; the subfolder
  name is the module name.
- Hang module-owned assets on the instance with `attach_module_assets` so they
  save into the same subfolder:
  - tokenizer for text encoder modules,
  - image/video/audio processors for encoder modules,
  - codec processors for codec modules.
  The binder and the HF exporter look for `_processor`; an extractor stored only
  as `_feature_extractor` is not saved, and the exported module cannot reload it.
  Bind it under both names.
- Default graphs come from the family's `configs/seed_omni/<Family>/...` YAML via
  `load_family_graphs`; pass the `training_graph` / `generation_graph` kwargs
  through so CLI overrides still win.
- Filter monolithic checkpoint keys so each parameter belongs to one module
  (for example, move `embed_tokens.*` and `lm_head.*` to the text encoder and
  preserve tie-word-embedding semantics).
- Write converted checkpoints to local disk first (since `safetensors` requires
  local seek/mmap support) and copy the finished root to remote storage
  afterwards.

## Load targets, `assign=True`, and the silent no-op

Two rules that between them account for most of the loading defects in review.
Both are silent when violated, which is why they need to be rules rather than
things to notice.

**1. The load target must match the key prefix.** `OmniHFLayout.route()` yields
**wrapper-relative** keys:

```text
audio_tower.conv2d1.weight      # route() output
```

so the bucket must be loaded into the object whose parameter names carry that
prefix — the wrapper `audio` — not the inner `audio.audio_tower`, whose names
start at `conv2d1.weight`. The same held for `vision`, `talker`, and the codec
(`code2wav.`-prefixed keys into `codec`, not `codec.code2wav`). The backbone is
the exception: it loads its inner `language_model`, so its bucket's
`language_model.` prefix is stripped explicitly.

The general statement: **the prefix a module's bucket keeps is the attribute
path from the module instance to the parameter.** `te.embed_tokens.weight` means
the bucket is `{"embed_tokens.weight": ...}` loaded into `te`;
`llm.language_model.layers...` means the bucket keeps `language_model.` and is
loaded into `llm.language_model` only after stripping it.

The decision procedure, when it is not obvious: **open the module's `__init__`
and find the attribute whose name matches the prefix.**

- The wrapper holds the tower as `self.vision_tower` → the prefix is part of its
  own parameter path → **load the wrapper, keep the prefix**.
- The backbone holds its inner model as `self.language_model` → its state dict is
  relative to that child → **load the child, strip the prefix**.
- The backbone replaces the inner `embed_tokens` with `nn.Identity()` (so it owns
  no embedding) → any leftover key surfaces as a strict-load failure naming the
  wrong module, which is why the text encoder must claim those prefixes first.

One prefix rule per module, applied to a handful of module shapes. Keep the
prefix when the module owns the attribute; strip it when you descend into a
child.

**2. Modules are built on `meta`, so every load needs `assign=True`.** The
converter constructs modules inside `init_empty_weights()`. A
`load_state_dict` without `assign=True` then copies from real parameters into
`meta` ones, which PyTorch treats as a **no-op**: it emits a `UserWarning` and
returns normally, and `strict=True` still passes. The module keeps its `meta`
parameters, the conversion reports success, and the checkpoint is unloadable.
Every conversion call site in tree uses `assign=True`
(`modules/qwen3omni/convert_model.py`, `modules/qwen3vl/convert_model.py`).

Verified behaviour:

```python
with init_empty_weights():
    tgt = M()
tgt.load_state_dict(sd)                 # meta? still True; only a warning
tgt.load_state_dict(sd, assign=True)    # meta? False; values equal
```

An offline split that "works" is not evidence for either rule. The per-expert
keys on Qwen3-Omni matched no fused parameter, so the experts kept their
fused-shape init and a direct upstream load trained on random experts while the
offline path looked fine. Register the MoE converter on the wrapper, the way
`qwen3_moe` does.

**3. Every load failure is an INFO log, not an exception.** This is the reason
the two rules above need to be rules. In `veomni/models/checkpoint/weights.py`:

| Situation | What happens |
|---|---|
| Source key routes to a module with no such parameter | `logger.info_rank0("Unexpected key in state dict: ...")` — the tensor is dropped |
| Module parameter with no source key | `logger.info_rank0("Find missing key(s) in state dict: ..., initialize them.")` — then random init |
| Source key routes to **no** module at all | `HFSourceKeyConverter.skipped += 1` and the tensor is skipped — with no message |

None of the three raises, and nothing in `veomni/` or `tests/` asserts on
`skipped`. So a mis-typed prefix, or a submodule you forgot to list, produces a
model that trains happily on partly-random weights.

`load_state_dict(strict=True)` only protects the **offline converter**, and only
once you have chosen a load target. The **direct** `model.model_path` load goes
through the converter above and is never strict.

Close the unclaimed-key hole in the layout, as `cosmos3/hf_layout.py` does:

```python
class <Family>HFLayout(OmniHFLayout):
    def route(self, source_key):
        routed = super().route(source_key)
        if routed is None and not source_key.startswith(_UNUSED):
            raise ValueError(f"<Family> has no route for checkpoint key {source_key!r}.")
        return routed
```

Declare the genuinely unused prefixes (`_UNUSED`) explicitly, so an unclaimed key
is an error rather than a silence. Then the offline path and the direct path
agree, and a new submodule in a checkpoint update cannot slip past both.

**5. The layout path has no strict load, so add a key/shape contract.** Because
the direct `model.model_path` load goes through the converter above, there is no
moment at which the framework compares the module's parameters against what the
checkpoint holds. `OmniHFLayout.validate_module_state(source_path, name, model)`
exists for exactly this and **defaults to a no-op** — called after module
construction, before weights load, while the module may still be on `meta`, so it
may inspect keys and shapes but not values. Cosmos3 is the only family that
implements it, and it is worth copying:

```python
def validate_module_state(self, root, name, model):
    expected = {key: tuple(t.shape) for key, t in model.state_dict().items()}
    actual = <the source's key -> shape map for this module>
    if expected != actual:
        raise ValueError(
            f"{name} weight mismatch: missing={sorted(expected.keys() - actual.keys())}, "
            f"unexpected={sorted(actual.keys() - actual.keys())}, "
            f"shape mismatch={sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])}"
        )
```

That single override turns every silent-drop and random-init case above into a
startup error naming the offending keys. For a family with a straightforward
prefix map, the "unchanged" test and this hook together are the whole safety
net — one proves the offline split, the other proves the direct load.

**6. `tied_source_keys` is for tied checkpoints.** For an **untied** source that
stores both `lm_head.weight` and the embedding with different values, the map
stays **empty** and `tie_word_embeddings` must be `False`. Listing them would
tell the exporter to overwrite one with the other. The map exists for the other
case: a model that ties, whose checkpoint nonetheless stored a duplicate copy
(`qwen3vl/hf_layout.py`).

## Tie resolution

`tie_word_embeddings` is a **config field**. Let the config decide, and let one
predicate drive both the layout and the family converter so they cannot disagree.
Three over-corrections on Janus are the cautionary tale:

- Flags alone are not enough when the checkpoint stores a distinct head.
- Equal stored tensors must **not** override an explicit
  `tie_word_embeddings: false` — transformers leaves the head independent even
  when the values happen to match, and the two diverge during SFT.
- An omitted `lm_head.weight` must still tie, or the loader randomly initializes
  the head.

A module with no head at all (`JanusSiglipConfig`, `JanusVqvaeConfig`) must still
declare `tie_word_embeddings = False`, because the shared post-load tie calls
`get_output_embeddings()` and a truthy inherited value would raise.

## Safetensors vs `.bin`

`safe_open` cannot read a pickle. An `os.path.isfile` guard on
`pytorch_model.bin.index.json` passes because the shards are real files, and the
failure then surfaces as `SafetensorError: header too large` during module
construction. Either read `.bin` through the torch path, or detect it up front
and refuse with a message naming both ways forward (re-save with
`safe_serialization=True`, or run the family converter).

Note that loading and **exporting** are different permissions: a `.bin` root can
load and convert, while `save_hf_weights` exports in the source layout and needs
safetensors weights to key the output on. Say which one a doc command does.

## Validation

- Reload the root with `OmniModel.from_pretrained` and check module names,
  graph scenarios and `infer_type`.
- When re-converting, compare tensors against the previous checkpoint
  (keys, shapes, dtypes, values).
- Run at least one training or inference smoke test that exercises the split.
- **Load every routed key into the object the converter actually loads it
  into.** Assert the destination's parameter names accept the bucket, for all
  destinations — a routing assertion and a `inspect.getsource` check both miss a
  wrong load target, and one such test silently omitted the bucket it was
  written for.
- If a full upstream-vs-split weight comparison needs a checkpoint too large to
  fetch, say so and flag it. Do not describe it as verified.
