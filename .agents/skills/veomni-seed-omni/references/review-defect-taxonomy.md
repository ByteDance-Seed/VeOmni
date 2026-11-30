# Review Defect Taxonomy

Read this **before opening a PR** and before writing the tests for a new
module. It is the list of things that actually got a SeedOmni model port sent
back, distilled from the review record of the three most recent ones:

| PR | Model | Comments | Distinct threads | P1 / P2 / P3 |
|----|-------|----------|------------------|--------------|
| #1496 | Qwen3-Omni | 133 | 44 | 31 / 33 / 6 |
| #1449 | Janus | 149 | 45 | 11 / 22 / 4 |
| #1463 | Cosmos3-Nano | 93 | 38 | 3 / 16 / 7 |

The failures are not random. They cluster into a handful of classes, and each
class is preventable at design time by a check you can run yourself on a
CPU-only machine. Work the tables below against your own diff before you ask
for review.

**The through-line:** every top class is a *contract you did not know you had* —
the shape of the carrier, the shape the collator hands a hook, which of several
`sp_size > 1` paths is active, what a checkpoint key is relative to. Read the
named source file for each, not just this page. The source is the only authority.

---

## A. Sequence / context parallelism (26 findings — the largest class)

Every one of these is "the SP branch was written, never executed".

| Symptom | What was wrong | Where to look |
|---|---|---|
| Vision tower double-shards | `pre_forward` already sliced the image **batch** across the SP group, then attention applied Ulysses again and spliced patches from different images into one sequence | `modules/janus/siglip/accelerated/accelerated.py` — the batch-sharding path passes `skip_ulysses=True` |
| Producer-local windows concatenated | Each producer sliced *its own* subsequence, so concatenating two windows did not reconstruct this rank's packed window. Mixed batches must `gather_sp_sharded_groups` per producer before packing | `modules/qwen3omni/llm/accelerated/accelerated.py` |
| Mask width halved twice | Mask built from `inputs_embeds.size(1)` — already this rank's window — then narrowed again by the full-row schedule | same file; build the mask over the **full** packed length |
| Mask length counted the wrong items | `full_len` summed every carrier item, including assistant-audio targets the packer skips, so a 7-token row became 24007 | same file; use the packer's own predicate (`is_thinker_input`) |
| Output shape keyed off the input shape | `_carrier_is_sharded` recorded whether *inputs* arrived sliced; a mixed batch regathers inputs but the switch still says the output must be a window | same file; read `ps.sp_size > 1 and ps.skip_sp_gather_between_modules` directly |
| Per-rank loss term averaged | Router balancing loss is a product of two batch-level means; per-rank values do not average to the full-batch value | gather the logits over the SP group, strip the pad tail, then form the product |
| Wrong relative import depth | `from ...base.sp_shard` one level too shallow, so `ModuleNotFoundError` — the branch never runs in the default test | count the dots against the file's own depth |

**The rule.** Write the SP path, then *run it*: a single test with
`sp_size = 2` that compares loss, every gradient and one optimizer step against
the `sp_size = 1` baseline. `tests/seed_omni/modules/<family>/test_<family>_accel_align.py`
is the pattern. If the test only drives a text-only batch, the media producers'
shard branches are never reached — the Qwen3-Omni review found exactly that:
"that is the real problem: nothing ran it."

An empty slice under SP is a special case with its own trap: `torch.zeros(0, h).mean()`
is **NaN**, and `NaN * 0` is still NaN, so a dummy anchor poisons the real
embeddings it was only meant to touch with zero gradient. Use `sum() * 0`.

---

## B. Vacuous tests (18 findings)

A test that cannot fail is worse than no test: it reports coverage it does not
have, and it makes a reviewer trust a fix that was never verified.

| Symptom | Why it passes | Fix |
|---|---|---|
| Gradient comparison asserts nothing | `state_dict()` returns **detached** tensors, so `.grad` is always `None` and the comparison loops run over empty dicts | read `named_parameters()`; assert both key sets are equal **before** comparing |
| Source-string assertion | `inspect.getsource` proves a call site is *spelled* a certain way; it never executes it. One such test also omitted one of the six destinations it claimed to cover | call the converter and look up every routed key on the object it loads into |
| File-wide CPU lease | `pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))` hides the accelerator, so every fused-kernel case **skips** on the runners it was written for — 0 of 11 cases ran on a GPU | mark per case: `_CPU` on pure-Python ones, an accelerator-providing plan on fused ones |
| Shape never exercised | The parity fixture built its own `bias=False` linear instead of the shipped head, so a missing bias went unnoticed (loss 3.169 vs 3.648, bias grad `None`) | run the real module's loss on the real shapes, including the batched `[1,T,H]` training shape |
| Render-only string test | Compared the *rendered* chat template instead of token ids; a byte-level BPE tokenizes `": Hello"` and `":Hello"` differently, so the first supervised token was wrong while the test passed | tokenize both sides with the checkpoint's own BPE and compare **ids and labels** |

**Mutation-check every test you write for a fix.** Revert the fix, confirm the
test fails, restore it. The review record is full of "Verified to fail against
the previous version" — that sentence is the standard, not a bonus.

Two subtleties from the record that a mutation check alone will not catch:

- **`AutoTokenizer` can hide the bug.** On the Janus checkpoint it resolved to a
  Metaspace tokenizer, under which `"Hello"` and `" Hello"` are the same id — so
  a test built on it would pass regardless. Load `tokenizer.json` directly
  (`PreTrainedTokenizerFast(tokenizer_file=...)`) for byte-level parity.
- **A passing test can pass for the wrong reason.** The chat-template test
  rendered the concatenation correctly while the *tokenization* was still wrong,
  because the separator sat in a different span. Assert the artefact the model
  actually consumes.

---

## C. Checkpoint loading (21 findings)

The dangerous half of this class is silent: the model trains, loss goes down,
and the weights were never restored.

| Symptom | What was wrong | Fix |
|---|---|---|
| Randomly-initialized experts | Direct upstream load renamed per-expert keys, but the wrapper exposed no `_create_checkpoint_tensor_converter`, so the fused expert params matched nothing and kept their init. The **offline split worked**, which is why it was missed | register the MoE converter on the wrapper, the way the `qwen3_moe` sibling does |
| Load succeeded, weights never arrived | Modules are built inside `init_empty_weights()`, and `load_state_dict` **without** `assign=True` is a silent no-op onto `meta` parameters — it warns and returns, and `strict=True` still passes | every conversion call site uses `assign=True`; see `checkpoint-splitting.md` |
| Strict load fails on the first bucket | The route returns *wrapper-relative* keys (`audio_tower.conv2d1.weight`); passing that bucket to `audio.audio_tower.load_state_dict()` expects `conv2d1.weight` | load into the object whose parameter names carry the prefix — the wrapper |
| Tie resolution disagrees between paths | Three rounds of over-correction: flags alone cannot decide it, `equal` tensors must not override an explicit `tie_word_embeddings=False`, and an omitted `lm_head.weight` must still tie | `tie_word_embeddings` is a **config field**: let the config decide, and let the same predicate drive both the layout and the family converter |
| `.bin` root reaches `safe_open` | `os.path.isfile` passed on real `.bin` shards, then `SafetensorError: header too large` | either read `.bin` through the torch path or refuse it up front with a message naming both ways forward |
| Source key routes to nothing, silently | An unclaimed key hits `HFSourceKeyConverter.skipped += 1` and is dropped with **no message**, and nothing in the repo asserts on `skipped` — so a mistyped prefix or a forgotten submodule yields a model that trains on partly-random weights | override `route()` in the layout to raise on an unclaimed key, listing the prefixes that are genuinely unused (the `cosmos3/hf_layout.py` pattern) |
| Load failure reported, then ignored | The other two failures are `logger.info_rank0` lines: "Unexpected key in state dict" (tensor dropped) and "Find missing key(s) …, initialize them" (random init). Neither raises | treat those INFO lines as errors during conversion; the direct `model.model_path` load is never strict |

**The rule.** Validate a conversion by loading every routed key into the object
the converter actually loads it into — all of them. A routing assertion alone
cannot see a destination mismatch, which is why the review pushed from
`inspect.getsource` to a behavioural load. If a full upstream-vs-split comparison
needs a 67 GB download, say so and flag it; do not claim the comparison ran.

---

## D. Docs that do not describe the code (17 findings)

Docs are part of the change, and reviewers check them against the source.

| Symptom | Fix |
|---|---|
| Documents an API that does not exist (`is_backbone_input`, `meta["_not_backbone_input"]`) | grep the symbol; if it is gone, describe the real contract |
| Documents an earlier design (RNG-only state hook after it was generalized) | the doc and `.agents/knowledge/` row must both move when the contract does |
| `#L` anchors that drift onto other code | **do not** link a line number for a symbol that will move — link the file or the class. One page needed three separate anchor fixes |
| A command that cannot run (Hub id where the code reads local files; a `--mimi-only` mode that loaded the full model first) | run the command. If it needs two checkpoints, say so, or add the mode that makes it reproducible |
| A claim the code does not support ("exactly those numbers") | narrow the claim to what the command actually exercises |
| Wrong CLI path (`--accelerator.ep_size` when `OmniArguments` nests it under `model`) | run `--help` or the command itself |
| Adapter paths under a directory that does not exist (`hf_ckpt/<module>/` for `lora_ckpt/<module>/`) | check the writer's actual layout |

**Every command in a doc page gets run once before the PR opens**, on a
machine where its inputs exist. This is not optional bookkeeping: a reviewer
who finds one unreproducible command will re-check the rest.

---

## E. Carrier, dummy items, and dynamic batching (12 findings)

| Symptom | What was wrong |
|---|---|
| Hooks reject the collator's batch keys | `WeightedMultiSourceDataset` appends `ds_idx` / `source_name` and `SeedOmniCollator` forwards the whole batch to every node, so a hook whose signature names only `conversation_list` dies with an unexpected-keyword before its first media forward. Every shipped hook takes `**kwargs` and drops the rest; the executor really does `pre_forward(method=method, **inputs)` over the whole batch |
| `dyn_bsz` undercounts | The dummy placeholder's metadata omitted `_OMNI_TOKEN_LEN`, so `get_length_fn` counted 13 encoder rows as zero while the audio hook still processed them |
| Token count off by 256x | A permissive `getattr(processor, "patch_size", 1)` fallback counted one token per pixel — 147456 instead of 576 at 384/16 — and `dyn_bsz` then discarded ordinary samples |
| Token count from a class default | `JanusVqvaeProcessor.num_image_tokens` is a fixed 576; the codec's real grid may be 2×2=4. Read `vq_config.num_patches` |
| Anchor written to a dead object | `maybe_merge_outputs` does `parts.pop()`, so `tail.meta[...] = ...` wrote to a row no longer in the list. Read `conversation_list[-1]` **after** the merge |
| Dtype mismatch in `dyn_bsz` | A VQ token count derived from the decode grid when the alias exposes none |

**The rule.** Every item a preprocessor touches — real **and** `is_dummy=True` —
carries `meta[_OMNI_TOKEN_LEN]` set from the same source of truth the GPU hook
will use. Never derive it from a processor attribute that may be absent, and
never from a class constant.

---

## F. Graph and config wiring (13 findings)

| Symptom | What was wrong |
|---|---|
| Node ran twice, second silently skipped | `GenerationGraph.iter_nodes` executes each endpoint **once per state body**, so a repeated `janus_llama` in one body was deduped; with CFG off, text then sampled from a raw embedding. Two P1s confirmed the graph was not salvageable — it was deleted |
| Backbone ran before the sampler | `text_ar` body ordered `[llama.generate, text_encoder.generate]`, i.e. the backbone consumed hidden states left by the previous state |
| Recipe selected modules a graph did not have | A speech command pointed at `thinker_only/modules.yaml`, which omits Talker and Codec, while `audio_output` requires both — graph validation fails |
| Persisted checkpoint values leaked into a text-only recipe | Omitting `add_speech_system_prompt` / `collect_thinker_states` preserved `true` from the exported checkpoint, silently injecting a speech persona |
| Configs pointed at directories absent from the revision | All five smoke `CONFIG` paths were wrong; every phase failed before exercising a model |
| Stale schema key | `gated_mlp_implementation` was no longer a field of `OpsImplementationConfig`; parsing rejects the recipe before any model config migration |
| Unreachable save cadence | `save_steps: 250` on a 500-step run, or `max_steps` below the computed step count, silently truncating an offline-encode pass |

Run `.agents/skills/veomni-seed-omni/scripts/preflight.py` — it builds every
graph, parses every launcher and cross-checks graph endpoints against the
modules file. It catches the mechanical half of this class in seconds.

---

## G. Precision, dtype and FSDP (8 findings)

| Symptom | What was wrong |
|---|---|
| Noise level disagrees with the timestep | BF16 VAE latents cast the noise to BF16 and rounded `sigma` (0.999 → 1.0) while the timestep kept the FP32 value. Calling `.float()` in the loss cannot recover precision already lost — promote the latents and keep noise/interpolation in FP32 |
| Frozen module's inputs silently downcast | `cast_forward_inputs=True` made module-level FSDP cast the frozen thinker's **TMRoPE coordinates** to BF16; positions above 256 round, changing the talker's conditioning |
| Sharded codebook at lookup | `vqmodel.decode()` reaches the codebook by attribute (`self.quantize.get_codebook_entry` → `self.embedding(...)`), so FSDP2 never enters the quantizer's forward hook. Gathering the codebook only moves the error to the decoder convolutions (`converted to DTensor`) |
| LoRA adapter on a wrapper | `lora_config` targeting `proj_in` replaces it with `LoraLinear`, which has `base_layer.weight` but no `.weight` |

**On FSDP limits, prefer refusing to guessing.** The Janus codec case was fixed
by raising with the supported modes named (`ddp` or `eager`), after two gather
attempts failed. That is a legitimate outcome; a silent wrong answer is not.

---

## H. Chat template and tokenization (4 findings)

Four rounds on one template, and each round fixed the *string* while the tokens
stayed wrong:

1. Missing EOS at every assistant→user boundary → `answer1<|User|>: q2`.
2. Separator flattened into a constant → `":Hello"` where upstream emits `": Hello"`.
3. Separator in the right string but the wrong **span** → it tokenized standalone,
   so the first supervised token was `17464` (`Hello`) instead of `37727` (` Hello`).
4. The fix then broke inference: training encoded `": <boi>"` while the
   generation prompt ended at `":"`, so image decoding was conditioned on a
   prefix the model was never trained on. Aligning it changed the smoke image
   (`std 78.92 → 70.11`) — which is the fix being visible, not a regression.

**The rule.** A chat template is correct only when the **token ids it produces**
match upstream's Jinja template, for three shapes: a text answer, a
generated-image turn, and a bare generation prompt. Compare ids and supervision
labels, with the checkpoint's own tokenizer file.

---

## I. Loss and auxiliary terms (8 findings)

| Symptom | What was wrong |
|---|---|
| Auxiliary loss never applied | Router outputs were dropped by the wrapper, so training optimized CE alone while `router_aux_loss_coef > 0` |
| Fused CE backend scores a different head | `chunk_loss` needs non-empty `weight`; passing only logits raises, and passing the wrong intermediate scores against the wrong width. Then the **bias** was omitted: loss 3.169 vs 3.648 and `bias.grad is None` |
| Fused call shape | Training supplies `[1,T,H]`; the code flattened `hidden_states` but not `ones`, so `ForCausalLMLoss` rejected mismatched leading dims |
| Backend with no bias path | `liger_kernel`'s VeOmni row hardcodes `bias=None`; score through the eager row over logits rather than dropping the bias |

If a config field selects a backend, **every** backend it can select must be
covered by a test, on a device where it actually runs.

---

## Checklist before asking for review

Run each line, not just read it.

1. `python .agents/skills/veomni-seed-omni/scripts/preflight.py --configs <dir> --docs <page> --tests <files> --converters <dir>`
2. `pytest tests/seed_omni -q` — and confirm your new cases **run**, not skip.
3. The SP parity test: `sp_size=2` vs `sp_size=1`, loss + every gradient + one step.
4. Mutation check on each fix: revert it, watch the test fail, restore.
5. Every doc command executed once.
6. Every doc `#L` anchor removed in favour of a file/class link, or verified.
7. `make quality`.
8. Every `CHECK` line from preflight answered by hand.
9. Re-read section A against your diff: which SP paths did you write and not run?
10. Re-read section B: which of your tests would still pass if the fix were
    reverted?

If one of these is not done, say which and why in the PR body. A known gap
stated is fine; a gap discovered by a reviewer is the thing this page exists to
prevent.
