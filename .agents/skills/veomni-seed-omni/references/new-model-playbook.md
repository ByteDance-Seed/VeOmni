# New Model Playbook

The end-to-end sequence for putting a new model family on SeedOmni. Follow the
phases in order; each one ends in an artefact you can check, and no phase
depends on the next.

This page is the *sequence*. The contracts live in the sibling references —
`module-contract.md`, `data-flow.md`, `graph-runtime.md`,
`per-module-parallel.md`, `checkpoint-splitting.md` — and the failure modes each
phase is defending against are in `review-defect-taxonomy.md`. Read the
taxonomy first if you are porting a model that is already partly written.

**Set the scope before phase 0.** A "support model X" request usually means
training on the conversation carrier plus inference for the scenarios the
checkpoint can actually do. Packed graphs, offline-cache encoding, interleaved
FSM scenarios and multi-source composition are opt-in extras, and each one
roughly doubles the surface. Ship the conversation path; add the rest only when
asked or when profiling asks for it (`docs/seed_omni/usage/adding_a_model.md`
§4.1 measures what packing actually buys). Declaring a narrower scope up front
is not a shortcut — #1496 landed with a deliberate "no packed chain" decision
and it removed a whole review thread.

---

## Phase 0 — Read the source model, not just its config

Before writing code, answer these from the upstream implementation:

| Question | Why it decides the module split |
|---|---|
| Which submodules produce inputs, which produce targets? | A tower that only encodes is a pure producer; a codec that both encodes and decodes is two graph nodes |
| Where do token embeddings and the LM head live, and is the tie real? | Decides the text-encoder boundary and the `tie_word_embeddings` rule (`checkpoint-splitting.md`) |
| What is the sequence layout — one packed row, or per-modality tensors? | Decides whether a packed graph is even possible (`adding_a_model.md` §4.1) |
| Which position encoding does it use, and does it read fields off a *different* config? | TMRoPE/M-RoPE adapters are where most silent shape bugs live |
| Does anything read a processor attribute that may be absent? | Never derive token counts from those; use the config |
| What does the checkpoint store that the config does not say? | Tied duplicates, renamed experts, computed tables — see section C of the taxonomy |

Write the answers down. Every one of them becomes either a module boundary or a
test.

---

## Phase 1 — Module split and config skeleton

Create `veomni/models/seed_omni/modules/<family>/<sub>/` per
`module-contract.md` §1: `configuration.py` with a unique `model_type`,
`modeling.py` as a pure HF-native class, `accelerated/accelerated.py`,
optional `processing.py`. Register all four in `modules/__init__.py`.

Checks:

- Each `modeling.py` class loads and runs under plain `from_pretrained` with no
  VeOmni import.
- Declare the HF attention capability flags the module accepts. Without
  `_supports_sdpa`, an unset `attn_implementation` silently falls back to
  `eager` while an explicit `"sdpa"` raises.
- `InferenceMixin` precedes `PretrainedOmniModule` in the bases.
- `TrainingMixin` type stubs go under `if TYPE_CHECKING:`.

---

## Phase 2 — Checkpoint conversion

Decide layout vs converter first (`checkpoint-splitting.md`): an `OmniHFLayout`
when every module is a key-prefix slice, a `convert_model.py` when you must
combine sources, repack tensors or generate assets.

**Write the graph YAML before you convert, or pass it explicitly.** A family's
default graphs are read from its `configs/seed_omni/<Family>/` directory, and a
layout whose directory does not exist yet degrades to `({}, {})` with a warning:
the conversion then succeeds and carries no graphs, and the failure surfaces much
later at graph validation. Either create the configs first (pull Phase 4 forward
for this) or pass `training_graph` / `generation_graph` to the converter.

The one check that matters: **load every routed key into the object the
converter actually loads it into.** Write it as a behavioural test that fails
when the destination changes — not a source-string assertion (taxonomy §B, §C).
Cover the tied-head cases the checkpoint can present: both keys stored equal,
both stored different, head absent.

And close the unclaimed-key hole: a source key that routes to no module is
skipped with no message (`checkpoint-splitting.md` rule 3). Override `route()` to
raise, listing the prefixes you know are unused.

Then:

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py \
    --converters veomni/models/seed_omni/modules/<family>
```

It requires `assign=True` on every `load_state_dict` in a `convert*.py`, which is
the silent no-op that leaves modules on `meta`.

---

## Phase 3 — Data flow: preprocessors, dummies, `dyn_bsz`

Read `data-flow.md` and implement `processing.py`. Non-negotiables:

- `item.meta[_OMNI_TOKEN_LEN]` on **every** item, real and `is_dummy=True`.
- Dummy injection **per sample**, never per batch.
- Token counts derived from the same source the GPU hook will use.
- `bind_dummy_inputs()` for any encoder whose modality can be absent.

Write the preprocessor test with a normally-loaded processor **and** one missing
the convenient attribute, since that is where the 256× undercount came from.

---

## Phase 4 — Graphs and configs

Create `configs/seed_omni/<Family>/<variant>/` per `graph-runtime.md`. Then run:

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py --configs configs/seed_omni/<Family>/<variant>
```

It parses every launcher (catching a stale schema key), checks every config path
it references, and builds every graph to confirm the endpoints match the modules
file. Fix what it reports before continuing — those are exactly the defects that
made recipes unrunnable in review.

Then reason about the parts it cannot check:

- Which module set does each `infer_type` need, and does its `modules.yaml`
  load exactly that set?
- Does a recipe omit a flag that a checkpoint exported by another recipe will
  restore as `true`? State such flags explicitly.
- Is every save cadence reachable within the run it configures?

---

## Phase 5 — Parallelism

Start with every module eager. Enable FSDP2/DDP and Ulysses per module only
after a single-rank step runs, and check the `dp_size` constraint in
`per-module-parallel.md` each time you touch an `accelerator` block.

For each module with `sp_size > 1`, write the parity test **in the same commit**:
`sp_size=2` vs `sp_size=1`, comparing loss, every gradient, and one optimizer
step. Drive a batch that reaches the media shard branches — a text-only batch
never will (taxonomy §A).

Two specifics that cost the most review rounds:

- Batch-sharded towers (SigLIP, VQVAE) must pass `skip_ulysses=True`.
- `mean()` over an empty SP slice is NaN and `NaN * 0` propagates; use `sum() * 0`.

### Which axis, and where the flag goes

Before writing an SP branch, answer one question: **does this module's attention
honour Ulysses?**

| Attention | Shard | What to do |
|---|---|---|
| Ulysses-aware (the patched backbones / ViTs) | the token sequence | `sp_pad` + slice in `pre_forward`, `gather_outputs` + `narrow` in `post_forward` |
| Not Ulysses-aware (SigLIP, VQVAE) | the **batch** | slice the replicated image batch; call the tower with `skip_ulysses=True` so the adapter does not gather Q/K/V along a dim that is not the sequence axis |

Getting this wrong produces correct **shapes** and wrong **numbers**, which is
why only the `sp_size=2`-vs-`sp_size=1` numerical comparison catches it.

### The all-dummy batch under SP, and one inconsistency to know about

In training every node runs on every micro-batch, so an all-dummy batch must
still build a graph to the module's parameters — that is the FSDP gradient
anchor. The usual shape is
`if is_dummy and not (self.training and get_parallel_state().fsdp_enabled): return zeros`
in `forward`, so the tower is skipped only when there is no anchor to make.

The in-tree modules disagree about whether `is_dummy` should travel through the
SP branch: `janus/siglip` returns it on both paths, `qwen3vl/vision` drops it on
the SP path (it is a training-only path that always runs the tower). Both work
because their `forward` matches. **Pick one and make `forward` and
`forward_pre` agree** — a `forward` that reads `is_dummy` on a path that stopped
supplying it fails only on the all-dummy step, which is easy to miss locally.

### `dummy_inputs()` has no settled signature

`TrainingModuleMixin.dummy_inputs` is declared as
`dummy_inputs(self, *, batch_size, device, dtype)` and returns `{}`, but the
shipped implementations (`janus/siglip`, `qwen3vl/vision`) override it as
`dummy_inputs(self)` with a different return shape, and nothing in the framework
calls it. If you implement it, give every parameter a default so both call forms
work, and do not rely on it as the training-dummy mechanism — that is
`ModulePreprocessorBase.bind_dummy_inputs` plus per-sample `is_dummy` items.

---

## Phase 6 — Training smoke, then loss correctness

Run a short training job and confirm loss decreases and the checkpoint resumes.
Then check the parts a smoke run cannot see:

- Auxiliary terms (router balancing, VQ) actually reach the total loss.
- Every selectable fused CE backend produces a finite loss, a gradient on the
  head **and its bias**, and agrees with eager.
- The fused call is fed the shape training really supplies (`[1,T,H]`, not a 2-D
  probe).

---

## Phase 7 — Inference

Get one scenario working end to end before adding a second. If a scenario needs
a different module set, give it its own `modules.yaml` pair; a graph that
requires modules the recipe does not load fails validation.

For any AR-plus-forced-token path, align the **generation prefix** with the
trained prefix token-for-token (taxonomy §H). If a scenario cannot be exercised
by any available checkpoint — as with Janus interleaved generation — delete it
rather than shipping a path nothing can reach.

---

## Phase 8 — Documentation

Add `docs/seed_omni/models/<family>.md` following the shape of `janus.md` or
`qwen3omni.md`: modules table, checkpoint, data, train, resume, inference,
tests. Register it in `docs/index.md`.

Rules that came straight from review:

- **No `#L` anchors for symbols that will move.** Link the file or the class.
- Run every command once. If it needs two checkpoints, say so or add a mode.
  A Hub id in a command that resolves local paths is the most common version of
  this: check whether the code it calls accepts a remote id before documenting one.
- Describe the code that exists. Grep every symbol you name.
- If you changed a shared contract (a runtime hook, an argument field), update
  the matching `.agents/knowledge/` row in the same commit — an agent reading
  the old row will implement the old contract.

The doc build is a CI gate with warnings-as-errors
(`make -C docs html SPHINXOPTS=-W`), so a new page must be added to
`docs/index.md` and every cross-reference must resolve. That includes relative
links to source files and any `#L` anchor.

Then:

```bash
python .agents/skills/veomni-seed-omni/scripts/preflight.py \
    --configs configs/seed_omni/<Family>/<variant> \
    --docs docs/seed_omni/models/<family>.md \
    --tests tests/seed_omni/modules/<family> \
    --converters veomni/models/seed_omni/modules/<family>
```

Read any `CHECK` line it prints: those are the shapes it cannot decide for you.

---

## Phase 9 — The review gate

Run `/veomni-review`, then work `review-defect-taxonomy.md` section by section
against your own diff. The checklist at the end of that page is the same list a
reviewer applies; doing it first turns two or three review rounds into one.

For each fix, mutation-check it. For each test, ask: *would this still pass if
the fix were reverted?* If yes, the test is decoration (taxonomy §B).

---

## What "done" looks like

- A single-rank training step and a `sp_size=2` step agree on loss, gradients
  and the optimizer update.
- The converted checkpoint restores every routed tensor, verified behaviourally.
- `preflight.py` is green for the family's configs and docs.
- `pytest tests/seed_omni -q` passes, and the new cases *run* on their intended
  device rather than skipping.
- Every doc command has been executed.
- `make quality` passes.
- The PR body states the scope — what is deliberately not included — and any
  check that was not run, with the reason.
