# New Model Playbook

End-to-end sequence for adding a model family to SeedOmni. Follow the phases in
order; each ends in a verifiable artifact. Detailed contracts live in the sibling
references.

**Scope first.** Default scope is training on the conversation carrier plus
inference for scenarios the checkpoint supports. Packed graphs, offline-cache
encoding, and cross-family composition are opt-in extras — ship the conversation
path first (`docs/seed_omni/usage/adding_a_model.md` §4.1).

## Phase 0 — Inspect Upstream Model & Checkpoint

Determine from upstream modeling code (not just `config.json`):

- **Module boundaries**: which submodules encode inputs, run the backbone, or
  decode targets (a codec that both encodes and decodes becomes two endpoints).
- **Embeddings & LM head**: where `embed_tokens` and `lm_head` live, and whether
  `tie_word_embeddings` is truly tied.
- **Position encoding & cross-config fields**: whether RoPE/M-RoPE/TMRoPE helpers
  read fields from a sibling config (e.g. `audio_config.n_window`) that a split
  submodule config lacks — build a compatible adapter if so.
- **Checkpoint extras**: stored duplicates of tied weights, weights needing a
  checkpoint tensor converter (e.g. repacking, quantization, or divisibility
  padding), auxiliary heads/stages, or non-standard shard layouts.
- **Missing ops or kernels**: if the model needs kernels not yet in
  `veomni/ops/kernels/`, register them via `/veomni-new-op` (`VeomniOp`) rather
  than writing inline kernel wrappers or `inspect.unwrap` workarounds inside
  module `modeling.py`.

## Phase 1 — Module Split & Registration

Create `veomni/models/seed_omni/modules/<family>/<sub>/` (`module-contract.md`):
`configuration.py` (unique `model_type`, `sub_configs` declared, `ops_implementation`
forwarded to `super().__init__`), `modeling.py`, and optional `processing.py` /
`packed.py`. Register in the module's own `__init__.py`.

Check:
- `modeling.py` holds one class: weights, `forward` / `generate`, and the
  training hooks (a local `TrainingMixin` listed as a base).
- `InferenceMixin` and the hook mixins precede `PretrainedOmniModule` in bases.
- Do **not** create a family-level `carrier.py` or stash batch/step-level state
  onto `conversation_list[0][0].meta`: pass cross-module auxiliary activations
  via explicit `batch` keys (`post_forward` → `pre_forward`, using distinct keys
  per consumer on fan-out so each consumer clears its own key to `None`) and
  FSM step state via explicit `ctx` kwargs/return dicts.
- Every compute module's `generate()` (and custom FSM endpoints) delegates
  through `self.forward(...)` (or `self.encode()`/`self.decode()` on
  `TextEncoder`) — never bypasses `self.forward(...)` to call inner submodules
  directly.
- Declare attention capability flags (`_supports_sdpa`, `_supports_flash_attn`)
  on attention-owning wrappers so unset `attn_implementation` does not silently
  degrade to `eager` and explicit `"sdpa"` does not raise.
- Use standard `freeze: bool` + `freeze_model()` for independently freezable
  modules rather than model-specific `freeze_<name>` config aliases.
- Guard `TrainingMixin` typing-only stubs under `if TYPE_CHECKING:`.

## Phase 2 — Configs & Graphs

Create `configs/seed_omni/<Family>/<variant>/` (`graph-runtime.md`) **before**
first checkpoint conversion so `OmniHFLayout` / `load_family_graphs` embed the
default graphs into the split root.

Check:
- Parse every launcher YAML through `parse_omni_args(OmniArguments)` and verify
  all referenced `configs/` paths exist and every graph endpoint is loaded by
  its paired `modules.yaml`.
- Each `infer_type` pairs with a `modules.yaml` that loads exactly its required
  modules.
- Explicitly set boolean/mode flags in `model_config` when a recipe must not
  inherit values persisted in a checkpoint exported by another recipe.
- `save_steps` / `max_steps` are reachable and do not silently truncate
  `offline_embedding` runs.

## Phase 3 — Checkpoint Layout & Conversion

Prefer `OmniHFLayout` when every module is a key-prefix slice; use
`convert_model.py` when combining multiple sources, repacking tensors, or
generating assets (`checkpoint-splitting.md`).

Check:
- Every converter `load_state_dict` passes `assign=True` under
  `init_empty_weights()`.
- Override `route()` to reject unexpected unclaimed keys and implement
  `validate_module_state()` for direct-load key/shape checking.
- Register MoE/custom checkpoint tensor converters on the wrapper so direct
  upstream loads match the offline split.
- Write a behavioral load test verifying every routed bucket loads into its real
  destination object with values intact (cover tied/untied head variants).

## Phase 4 — Data Flow, Preprocessors & Chat Templates

Implement `processing.py` and chat templates (`data-flow.md`).

Check:
- Set `item.meta[_OMNI_TOKEN_LEN]` on **every** item (real and `is_dummy=True`),
  derived from module config (never fragile processor attributes or class constants).
- Inject `is_dummy=True` placeholders **per sample** when `not inference`.
- Implement `bind_dummy_inputs()` on each media `ModulePreprocessorBase` subclass
  and reject processor/config image-size mismatches.
- Chat template tests compare **token IDs and supervision labels** against
  upstream's Jinja template using the checkpoint's actual `tokenizer.json`
  (single-turn, multi-turn EOS boundaries, media turns, and generation prompt).

## Phase 5 — Parallelism (FSDP2 / DDP / SP / CP / EP)

Verify single-rank eager forward/backward first, then enable FSDP2/DDP and SP
(`per-module-parallel.md`).

Check:
- All distributed modules and `model.accelerator` share one `dp_size`.
- Choose SP shard axis by attention type: sequence-dim for Ulysses-aware modules;
  batch-dim + `skip_ulysses=True` (verified to reach attention) for non-Ulysses towers.
- Zero implicit host-device syncs: compute sequence lengths, per-item geometric
  metadata, and supervised target counts on CPU before `.to(device, non_blocking=True)`.
- Keep every collective-owning module participating symmetrically on empty shards.
- Enforce custom frozen parameter storage dtypes across/after `mixed_precision`
  `model.float()` (never rely on casting only in `freeze_model()`).
- Use `sum() * 0` (never `mean()`) for dummy / empty-slice anchors.
- Match `is_dummy` handling between `forward_pre` and `forward` on SP and non-SP paths.
- Add `sp_size=2` vs `sp_size=1` numerical parity tests (loss, all `named_parameters()`
  gradients, optimizer step) **with media items in the batch** so media shard
  branches actually execute, plus `sp_size=2` parity for any module whose
  `generate()` supports SP.

## Phase 6 — Training & Loss Verification

Run a short training + DCP resume smoke test, then verify:

- Every auxiliary loss reaches `_loss` and is gathered before batch-level
  reductions under SP.
- Multi-loss modules emit matching `_loss_tokens` dicts (reduced over the exact
  same group as `_loss`) and implement `count_loss_tokens(method, micro_batches)`
  for `train.loss_reduction="token_mean"` (`docs/seed_omni/mixins/loss_tokens.md`).
- Zero-supervision micro-batches route via host-side counts to the eager
  fallback without `NaN` or GPU-to-CPU syncs.
- Every selectable CE backend (`eager`, `chunk_loss`, `liger_kernel`) is tested
  on realistic `[1, T, H]` training shapes, preserving head bias and gradients,
  on a device where it actually executes.
- Precision-sensitive inputs stay FP32 where required (e.g. `cast_forward_inputs: false`
  for float RoPE coordinates; FP32 noise/interpolation in flow matching).

## Phase 7 — Inference

Bring up one scenario end to end before adding others.

Check:
- Every compute module's implemented **compute-performing** generation/FSM
  endpoints delegate through `self.forward(...)` (or `self.encode()`/`self.decode()`
  on `TextEncoder`), verified with a spy test on each compute-performing
  endpoint plus wrapped dispatch via `call_graph_endpoint` / `wrapped.__call__`
  (state-only FSM endpoints that do not run model compute still verify wrapped
  dispatch); cross-module floating-point activations move to
  `(self.device, self.dtype)`, while integer and boolean tensors move to
  `self.device` only.
- Generation prompts align token-for-token with training prefixes (including any
  forced modality-start tokens).
- Every **text-emitting** endpoint honors `generation_kwargs["max_new_tokens"]`
  and checks stop tokens and remaining budget per emitted token. The FSM also
  counts every graph pass across all states against `max_new_tokens`
  (`modeling_omni.py`), except that a silent pass 1 (emitting no artifact, e.g.
  prompt prefill) increases the pass limit by 1; states running after text
  completes consume the same budget, and a non-text decoder's modality-specific
  budget does not exempt it from that pass cap.
- Signal-only wait states may omit `default`; whenever an FSM state declares a
  `default` transition, it must be last (`generation_graph.py`). Test real
  `GenerationGraph` execution directly against the shipped `infer/graph_infer*.yaml` files.
- Generation paths that do not shard prompts refuse `sp_size > 1` explicitly.
- Codecs whose decode bypasses FSDP2 unshard hooks (e.g. direct codebook lookup)
  either register unsharding or explicitly reject FSDP2 inference.
- Delete unreachable or unexercisable FSM scenarios rather than shipping dead graphs.

## Phase 8 — Documentation & Final Gate

Add `docs/seed_omni/models/<family>.md` (modules, checkpoint, data, train,
resume, inference, tests) and **register it in `docs/index.md` toctree**.

Check:
- Organize tests into the canonical family layout under
  `tests/seed_omni/modules/<family>/`: `test_<family>_modules.py`,
  `test_<family>_hf_layout.py`, and `test_<family>_accel_align.py` (plus
  optional `test_<family>_chat_template.py`).
- Link files or classes instead of fragile `#L<line>` anchors.
- Execute every documented CLI command once (use local paths where converters do
  not resolve Hub IDs; verify CLI flag nesting under `--model.*`).
- Grep every symbol and path mentioned in docs; update `.agents/knowledge/` if
  any shared contract changed.
- Run `references/validation.md` checks (`pytest tests/seed_omni -q`,
  `make quality`, device-API & doc-path scanners, Sphinx `-W` docs build, and
  `/veomni-pr`).
