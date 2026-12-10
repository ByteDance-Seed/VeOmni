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
- **Checkpoint extras**: stored duplicates of tied weights, per-expert keys
  needing a checkpoint tensor converter, row-padded sharded PLE/n-gram tables,
  standalone MTP weights, or non-standard shard layouts.
- **Missing ops or decode kernels**: if the model needs kernels not yet in
  `veomni/ops/kernels/` (e.g. 1-token `causal_conv1d_update` or
  `recurrent_gated_delta_rule` for decode), register them via `/veomni-new-op`
  (`VeomniOp`) rather than writing inline kernel wrappers or `inspect.unwrap`
  hacks inside module `modeling.py`.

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
  onto `conversation_list[0][0].meta`: pass auxiliary inter-module tensors via
  explicit `batch` keys (`post_forward` → `pre_forward`, cleared to `None`
  after consumption) and FSM step state via explicit `ctx` kwargs/return dicts.
- Every compute module's `generate()` (and custom FSM endpoints) delegates
  through `self.forward(...)` (or `self.encode()` on `TextEncoder`) — never
  bypasses `self.forward(...)` to call inner submodules directly.
- Declare attention capability flags (`_supports_sdpa`, `_supports_flash_attn`)
  on attention-owning wrappers so unset `attn_implementation` does not silently
  degrade to `eager` and explicit `"sdpa"` does not raise.
- Use standard `freeze: bool` + `freeze_model()` for independently freezable
  modules rather than duplicate `freeze_<name>` config keys.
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
- Zero implicit host-device syncs: compute `packed_seq_lens`, `grid_rows`,
  CPU per-item `grid_thw`, and supervised label counts on CPU before `.to(device, non_blocking=True)`.
- Keep every collective owner (2D PLE/n-gram, EP MoE) participating on empty shards.
- Enforce custom frozen storage dtypes (e.g. BF16 PLE tables) across/after
  `mixed_precision` `model.float()` (never rely on casting only in `freeze_model()`).
- Use `sum() * 0` (never `mean()`) for dummy / empty-slice anchors.
- Match `is_dummy` handling between `forward_pre` and `forward` on SP and non-SP paths.
- Add `sp_size=2` vs `sp_size=1` numerical parity tests (loss, all `named_parameters()`
  gradients, optimizer step) **with media items in the batch** so media shard
  branches actually execute, plus `sp_size=2` parity for any module whose
  `generate()` supports SP.

## Phase 6 — Training & Loss Verification

Run a short training + DCP resume smoke test, then verify:

- Every auxiliary loss (router balancing, VQ, MTP) reaches `_loss` and is
  gathered before batch-level reductions under SP.
- Multi-loss modules emit matching `_loss_tokens` dicts (reduced over the exact
  same group as `_loss`) and implement `count_loss_tokens(method, micro_batches)`
  for `train.loss_reduction="token_mean"` (`docs/seed_omni/mixins/loss_tokens.md`).
- Zero-supervised micro-batches (including all-ignored MTP labels) route via
  host-side counts to the eager fallback without `NaN` or GPU-to-CPU syncs.
- Every selectable CE backend (`eager`, `chunk_loss`, `liger_kernel`) is tested
  on realistic `[1, T, H]` training shapes, preserving head bias and gradients,
  on a device where it actually executes.
- Precision-sensitive inputs stay FP32 where required (e.g. `cast_forward_inputs: false`
  for float RoPE coordinates; FP32 noise/interpolation in flow matching).

## Phase 7 — Inference

Bring up one scenario end to end before adding others.

Check:
- Every compute module's `generate()` delegates through `self.forward(...)`
  (pinned by a spy test); cross-module tensors move to `(self.device, self.dtype)`.
- Generation prompts align token-for-token with training prefixes (including any
  forced modality-start tokens).
- Every text-emitting endpoint (both standard AR `generate()` and speculative
  verify) honors `generation_kwargs["max_new_tokens"]` and checks stop tokens
  and remaining budget per emitted token.
- Every non-terminal FSM state ends with a `default` transition; test real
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
