# Per-Module Parallelism

Read this before editing per-module `accelerator` blocks, DDP/FSDP2 behavior,
extra parallel dimensions, SP/CP, or distributed/eager inference configs.
User-facing doc: `docs/seed_omni/distributed/per_module_parallelism.md`.

## Config Ownership

- Top-level `accelerator` defines the default topology (`"base"`).
- A module may override with its own `accelerator:` block in a modules YAML.
- Each **distributed** `OmniModuleRuntime` registers its `ParallelState` under
  `self.module_name` via `init_parallel_state_from_config(accelerator,
  self.module_name)` and enters it via `use_parallel_state(self.module_name)`
  (`OmniModuleRuntime._scoped()`). Eager modules register no module-scoped
  `ParallelState` (`_scoped()` is a no-op; calling `use_parallel_state` for
  them raises `ValueError`), so eager code must not depend on one.
- Identical-topology modules share the cached `ParallelState` / device mesh in
  `_PARALLEL_STATE_CACHE`; different topologies build distinct meshes.
- `accelerator.fsdp_config.fsdp_scope: model` wraps the composed `OmniModel`
  once instead of each module. Wrap targets are scoped as `{child}.{ClassName}`
  from each child's `_no_split_modules`.

```yaml
text_encoder:
  accelerator:
    extra_parallel_sizes: [4]
    extra_parallel_names: ["emb"]
    extra_parallel_placement_innermost: [false]

vision_encoder:
  accelerator:
    fsdp_config:
      fsdp_mode: ddp

backbone:
  accelerator:
    fsdp_config:
      fsdp_mode: fsdp2
```

## Runtime Rules

- Distributed module code calling `get_parallel_state()` must run under that
  module's `use_parallel_state(module_name)` scope (never rely on an unscoped
  ambient global `ParallelState`); eager modules have no module-scoped state.
- Modules with sharded weights should expose `get_parallel_plan()`.
- DDP does not proxy all attributes: unwrap for `pre_forward` / `post_forward`
  while calling the wrapper for `forward`.
- Mixed DDP/FSDP2/ExtraParallel modules require the Omni grad-clipping path
  (`veomni_omni_module_clip_grad_norm`), not a naive `clip_grad_norm_`.
- Check per-module extra-parallel deduplication before changing mesh creation.

## Sequence & Context Parallel (`ulysses_size` / `cp_size`)

> Every distributed module must share one **`dp_size`** (so
> `sp_size = cp_size * ulysses_size = world_size // dp_size`, `pp_size = tp_size = 1`).
> Each module may independently select Ulysses (`ulysses_size = S, cp_size = 1`)
> or CP (`cp_size = S, ulysses_size = 1`). Combining `cp_size > 1` and
> `ulysses_size > 1` on one module is unsupported (`docs/seed_omni/distributed/sequence_parallel.md`).

- When overriding `cp_size > 1` on a module whose base config sets `ulysses_size > 1`
  (or vice versa), explicitly set the other axis to `1` because `_deep_update`
  merges keys individually. `_validate_omni_dp_size` enforces uniform `dp_size`.
- The dataloader yields `dp_size` distinct shards replicated across each
  `sp_group`, so all ranks in an `sp_group` receive the same sample.
- SP slicing/gathering lives inside `pre_forward` / `post_forward` (one forward
  pass per module; when gathering, `gather_outputs` all-gathers and strips
  padding, and its backward all-reduce cancels with FSDP2 grad averaging over
  `dp_shard_sp`):
  - `pre_forward`: stash pre-slice full seqlens for the meter first, rebuild
    varlen `cu_seqlens` over the full padded sequence, then `sp_pad` +
    `slice_input_tensor` / `sp_pad_and_slice` and save real pre-pad length.
  - `post_forward`:
    - When `skip_sp_gather_between_modules` is `False`: call
      `gather_outputs(chunk, gather_dim, group=group)` -> `narrow` off SP pad ->
      SP-agnostic write-back.
    - When `skip_sp_gather_between_modules` is `True`: skip the gather and
      write back the local window directly so the downstream shard packer
      receives the expected local window width.
- **Process group isolation**: `comm.py` getters resolve from the scoped
  `ParallelState`'s device-mesh subgroups (`ulysses_group`, `cp_group`,
  `sp_group`, `dp_group`) under `use_parallel_state`.
- **Nested configs**: declare `sub_configs = {"<name>": <Cfg>}` on top-level
  configs so `attn_implementation` (`veomni_flash_attention_2`) propagates to
  inner models.

### Choosing Shard Axis & SP Implementation Rules

- **Sequence-dim (Ulysses)**: text backbones (`qwen3/llm`, `janus/llama`,
  `qwen3vl/llm`) and Ulysses-aware ViTs (`qwen3vl/vision`) shard the packed
  token/patch sequence and rebuild `cu_seqlens` from replicated metadata.
- **Batch-dim (non-Ulysses towers)**: encoders like SigLIP / VQVAE shard the
  replicated image batch (`dim=0`). DDP modules average param grads over
  `fsdp_group` under SP and set `broadcast_buffers=False`
  (`.agents/knowledge/veomni-seed-omni.md` constraint 5,
  `veomni/distributed/CONTRACT.md`).
- **Avoid double-sharding batch-sharded towers**: pass `skip_ulysses=True` into
  the tower's attention call, and verify every intermediate wrapper forwards
  `**kwargs` all the way to the attention entry point. Pin with a test asserting
  the attention call receives `skip_ulysses=True`.
- **Mixed-modality producer regathering**: each producer slices its own
  subsequence, so never concatenate producer-local windows directly. For
  mixed-modality batches, call `gather_sp_sharded_groups` per producer (in exact
  producer concat order, including audio and dummy items) before the packer
  slices the full row. Keep the direct path only for single-modality batches.
- **Mask, sequence-length, & downstream SP window consistency**:
  - Under shard handoff, build masks over the full packed length (not local
    `inputs_embeds.size(1)`) and slice once.
  - Reuse the packer's own item-inclusion predicate when computing full packed
    length (e.g. skip assistant speech targets if the packer skips them).
  - Gate whether output must be a local window on
    `ps.sp_size > 1 and ps.skip_sp_gather_between_modules`, not on whether
    inputs arrived sliced.
  - When a module hands off auxiliary activations to a downstream module under
    SP, pass the padded SP window alongside host-side sequence lengths without
    reading device metadata back to host; if the downstream consumer needs
    neighboring positions across rank boundaries (e.g. shifted states), perform
    a halo exchange, gather, or shift before sharding (or explicitly refuse SP)
    rather than relying on local padding alone.
- **Keep every collective owner participating on empty shards**: any module
  running distributed collectives over sharded weights must execute them
  symmetrically on every rank even when a rank's local token slice is empty.
- **Mixed-precision `model.float()` vs frozen storage dtypes**:
  `OmniModuleRuntime` invokes `freeze_model()` before
  `_build_parallelized_model()`, where `mixed_precision.enable=True` casts the
  module via `model.float()`. Under per-module wrapping (`fsdp_scope='module'`),
  modules supporting a custom frozen parameter storage dtype can enforce it via
  `build_parallelize_model(weights_path=..., args=...)` and
  `torch.utils.swap_tensors` for `DTensor` shards (never `param.data = ...`).
  Note that during training, `fsdp_mode='fsdp2'` still calls `fully_shard` on
  frozen online modules (frozen modules stay unwrapped only on the DDP path,
  via custom parallelization, or in inference `eager` mode). Under composed
  wrapping (`fsdp_scope='model'`), `OmniModuleRuntime` skips the child module's
  `build_parallelize_model`, wraps all online children (including frozen ones),
  and rejects eager children — so restore the frozen dtype post-wrap or use
  per-module wrapping (`fsdp_scope='module'`).
- **Batch-wide auxiliary losses under SP**: non-linear batch-level terms (e.g.
  products of batch means) do not average across ranks — gather logits across
  `sp_group`, strip padding, then compute the loss.
- **Empty-slice anchors**: always use `sum() * 0`, never `mean()`.
- **Relative imports in `modeling.py`**: `<sub>/modeling.py` is one level
  shallower than the old `accelerated/` file was, so an import moved from there
  loses a dot (`....base` becomes `...base`). Importing a sibling package's
  `packing.py` from `modeling.py` can also close a cycle
  (`packing -> <sub>.modeling -> packed -> packing`); import it lazily inside
  the hook. Ensure tests execute every SP branch (including media producers) so
  lazy imports and slicing code actually run.

## Inference

- Eager inference is the default for modules without a distributed accelerator;
  keep separate eager and FSDP module configs when both are supported.
- Under `torchrun`, pin eager full-replica modules to each rank's local device.
- **SP in `generate()`**: if a module's `generate()` supports `sp_size > 1`
  (e.g. Ulysses-aware ViTs), pad+slice inputs and gather+narrow outputs around
  `self.forward(...)` using the exact same SP logic as training and verify it
  with a multi-rank `sp_size=2` parity test. Generation paths that do not shard
  prompts must explicitly refuse `sp_size > 1` (since `generate` feeds
  replicated prompts on all ranks).
- Codecs whose decode bypasses FSDP2 unshard hooks (e.g. direct attribute access
  on a sharded codebook table) must either register unsharding or explicitly
  refuse FSDP2 inference.
