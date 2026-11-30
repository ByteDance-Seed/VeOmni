# Per-Module Parallelism

Read this before editing per-module `accelerator` blocks, DDP/FSDP2 behavior,
extra parallel dimensions, or distributed/eager inference configs. The user-facing
version is `docs/seed_omni/distributed/per_module_parallelism.md`.

## Config Ownership

- Top-level `accelerator` defines the default/global topology (`"base"`).
- A module may override with its own `accelerator:` block in a modules YAML.
- Each `ModuleRuntime` registers its `ParallelState` under `self.module_name` via
  `init_parallel_state_from_config(accelerator, self.module_name)` and enters it
  via `use_parallel_state(self.module_name)` (`ModuleRuntime._scoped()`); module
  code must never rely on an unscoped ambient global `ParallelState`.
- Identical-topology modules share the cached `ParallelState` / device-mesh
  object in `_PARALLEL_STATE_CACHE` under their respective module names, while a
  module with a different topology builds its own `ParallelState` and mesh.
- `accelerator.fsdp_config.fsdp_scope: model` wraps the composed `OmniModel`
  once instead of each module. Module YAML is not rewritten: mesh, init
  device, and FSDP wrap knobs come from the top-level accelerator. Wrap
  targets are each child's `_no_split_modules` scoped as `{child}.{ClassName}`,
  so a class name applies only under its own child; leftover params unshard
  on `OmniModel.forward()` (the FSDP root).

## Common Patterns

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

- Module code that calls `get_parallel_state()` must run under the module's
  parallel-state scope.
- A module with sharded weights should expose `get_parallel_plan()`.
- DDP wraps modules and does not proxy all attributes. Hook dispatch may need to
  unwrap for `pre_forward` / `post_forward` while calling the wrapper for actual
  forward.
- Mixed DDP/FSDP2/ExtraParallel modules require the Omni-specific grad clipping
  path, not a naive `clip_grad_norm_` over all parameters.
- Per-module extra-parallel lists may need deduplication before mesh creation;
  check the current trainer helper before changing this area.

## Sequence & Context Parallel (`ulysses_size` / `cp_size`)

> SeedOmni requires every distributed module to share one **`dp_size`** (and
> therefore one unified `sp_size = cp_size * ulysses_size = world_size // dp_size`
> with `pp_size = tp_size = 1`), while each module may independently choose
> Ulysses SP (`ulysses_size = S, cp_size = 1`) or Context Parallelism
> (`cp_size = S, ulysses_size = 1`). Combining `cp_size > 1` and `ulysses_size > 1`
> on a single module is not supported yet. Design and invariants:
> `docs/seed_omni/distributed/sequence_parallel.md`.

`dp_size` is **uniform across all distributed modules** (`pp_size = tp_size = 1`).
You can set a uniform `model.accelerator.ulysses_size` (or `cp_size`), or override
`ulysses_size` and `cp_size` per module in `modules_train.yaml` as long as
`cp_size * ulysses_size` is identical across all distributed modules and
`model.accelerator`. Because `_deep_update` merges keys individually, overriding
`cp_size > 1` on a module when the base config has `ulysses_size > 1` (or vice
versa) requires setting `ulysses_size: 1` (or `cp_size: 1`) so the module does
not enable both axes simultaneously (`AcceleratorConfig` / `ParallelState`
rejects `cp_size > 1 and ulysses_size > 1`), and `build_omni_model_runtime_args`
enforces `_validate_omni_dp_size` to verify that all distributed modules and
`model.accelerator` resolve to the same `dp_size`.
The dataloader is the standard `BaseTrainer` build-time sharded
loader: it yields `dp_size = world / sp_size` **distinct** shards and
**replicates** each shard across its `sp_group`, so every rank of an `sp_group`
holds the SAME sample.

A module with `sp_size = S > 1` runs single-pass sequence/context parallelism,
with the slice/gather living INSIDE its own `pre_forward` / `post_forward` (no
separate `sp_pre_forward` / `sp_post_forward` hooks — same shape as single-model
SP):

    kwargs = module.pre_forward(**data)    # if sp_size>1: pad + slice replicated sample to 1/S
    out    = module(**kwargs)              # ONE forward; attention runs its configured SP/CP collective
    out    = module.post_forward(**out)    # if sp_size>1: gather_outputs → all-gather + strip pad; then SP-agnostic write-back

During the module's forward and backward pass, intermediate layer activations scale
as `≈ 1/S` of a full sample (no loop, no per-sample checkpoint, no CPU offload),
while `post_forward`'s `gather_outputs` materializes the full-sequence module
output on every SP rank before stripping padding. `gather_outputs` uses
autograd-aware `_Gather`; its backward all-reduce over the SP group is cancelled
by FSDP2's grad averaging over the `dp_shard_sp` mesh, so gradients match the
non-SP baseline (`.agents/knowledge/veomni-seed-omni.md` §3).

Primitives (`distributed/sequence_parallel`), each called from an
`if get_parallel_state().sp_size > 1:` branch:

- In `pre_forward` (after stashing the full pre-slice seqlens for the meter):
  `sp_pad` + `slice_input_tensor` / `sp_pad_and_slice` to this rank's `1/S` chunk
  (rebuild any varlen `cu_seqlens` over the FULL padded sequence first); stash the
  sample's real pre-pad length for the gather.
- In `post_forward`: `gather_outputs(chunk, gather_dim, group)` to all-gather the
  full sequence on every rank, then `narrow` off the SP pad, then fall through to
  the SP-agnostic write-back.

Which dim shards depends on the module's attention:
- **Sequence-dim (Ulysses)** — text backbones (`qwen3/llm`, `janus/llama`,
  `qwen3vl/llm`) shard the packed token sequence; the Qwen3-VL ViT
  (`qwen3vl/vision`) shards the flat patch sequence and rebuilds its ViT
  `cu_seqlens` from the (replicated) `grid_thw`.
- **Batch-dim** — SigLIP (`janus/siglip`) / VQVAE (`janus/vqvae`), whose attention
  does not honor Ulysses, shard the (replicated) image batch instead — slicing the
  replicated batch is exactly per-rank image balance. DDP modules AVG param grads
  over `fsdp_group` in `veomni_clip_grad_norm` /
  `veomni_omni_module_clip_grad_norm` when `sp_size > 1`, and set
  `broadcast_buffers=False` under SP (constraint 7a).

**Per-module group isolation.** Each `ModuleRuntime` registers its `ParallelState`
under `self.module_name` (reusing a cached `ParallelState` only when two modules
have identical topology keys, and building a distinct mesh when their topologies
differ). This is safe because the SP/DP/CP process groups are
**ParallelState-local**: the `comm.py` getters (`get_ulysses_sequence_parallel_group`,
`get_context_parallel_group`, `get_unified_sequence_parallel_group`,
`get_data_parallel_group`) resolve from
`get_parallel_state().{ulysses,cp,sp,dp}_group` (the current state's device-mesh
subgroup) — there are no group globals. Since `use_parallel_state` (via the
graph's `module_context` and `ModuleRuntime._recompute_context`) scopes
`_PARALLEL_STATE` per module for its forward and grad-checkpoint recompute:
- **Ulysses-enabled modules (`ulysses_size > 1`)**: `veomni_flash_attention_2`
  reaches its all-to-all group through `get_ulysses_sequence_parallel_group()`,
  automatically using the scoped module's Ulysses subgroup.
- **CP-enabled modules (`cp_size > 1`)**: context-parallel attention reads the
  scoped module's CP subgroup via `get_context_parallel_group()` /
  `get_parallel_state().cp_group` (when `ulysses_size == 1`, `ulysses_group` is
  `None`), while `pre_forward` / `post_forward` slice and gather over the
  unified `sp_group` (`get_unified_sequence_parallel_group()`).
No key bookkeeping is needed, and there is no group-injection seam: SP unit
tests build a real state via `_init_parallel_state(dp_size=1, ulysses_size=world_size)`
and toggle the no-SP path with `set_parallel_state(None)`.

**Nested configs:** for an SP module whose weights live in a nested HF config
(e.g. `Qwen3VLVisionEncoderConfig.vision_config`,
`Qwen3VLLlmConfig.text_config`), declare `sub_configs = {"<name>": <Cfg>}` on
the top-level config so `transformers` propagates `attn_implementation`
(`veomni_flash_attention_2`) to the inner model.

Metering must stash **pre-slice full-sample** seqlens in `pre_forward` (see
`module-contract.md` and `.agents/knowledge/veomni-seed-omni.md` §3). All backbones (`qwen3/llm`, `janus/llama`,
`qwen3vl/llm`), the text encoder (`text_encoder`) and vision towers
(`qwen3vl/vision`, `janus/siglip`, `janus/vqvae`) support `sp_size > 1`. The
Qwen3-VL in-model backbone (`qwen3vl/llm`) slices the packed sequence including
DeepStack visual embeds and 3-row M-RoPE `position_ids` after normalizing
`visual_pos_masks` and per-layer DeepStack embeds to tensors.

## Inference

- Eager inference is the default for modules without a distributed accelerator.
- A module needs distributed launch when its inference accelerator uses non-eager
  FSDP/DDP.
- Under `torchrun`, pin eager full-replica modules to each rank's local device.
- Keep separate module config files for eager and distributed inference when
  both modes are supported.
- A generation path that only slices in `pre_forward` must **refuse**
  `sp_size > 1` rather than run: `generate` feeds the full prompt on every rank,
  so attention exchanges lengths for one shard against a replicated sequence.
  Raise with the supported mode named, as `JanusLlama.generate` and
  `Qwen3VLLlm.generate` do.

## Traps that reached review

Every item below was a real finding on a shipped port. `review-defect-taxonomy.md`
section A carries the longer version.

- **Double-sharding a batch-sharded tower.** A tower whose `pre_forward` already
  slices the image batch across the SP group must pass `skip_ulysses=True` into
  its own attention call, or Ulysses gathers patches from different images into
  one sequence — silently, with wrong gradients. The flag is a no-op at
  `sp_size == 1`.

  **The flag only works if it reaches attention.** `skip_ulysses` travels as a
  keyword, so every wrapper between your module and the attention call has to
  forward `**kwargs`. An HF-derived submodule that names its parameters
  explicitly and does not forward unknown ones will accept the call and drop the
  flag — the same "correct shapes, wrong numbers" failure. Verify the chain ends
  at attention (grep the attention entry point for `skip_ulysses`), and pin it
  with a test that captures the kwargs the attention call received, not only with
  a numerical comparison.
- **Concatenating producer-local windows.** Each producer slices *its own*
  subsequence, so two windows do not reconstruct this rank's packed window. A
  mixed-modality batch must `gather_sp_sharded_groups` per producer (in the
  exact order each producer concatenated, including audio and dummy images)
  before the ordinary packer slices the reassembled row. Single-modality batches
  keep the direct path — that is the only case the fast path was ever valid for.
- **Building the mask from the local width.** Under shard handoff
  `inputs_embeds.size(1)` is already this rank's window; shaping a mask from it
  and then narrowing by the full-row schedule halves it twice. Build over the
  full packed length and slice once.
- **Computing that length from a different predicate than the packer.** If the
  packer skips assistant-speech targets and the length does not, a 7-token row
  becomes 24007 and DeepStack indexing runs off the end. Reuse the packer's own
  predicate rather than writing a second copy of it.
- **Keying the output shape off the input shape.** "Did my inputs arrive
  sliced?" and "must my output be a window?" are different questions: a mixed
  batch regathers inputs while the run-wide switch still demands a window on the
  way out. Read `ps.sp_size > 1 and ps.skip_sp_gather_between_modules`.
- **Averaging a batch-wide loss term per rank.** A product of two batch-level
  means does not average across ranks. Gather the logits over the SP group,
  strip the pad tail, then form the product.
- **Relative import depth.** `audio/accelerated/` is one level deeper than
  `vision/modeling.py`; `...base` becomes `....base`. The import sits inside the
  branch, so a text-only test never resolves it.
- **Empty-slice arithmetic.** `torch.zeros(0, h).mean()` is NaN and `NaN * 0`
  propagates. Dummy anchors use `sum() * 0`.

The lesson the reviewers drew, twice: *nothing ran the branch*. A single-modality
or text-only test reaches neither media producer's shard path. The parity test
must drive a batch with media in it.

There is a live example of this trap in the tree, and it is worth reading before
you trust a "covered" comment:
`tests/seed_omni/modules/janus/test_janus_accel_align.py` excludes
`janus_siglip` / `janus_vqvae` with the comment *"neither slices"* — but
`janus/siglip/accelerated/accelerated.py` **does** slice
(`slice_input_tensor(pixel_values, dim=0, ...)` when `sp_size > 1`). The
batch-shard branch therefore has no executing test, and the comment asserting
otherwise is what makes it invisible. When you add a module of this shape, your
parity test is new coverage, not a copy — and the cheapest guard is to assert the
branch was *entered* (instrument `slice_input_tensor`, or check `_sp_own_len` is
set and cleared) so "same loss" cannot pass because the same path ran twice.
