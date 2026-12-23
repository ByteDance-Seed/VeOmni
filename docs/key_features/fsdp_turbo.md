# FSDPTurbo low precision and SwapCore

Text, VLM, DiT and Text DPO use `create_base_trainer(args)`. With an empty
or absent `model.fsdp_turbo`, they keep the standard VeOmni trainer and do
not import FSDPTurbo. A non-empty section selects `TurboBaseTrainer` for
the training model. In DPO this is the policy only. DiT's condition model
and offline embedding path do not receive these features. The standalone
OmniTrainer has a separate lifecycle.

## Source setup

Use matching VeOmni and FSDPTurbo checkouts from `feature/turbo-base-trainer`.
Start from a working [Ascend environment](../hardware_support/ascend_npu.md)
with the runtime dependencies of both projects. The quantization converters
also require compatible `torchao` and `torchao-ascend` builds. For source
integration, expose the two repository roots to the usual VeOmni launcher.

```bash
export PYTHONPATH="/path/to/VeOmni:/path/to/FSDPTurbo:${PYTHONPATH}"
```

VeOmni's default dependency group pins Transformers 5.24.1. FSDPTurbo's
package metadata caps it at 5.22.2. The two default dependency sets cannot
be resolved together. The source setup above is for testing the integration
and has no joint package compatibility guarantee.

## Configure a training model

Under `model.fsdp_turbo`, use FSDPTurbo's native `quantization` and `memory`
sections. The trainer passes the mapping directly to `load_feature_config`.
Move any flat quantization fields or top-level `quantization_plan` into
`quantization.quantization_plan`. For MX, explicitly set
`enable_fsdp_low_precision_all_gather: false` to use `jit_quant`.
Enable `recompute` or `swap_activation` explicitly alongside its plan.

Merge the following fields into a Qwen3.5 MoE job. Check the layer paths
against the model's `named_modules()` and the operator names against the
installed backend. The example assumes the NPU grouped matmul operator is
registered and runs inside the selected expert module.

```yaml
model:
  accelerator:
    init_device: meta
    fsdp_config:
      fsdp_mode: fsdp2
  ops_implementation:
    linear_implementation: eager
    gated_mlp_implementation: eager
    moe_implementation: fused_npu
  fsdp_turbo:
    quantization:
      quantization_plan:
        quant_recipe: mxfp8
        quant_format: E4M3
        block_size: 32
        converters: [quantize.linear.mx, quantize.moe.mx]
        quant_apply_modules: ["model.language_model.layers.{*}"]
        quant_ignored_modules: ["*.mlp.gate", "*.mlp.shared_expert_gate"]
        enable_fsdp_low_precision_all_gather: false
    memory:
      recompute: true
      recompute_plan:
        apply_modules: ["model.language_model.layers.{*}.mlp"]
        early_stop: false
        flatten_inputs: true
        swap_inputs: true
      op_replay_scopes:
        - name: moe_experts
          apply_modules: ["model.language_model.layers.{*}.mlp.experts"]
          cache_ops: ["npu.npu_grouped_matmul.default"]
      swap_plan:
        capacity_mb: 1024
        keep_rate: 0.0
        enable_prefetch: true
```

- **Low precision only** — omit `memory`. For a dense model keep only
  `quantize.linear.mx`. The MX filter compares `quant_apply_modules` with
  the prefix ending in `layers.N`. Use full paths for exclusions. The
  trainer rejects an MX Linear plan with no converted projections and a
  MoE plan with no converted experts.
- **Replay or checkpoint input swapping only** — omit `quantization`.
  Choose replay targets that execute inside the checkpoint region. FSDPTurbo
  matches module names across the model. Unmatched targets and calls outside
  the checkpoint region produce no replay entries and raise no setup error.
  Omit `op_replay_scopes` to swap just the checkpoint inputs. Set
  `flatten_inputs` for tensors passed in nested arguments. Use
  `early_stop: false` when recomputing collectives.
- **Activation swapping without Turbo recomputation** — use the following
  section. ActStash handles tensors saved for backward inside these modules.
  It can also wrap a Turbo checkpoint region. Select distinct targets when
  the checkpoint inputs are already covered by `swap_inputs`.

```yaml
model:
  fsdp_turbo:
    memory:
      swap_activation: true
      swap_activation_plan:
        impl: stash
        apply_modules: ["model.language_model.layers.{*}.mlp"]
      swap_plan:
        capacity_mb: 1024
```

## Execution and constraints

- `TurboBaseTrainer` owns the feature configuration, quantization, expert
  dispatch and SwapCore resources. It subclasses the selected task runtime
  directly and calls `pre_shard` and `post_shard` around its native parallelization
  step, after freezing and before optimizer construction. The runtime releases
  its trainer reference after construction. Each task keeps its own `train()` loop.
- The trainer applies quantization before sharding.
  VeOmni owns weight loading, sharding, optimization and checkpointing.
  MX uses on-demand compute quantization (`jit_quant`) with the framework
  weight cache and low-precision all-gather disabled.
- Quantized experts use the final local or all-to-all dispatcher after
  sharding. For these models the trainer installs memory wrappers after the
  dispatcher so replay covers the actual expert computation. Other models
  receive memory wrappers before sharding.
- Only `memory.recompute: true` turns off native gradient checkpointing and selective
  recomputation for the training model. Replay, checkpoint inputs and ActStash
  share one SwapCore cache. It advances once per optimizer step. Recompute
  alone allocates no cache. Swapping temporarily installs FSDPTurbo's
  process-wide accelerator proxy. Run one such trainer per process.
- On normal exit the trainer waits for pending saves before releasing the cache.
  Setup and training failures release local resources without a distributed
  barrier. Both paths restore the process accelerator. Forward wrappers stay
  on the training model for its lifetime. Build a fresh model for another job.
- Disable HyperParallel and torch.compile. Turbo memory requires VeOmni
  activation offload to be off. Low precision requires meta initialization
  and FSDP2 with LoRA, native low-precision communication and
  `extra_parallel_only` disabled. Avoid a second quantizing kernel for the
  same projections. Turbo MoE requires SwiGLU experts with merged
  `gate_up_proj` weights shaped `[E, 2I, H]` and `down_proj` weights shaped
  `[E, H, I]`, where `E` counts experts, `I` is the intermediate size and `H`
  is the hidden size. Disable VeOmni's temporary expert replicas.
