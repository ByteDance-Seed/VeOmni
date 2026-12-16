# Qwen3.5-MoE EP load balancing

Temporary expert replicas redistribute routed tokens across EP ranks. The
feature is opt-in; OFF keeps the existing execution path. No persistent
parameters, optimizer entries or checkpoint keys are added.

## Usage and scope

```yaml
train:
  moe_ep_load_balance:
    enabled: true
    max_replicas_per_rank: 1
    optimize_memory: true
```

Use full-SFT Qwen3.5-MoE with FSDP2, EP>1, ep_outside=false and
resolved dp_replicate_size=1. Select `fused_triton` on NVIDIA CUDA or
`fused_npu` on Ascend. Enabling this feature on ROCm is unsupported.
Ordinary MoE training with balancing disabled is unaffected.
FSDP CPU offload, activation offload, LoRA and checkpoint resume are rejected.
Use the same dependencies for OFF and ON. On Hopper, verify GDN backward
reproducibility before comparing gradients (see [FLA #640](https://github.com/fla-org/flash-linear-attention/issues/640)).
Use YAML booleans for `enabled` and `optimize_memory`.
Gradient checkpointing and checkpoint saving remain allowed. Replica slots
must not exceed the original expert rows per EP rank. See the
[configuration reference](../usage/arguments.md#moeepbalanceconfig).

To compare runs, change only the balancing flags. With balancing enabled,
`optimize_memory: false` selects the concatenated-weight implementation.
Use the same checkpoint, data order, optimizer and accelerator configuration.

## Execution and precision

- The planner gathers actual token histograms, chooses deterministic temporary
  replicas and assigns concrete occurrences without changing router weights.
- Custom planners must run matching collectives on all EP ranks. After they
  return, one EP metadata exchange checks each sender's counts per physical
  expert, the ordered replicas and their transfer sizes. All ranks reject
  inconsistent plans before moving weights or tokens. The built-in planner
  uses its original histogram exchange alone.
- Qwen3.5 expert modules declare replica support. The job configuration prepares
  an EP setup action that attaches the controllers after EP and FSDP2 wrapping.
  Each expert module passes its controller to its selected fused implementation.
- Dispatch restores logical order before combine and gradient reduction.
  Temporary weights return contributions to their original owners.
- CUDA keeps ordered FP32 prefixes and the original grouped-GEMM reduction
  configuration. Aligned chunk permutation and weighted combine retain
  fallbacks for unsupported shapes and layouts.
- On Ascend, eligible balanced EP modules scale singleton FSDP2 gradients in
  the reduction output. Turning balancing off keeps the native FSDP2 setter.
- Native NPU restores owner X/dY in OFF order before the original grouped
  weight-gradient kernel. Independently rounded partial wgrads are not summed.
- Memory mode reads local/replica weights separately. Per-layer buffer leases
  retain graph ownership, track all consuming streams and exclude failed work
  from reuse. Legacy retains a concatenated weight copy.
- Physical before/after load, active replicas and moved tokens are recorded
  once per EP group and reduced over the owning FSDP group. Monitoring is
  disabled by default; set moe_load_balance_monitor_interval to collect it.
  Standard `ep_rank_imbalance_{before,after}` metrics average the normalized
  imbalance of each nonempty plan before aggregating EP groups or time. Thus
  opposite hotspots cannot cancel. `ep_rank_plan_imbalance_{before,after}_peak`
  preserves the worst plan per layer; `ep_rank_cumulative_imbalance_{before,after}`
  separately describes the cumulative physical rank-load distribution.
  Physical counts accumulate on the host and transfer to the collective
  device when an interval snapshot is collected.
