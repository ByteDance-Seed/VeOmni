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
resolved dp_replicate_size=1. Select fused_triton on CUDA or fused_npu on
Ascend. CPU/activation offload, LoRA and checkpoint resume are rejected.
The GPU extra requires FLA >=0.5.1. On Hopper with the locked Triton 3.6 stack, this uses
FLA's TileLang GDN backward to avoid the known Triton gradient error
([FLA #640](https://github.com/fla-org/flash-linear-attention/issues/640)).
The GPU extra includes TileLang; use the locked dependencies for both OFF and ON.
Use YAML booleans for `enabled` and `optimize_memory`.
Gradient checkpointing and checkpoint saving remain allowed. Replica slots
must not exceed the original expert rows per EP rank. See the
[configuration reference](../usage/arguments.md#moeepbalanceconfig).

## Execution and precision

- The planner gathers actual token histograms, chooses deterministic temporary
  replicas and assigns concrete occurrences without changing router weights.
- Qwen3.5 expert modules declare replica support. The job configuration prepares
  an EP setup action that attaches the controllers after EP and FSDP2 wrapping.
  Each expert module passes its controller to its selected fused implementation.
- Dispatch restores logical order before combine and gradient reduction.
  Temporary weights return contributions to their original owners.
- CUDA keeps ordered FP32 prefixes and the original grouped-GEMM reduction
  configuration. Aligned chunk permutation and weighted combine retain
  fallbacks for unsupported shapes and layouts.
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

## Historical validation results

| Cohort | Scope | Memory throughput vs matched OFF | Precision / balancing |
| --- | --- | ---: | --- |
| GPU GP04 | 4 H20-3e, L8/EP4, 5 groups × 3 modes × 100 steps | +0.253% mean | Loss/grad-norm exact; every measured ON step active |
| GPU GP06 | Same topology and repeated protocol | +6.472% pooled, +0.116% paired median | Exact curves; pooled gain influenced by one slow OFF group |
| A2 C04 | 8 Ascend 910B3, L24/EP8, 20 steps/mode | −21.15% | Exact curves; four strict native partial-migration cases |
| A2 R02 | Same source, scoped input-Embedding FSDP grouping, 20 steps/mode | −12.65% | Eight matched layout windows exact; ON active every step |

A2 R02 Memory is 4.128807 s/step and matched OFF mean is 3.606386 s/step.
The scoped layout also speeds up OFF. The A2 C04 and R02 cohorts fell short
of throughput nonregression in their 20-step checks. The throughput
acceptance gate is nonregression. A five-percent gain remains aspirational.

The later 8-device Ascend 910B3 L24/EP8 validation at `95eda94a` used
native top-8 BF16 training and the default chunk-loss allocator policy.
Memory ON throughput exceeded matched OFF by 210.44% in the 100-step run
and 199.47% in the 200-step run. The respective measured windows were 80
and 180 steps after excluding the first 20 steps of each run.

The historical GPU cohorts exclude 20 warmup steps, and the short A2
qualification runs exclude five. Timing uses the slowest-rank synchronized
whole window and one global token count.
Thresholds and hardware/software/source cohorts are not pooled across runs.
The older A3 comparison at `639469d` used an experimental pre-loss NPU cache
reclamation step that synchronized the device before freeing cached blocks.
Native precision uses abs(delta)<=1e-4+1e-3*abs(reference). Short NPU windows
are qualification evidence, not the five-group formal performance protocol.
Memory C04 allocated peak is 50.283 GiB, near OFF 50.624–50.626 GiB and below
Legacy 54.772 GiB; memory savings do not establish a throughput benefit.

[Published evidence for the historical table](https://github.com/ZhentaoFan/VeOmni/tree/fc459f6c92bcbcfe4e2178a81f7ce1f1755bf158/docs/performance)
identifies the source and runtime of each cohort. When validating a new
revision, record paired OFF, Legacy and Memory throughput on the same hardware
with the same loss implementation and allocator settings.

## Regression coverage

Retained tests cover deterministic/conservative planning, actual multi-rank
routing and owner gradients, BF16 partial migrations, empty segments, frozen
weights, retained graphs, stream/event lifetimes, unsupported configurations,
physical scalar aggregation and CUDA two-storage kernels. The hardware E2E
uses the native hybrid fixture and fails if the devices or kernel packages
required by the selected accelerator CI job are missing. The validated training
scope is EP with FSDP2 as described above.
