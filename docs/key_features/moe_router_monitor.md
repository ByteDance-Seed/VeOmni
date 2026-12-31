# MoE Router Monitor and Expert Load Heatmaps

## Background

Mixture-of-Experts models select a small set of experts for each token. Uneven
selection can leave some experts idle while others carry most work. The router
monitor records actual expert selections and exposes per-layer imbalance metrics
and a heatmap. It is an observation tool: it does not change routing, add a
balancing loss or measure expert execution time.

Use an already working [MoE training recipe](../examples/qwen3_moe.md) and
[hardware installation](../get_started/installation/install.md).

## Features

### Expert selection counting

The router decides which experts receive a token. The monitor reads decisions
the model has already made and counts selections; it does not route tokens again.
If one token selects experts 0 and 2, each expert receives one count. Selecting k
experts contributes k selections.

```text
Model selects experts → accumulate counts per layer → reach reporting step
                     → sum participating ranks' counts → produce ratios/heatmap
                     → reset counts and start the next window
```

A reporting window includes multiple forwards and micro-batches. With an interval
of 100 in a normal run starting from scratch, the first report covers observations
from steps 1–100, but its caption is `Steps 0-100` because the initial
accumulation start is zero. The next window starts at step 101 and, if reported
at step 200, is captioned `Steps 101-200`.

### Load normalization and imbalance metrics

Each row is a registered MoE layer and each column is an expert. A cell shows the
expert's share of all selections in that layer, not its execution time. Each row
with observations sums to 1.

Suppose a layer has two experts, selected 75 and 25 times during one window:

| Quantity | Expert 0 | Expert 1 |
| --- | --- | --- |
| Actual selection share | 75% | 25% |
| Share under uniform routing | 50% | 50% |
| Deviation relative to uniform | `(75% - 50%) / 50% = +0.5` | `(25% - 50%) / 50% = -0.5` |

Here, 0.5 means 50% above the uniform value, not 50 percentage points above it.
Three metrics summarize a layer's deviations:

| Metric | How to read it | Example result |
| --- | --- | --- |
| `max_vio` | Largest deviation: how far the busiest expert exceeds uniform routing. | `0.5` |
| `min_vio` | Smallest deviation: how far the least selected expert falls below uniform routing. | `-0.5` |
| `avg_vio` | Mean absolute deviation: the overall departure from uniform routing. | `0.5` |

For E experts, let `C[l,e]` be the count and
`P[l,e] = C[l,e] / max(sum_e C[l,e], 1)` the share. The relative deviation is
`D[l,e] = E * P[l,e] - 1`. The three metrics are the maximum, minimum and mean
absolute value of each row of D.

Uniform routing with observations gives zero for all three. An unattached
monitor (one with no registered router groups) takes the empty-return path:
`get_load_matrix()` returns an empty matrix, `compute_metrics()` returns `{}`,
and the caption range does not advance. Once `attach_moe_router_monitor()` has
attached routers, zero-filled `[layers, experts]` tables are pre-allocated on
each group, so even before the first forward (or after a reset with no new
observations) an attached layer with zero selections has a zero row producing
`max_vio=-1`, `min_vio=-1`, and `avg_vio=1`, and `compute_metrics()` advances
the window. This means **no observations**, not balanced routing or measured load.

### Aggregation across parallel ranks

A rank is a training process. Data-parallel (DP) processes handle different data,
and sequence-parallel (SP) processes handle different sequence slices, so their
observations must be combined. Every participating rank executes the reduction,
which sums their counts; only publishing the result can be rank-0-only.

The current callback supplies `parallel_state.fsdp_group` as the DP+SP aggregation
group. It does not perform an additional expert-parallel (EP) group reduction,
which would treat replicated gate observations as more distinct tokens. Although
the generic argument help mentions EP/DP, this call chain determines the actual
communication scope.

### Monitor integration and counting scope

`MoERouterMonitorCallback` creates the monitor when `moe_load_balance_monitor_interval > 0`
on both `BaseTrainer` (standard text/VLM/DiT/RL recipes) and `OmniTrainer` (SeedOmni
multi-module graphs). At training start it discovers supported routers across the model
(or across each `OmniModuleRuntime` tower) and attaches forward hooks; if none are
recognized, it warns and disables monitoring. Most supported routers expose selected
indices through a forward hook. VeOmni's Qwen3.5-MoE registers its router class via
`register_external_record_router` and records the final selections in its MoE block, so
Qwen3.5-MoE counts the experts selected after router replay (the upstream Hugging Face
Qwen3.5 router still uses the forward hook).

Supported routers expose selected top-k indices directly in their forward output, and
the custom op `veomni::record_moe_expert_counts` (`scatter_add_` into a static
`[layers, experts]` `int64` table) accumulates counts on-device without graph breaks.
Inside the custom op, checking `torch._C._current_graph_task_id() != -1` returns
immediately whenever an autograd backward graph task is active, so eager
activation-checkpoint recomputation is not double-counted.

## Configuration and usage

Merge this fragment into an existing supported MoE or SeedOmni MoE recipe:

```yaml
train:
  moe_load_balance_monitor_interval: 100
  moe_monitor_log_per_layer: false
  wandb:
    enable: true
    project: veomni-router-monitor
    name: router-load-check
```

This is a **configuration fragment**, not a complete model/data configuration.
Use the recipe's existing launch command after merging. Rank 0 populates scalar
`moe/*` health metrics on `trainer.step_env_metrics` and logs a summary line
even when `train.wandb.enable=false`; W&B is only required for heatmap rendering
and upload.

| Field | Default | Behavior |
| --- | --- | --- |
| `train.moe_load_balance_monitor_interval` | `0` | Disabled at zero or negative values. Use a positive integer N to report every N optimizer steps. |
| `train.moe_monitor_log_per_layer` | `false` | Emit per-layer `moe/{max,min,avg}_vio/layer_<i>` keys into `step_env_metrics` (W&B always receives per-layer series when enabled). |
| `train.wandb.enable` | `false` | Publishes scalars and heatmap images to W&B on rank 0. |

Run through at least one reporting boundary. Confirm startup reports attached
router modules and inspect these keys (in single-group models they use `moe/...`;
in multi-group / multi-tower runs such as `llm` + `mtp`, per-group heatmaps and
per-layer series are prefixed as `moe/<group>/...` while combined aggregates stay
under `moe/...`):

* `moe/expert_load_heatmap` (or `moe/<group>/expert_load_heatmap` for multi-group runs): expert columns, registered-router layer rows (W&B image);
* `moe/{max,min,avg}_vio/layer_<i>` (or `moe/<group>/{max,min,avg}_vio/layer_<i>`): per-layer metrics;
* `moe/{max,min,avg}_vio/{max,avg}` (plus `moe/<group>/...` for multi-group runs): across-layer aggregates;
* `moe/{neff2_mean,neff2_min,neff2_ratio_mean,dead_experts_avg,dead_experts_max,healthy_experts_avg,normal_experts_avg}`: effective expert count and health-band summaries (plus `logical_ep_load_max_over_mean` under EP and `bias*_spread_max` / `bias*_absmean` / `bias*_delta_absmean` on biased gates).

All ranks execute the collective count reduction and reset at each reporting boundary,
while `MoERouterMonitorCallback` passes `format_only_on` and `render_heatmap` so only
rank 0 transfers the packed summary to host or renders the matplotlib heatmap.
The callback enables physical EP balance telemetry only when
`train.moe_ep_load_balance.enabled` is set; direct users of `MoERouterMonitor` must
pass `collect_ep_balance=True` on every rank in the monitor group to collect physical
metrics.
In particular, `moe/min_vio/max` is the maximum of the per-layer minimum values;
it is not the most negative deficit across all layers.
