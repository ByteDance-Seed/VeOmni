---
name: veomni-profile
description: "Profile training performance, analyze Chrome traces (stream-overlap union) and memory snapshots, inspect MFU and throughput metrics, and tune VeOmni performance knobs."
---

# VeOmni Performance Profiling & Analysis

See `references/perf_knobs.md` for bottleneck-to-knob mappings, MFU definitions, and `ProfileConfig` options.

## Profiling Infrastructure

| Component | Location | Purpose |
|---|---|---|
| `ProfileConfig` | `veomni/arguments/arguments_types.py` | `enable`, `start_step`, `end_step`, `trace_dir`, `profile_memory`, `with_stack`, `rank0_only` |
| `create_profiler()` | `veomni/utils/helper.py` | Builds `torch.profiler.profile` (CUDA) or `torch_npu.profiler` (NPU) |
| `ProfileTraceCallback` | `veomni/trainer/callbacks/trace_callback.py` | Hooks profiler into `BaseTrainer` |
| `VeomniFlopsCounter` | `veomni/utils/count_flops.py` | Analytical FLOPs/MFU counter |
| `EnvironMeter` | `veomni/utils/helper.py` | Emits `mfu`, `mfu(%)`, `tokens_per_second(M)`, `step_time(s)` |

## Mode 1: Analyze Existing Traces & Step Metrics

1. **Read per-step metrics first**: inspect `mfu(%)`, `tokens_per_second(M)`, and `step_time(s)` before diving into Chrome traces.
2. **Compute GPU busy / comm / overlap time via interval union (NEVER naive `sum(dur)`)**:
   Multi-stream kernels (compute + NCCL all-gather/reduce-scatter) overlap in wall time; summing `dur` double-counts concurrent streams and inflates percentages past 100%. Merge `[ts, ts + dur]` intervals per category first:

   ```python
   import gzip, json

   def merge_union_us(intervals):
       if not intervals:
           return 0.0
       intervals.sort()
       total, cur_s, cur_e = 0.0, intervals[0][0], intervals[0][1]
       for s, e in intervals[1:]:
           if s <= cur_e:
               cur_e = max(cur_e, e)
           else:
               total += cur_e - cur_s
               cur_s, cur_e = s, e
       return total + (cur_e - cur_s)

   def summarize_trace(path):
       from collections import defaultdict
       opener = gzip.open if path.endswith(".gz") else open
       with opener(path, "rt") as f:
           events = json.load(f).get("traceEvents", [])
       by_pid = defaultdict(lambda: ([], [], []))
       for ev in events:
           if ev.get("cat") == "kernel" and ev.get("dur", 0) > 0:
               compute, comm, all_gpu = by_pid[ev.get("pid", 0)]
               iv = (ev["ts"], ev["ts"] + ev["dur"])
               all_gpu.append(iv)
               (comm if "nccl" in ev.get("name", "").lower() else compute).append(iv)
       out = {}
       for pid, (compute, comm, all_gpu) in sorted(by_pid.items()):
           gpu_busy = merge_union_us(all_gpu)
           comp_us, comm_us = merge_union_us(compute), merge_union_us(comm)
           out[pid] = {"gpu_busy_ms": gpu_busy / 1e3, "compute_ms": comp_us / 1e3, "comm_ms": comm_us / 1e3, "overlap_ms": (comp_us + comm_us - gpu_busy) / 1e3}
       return out
   ```
3. **Multi-rank comparison**: merge traces with `scripts/profile/merge_chrome_trace.py` or compare per-rank step durations to find stragglers.
4. **Memory snapshots**: load `.pkl` snapshots (`profile_memory: true`) to inspect peak allocated bytes and top allocation stacks.

## Mode 2: Capture Profiles During Training

Use **positional `config_file`** (never `--config`):

```bash
bash train.sh tasks/train_text.py configs/text/<model>.yaml \
  --train.profile.enable=true \
  --train.profile.start_step=5 \
  --train.profile.end_step=10 \
  --train.profile.trace_dir=./profile_output \
  --train.profile.rank0_only=true
```

After changing a perf knob (see `references/perf_knobs.md`), re-run with identical config/seed, verify loss parity, and compare step metrics + interval-union trace breakdowns.

For Ascend trace finalization, detached offline analysis, and online analysis settings, see [Ascend profiling](../../../docs/hardware_support/ascend_npu.md#ascend-trace-analysis).
