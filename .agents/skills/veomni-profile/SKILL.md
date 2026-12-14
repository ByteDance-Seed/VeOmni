---
name: veomni-profile
description: "Profile training performance, analyze Chrome traces via interval-union summaries and memory snapshots, inspect MFU and throughput metrics, and tune VeOmni performance knobs."
---

# VeOmni Performance Profiling & Analysis

See `references/perf_knobs.md` for bottleneck-to-knob mappings, MFU definitions, and `ProfileConfig` options. For closed-loop hypothesis testing with acceptance gates, use `/veomni-rsi`.

## Profiling Infrastructure

| Component | Location | Purpose |
|---|---|---|
| `ProfileConfig` | `veomni/arguments/arguments_types.py` | `enable`, `start_step`, `end_step`, `trace_dir`, `profile_memory`, `with_stack`, `rank0_only` |
| `create_profiler()` | `veomni/utils/helper.py` | Builds `torch.profiler.profile` (GPU/XPU/MLU) or `torch_npu.profiler` (NPU) and exports trace summaries |
| `profile_summary` | `veomni/utils/profile_summary.py` | Interval-union Chrome/Ascend trace summarizer (`export_profile_summary`, `summarize_chrome_trace`, CLI) |
| `ProfileTraceCallback` | `veomni/trainer/callbacks/trace_callback.py` | Hooks profiler into `BaseTrainer` and flags `profiler_active` steps |
| `VeomniFlopsCounter` | `veomni/utils/count_flops.py` | Analytical FLOPs/MFU counter and peak device TFLOPS table |
| `EnvironMeter` | `veomni/utils/helper.py` | Emits `mfu`, `mfu(%)`, `tokens_per_second(M)`, `step_time(s)`, memory watermarks, and straggler skew |

## Mode 1: Analyze Existing Traces & Step Metrics

1. **Read structured step metrics first**: inspect `<output_dir>/run_summary.json` (`steady_state` excludes warmup and `profiler_active` steps), `<output_dir>/metrics.jsonl`, and `<output_dir>/run_manifest.json` (`ops_bound`, `flops_known`) before diving into raw traces.
2. **Use interval-union trace summaries (NEVER naive `sum(dur)`)**:
   Multi-stream kernels (compute + collective all-gather/reduce-scatter + async memcpy) overlap in wall time; summing raw `dur` double-counts concurrent streams and inflates percentages past 100%.
   - When `train.profile.enable=true`, VeOmni automatically writes `<trace_dir>/profile_summary_latest.json` (from rank 0) and `<trace_dir>/profile_summary_rank<r>_<stem>.json`.
   - For any existing `.json`, `.pt.trace.json.gz`, or Ascend `ASCEND_PROFILER_OUTPUT/trace_view.json` directory, run the standalone CLI:
     ```bash
     python3 -m veomni.utils.profile_summary <trace.pt.trace.json.gz> --out <summary.json> --top-k 15
     ```
   - Key fields in `profile_summary_latest.json`:
     - **Wall-time partition**: `trace_span_ms == compute_union_ms + comm_exposed_ms + memcpy_exposed_ms + gpu_idle_exposed_ms`
     - **Overlap efficiency**: `comm_union_ms`, `comm_overlapped_ms`, `comm_overlap_ratio`, `comm_exposed_pct`
     - **Host stalls**: `gpu_idle_exposed_pct`, `host_sync_calls`, `host_sync_total_ms`, `kernel_launch_total_ms`
     - **Kernel attribution**: `compute_breakdown` (`gemm_matmul`, `attention`, `norm_rope_loss_triton`, `elementwise_other`), `comm_breakdown`, `top_kernels`, and `top_comm_kernels`
3. **Multi-rank comparison**: merge traces with `scripts/profile/merge_chrome_trace.py` or compare per-rank `profile_summary_rank<r>_*.json` and `timing.straggler_ratio` to isolate stragglers.
4. **Memory snapshots**: load `.pkl` snapshots (`profile_memory: true`) to inspect peak active allocations and stack traces.

## Mode 2: Capture Profiles During Training

Use **positional `config_file`** (never `--config`):

```bash
bash train.sh tasks/train_text.py configs/text/<model>.yaml \
  --train.profile.enable=true \
  --train.profile.start_step=5 \
  --train.profile.end_step=7 \
  --train.profile.trace_dir=./profile_output \
  --train.profile.rank0_only=true
```

After changing a perf knob (see `references/perf_knobs.md`), re-run with identical config/seed, verify loss parity, and compare `<output_dir>/run_summary.json` + `<trace_dir>/profile_summary_latest.json`.
