---
name: veomni-rsi
description: "Run an autonomous, metrics-first Recursive Self-Improvement (RSI) loop to optimize VeOmni training throughput, MFU, communication overlap, or peak memory using native telemetry and interval-union profiler summaries."
---

# VeOmni Metrics-First RSI Loop

Optimize training throughput (`step_time_s`, `tokens_per_s`, `mfu_pct`) or peak device memory through disciplined hypothesis -> measurement -> gate cycles backed entirely by VeOmni native telemetry (`train.metrics` + `veomni/utils/profile_summary.py`), `pytest`, and `git`. Do not invent ad-hoc benchmark harnesses or external ledger files.

## Loop Overview

Each iteration executes one atomic optimization hypothesis against a reproducible baseline on identical hardware, data, and seed:

1. **Capture Baseline** -> fixed short training run emitting native JSON artifacts.
2. **Diagnose Bottleneck** -> classify compute, exposed collective comm, host sync/idle bubbles, dataloader stalls, or memory pressure from structured artifacts.
3. **Implement Minimal Change** -> route kernel work to `/veomni-new-op`, profiling deep-dives to `/veomni-profile`, or surgical trainer/parallel/config edits.
4. **Verify 3 Hard Gates** -> Correctness, Stability, and Performance. Commit winners; `git checkout --` losers immediately.

---

## Step 1: Capture Reproducible Baseline

Launch a short, deterministic run (`10-15` steps) with native telemetry enabled (`--train.metrics.enable=true`, on by default) and checkpoint saving disabled unless specifically optimizing checkpoint I/O. Enable `train.profile` on `2` middle steps (`run_summary.json` automatically excludes `profiler_active` steps from `steady_state` statistics):

```bash
bash train.sh tasks/train_text.py configs/text/<model>.yaml \
  --train.seed=42 \
  --train.num_train_epochs=1 \
  --train.max_steps=12 \
  --train.checkpoint.save_steps=0 \
  --train.checkpoint.save_epochs=0 \
  --train.checkpoint.save_hf_weights=false \
  --train.checkpoint.output_dir=<baseline_dir> \
  --train.metrics.enable=true \
  --train.metrics.steady_warmup_steps=3 \
  --train.profile.enable=true \
  --train.profile.start_step=6 \
  --train.profile.end_step=8 \
  --train.profile.trace_dir=<baseline_dir>/traces \
  --train.profile.rank0_only=true
```

When `train.sync_each_train_step=false`, pass `--train.metrics.sync_steady_window=true` so steady-window wall clock is exact at window boundaries without adding per-step device sync overhead.

---

## Step 2: Diagnose Bottleneck from Native Artifacts

Inspect the generated JSON artifacts in `<output_dir>` and `<trace_dir>` in order — never guess before reading the numbers:

1. **Configuration & Bound Ops (`<output_dir>/run_manifest.json`)**:
   - Check `model.ops_bound`: confirm attention, RMSNorm, RoPE, SwiGLU, MoE, and cross-entropy bound to fused backends rather than silent `eager` or `sdpa` fallbacks.
   - Check `hardware.flops_known` and `hardware.peak_tflops_per_gpu` before trusting `mfu_pct`, and verify `parallel` (`fsdp_mode`, `ulysses_size`, `ep_size`) plus `memory_saving` flags (`gradient_checkpointing`, `activation_offload`, `torch_compile`).

2. **Steady-State Step & Memory Telemetry (`<output_dir>/run_summary.json` & `<output_dir>/metrics.jsonl`)**:
   - Read `steady_state.step_time_s` (`p50`, `p90`, `cv`), `steady_state.tokens_per_s.p50`, and `steady_state.mfu_pct.p50` (`cv` sets your run-to-run noise floor).
   - Check host/rank stalls in `<output_dir>/metrics.jsonl`:
     - High `timing.data_wait_s` or `timing.max_rank_data_wait_s` -> dataloader starvation (`num_workers`, prefetch, CPU tokenization/packing).
     - High `timing.straggler_ratio` (`max_rank_step_s / min_rank_step_s > 1.08`) -> sequence length imbalance across DP ranks or MoE expert load skew.
   - Check memory pressure: `memory_headroom_min_gb`, `lifetime_max_reserved_gb`, `steady_alloc_retries_total` (`> 0` means PyTorch caching allocator thrashing!), and `steady_recompiles_total` (`> 0` means dynamic-shape `torch.compile` guard churn).

3. **Stream-Overlap Trace Breakdown (`<trace_dir>/profile_summary_latest.json`)**:
   Generated automatically when `train.profile.enable=true`, or run standalone on any `.json` / `.pt.trace.json.gz` / Ascend directory:
   ```bash
   python3 -m veomni.utils.profile_summary <trace_path> --out <summary.json>
   ```
   Route your intervention from the interval-union partition (`compute_union_ms + comm_exposed_ms + memcpy_exposed_ms + gpu_idle_exposed_ms == trace_span_ms`):

   | Dominant Signal | Root Cause | Action Route |
   |---|---|---|
   | `host_sync_total_ms` high or `gpu_idle_exposed_pct > 5%` | Implicit `.item()` / `.cpu()` host syncs, Python dispatch overhead, or dynamic shape stalls | Eliminate per-micro-step syncs; verify with `tests/models/transformers/test_model_forward_no_implicit_sync.py`; apply selective `torch.compile` |
   | `comm_exposed_pct > 10%` (`comm_overlap_ratio` low) | Unhidden FSDP AllGather / ReduceScatter (`top_comm_kernels`) or SP/EP AllToAll | Tune FSDP2 prefetch/reshard, async Ulysses SP, gradient accumulation (`micro_batch_size` / dynamic batch token budget) |
   | `memcpy_exposed_ms` high | Synchronous H2D/D2H copies or unoverlapped activation/optimizer offload | Use pinned memory + `non_blocking=True` or async activation offload |
   | `compute_pct > 85%` with high `elementwise_other` or unfused ops in `top_kernels` | Memory-bandwidth-bound elementwise chains, norm/RoPE/loss, or MoE permute/GEMM | Delegate fused Triton/QuACK/NPU kernel implementation to `/veomni-new-op` |
   | Low VRAM utilization (`memory_headroom_min_gb` large) | Excess activation checkpointing or undersized micro-batch | Reduce recompute granularity or raise `micro_batch_size` / `dyn_bsz` token window |

---

## Step 3: Enforce the 3 Hard Acceptance Gates

Re-run the candidate against the exact baseline command (`--train.checkpoint.output_dir=<candidate_dir>`). A candidate MUST pass all three gates to be kept:

### 1. Correctness Gate
- Run unit tests for touched modules (`pytest tests/...`), `make quality`, `make check-agent-docs`, and device API checks:
  ```bash
  python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
  ```
- `nan_or_inf_steps == 0` in `<candidate_dir>/run_summary.json`.
- **Loss trajectory parity** (`loss_first_5`, `loss_last_5`, and step-by-step `loss` in `<candidate_dir>/metrics.jsonl` vs `<baseline_dir>/metrics.jsonl`):
  - Pure systems/overlap/sync/dataloader changes: bitwise identical or `max |delta_loss| <= 1e-4`.
  - Fused math kernels / BF16 reduction-order changes: bounded statistical parity with zero divergence trend, backed by forward + backward numerical parity tests against eager via `/veomni-new-op`.

### 2. Stability Gate
- `steady_alloc_retries_total == 0` (no caching-allocator OOM thrashing in steady state).
- `steady_recompiles_total == 0` (no steady-state `torch._dynamo` recompilation).
- Safe `memory_headroom_min_gb` (do not push reserved memory onto the allocator cliff unless explicitly trading headroom with verified zero retries on max-length batches).
- If a candidate crashes or OOMs, inspect `<candidate_dir>/crash_rank_<r>.json` (`phase`, `is_oom`, offending micro-batch shapes / `cu_seq_lens_q`, `inactive_split_bytes`, `traceback`) before formulating the next fix.

### 3. Performance Gate
- Measurable improvement in `steady_state.step_time_s.p50` (and `steady_state.tokens_per_s.p50`): require `>= 2%` speedup **and** delta exceeding `2 * baseline.steady_state.step_time_s.cv`, **or** a meaningful reduction in `lifetime_max_allocated_gb` / `lifetime_max_reserved_gb` with zero throughput regression (`<= 0.5%` step-time delta).
- Verify in `<candidate_dir>/traces/profile_summary_latest.json` that the targeted metric (`host_sync_total_ms`, `comm_exposed_ms`, `gpu_idle_exposed_ms`, or target kernel `total_ms`) actually moved as predicted by your hypothesis.
- **Keep or Revert**: commit verified wins cleanly (`git commit`, English message, no `Co-Authored-By`) so each commit is a new validated baseline; revert failed or neutral experiments immediately so dead code never accumulates.
