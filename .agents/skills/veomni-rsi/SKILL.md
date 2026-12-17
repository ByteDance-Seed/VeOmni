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
4. **Verify 3 Hard Gates** -> Correctness, Stability, and Performance. Run each experiment in a dedicated git worktree (or record the pre-experiment diff before editing) so reverting a `REVERT` candidate only undoes the experiment's own changes and never discards pre-existing user edits. Commit winners cleanly.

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
   - Check dirty workspace provenance (`git_commit`, `git_dirty`, `git_dirty_files`, `git_diff_sha1`), `allocator` (`expandable_segments`, `env_var`), allowlisted `env`, and `startup_timing` (`dist_setup_s`, `model_build_s`, `dataloader_init_s`, `ckpt_load_s`).

2. **Steady-State Step, Memory & Stability Telemetry (`<output_dir>/run_summary.json` & `<output_dir>/metrics.jsonl`)**:
   - Read `steady_state.step_time_s` (`p50`, `p90`, `p95`, `cv`), `steady_state.tokens_per_s.p50`, `steady_state.mfu_pct.p50`, and `steady_state.grad_norm` (`cv` sets your run-to-run noise floor; `p95` exposes periodic tail stalls).
   - Check host/rank stalls in `<output_dir>/metrics.jsonl`:
     - High `timing.data_wait_s` or `timing.max_rank_data_wait_s` -> dataloader starvation (`num_workers`, prefetch, CPU tokenization/packing).
     - High `timing.straggler_ratio` (`max/min`) AND high `timing.straggler_imbalance_ratio` (`max/mean > 1.08`) -> genuine rank bottleneck (inspect `multimodal.*_max_over_mean`, `tokens_max_over_mean`, `seqlen_sq_max_over_mean`, or `router.*` MoE skew).
   - Check `vram` and `host_memory` blocks in `<output_dir>/run_summary.json`:
     - `vram.device_used_max_gb`, `vram.outside_allocator_max_gb`, `vram.outside_allocator_leak_mb_per_step` (computed over clean consecutive steady steps excluding `profiler_active` transitions), `vram.true_headroom_min_gb`, `max_frag_ratio`, `steady_device_allocs_total`, and `steady_alloc_retries_total` (`> 0` means caching-allocator thrashing).
     - `host_memory.proc_rss_max_gb`, `host_memory.proc_rss_growth_gb`, `host_memory.proc_rss_steady_leak_mb_per_step`, and `host_memory.system_used_max_pct`.
   - Check `stability` block & compilation churn: `nan_or_inf_steps`, `grad_clip_rate`, `grad_norm_spike_count`, `loss_spike_count`, `steady_recompiles_total`, `steady_triton_compiles_total`, and (when `--train.metrics.diagnostic_interval=N` is enabled) `adam_underflow_ratio_last` and `adam_extreme_ratio_count_max`.
   - Optional opt-in deep diagnostics: enable `--train.metrics.diagnostic_interval=10` for low-frequency FSDP2 Adam moment underflow and per-modality weight/grad RMS checks, or `--train.comm_audit.enable=true --train.comm_audit.start_step=2 --train.comm_audit.end_step=5` for bounded-window collective route auditing.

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

## Step 3: Enforce the Quantitative Acceptance Gate (`veomni/utils/rsi_gate.py`)

Re-run the candidate against the exact baseline command with both `--train.checkpoint.output_dir=<candidate_dir>` and `--train.profile.trace_dir=<candidate_dir>/traces` (so candidate traces do not overwrite `<baseline_dir>/traces/profile_summary_latest.json`), then evaluate all 4 guardrail pillars and win criteria mechanically with `veomni/utils/rsi_gate.py`:

```bash
python3 -m veomni.utils.rsi_gate <baseline_dir> <candidate_dir> \
  --mode rsi \
  --output <candidate_dir>/gate_verdict.json
```

Pass `--strict-math` for pure systems/overlap/dataloader/communication edits (`max |Δloss| <= 1e-4`, `max rel Δgrad_norm <= 1e-3`); omit it for fused BF16 kernel / reduction-order changes (`<= 1%` relative loss, `<= 2.5%` relative `grad_norm`). Use `--mode regression` for non-regression CI checks (`PASS`/`FAIL`). The CLI prints a Markdown comparison table, writes `gate_verdict.json`, and exits `0` (`KEEP`/`PASS`) or `1` (`REVERT`/`FAIL`).

A candidate MUST pass all checks to be kept:

### 1. Correctness & Numerical Health Gate
- Run unit tests for touched modules (`pytest tests/...`), `make quality`, `make check-agent-docs`, and device API checks:
  ```bash
  python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
  ```
- Manifest compatibility (`device_type`, `device_name`, `world_size`, `model_type`, `seed`), `status == "completed"`, and `stability.nan_or_inf_steps == 0`.
- Stepwise `loss` and `grad_norm` parity in `metrics.jsonl`, non-increasing `loss_spike_count` and `grad_norm_spike_count`, and `adam_extreme_ratio_count_max == 0` when `diagnostic_interval > 0`.

### 2. Runtime Hygiene, VRAM & Host Memory Gate
- `steady_alloc_retries_total == 0`, `steady_recompiles_total == 0`, `steady_triton_compiles_total == 0`, and `max_straggler_ratio <= max(1.08, baseline + 0.02)`.
- `vram.device_used_max_gb` (or `allocator_reserved_max_gb`) `Δ <= +1.0 GiB`, `vram.outside_allocator_max_gb` `Δ <= +0.50 GiB`, and `vram.outside_allocator_leak_mb_per_step <= 1.0 MiB/step`.
- `host_memory.proc_rss_max_gb` `Δ <= +4.0 GiB`, `system_used_max_pct <= 90%`, `proc_rss_steady_leak_mb_per_step <= 5.0 MiB/step`, and `step_time_s.p95` regression `<= +2.5%` with `p95/p50 <= max(1.10, baseline + 0.03)`.
- If a candidate crashes or OOMs, inspect `<candidate_dir>/crash_rank_<r>.json` (`phase`, `is_oom`, offending micro-batch shapes / `cu_seq_lens_q`, `device_used_gb`, `non_pytorch_gb`, `inactive_split_peak_gb`, `allocator_conf`, `traceback`) before formulating the next fix.

### 3. Performance Win Gate (`--mode rsi`)
- **Throughput win**: `steady_state.step_time_s.p50` improves by `>= max(2.0%, 2.0 * baseline.steady_state.step_time_s.cv)` (with matching `tokens_per_s.p50` gain), **or**
- **VRAM win**: `vram.device_used_max_gb` (or `allocator_reserved_max_gb`) drops by `>= max(1.0 GiB, 3.0%)` with `Δstep_time_p50 <= +0.5%` and `Δstep_time_p95 <= +1.5%`.
- Verify in `<candidate_dir>/traces/profile_summary_latest.json` that the targeted metric (`host_sync_total_ms`, `comm_exposed_ms`, `gpu_idle_exposed_ms`, or target kernel `total_ms`) actually moved as predicted by your hypothesis.
- **Keep or Revert**: commit verified wins cleanly (`git commit`, English message, no `Co-Authored-By`) so each commit is a new validated baseline; revert failed or neutral experiments immediately so dead code never accumulates.
