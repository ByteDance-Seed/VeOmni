# VeOmni Performance Metrics & Tuning Knobs

## Step Metrics (`EnvironMeter`)

`EnvironMeterCallback` computes step efficiency metrics via `EnvironMeter`, and `TqdmCallback` surfaces live efficiency stats in the terminal progress bar:

| Metric | Meaning |
|---|---|
| `mfu` / `mfu(%)` | Model FLOPs Utilization (fraction / percentage of theoretical peak hardware FLOPs) |
| `tokens_per_second(M)` | Effective throughput in millions of tokens/sec across the job |
| `step_time(s)` | Wall-clock duration of one optimizer step |

## Bottleneck-to-Knob Mapping

| Symptom | First Checks | Tuning Knobs |
|---|---|---|
| Dataloader starvation | Gaps before forward kernels in trace | Increase `data.dataloader.num_workers`, enable prefetch, verify offline encoding / local cache |
| Low `mfu(%)` with large GPU idle gaps | Host-device syncs (`.item()`, dynamic shapes) | Run `pytest tests/models/transformers/test_model_forward_no_implicit_sync.py`; verify collator precomputes `cu_seq_lens` and `multimodal_metadata` |
| Attention dominates compute | Eager/SDPA active instead of Flash/Flex | Set `model.ops_implementation.attn_implementation` (`flash_attention_2` / `flash_attention_3` / `flex_attention`) |
| Unoverlapped NCCL comm > 30% | FSDP all-gather / SP all-to-all exposed | Tune FSDP2 reshard policy, enable async Ulysses SP, increase `micro_batch_size` / dynamic token budget |
| High peak memory / OOM | Activation or optimizer pressure | Enable `model.accelerator.gradient_checkpointing.enable=true`, `offload_config`, `SwapAdamW`, or tune `micro_batch_size` |
| MoE straggler ranks | Skewed expert routing or slow dispatch | Check `moe_implementation` (`fused_triton`, `fused_quack`, `deepgemm`, `fused_npu`) and `expert_fsdp_shard_dim` |

## Ascend NPU Profiling

On Ascend NPU, `create_profiler()` uses `torch_npu.profiler` (emitting AiC counters and NPU memory traces viewable in Ascend Insight). Guard any NPU-specific post-processing with `is_torch_npu_available()`.
