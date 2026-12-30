# RL Trainer

`VeOmniRLTrainer` is a passive, step-driven reinforcement learning (RL) training engine that reuses VeOmni's Pretrain modeling, FSDP2/EP/SP parallelization, optimizers, and offloading without owning the rollout engine, reward verifier, or dataloader.

External RL orchestrators (such as `veRL`, `AlphaSeed`, or `MonoRL`) drive rollout generation and advantage computation, then delegate forward/backward passes, optimizer updates, memory offloading, checkpointing, and inference weight export to `VeOmniRLTrainer`.

## Design Principles

- **Passive execution**: The caller controls the outer RL step loop, micro-batch scheduling, and PPO/GRPO loss function.
- **Role-based lifecycle**: Supports `actor`, `ref` (forward-only, no optimizer), and `critic` (optional value head) roles via `RLRuntimeConfig.role`.
- **Pretrain parity**: Reuses `VeOmniArguments`, `build_foundation_model`, `build_parallelize_model`, and `build_optimizer` directly so RL inherits all Pretrain model families and kernels.
- **RL-specific primitives (`veomni.rl`)**:
  - Fused policy head (`chunk_logprobs`) avoiding `[T, V]` full-logits materialization.
  - Built-in MoE Router Replay (`MoERouterReplay`, R2/R3 modes) and automatic MoE RL invariants (disabling dropout, router jitter, gate EMA updates, aux loss).
  - Skip-MTP isolation (`isolate_mtp_modules`) to exclude auxiliary MTP heads from RL training while preserving their weights during HF export.
  - Streaming EP/FSDP2 HF weight export (`export_hf_weights`, `save_hf_weights_safetensors`) with decoupled parallel safetensors writes.

## Quick Start

### 1. Construction

Build `VeOmniRLTrainer` directly from `VeOmniArguments` + `RLRuntimeConfig`, or from YAML files via `VeOmniRLTrainer.from_yaml`:

```python
from veomni.rl import RLRuntimeConfig
from veomni.trainer.rl_trainer import VeOmniRLTrainer

actor = VeOmniRLTrainer.from_yaml(
    pretrain_yaml="configs/text/qwen3_5_sft.yaml",
    role="actor",
    overrides={"model.model_path": "/path/to/Qwen3.5-27B"},
)

ref = VeOmniRLTrainer.from_yaml(
    pretrain_yaml="configs/text/qwen3_5_sft.yaml",
    role="ref",
    build_optimizer=False,
)
```

For unit tests or custom callers that already have an instantiated `nn.Module`, pass `model=...` and `parallelize=False`:

```python
trainer = VeOmniRLTrainer(
    rl_config=RLRuntimeConfig(
        role="actor",
        use_fused_policy_head=True,
        chunk_logprobs_size=1024,
        router_replay_mode="R2",
        skip_mtp=True,
    ),
    model=my_model,
    device="cuda:0",
    parallelize=False,
)
```

### 2. Reference Log-Prob Pass & Actor Update Step

```python
def grpo_loss_fn(outputs, ctx):
    log_probs = outputs["log_probs"]
    old_log_probs = ctx["old_log_probs"].to(log_probs.device, dtype=log_probs.dtype)
    advantages = ctx["advantages"].to(log_probs.device, dtype=log_probs.dtype)
    mask = ctx["response_mask"].to(log_probs.device, dtype=log_probs.dtype)

    ratio = (log_probs - old_log_probs).exp()
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * ratio.clamp(0.8, 1.2)
    return (pg_loss1.maximum(pg_loss2) * mask).sum() / mask.sum().clamp_min(1.0)

# Without built-in prefetch, pass (batch, options, context) triples:
micro_batches = [(batch, {}, batch) for batch in raw_batches]

# 1. Forward-only log-probs (e.g. ref or actor old_log_probs)
with ref.eval_mode():
    ref_log_probs = ref.forward_minibatch(
        micro_batches,
        lambda out, _ctx: out["log_probs"].detach(),
    )

# 2. Actor forward + backward + grad clip + optimizer step + zero_grad
with actor.train_mode():
    step_result = actor.train_minibatch(
        micro_batches,
        loss_fn=grpo_loss_fn,
        max_grad_norm=1.0,
    )
    lr = actor.lr_scheduler_step()

print(step_result.grad_norm, step_result.metrics)
```

### 3. Memory Offloading & Weight Sync to Rollout Engine

```python
# Export updated HF weights for rollout reload (in-memory stream or safetensors dir)
for name, tensor in actor.get_per_tensor_param(dtype=torch.bfloat16):
    rollout_engine.load_weight(name, tensor)

# Or write sharded safetensors in parallel (for filesystem weight sync)
index_path = actor.save_hf_weights("/path/to/sync_dir", dtype=torch.bfloat16, rank0_only=False)

# Offload actor params/grads/optimizer to CPU before rollout
actor.to("cpu", model=True, optimizer=True, grad=True)
# ... run vLLM / SGLang rollout ...
actor.to("cuda", model=True, optimizer=True, grad=True)
```

## Public API Reference

### Initialization & Configuration

| API | Description |
| --- | --- |
| `VeOmniRLTrainer(args, rl_config, ...)` | Constructs and (by default) initializes the RL engine for `actor`, `ref`, or `critic`. |
| `VeOmniRLTrainer.from_yaml(pretrain_yaml, rl_runtime_yaml=None, role=None, overrides=None)` | Dual-YAML constructor combining Pretrain `VeOmniArguments` with `RLRuntimeConfig`. |
| `RLRuntimeConfig` (`veomni.rl.config`) | Dataclass for RL runtime options: `role`, `use_fused_policy_head`, `chunk_logprobs_size`, `router_replay_mode` (`disabled`/`R2`/`R3`), `monitor_expert_mismatch`, `skip_mtp`, `enforce_moe_rl_invariants`, `enable_fp8_padding`, `enable_microbatch_prefetch`. |
| `initialize()` / `prepare_rl_role(...)` | Materializes model, applies FSDP2/EP/SP, isolates MTP, enforces MoE RL invariants, and builds optimizer/scheduler. |

### Execution & Optimization

| API | Description |
| --- | --- |
| `train_mode()` / `eval_mode()` | Context managers toggling model train/eval state and MoE Router Replay recording/replaying hooks. |
| `forward_micro_batch(batch, ...)` | Runs a single packed or padded micro-batch forward, returning `log_probs`, optional `entropy`, and `values` (critic). |
| `forward_minibatch(micro_batches, ...)` | Forward-only loop over micro-batches under `torch.no_grad()` (for `old_log_probs` / `ref_log_probs`). |
| `forward_backward_batch(micro_batches, loss_fn, ...)` | Runs gradient accumulation across micro-batches without stepping the optimizer. |
| `train_minibatch(micro_batches, loss_fn, max_grad_norm=None)` | Full RL mini-batch step: `forward_backward_batch` + gradient clipping + `optimizer_step_and_zero_grad()`, returning `RLStepResult(outputs, grad_norm, metrics)`. |
| `optimizer_step(max_grad_norm=None)` / `optimizer_step_and_zero_grad(...)` / `optimizer_zero_grad()` | Fine-grained optimizer control when the caller drives accumulation manually. |
| `lr_scheduler_step()` / `get_learning_rates()` | Advances the learning-rate scheduler and inspects current LRs. |

### Data Packing & Prefetching (`veomni.rl`)

| API | Description |
| --- | --- |
| `build_preprocessor()` / `RLMicroBatchPreprocessor` | Packs variable-length RL sequences (`pack_and_pad_rl_inputs`), computes FlashAttention varlen `cu_seq_lens_q`, and applies SP/FP8 padding. |
| `build_prefetcher()` / `prefetch_microbatches(...)` | Asynchronous background CPU-to-GPU micro-batch prefetcher (`RLMicroBatchPrefetcher`). |

### Offloading, Weight Export & Checkpointing

| API | Description |
| --- | --- |
| `to(device, model=True, optimizer=True, grad=False)` / `move_role_memory(...)` | Moves model, optimizer states, and gradients between GPU and CPU (FSDP2 `CPUOffloadPolicy`-safe). |
| `get_per_tensor_param(dtype=...)` / `get_per_tensor_param_shard(...)` | Streams full HF-named `(name, tensor)` pairs parameter-by-parameter across FSDP2/EP without full `state_dict()` copies. |
| `save_hf_weights(output_dir, dtype=..., rank0_only=False, skip_predicate=None)` | Exports sharded HF safetensors with decoupled collective gathers and parallel `ThreadPoolExecutor` disk writes. |
| `save_checkpoint(path, extra_state=None)` / `load_checkpoint(path)` | Saves and restores distributed model, optimizer, scheduler, and RL step state. |
| `save_role_checkpoint(...)` / `load_role_checkpoint(...)` | Role-scoped checkpoint helpers for multi-role RL orchestrators. |
