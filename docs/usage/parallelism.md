# Parallelism & Training Features

VeOmni composes PyTorch-native parallelism strategies through `model.accelerator.*` (`veomni/distributed/`).

## FSDP2 (Default Data Parallel)

VeOmni uses PyTorch composable `fully_shard()` (`fsdp_mode: fsdp2`, FSDP1 has been removed). `init_parallel_state_from_config()` builds a global `DeviceMesh` over `(pp, dp_replicate, dp_shard, cp, ulysses, tp)` and wraps each transformer block followed by the root model. Enable HSDP by setting `dp_replicate_size > 1`, or CPU offload via `fsdp_config.offload: true`.

When CPU offload is enabled, `parallelize_model_fsdp2()` automatically records the indexed accelerator compute device on every `VeOmniPreTrainedModel` under the wrapped root so `model.device` continues to report the compute device rather than `cpu`. External wrappers that apply PyTorch `CPUOffloadPolicy` directly should call `set_fsdp_cpu_offload_device(model, compute_device)` from `veomni.models.modeling_base` after wrapping (and `set_fsdp_cpu_offload_device(model, None)` to clear it).

### Planning Qwen3 VLM pipeline stages

The experimental `plan_qwen3_pipeline` helper computes parameter ownership before FSDP2 wrapping for the conditional generation wrappers of Qwen3-VL, Qwen3-VL-MoE and Qwen3-Omni. For Omni, pass the outer model config to plan its Thinker. The helper leaves the model unchanged. The trainer still requires `model.accelerator.pp_size=1`.

```python
from veomni.models.transformers.qwen3_pipeline import plan_qwen3_pipeline

# For an untied 32-layer Qwen3-VL decoder, put blocks 0–11 on the first stage.
first, last = plan_qwen3_pipeline(config, pp_size=2, split_points=(12,))
```

Each stage lists module paths relative to the original model, preserving global layer indices. The first stage owns the encoders, input embeddings and every block that receives DeepStack features. The last owns the final norm and output projection. Omit `split_points` to balance the decoder blocks subject to the DeepStack constraint.

## Ulysses Sequence Parallelism (`ulysses_size`)

Ulysses SP splits sequence length across `ulysses_size` ranks and exchanges sequence/head dimensions around attention via autograd-aware all-to-all (`veomni/distributed/sequence_parallel/ulysses.py`). Enable async overlap with `model.accelerator.enable_async: true` where supported. When SP is active, FSDP2 co-shards across `dp_shard_sp` (`dp_shard x ulysses x cp`).

## Expert Parallelism & ExtraParallel (`ep_size`, `extra_parallel_names`)

- **MoE Expert Parallel (`ep_size > 1`)**: shards 3D expert weights along `Shard(0)` using the model's `ParallelPlan`, exchanges routed tokens via all-to-all (`veomni/distributed/moe/moe_layer.py`), and shards local experts over `ep_fsdp` (`Shard(1)` default, or `fsdp_config.expert_fsdp_shard_dim: 0` for whole-expert FSDP shards).
- **Sharded Embedding (`extra_parallel_names: ["emb"]`)**: shards large vocabulary embeddings across the `emb` group with all-to-all lookup and tied projection support (`veomni/distributed/emb_parallel/`).
- **ExtraParallel-only (`fsdp_config.extra_parallel_only: true`)**: applies `ParallelPlan` without FSDP2 wrapping (requires `fsdp_mode: fsdp2`, `fsdp_scope: module` on Omni jobs, `mixed_precision.enable: false`, `<para>_fsdp_size == 1`, and no CPU offload or `torch.compile`).

### Low-Precision FSDP2 Parameter All-Gather (`low_precision_all_gather`)

By default (`fsdp_config.low_precision_all_gather: []`), FSDP2 gathers parameters in `mixed_precision.param_dtype` (for example BF16). Opt in to quantized all-gather transports with `fsdp_config.low_precision_all_gather`, which accepts one or more of `fp8`, `mxfp8`, `auto` (enable every supported transport whose ops are bound on the model), or `none`/empty to disable:

- **`fp8` (dense torchao projections)**: enables [tensorwise FP8](low_precision_training.md#tensorwise-fp8-parameter-allgather) on `linear` and `gated_mlp`. A scalar MAX reduction across shards lets forward and input gradients share a single E4M3 layout.
- **`fp8` (DeepGEMM routed experts)**: transports DeepGEMM 3D expert weights (`moe_implementation: deepgemm`) across FSDP2 all-gathers as FP8 `uint8` views with separate block scales. Requires `fsdp_mode: fsdp2`, BF16 mixed precision, and no CPU offload, and is incompatible with `torch.compile` (modules without DeepGEMM experts skip registration).
- **`mxfp8` (dense torchao projections)**: quantizes each rank's local master shard before the collective, so the same weights used by a `torchao` row with `dtype: mxfp8` arrive already in their E4M3/E8M0 block form instead of BF16. Forward and the input-gradient GEMM consume their own layout (rowwise and transposed, 2.0625 bytes per element before collective padding, against 2 for BF16), and the optimizer, DCP checkpoints and HF export keep operating on the ordinary master shards.

`low_precision_all_gather` requires eager native FSDP2 (`fsdp_size > 1`), BF16 mixed precision, accelerator-resident parameters, and no `torch.compile` or partial resharding.

Both dense torchao transports require even dim-0 sharding without tensor parallelism. For `fp8`, both **global** weight dimensions must be divisible by 16. For `mxfp8`, both **local** shard dimensions must be divisible by 32. All aliases of a shared projection weight must land in the same FSDP unit and use the same transport (tensorwise FP8 or MXFP8) and emulation setting.

Modules without matching bound ops ignore the setting. Both per-module (`fsdp_scope: module`) and composed (`fsdp_scope: model`) wraps disable `low_precision_all_gather` during inference and fall back to ordinary all-gather. See [low-precision training](low_precision_training.md#optional-fsdp2-allgather) for the op selection it pairs with.

## Memory, Compile & Adapter Features

- **Gradient Checkpointing & Async Activation Offload**: configure under `model.accelerator.gradient_checkpointing` and `model.accelerator.offload_config`. Async offload wraps checkpoint boundaries on `GradientCheckpointingLayer` blocks.
- **`torch.compile`**: enable via `model.accelerator.torch_compile.enable: true` (compiled per transformer block).
- **LoRA / PEFT (`model.lora_config`)**: supports both linear and fused 3D MoE-expert adapters (`veomni/lora/`), saving PEFT-compatible `lora_ckpt/` exports and trainable-only DCP resume checkpoints.
- **Distributed Muon (`model.optimizer.type: muon`)**: DTensor-aware Muon for 2D dense and 3D MoE expert weights (`veomni/optim/muon.py`), automatically routing excluded 2D router/gate tensors and 1D params to AdamW.
- **SwapAdamW (`model.optimizer.state_offload: cpu`)**: streams AdamW optimizer states from pinned host memory in budget-sized batches.
- **HyperParallel (Ascend SuperPoD)**: optional backend selected independently via `fsdp_config.fsdp_mode: hyper_fsdp2` and `optimizer.type: hyper_muon` (install `--extra hyper`).
- **Multi-Token Prediction (MTP), MoE Router Monitor & Channel Loss**: configured via trainer/model options in `veomni/arguments/arguments_types.py`.
