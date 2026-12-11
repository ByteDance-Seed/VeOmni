# FSDPTurbo

[FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo) is an optional FSDP2 prefetch,
communication throttling, and MoE scheduling backend integrated through a reversible
VeOmni adapter. It supports both FSDPTurbo's `native` mode (keeping PyTorch's native
`fully_shard` untouched) and `custom` mode (delegating `fully_shard` to
`fine_grained_fully_shard.fully_shard`) while inheriting VeOmni's native FSDP unit
partitioning (`_no_split_modules`, `ExtraParallel`, and mixed-precision exclusions) and
preserving native PyTorch `FSDPModule` and `DTensor` semantics across weight loading,
DCP checkpointing, gradient clipping, LoRA export, and optimizers. This integration
supports the Text and VLM trainers.

## Install dependencies

Install `fsdp-turbo` into your VeOmni environment alongside your target accelerator extra:

```bash
pip install -e /path/to/FSDPTurbo
```

Installing `fsdp-turbo` does not enable it automatically; select `fsdp_mode: turbo_fsdp2`
in your training YAML.

## Configure the backend

Add the following settings to your training YAML:

```yaml
model:
  accelerator:
    init_device: meta
    fsdp_config:
      fsdp_mode: turbo_fsdp2
      reshard_after_forward: true
      reshard_after_backward: true
      forward_prefetch: true
      fsdp_turbo:
        fsdp_implementation: native
        forward_prefetch_depth: 1
        backward_prefetch_depth: 1
        prefetch_wait_a2a: false
        backward_prefetch_on_moe_input: false
```

- `fsdp_implementation` (`"native"` | `"custom"`, default `"native"`): selects the FSDPTurbo implementation strategy; `"native"` keeps PyTorch native `fully_shard` (and supports `backward_prefetch_on_moe_input`), while `"custom"` switches to `fine_grained_fully_shard.fully_shard` (fixed `InflightQueue` cap of 2, HSDP single-slot All-Reduce buffer reuse, and single-shard buffer reuse).
- `forward_prefetch_depth` (`>= 0`): number of following blocks to prefetch during forward (`0` disables forward prefetch; overridden to `0` when `fsdp_config.forward_prefetch` is `false`).
- `backward_prefetch_depth` (`>= 0`): number of preceding blocks to prefetch during backward (`0` disables all backward prefetch, including PyTorch FSDP2's implicit 1-unit default).
- `prefetch_wait_a2a`: order forward prefetch after the most recent expert forward returns, including its combine and unpermute. With MoE input gradient prefetch, backward waits on a separate event recorded when the input gradient is ready (requires `ep_size > 1`).
- `backward_prefetch_on_moe_input`: issue MoE-layer backward parameter prefetches from the MoE input tensor gradient hook right after reverse dispatch All-to-All (requires `fsdp_implementation: native`, `ep_size > 1`, and `backward_prefetch_depth >= 1`).
- `quantization_plan` (optional mapping, default `null`): pass an FSDPTurbo `QuantizeConfig` mapping (`quant_recipe`, `quant_format`, `block_size`, `converters`, `quant_apply_modules`, `quant_ignored_modules`, `extra_args`) so FSDPTurbo applies JIT quantization / QAT to matching dense and MoE layers and reversibly replaces quantized MoE experts' `forward` with FSDPTurbo's EP/local dispatcher while preserving VeOmni's `ParallelPlan`, FSDP2 wrapping, weight loading, and DCP checkpointing. Leave VeOmni's native low-precision ops off (`linear_implementation: eager`, `gated_mlp_implementation: eager`).

`turbo_fsdp2` requires `model.accelerator.init_device: meta` and cannot be combined with
`torch_compile.enable: true`, `fsdp_config.extra_parallel_only: true`,
`fsdp_config.low_precision_reduce_scatter_comm: true`, or
`fsdp_config.expert_weight_fp8_all_gather: true`.

Normal trainer teardown drains pending DCP saves and removes the FSDPTurbo patch.

## Train dense layers and MoE experts with MXFP8

This example selects decoder layers under `model.language_model.layers` and uses four-way expert parallelism. Adjust the module patterns to match your model.

```yaml
model:
  ops_implementation:
    linear_implementation: eager
    gated_mlp_implementation: eager
    moe_implementation: fused_npu
  accelerator:
    init_device: meta
    ep_size: 4
    fsdp_config:
      fsdp_mode: turbo_fsdp2
      fsdp_turbo:
        fsdp_implementation: native
        quantization_plan:
          quant_recipe: mxfp8
          quant_format: E4M3
          block_size: 32
          converters: [quantize.linear.mx, quantize.moe.mx]
          quant_apply_modules: ["model.language_model.layers.{*}.*"]
          quant_ignored_modules: ["*lm_head*", "*visual*", "*.mlp.gate", "*.mlp.shared_expert_gate"]
```

For dense layers only, select `quantize.linear.mx`; expert parallelism is optional. For experts only, select `quantize.moe.mx`. The expert converter expects merged `gate_up_proj` and `down_proj` weights. Omit `enable_fsdp_low_precision_all_gather` from the plan because the adapter disables it internally.

For W8A16 QAT, `quantize.moe.w8a16` selects expert containers with fused 3-D weights. On DeepSeek-V4 it converts `mlp.experts` and skips the ordinary `mlp.shared_experts` MLP, even with an empty `quant_ignored_modules` list.

## Adapter patch targets

`fsdp_turbo.integration.veomni` rebinds the parallelization entry point in `native` mode and also the sharding function in `custom` mode:

| Binding / helper | Purpose |
| --- | --- |
| `veomni.distributed.torch_parallelize.fully_shard` | (`custom` mode only) Delegate FSDP wrapping to `fine_grained_fully_shard.fully_shard` while preserving root `reshard_after_forward=False`. |
| `veomni.distributed.torch_parallelize.parallelize_model_fsdp2` | Configure multi-depth forward/backward prefetch, zero-depth backward override, and MoE prefetch hooks. |

Prefetch follows module registration order within each parent container. The adapter looks up expert units only when MoE scheduling is enabled.
