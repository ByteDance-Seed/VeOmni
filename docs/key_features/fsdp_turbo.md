# FSDPTurbo

[FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo) is an optional FSDP2 prefetch and MoE
communication scheduling extension integrated through a reversible VeOmni adapter.
Currently it enables FSDPTurbo's `native` mode (keeping PyTorch's native `fully_shard`
untouched) while inheriting VeOmni's native FSDP unit partitioning (`_no_split_modules`,
`ExtraParallel`, and mixed-precision exclusions) and preserving native PyTorch
`FSDPModule` and `DTensor` semantics across weight loading, DCP checkpointing, gradient
clipping, LoRA export, and optimizers. The configuration exposes `fsdp_implementation: native | custom`,
with `native` currently enabled and `custom` reserved for a future step. This integration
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

- `fsdp_implementation` (`"native"` | `"custom"`, default `"native"`): selects the FSDPTurbo implementation strategy; currently only `"native"` (PyTorch native `fully_shard`) is supported, while `"custom"` is rejected until enabled.
- `forward_prefetch_depth` (`>= 0`): number of following blocks to prefetch during forward (`0` disables forward prefetch; overridden to `0` when `fsdp_config.forward_prefetch` is `false`).
- `backward_prefetch_depth` (`>= 0`): number of preceding blocks to prefetch during backward (`0` disables all backward prefetch, including PyTorch FSDP2's implicit 1-unit default).
- `prefetch_wait_a2a`: order forward/backward prefetch All-Gather streams behind the latest MoE expert All-to-All completion event (requires `ep_size > 1`).
- `backward_prefetch_on_moe_input`: issue MoE-layer backward parameter prefetches from the MoE input tensor gradient hook right after reverse dispatch All-to-All (requires `fsdp_implementation: native`, `ep_size > 1`, and `backward_prefetch_depth >= 1`).

`turbo_fsdp2` requires `model.accelerator.init_device: meta` and cannot be combined with
`torch_compile.enable: true`, `fsdp_config.extra_parallel_only: true`,
`fsdp_config.low_precision_reduce_scatter_comm: true`, or
`fsdp_config.expert_weight_fp8_all_gather: true`.

Normal trainer teardown drains pending DCP saves and removes the FSDPTurbo patch.

## Adapter patch targets

`fsdp_turbo.integration.veomni` leaves `veomni.distributed.torch_parallelize.fully_shard` untouched in `native` mode and rebinds at most two VeOmni attributes:

| Binding / helper | Purpose |
| --- | --- |
| `veomni.distributed.torch_parallelize.parallelize_model_fsdp2` | Configure multi-depth forward/backward prefetch, zero-depth backward override, and MoE prefetch hooks. |
| `veomni.distributed.moe.moe_layer.all_to_all` | Record expert All-to-All completion events when `prefetch_wait_a2a: true`. |
| `veomni.distributed.torch_parallelize.sort_fqn_by_submodule_first` | Order target blocks within each container prefix (called, not replaced). |
