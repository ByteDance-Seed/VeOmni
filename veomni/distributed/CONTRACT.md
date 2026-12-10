# Distributed & Checkpoint Contract (`veomni/distributed/`, `veomni/checkpoint/`)

Hard invariants for FSDP2, `ParallelState` scoping, Ulysses SP, DDP+SP, Expert/ExtraParallel, activation offload, and DCP.

## FSDP2 & Device Mesh (`veomni/distributed/parallel_state.py`, `veomni/distributed/torch_parallelize.py`)

- VeOmni uses **FSDP2 (`fully_shard()`)** exclusively (FSDP1 is removed). `parallelize_model_fsdp2()` wraps each transformer block, then the root model on `ParallelState.fsdp_mesh` (which fuses with SP as `dp_shard_sp` when SP is enabled).
- `init_parallel_state_from_config()` builds a global `DeviceMesh` with dims `pp, dp_replicate, dp_shard, cp, ulysses, tp` and flattened subviews `dp`, `sp`, `dp_shard_sp`, `dp_sp`, plus `[<para> x <para>_fsdp]` submeshes for each ExtraParallel dimension (e.g. `ep`).
- **Local `ParallelState` scoping**: model, op, and collective helpers never store `ParallelState` objects; `VeOmniModelRuntime.parallel_state` does a by-name registry lookup on every access. `BaseTrainer._setup()` registers `"base"`; `VeOmniModelRuntime.__init__` scopes build/wrap/load/optimizer under `use_parallel_state(self.model_name)`; runtime ops scope per-op (`forward`, `postforward`, `backward`) rather than whole `train_step`. As an explicit exception, `Callback.__init__` snapshots `self.parallel_state = get_parallel_state()` at construction by design (used by `ChannelLossComputer` so callback collectives stay independent of ambient state). Call `clear_parallel_state()` after `destroy_process_group()`.

## Ulysses Sequence Parallel (`veomni/distributed/sequence_parallel/`)

- SP exchanges sequence/head dims via `_SeqAllToAll` (`gather_seq_scatter_heads` / `gather_heads_scatter_seq`), not all-gather. `comm.py` has no global groups — all getters read the active `ParallelState`.
- **Gradient scaling**: DP grad reduction averages over SP ranks too (`dp_shard_sp` / `dp_sp`), so each SP rank's backward must produce `sp_size x` its share (`ReduceLoss.backward` multiplies by `sp_world_size`; gathered-output losses must use `_Gather(..., sum_grad=True)` or `grad_scale=True, sum_grad=False`). Always compare SP gradients against single-rank references, not only losses.
- **Backward collectives**: never reduce an incoming `grad_output` in place without cloning (`_Gather.backward` uses out-of-place `reduce_scatter*` or clones before `all_reduce`). Keep every differentiable SP collective in every rank's autograd graph (attach zero-valued dependencies if rank-local packed boundaries leave a halo unused) to avoid mismatched collective counts.

## DDP Rules (`parallelize_model_ddp`)

- Pass `broadcast_buffers=False` unconditionally (matching FSDP2 semantics).
- Under `ddp` + `sp_size > 1`, `veomni_clip_grad_norm()` all-reduces `p.grad` over `fsdp_group` (`dp_sp`) using `SUM` then divide (never `ReduceOp.AVG`, unsupported on NPU), iterating over `requires_grad` parameters and zero-filling missing grads to prevent hangs.
- `parallelize_model_ddp()` materializes/loads meta weights via `_materialize_and_load_weights()` gated on `param.is_meta` (refusing `init_device == "cpu"` at config parse time and refusing models with an ExtraParallel `ParallelPlan`). Note: dataclass `Literal` annotations are not enforced on YAML inputs — enforce rejections explicitly in `__post_init__`.

## Expert Parallel & ExtraParallel (`veomni/distributed/parallel_plan.py`, `veomni/distributed/moe/`)

- `ParallelPlan` defines ExtraParallel weight sharding (`Shard(0)` on EP mesh). In FSDP2, EP modules shard on `ep_fsdp` (`Shard(1)` default, or `expert_fsdp_shard_dim=0` for whole-expert shards recorded in `SpecInfo`; same-dim EP+FSDP requires `_StridedShard(dim, split_factor=ep_size)` in DCP so global expert IDs are not permuted).
- `fsdp_config.extra_parallel_only` applies `ParallelPlan` without FSDP2 wrapping: requires `fsdp_mode == "fsdp2"` (and `fsdp_scope: module` on Omni jobs), `mixed_precision.enable=False`, `<para>_fsdp_size == 1`, and no CPU offload or `torch.compile`.
- **Low-precision FSDP2 parameter all-gather** (`veomni/distributed/fsdp2/low_precision_all_gather.py`, configured via `fsdp_config.low_precision_all_gather: list[str]` with modes `fp8`, `mxfp8`, `auto`, or empty/`none` for native `mixed_precision.param_dtype`): dispatches per-module via the `_TRANSPORTS` registry based on bound ops, requires sharded native FSDP2, BF16 mixed precision, no CPU offload, and no `torch.compile`, and is disabled during inference and on frozen DPO reference models. `fp8` targets DeepGEMM `veomni_moe` handles, keeps `FP8ExpertWeight` opaque outside DeepGEMM, transports FP8 payloads as `uint8` views with separate scale all-gather, and skips synchronous activation offload for `FP8ExpertWeight`. `mxfp8` targets projections bound to a `torchao`/`mxfp8` row, registers hooks on materialized local shards, and serves `MXFP8GatheredWeight` views (`low_precision_weight.py`) in both GEMM orientations while optimizers, DCP and HF export keep operating on ordinary master shards (requires dim-0 sharding with both local dims divisible by 32 and no TP).
- **Async activation offload** (`veomni/distributed/async_offload.py`): selected modules must own gradient checkpointing inside `__call__` (like `GradientCheckpointingLayer`) so offload hooks wrap the checkpoint boundary; never select both parent and checkpointed children. Since `transformers==5.23.0`, `GradientCheckpointingLayer` wraps `forward` via `__init_subclass__` rather than overriding `__call__`, so `_patch_instance_call` stays outside the boundary, while hooks registered on the checkpointed block itself no longer fire on backward replay (assert recomputation via child-module hooks instead).

## Distributed Checkpoint (`veomni/checkpoint/`)

- DCP save/load is collective across all ranks. `CheckpointCallback` owns cadence; `ModelCheckpointManager` owns DCP/HF/LoRA I/O (`model/ckpt/`, `model/optimizer/`, per-rank `model/<module>/extra_state/extra_state_rank_{R}.pt`); `GlobalStateCallback` owns per-rank job cursors (`loader/rank_{N}.pt`, `extra_state/rank_{N}.pt`) and `checkpoint_manifest.json`.
- Keep `veomni/checkpoint/dcp_consolidation.py::apply_dcp_consolidation_patch` for non-floating (int/bool) tensor byte sizes until upstream PyTorch DCP consolidation handles them natively. Offline DCP-to-HF conversion casts `save_dtype` onto floating tensors only.
- LoRA adapter export must forward both `SpecInfo.placement.dim` and `SpecInfo.fsdp_shard_dim` to `restore_extra_parallel_dim`.
- **`DistributedAdafactor` (`model.optimizer.type: adafactor`, `veomni/optim/adafactor.py`)**: preserves FSDP2 DTensor placements on factored row/column statistics (incompatible with `fsdp_mode: hyper_fsdp2`, `fsdp_config.offload: true`, and `state_offload: cpu`; falls back to unfactored `exp_avg_sq` on 2D non-persistent ExtraParallel weights sharded along the last two dims).
- **Optimizer `state_offload: cpu` (`veomni/optim/host_state.py`)**: `SwapAdamW` and `DistributedMuon` share `HostStateMixin` to stream host-buffered optimizer states onto the device in batches sized from `state_offload_device_memory_fraction` (mutually exclusive with `fsdp_config.offload: true`).
