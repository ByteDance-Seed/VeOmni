# MoE, Expert Parallel, Muon & Router Replay Reference

## `ParallelPlan` & EP Sharding

Define `parallel_plan.py` in the model package only for ExtraParallel sharding (EP experts or sharded embeddings — FSDP2 wrapping is generic and needs no `ParallelPlan`):

- Mark 3D expert weights (`experts.gate_up_proj`, `experts.down_proj`, etc.) with `Shard(0)` on the `ep` mesh via `SpecInfo`.
- Return `get_parallel_plan()` on the model class so `build_parallelize_model()` discovers it automatically.
- Use `veomni/distributed/moe/moe_layer.py` for EP token dispatch/combine and `VeomniOp("moe_experts", ...)` for grouped expert compute (`activation=self.activation`).
- Verify router loss semantics before enabling `load_balancing_loss_func`: do not attach softmax-based Switch auxiliary loss to sigmoid+bias routers (e.g., MiniMax M3).

## Checkpoint Conversion & Streaming Load

Register conversion hooks on the model class:

- `_create_checkpoint_tensor_converter = staticmethod(create_<m>_checkpoint_tensor_converter)` — fuses per-expert `gate_proj` + `up_proj` into 3D `gate_up_proj` (and `down_proj` stack). Implement `fused_expert_target` + `for_expert_range` when supporting streaming EP loads (`extra_parallel_stream_load`).
- `_convert_fqn_to_index_mapping` — converts per-expert HF safetensors index keys into fused model FQNs (`convert_per_expert_fqn_mapping_to_fused`), which the save/export path uses to filter model weights.
- `_convert_lora_targets_to_parameters` — maps LoRA target module names onto fused 3D expert parameters.

## Muon & Router Replay

- Exclude custom 2D router gates, indexers, score heads, or non-hidden projections from `DistributedMuon` (routing them to AdamW in `veomni/optim/muon.py::split_muon_adamw_params`).
- Register custom MoE router classes in `veomni/utils/moe_router_replay.py` when supporting router replay.

## Validation

- Unit: `pytest tests/models/transformers/<family>/ tests/optim/`
- E2E: extend `tests/e2e/test_e2e_parallel.py` with `(SP1, EP1)` and `(SP2, EP2)` cases.
