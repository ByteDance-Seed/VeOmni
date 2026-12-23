# Ops Contract (`veomni/ops/`)

Hard invariants for `OP_REGISTRY`, `OpEntry`, `VeomniOp`, quantization-aware training (QAT), FlexAttention, RoPE, and hardware guards.

## Registry Identity & `OpEntry` Metadata (`veomni/ops/registry.py`)

- Every row is uniquely keyed by `(op, variant, implementation, device)`. A **variant** changes the tensor contract or model geometry (`standard`, `offset`, `deepseek_v4`); an **implementation** keeps the contract and changes execution (`eager`, `liger_kernel`, `triton`, `torch_npu`, `qat`, `deepgemm`). Never make `eager` a variant.
- Each row provides **either** a raw `(forward, backward)` pair (`forward` returns `(output, SavedState)`; positional tensor inputs + keyword non-tensor attributes) **or** an opaque `wrapper` — never both. Compound raw kernels call nested raw `forward`/`backward` via `veomni/ops/compound.py`, not the autograd wrapper.
- `OpEntry` carries hardware `requirement`, `requires`, `default`, `description`, and optional `all_gather` (returning an `AllGatherSpec` or `None` based on the handle's resolved `dtype`/kwargs) metadata populated via `register_op`.
- Import every new family under `veomni/ops/kernels/__init__.py` so registration occurs on `import veomni.ops`.

## Hardware Guards & Availability

- Guard vendor imports lazily inside entry points and declare explicit `KernelRequirement` (`veomni/ops/platform/`) + `requires=(...)` for optional packages (`torchao`, `magi-attention`, etc.).
- Selecting an unavailable implementation must fail explicitly; never silently fall back to `eager`.
- Optional packages stay out of the default `gpu` extra so wheel churn does not impact every job (state lack of default CI coverage in docs).
- Device-agnostic code uses `veomni/utils/device.py` helpers (`get_device_type()`, `get_torch_device()`, `synchronize()`, `empty_cache()`), never raw `torch.cuda.*` or `.cuda()`. Dispatch on device-type sets (e.g. `MOE_TRITON_DEVICE_TYPES`), not `== "cuda"`.

## Quantization-Aware Training (QAT) & Low-Precision Rows

- QAT is configured per op family (`linear`, `gated_mlp`, `moe_experts`, `kv_round`), never as a global recipe (`qat` uses TileLang on NVIDIA SM90+ and Triton on AMD ROCm `gfx942`/`gfx950` for `dtype="fp8"`; `dtype="fp4"` is NVIDIA SM90+ only). On Ascend 950, Triton-Ascend supports FP8 `qat` for `linear` (standard and grouped) and `gated_mlp` (standard). Geometry parameters (`block_size`, `quant_features`, `rope_features`, `expert_dtype`) travel as call arguments, not implementation names.
- `linear` and `gated_mlp` rows take the projection/MLP **module** (not raw weights) so LoRA-wrapped modules are handled inside the family: reference/bf16 rows fall back to module `forward`; **quantizing rows must refuse** wrapped projections, sharded 2D DTensor weights (activation DTensors may shard only non-quantized dims; stacked 3D expert weights allow `Replicate` or `Shard(0)`), and unsupported activations rather than silently training unquantized.
- `gated_mlp` passes `activation=config.hidden_act` at call time (`veomni/ops/activation.py`); optional `swiglu_limit` is likewise a call argument (DSV4-shaped gate/up clamp) and `clamp_dtype="fp32"|"input"` selects its compute width — DeepSeek-V4 keeps the default `fp32`, GLM-5 text/shared/vision/merger pass `input` so bf16 matches Hugging Face. Quantizing rows (`qat`, `torchao`) default to `clamp_dtype="input"` (model dtype) when omitted while honoring explicit `clamp_dtype="fp32"`; `deepgemm` always clamps in the model dtype and refuses `clamp_dtype!="input"` when `swiglu_limit` is set. `moe_experts` rows also take `activation=`, with `apply_activation_backward` using exact ATen backward ops (`aten.silu_backward`, `aten.gelu_backward`) for `torch.compile` and activation-offload compatibility.
- **DeepGEMM** (`moe_implementation: deepgemm`, CUDA SM90/SM100 only) requires one CUDA device per process (`GroupedLayout.from_counts()` enforces device context) and SiLU activation only.

## EP Alias Combine

- `moe_unpermute/alias` consumes two dispatcher-owned permutations mapping logical rows to routing occurrences and physical rows. Kernels preserve logical accumulation order and the standard backend's gradient reduction. Keep hardware and layout selection inside the op.

## MoE Weighted Gather (non-EP)

- `moe_weighted_gather` and `moe_weighted_gather_backward` (`veomni/ops/kernels/moe_experts/shared/dispatch.py`) fuse post-FC2 routing-weight scaling with top-k gather/scatter for non-EP `moe_experts` (`standard`/`fused_triton`, `swiglu_oai`/`fused_triton` and `qat` via delegation, `gpt_oss`/`fused_quack`) and `moe_experts_lora` (`shared`/`fused_triton`, `independent`/`fused_triton`). `standard`/`fused_quack` scales pre-FC2 and calls unweighted `moe_gather`; shared EP dispatch/combine routes through `VeomniOp("moe_token_permute", "standard", token_permute_impl)` and `VeomniOp("moe_token_unpermute", "standard", token_permute_impl)` (defaulting to `"eager"`, which delegates to `veomni/distributed/moe/moe_utils.py` and `VeomniOp("moe_unpermute", "standard", ...)` using `triton` on NVIDIA CUDA and pure PyTorch elsewhere, while Ascend `fused_npu` callers pass `token_permute_impl="torch_npu"` with `bincount` preprocessing so `eager` rows stay pure PyTorch even on NPU hosts).
- **Precision contract**: forward output and `grad_fc2_output` match unfused `x * scattered_weights` + `moe_gather`/`moe_scatter` bit-for-bit (`enable_fp_fusion=False`, staged product rounding). `grad_gate_weights` preserves per-element `prod_w_dtype` rounding but reduces in FP32 across `BLOCK_N` chunks (so reduction order differs from a single `torch.sum`, with no fixed ULP bound under cancellation).
- **Backend scope**: fused Triton weighted-gather kernels run on NVIDIA CUDA; ROCm and MLU retain the unfused `moe_gather`/`moe_scatter` fallback (not covered by GPU CI). `group_gemm_fused_moe_forward` enforces 2-D `[B*S, topk]` `routing_weights` matching `selected_experts` for both EP and non-EP.

## FlexAttention & RoPE Stability

- **FlexAttention** (`veomni/ops/kernels/attention/standard/flex/`): reject `output_attentions=True` at entry; normalize 3D `[T,H,D]` / 4D `[B,H,S,D]` explicitly; compile with `dynamic=True, fullgraph=True` deriving bounds from post-Ulysses Q/K shapes; use device buffers indexed by token positions (never constant `buffer[0]` or symbolic row-width arithmetic); keep FA4 partial-tile bounds protection and separate JIT-cache namespaces intact.
- **RoPE under gradient checkpointing**: FSDP2 may cast fixed cos/sin tables to BF16 on the first pass while non-reentrant recomputation sees FP32. Normalize saved fixed tables to `q.dtype` (or keep fixed FP32 constants outside FSDP input casting when required, e.g. HunyuanVideo 1.5).

## Documentation & Testing

- All public modules, classes, and functions under `veomni/ops/` (including `forward`/`backward`/`wrapper`/`__call__`) require English docstrings (`tests/ops/base/test_op_documentation.py`).
- Single-tensor rows (e.g. `kv_round`) must remain callable under `torch.compile` in inference mode (`tests/ops/base/test_op_entry.py`).
- `tests/ops/` runs wholesale in GPU and NPU unit CI; test forward/backward parity, dtype/shape contracts, `OpEntry` metadata, and explicit failure when requirements are unmet.
