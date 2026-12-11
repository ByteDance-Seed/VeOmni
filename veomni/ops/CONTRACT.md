# Ops Contract (`veomni/ops/`)

Hard invariants for `OP_REGISTRY`, `OpEntry`, `VeomniOp`, quantization-aware training (QAT), FlexAttention, RoPE, and hardware guards.

## Registry Identity & `OpEntry` Metadata (`veomni/ops/registry.py`)

- Every row is uniquely keyed by `(op, variant, implementation, device)`. A **variant** changes the tensor contract or model geometry (`standard`, `offset`, `deepseek_v4`); an **implementation** keeps the contract and changes execution (`eager`, `liger_kernel`, `triton`, `torch_npu`, `qat`, `deepgemm`). Never make `eager` a variant.
- Each row provides **either** a raw `(forward, backward)` pair (`forward` returns `(output, SavedState)`; positional tensor inputs + keyword non-tensor attributes) **or** an opaque `wrapper` — never both. Compound raw kernels call nested raw `forward`/`backward` via `veomni/ops/compound.py`, not the autograd wrapper.
- `OpEntry` carries hardware `requirement`, `requires`, `default`, and `description` metadata populated via `register_op`.
- Import every new family under `veomni/ops/kernels/__init__.py` so registration occurs on `import veomni.ops`.

## Hardware Guards & Availability

- Guard vendor imports lazily inside entry points and declare explicit `KernelRequirement` (`veomni/ops/platform/`) + `requires=(...)` for optional packages (`torchao`, `magi-attention`, etc.).
- Selecting an unavailable implementation must fail explicitly; never silently fall back to `eager`.
- Optional packages stay out of the default `gpu` extra so wheel churn does not impact every job (state lack of default CI coverage in docs).
- Device-agnostic code uses `veomni/utils/device.py` helpers (`get_device_type()`, `get_torch_device()`, `synchronize()`, `empty_cache()`), never raw `torch.cuda.*` or `.cuda()`. Dispatch on device-type sets (e.g. `MOE_TRITON_DEVICE_TYPES`), not `== "cuda"`.

## Quantization-Aware Training (QAT) & Low-Precision Rows

- QAT is configured per op family (`linear`, `gated_mlp`, `moe_experts`, `kv_round`), never as a global recipe (`qat` uses TileLang on NVIDIA SM90+ and Triton on AMD ROCm `gfx942`/`gfx950` for `dtype="fp8"`; `dtype="fp4"` is NVIDIA SM90+ only). Geometry parameters (`block_size`, `quant_features`, `rope_features`, `expert_dtype`) travel as call arguments, not implementation names.
- `linear` and `gated_mlp` rows take the projection/MLP **module** (not raw weights) so LoRA-wrapped modules are handled inside the family: reference/bf16 rows fall back to module `forward`; **quantizing rows must refuse** wrapped projections, sharded 2D DTensor weights (activation DTensors may shard only non-quantized dims; stacked 3D expert weights allow `Replicate` or `Shard(0)`), and unsupported activations rather than silently training unquantized.
- `gated_mlp` passes `activation=config.hidden_act` at call time (`veomni/ops/activation.py`); optional `swiglu_limit` is likewise a call argument (DSV4-shaped gate/up clamp) and `clamp_dtype="fp32"|"input"` selects its compute width — DeepSeek-V4 keeps the default `fp32`, GLM-5 text/shared/vision/merger pass `input` so bf16 matches Hugging Face. Quantizing rows (`qat`, `torchao`) default to `clamp_dtype="input"` (model dtype) when omitted while honoring explicit `clamp_dtype="fp32"`; `deepgemm` always clamps in the model dtype. `moe_experts` rows also take `activation=`, with `apply_activation_backward` using exact ATen backward ops (`aten.silu_backward`, `aten.gelu_backward`) for `torch.compile` and activation-offload compatibility.
- **DeepGEMM** (`moe_implementation: deepgemm`, CUDA SM90/SM100 only) requires one CUDA device per process (`GroupedLayout.from_counts()` enforces device context) and SiLU activation only.

## FlexAttention & RoPE Stability

- **FlexAttention** (`veomni/ops/kernels/attention/standard/flex/`): reject `output_attentions=True` at entry; normalize 3D `[T,H,D]` / 4D `[B,H,S,D]` explicitly; compile with `dynamic=True, fullgraph=True` deriving bounds from post-Ulysses Q/K shapes; use device buffers indexed by token positions (never constant `buffer[0]` or symbolic row-width arithmetic); keep FA4 partial-tile bounds protection and separate JIT-cache namespaces intact.
- **RoPE under gradient checkpointing**: FSDP2 may cast fixed cos/sin tables to BF16 on the first pass while non-reentrant recomputation sees FP32. Normalize saved fixed tables to `q.dtype` (or keep fixed FP32 constants outside FSDP input casting when required, e.g. HunyuanVideo 1.5).

## Documentation & Testing

- All public modules, classes, and functions under `veomni/ops/` (including `forward`/`backward`/`wrapper`/`__call__`) require English docstrings (`tests/ops/base/test_op_documentation.py`).
- Single-tensor rows (e.g. `kv_round`) must remain callable under `torch.compile` in inference mode (`tests/ops/base/test_op_entry.py`).
- `tests/ops/` runs wholesale in GPU and NPU unit CI; test forward/backward parity, dtype/shape contracts, `OpEntry` metadata, and explicit failure when requirements are unmet.
