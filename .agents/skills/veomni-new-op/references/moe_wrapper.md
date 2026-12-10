# Opaque Wrappers, MoE Traits & QAT Reference

## Opaque Wrappers

Use `wrapper=...` (not `forward`/`backward`) for eager PyTorch references, library ops with built-in autograd (`liger_kernel`, `torch_npu`, `torchao`), or module-taking rows (`linear`, `gated_mlp`).

## MoE Rows

Every `moe_experts` registration in `veomni/ops/kernels/moe_experts/__init__.py` registers via `register_op`:

```python
from veomni.ops import register_op

register_op(
    "moe_experts",
    "standard",
    "fused_triton",
    description="Fused Triton grouped-GEMM MoE experts",
    wrapper=fused_triton_moe,
    requirement=...,
)
```

- Every `moe_experts` row accepts `activation=`. Hand-written autograd rows (`fused_triton`, `qat`) use `apply_activation` / `apply_activation_backward` (`veomni/ops/activation.py`, ATen backward ops for bit-exact bf16/fp32 and `torch.compile` compatibility).
- Quantizing MoE rows (`qat`, `deepgemm`) must **refuse** unsupported activations and LoRA-wrapped experts rather than falling back to bf16 math.

## QAT & Quantizing Rows

- Validate supported `dtype` inside the row wrapper and keep `QUANTIZING_IMPLS` in sync where used.
- Refuse sharded 2D DTensor weights (ordinary projections require `Replicate`, while stacked 3D expert weights in `fp8_fake_quant_stacked_weight` accept `Replicate` or `Shard(0)`) and wrapped projections (e.g., `LoraLinear`) on quantizing rows — never fall back silently to unquantized `forward`.
- Geometry and precision parameters (`block_size`, `quant_features`, `rope_features`, `dtype`) travel as call kwargs, not implementation names.
