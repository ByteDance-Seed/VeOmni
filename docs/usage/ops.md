# Op Selection (`model.ops_implementation`)

VeOmni selects tensor-level kernel implementations through `OpsImplementationConfig` (`model.ops_implementation.*` in YAML) defined in `veomni/arguments/arguments_types.py`. Modeling classes construct instance-local `VeomniOp` handles (`veomni/ops/registry.py`) from `self.config.ops_config`; explicit selections fail clearly rather than falling back silently to `eager`.

## Quick Reference

| Op | Config field (`model.ops_implementation.*`) | Common values | Default |
|---|---|---|---|
| Attention | `attn_implementation` | `eager`, `sdpa`, `flash_attention_2`, `flash_attention_3`, `flash_attention_4`, `flex_attention`, `aiter`, `magi_attention`, `sage_attention`, `native-sparse` | `flash_attention_2` |
| RMSNorm | `rms_norm_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU) |
| RoPE | `rotary_pos_emb_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU) |
| Vision RoPE | `rotary_pos_emb_vision_implementation` | `eager`, `torch_npu` | `eager` |
| Gated MLP | `gated_mlp_implementation` | `eager`, `liger_kernel`, `qat`, `torchao`, `deepgemm` | `liger_kernel` (GPU/MLU), `eager` (NPU) |
| Dense projection | `linear_implementation` | `eager`, `qat`, `torchao`, `deepgemm` | `eager` |
| MoE experts | `moe_implementation` | `eager`, `fused_triton`, `fused_quack`, `qat`, `deepgemm`, `fused_npu`, `fused_mlu` | `fused_triton` (GPU), `fused_npu` (NPU), `fused_mlu` (MLU) |
| Cross-entropy loss | `cross_entropy_loss_implementation` | `eager`, `liger_kernel`, `chunk_loss` | `liger_kernel` (GPU/MLU), `chunk_loss` (NPU) |
| Load-balancing loss | `load_balancing_loss_implementation` | `eager`, `triton` | `triton` (GPU), `eager` (NPU) |
| KV / indexer round | `kv_round_implementation` | `none`, `eager`, `triton` | `none` |
| Gated RMSNorm | `rms_norm_gated_implementation` | `eager`, `fla`, `torch_npu` | `fla` (GPU) |
| Causal Conv1D | `causal_conv1d_implementation` | `eager`, `fla`, `triton` | `fla` (GPU) |
| Gated delta rule | `chunk_gated_delta_rule_implementation` | `eager`, `fla`, `flash_qla`, `triton`, `fla_npu` | `fla` (GPU) |
| Kimi K3 KDA / SituGLU | `chunk_kda_implementation`, `situ_and_mul_implementation` | `eager`, `ascendc` / `fla` / `triton` | `ascendc` / `triton` (NPU), `eager` (GPU) |
| DeepSeek-V4 DSA & mHC | `dsa_indexer_implementation`, `dsa_attention_implementation`, `mhc_implementation` | `eager`, `cudnn`, `flashmla_cudnn`, `tilelang`, `triton`, `cann` | `eager` |
| Qwen4-Exp QSA | `qsa_attention_implementation`, `qsa_indexer_implementation` | `eager`, `tilelang`, `torch_npu` | `eager` |
| MiniMax sparse attn | `minimax_sparse_attention_implementation` | `eager`, `torch_npu` | `torch_npu` (NPU), `eager` (other) |

## Quantization-Aware Training & Low-Precision Kernels

- **Per-family QAT**: `linear`, `gated_mlp`, `moe_experts`, and `kv_round` are selected independently (`qat` uses TileLang on NVIDIA SM90+ and Triton on AMD ROCm `gfx942`/`gfx950` for `dtype=fp8`; `dtype=fp4` is NVIDIA SM90+ only). Example (`configs/text/deepseek_v4_qat.yaml`):
  ```yaml
  model:
    ops_implementation:
      linear_implementation: qat
      gated_mlp_implementation: qat
      moe_implementation: qat
      kv_round_implementation: triton
  ```
- **DeepGEMM FP8 MoE**: opt in with `moe_implementation: deepgemm` on NVIDIA SM90/SM100 (requires CUDA, SiLU activation, and one GPU per process; optional `fsdp_config.expert_weight_fp8_all_gather: true`).
- **Low-precision (`torchao`)**: install `--extra float8` and see [Low-Precision Training](low_precision_training.md). Note that optional extras (`float8`, `magi`) are excluded from default CI.
