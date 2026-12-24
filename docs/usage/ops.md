# Op Selection (`model.ops_implementation`)

VeOmni selects tensor-level kernel implementations through `OpsImplementationConfig` (`model.ops_implementation.*` in YAML) defined in `veomni/arguments/arguments_types.py`. Modeling classes construct instance-local `VeomniOp` handles (`veomni/ops/registry.py`) from `self.config.ops_config`; explicit selections fail clearly rather than falling back silently to `eager`.

## Quick Reference

| Op | Config field (`model.ops_implementation.*`) | Common values | Default |
|---|---|---|---|
| Attention | `attn_implementation` | `eager`, `sdpa`, `flash_attention_2`, `flash_attention_3`, `flash_attention_4`, `flex_attention`, `aiter`, `magi_attention`, `sage_attention`, `native-sparse` | `flash_attention_2` |
| RMSNorm | `rms_norm_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU) |
| RoPE | `rotary_pos_emb_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton`, `cann` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU) |
| Vision RoPE | `rotary_pos_emb_vision_implementation` | `eager`, `liger_kernel`, `torch_npu` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU), `eager` (fallback) |
| Gated MLP | `gated_mlp_implementation` | `eager`, `liger_kernel`, `qat`, `torchao`, `deepgemm`, `torchao_ascend` | `liger_kernel` (GPU/MLU), `eager` (NPU). Call kwargs (not config): `activation=...`, optional `swiglu_limit=...`, and `clamp_dtype="fp32"\|"input"` (`standard` only; DeepSeek-V4 keeps `fp32`, GLM-5 passes `input`; `qat`/`torchao` default to `input` and honor explicit `fp32`; `deepgemm` always clamps in model dtype and refuses `clamp_dtype!="input"` when `swiglu_limit` is set) |
| Dense projection | `linear_implementation` | `eager`, `qat`, `torchao`, `deepgemm`, `torchao_ascend` | `eager` |
| MoE experts | `moe_implementation` | `eager`, `fused_triton`, `fused_quack`, `qat`, `deepgemm`, `fused_npu`, `fused_mlu`, `torchao_ascend` | `fused_triton` (GPU), `fused_npu` (NPU), `fused_mlu` (MLU) |
| Cross-entropy loss | `cross_entropy_loss_implementation` | `eager`, `liger_kernel`, `chunk_loss` | `liger_kernel` (GPU/MLU), `chunk_loss` (NPU) |
| Load-balancing loss | `load_balancing_loss_implementation` | `eager`, `triton` | `triton` (GPU), `eager` (NPU) |
| KV / indexer round | `kv_round_implementation` | `none`, `eager`, `triton` | `none` |
| Gated RMSNorm | `rms_norm_gated_implementation` | `eager`, `fla`, `torch_npu` | `fla` (GPU) |
| Causal Conv1D | `causal_conv1d_implementation` | `eager`, `fla`, `triton` | `fla` (GPU) |
| Gated delta rule | `chunk_gated_delta_rule_implementation` | `eager`, `fla`, `flash_qla`, `triton`, `fla_npu` | `fla` (GPU) |
| Kimi K3 KDA / SituGLU | `chunk_kda_implementation`, `situ_and_mul_implementation` | `eager`, `ascendc` / `fla` / `triton` | `ascendc` / `triton` (NPU), `eager` (GPU) |
| DSA (DeepSeek-V4 / GLM-5.3) & mHC | `dsa_indexer_implementation`, `dsa_attention_implementation`, `mhc_implementation` | `eager`, `cudnn`, `flashmla_cudnn`, `tilelang`, `triton`, `cann` | `eager` |
| Qwen4-Exp QSA | `qsa_attention_implementation`, `qsa_indexer_implementation` | `eager`, `tilelang`, `torch_npu` | `eager` |
| MiniMax sparse attn | `minimax_sparse_attention_implementation` | `eager`, `torch_npu` | `torch_npu` (NPU), `eager` (other) |
| DiffusionGemma dLLM attn | `dllm_hole_attention_implementation`, `wide_varlen_attention_implementation` | `eager`, `triton` | `eager` |

> **Non-EP `fused_triton` weighted gather**: On NVIDIA CUDA, non-EP `fused_triton` (plus `swiglu_oai`, `qat`, `moe_experts_lora` `fused_triton`, and `gpt_oss` `fused_quack`) fuses post-FC2 routing-weight scaling into the top-k gather/scatter kernels. ROCm and MLU retain the unfused `moe_gather`/`moe_scatter` fallback (no non-NVIDIA Triton CI coverage). Direct callers of these MoE entry points must pass `routing_weights` as a 2-D `[B*S, topk]` tensor matching `selected_experts.shape` rather than a flat 1-D tensor.
>
> **DeepSeek-V4 / V4.1 CANN RoPE (`rotary_pos_emb_implementation: cann`)**: Requires the optional `cann_ops_transformer` package, which is not covered by default CI. Explicit selection requires Ascend 910C (A3) and fails at resolution on other devices, including 910B and 950PR/DT. Select `eager` on those devices. Inputs and both tables must share a device. On 910C this dispatches to `cann_ops_transformer.ops.inplace_partial_rotary_mul` for non-empty 4-D `bfloat16`/`float16` NPU inputs with 3-D non-trainable `cos`/`sin` (`cos.shape == sin.shape`, batch size `1` or matching `x.shape[0]`, `cos.shape[1] == x.shape[seq_dim]`), `unsqueeze_dim in (-3, -2, 1, 2)`, even `head_dim <= 1024`, and `0 < 2 * cos.shape[-1] <= head_dim`; other inputs fall back to `eager`. For the CANN fast path, fixed tables use FP16, BF16 or FP32. The decoder shares half-width FP32 cosine, sine and negated sine across layers per rotary schedule and forward pass. Only kernel calls expand the coefficients. V4 and V4.1 keep the shared tables in FP32 during training and evaluation across all RoPE backends, including during FSDP2 input casting and checkpoint recomputation. Direct callers must keep table values and dtypes identical across checkpoint passes, including on eager fallback. Only the CANN fast path restores first-pass precision in backward if FSDP2 casts the tables. This cannot correct downstream operations recomputed with different inputs.

## DeepSeek-V4 Lightning Indexer Training

Set `model.model_config.dsa_indexer_loss: true` to train the Lightning Indexer.
Select `triton` for both DSA indexer and attention on AMD ROCm, or `tilelang`
for both on NVIDIA SM90+. Mixed backends are rejected. The objective requires
`ulysses_size: 1` and `cp_size: 1`.

## DeepSeek-V4 mHC on ROCm

Set `model.ops_implementation.mhc_implementation: triton` to use the ROCm
Triton backend for DeepSeek-V4 `pre`, `post`, and `head`. The kernels are adapted
from AMD Primus. The mix projection stays in FP32 `F.linear`, and the mix
coefficients stay in FP32. The backend supports `hc_mult` values 1, 2, 4, 8, and
16 and first-order gradients only. DeepSeek-V4.1 staggered mHC is not supported.
This setting is independent of the DSA indexer and attention implementations.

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
- **DeepGEMM FP8 MoE**: opt in with `moe_implementation: deepgemm` on NVIDIA SM90/SM100 (requires CUDA, SiLU activation, and one GPU per process; optional `fsdp_config.low_precision_all_gather: [fp8]` requires FSDP2, BF16 mixed precision, no CPU offload, and is incompatible with `torch.compile`).
- **Low-precision (`torchao`)**: install `--extra float8` and see [Low-Precision Training](low_precision_training.md). Note that optional extras (`float8`, `magi`) are excluded from default CI.

### Ascend 950 TorchAO (`torchao_ascend`)

The `torchao_ascend` op selections require `torchao` and `torchao-ascend` (no external FSDP adapter package is needed). VeOmni resolves the operand formats and imports `torchao_ascend` before loading the patched `torchao` MX kernels.

Each family takes its own operand formats and supports per-site `overrides` on models that bind `VeomniOp(..., site=...)` (such as Qwen3, Llama, and DeepSeek-V4).

```yaml
model:
  ops_implementation:
    linear_implementation:
      name: torchao_ascend
      kwargs: {weight_dtype: mxfp8, act_dtype: mxfp8}
      overrides:
        - site: 'layers\.0\..*'
          name: eager
        - site: 'layers\.\d+\.o_a_proj'  # DeepSeek-V4 grouped linear site
          name: eager
    gated_mlp_implementation:
      name: torchao_ascend
      kwargs: {weight_dtype: mxfp8, act_dtype: mxfp8}
      overrides:
        - site: 'layers\.0\.mlp'
          name: eager
    moe_implementation:
      name: torchao_ascend
      kwargs: {weight_dtype: mxfp8, act_dtype: mxfp8}
      overrides:
        - site: 'layers\.0\.experts'
          name: fused_npu
```

| Weight | Activation | Computation |
|---|---|---|
| `mxfp8` | `mxfp8` | MXFP8 matrix multiplication |
| `hifp8` | `hifp8` | HiFloat8 matrix multiplication (per-tensor scaling) |
| `mxfp4` | `mxfp8` | MXFP4 weights converted to MXFP8 for matrix multiplication |
| `mxfp4` | `bf16` | Weight-only MXFP4 QAT, with gradients enabled |
| `mxfp8` | `bf16` | Weight-only MXFP8 QAT |

Both operand formats are required. With MXFP8 or HiFloat8 activations, gradients default to the activation format. MXFP8 weights and activations also accept `grad_dtype: mxfp8_e5m2`. For BF16 activations, omit `grad_dtype`. The block size is 32 for MX and weight-only QAT formats; HiFloat8 uses per-tensor scaling via `torchao_ascend.hifloat8`. Use BF16 parameters and activations or BF16 NPU autocast with FP32 operands. `torchao_ascend` requires local weights after block-level FSDP unsharding.

Dense attention projections use `linear_implementation`, fused SwiGLU MLPs use `gated_mlp_implementation` (with activation and clamping in BF16), and routed SwiGLU experts use `moe_implementation` (two grouped projections with split or merged gate/up weights, VeOmni's all-to-all EP dispatch/combine, and router scores applied to BF16 expert outputs).

## Attention Adapter Contract

FlashAttention (`flash_attention_2`/`3`/`4`), `flex_attention`, and `magi_attention` share VeOmni's packed-sequence and Ulysses SP transport adapters (`veomni/ops/kernels/attention/`):

- **MagiAttention (`attn_implementation: magi_attention`, SM100+ `--extra magi`)**: for packed sequences, construct `MagiAttentionMask` via `MagiAttentionMask.from_cu_seqlens` or `MagiAttentionMask.from_ranges` (`veomni/ops/kernels/attention/mask/magi.py`; `magi_attention_mask_builder` builds a single unpacked range and does not preserve packed boundaries). The forward adapter validates packed Q/K range endpoints after sequence exchange and restores FFA's `[sequence, heads]` LSE tensor to `[batch, heads, local_sequence]`. Context parallel (`cp_size > 1`) is outside the current adapter contract.
- **FlexAttention (`attn_implementation: flex_attention`)**: models construct a native `BlockMask` (head-broadcast `BlockMask.shape[1] == 1` required under Ulysses SP); the adapter slices 1D `s_aux` tensors to rank-local query heads and restores LSE layout.
- **Ulysses SP transport**: exchanges local-sequence/global-head Q/K/V to full-sequence/local-head tensors before kernel execution and reverses the layout afterward; pass `skip_ulysses=True` for submodules that execute independently of the active Ulysses group.
- **Qwen-Image masked joint attention**: on FlashAttention rows (`flash_attention_2`/`3`/`4`, `veomni_flash_attention_*`), masked joint attention packs kept tokens into one varlen call without attending to padding and requires an exact 2-D `(batch_size, joint_len)` boolean or binary-integer keep-mask; select `sdpa` / `veomni_sdpa` for 4-D query-specific masks.
