# Low-Precision Training (FP8, MXFP8, FP4 QAT, and DeepGEMM MoE)

VeOmni configures low-precision training **per op family** through
`model.ops_implementation`, rather than through a global quantization switch or
module-swapping patch:

| Field | Low-precision rows | Supported `dtype` | Execution | Hardware / Extra |
| --- | --- | --- | --- | --- |
| `linear_implementation` | `torch_npu` (`standard` only) | `fp8`, `mxfp8`, `hifp8` | Native FP8, MXFP8 or HiFloat8 training GEMMs | Ascend 950 |
| `linear_implementation` | `torchao` (`standard` only) | `fp8` / `mxfp8` (`emulated: false`), `nvfp4` / `mxfp4` (`emulated: true`) | Dynamic FP8, block-scaled MXFP8, or FP4 fake-quant | `--extra float8` (`torchao==0.18.0`); SM89+ for native FP8, SM100+ for native MXFP8, CPU / SM80+ for emulated |
| `linear_implementation` | `qat` (`standard`, `grouped`) | `fp8` | Blockwise FP8 fake-quant | NVIDIA SM90+ with `tilelang`, AMD gfx942/gfx950 with `triton`, or Ascend 950 with `triton-ascend` |
| `linear_implementation` | `deepgemm` (`standard`, `grouped`) | `fp8` only | Native FP8 GEMM (forward, dgrad, wgrad) | Hopper SM90 / Blackwell SM100, `deep_gemm` + `triton` |
| `gated_mlp_implementation` | `torch_npu` (`standard` only) | `fp8`, `mxfp8`, `hifp8` | Native FP8, MXFP8 or HiFloat8 training GEMMs | Ascend 950 |
| `gated_mlp_implementation` | `torchao` | `fp8` / `mxfp8` (`emulated: false`), `nvfp4` / `mxfp4` (`emulated: true`) | Dynamic FP8, block-scaled MXFP8, or FP4 fake-quant | `--extra float8` (`torchao==0.18.0`); SM89+ for native FP8, SM100+ for native MXFP8, CPU / SM80+ for emulated |
| `gated_mlp_implementation` | `qat` | `fp8` | Blockwise FP8 fake-quant | NVIDIA SM90+ with `tilelang`, AMD gfx942/gfx950 with `triton`, or Ascend 950 with `triton-ascend` |
| `gated_mlp_implementation` | `deepgemm` (`standard`) | `fp8` only | Native FP8 GEMM (forward, dgrad, wgrad); SiLU / `swish` only | Hopper SM90 / Blackwell SM100, `deep_gemm` + `triton` |
| `moe_implementation` | `deepgemm` | `fp8` only (today) | Native FP8 grouped GEMM (forward, dgrad, wgrad) | Hopper SM90 / Blackwell SM100, `deep_gemm` + `triton` |
| `moe_implementation` | `qat` | `fp8`, `fp4` | Blockwise FP8/FP4 fake-quant + Triton grouped GEMM | FP8: NVIDIA SM90+ with `tilelang` + `triton`, or AMD gfx942/gfx950 with `triton`; FP4: NVIDIA only |
| `kv_round_implementation` | `triton`, `eager` | — | Stored KV / indexer activation rounding | `triton`: SM89+; `eager`: device-agnostic |

Every projection stays a plain `torch.nn.Linear` (and every expert stack stays
ordinary floating-point tensors): parameters and optimizer updates remain FP32,
FSDP2 unshards parameters to BF16 and reduces gradients in FP32, and checkpoints
remain standard floating-point weights. The projection operators load their
optional torchao kernels when a torchao row executes.

Quantizing `linear` and `gated_mlp` rows read projection weights directly,
so forward and backward module hooks on those projections do not run.
Register hooks on the enclosing attention or MLP module to observe its calls.

`lm_head` is outside the `linear` and `gated_mlp` op families and is never
quantized by these selections.

See [Op Selection](ops.md) for the registry overview and DeepGEMM MoE knobs.

---

## Native Ascend 950 projections

Use the `torch_npu` implementation on the `standard` Linear and Gated MLP
sites that the model binds through VeomniOp. Each selection is independent.
The default implementation on NPU remains `eager`. The native path uses
the regular NPU installation with no TorchAO packages.

```yaml
model:
  ops_implementation:
    linear_implementation:
      name: torch_npu
      kwargs: {dtype: mxfp8, recipe: hybrid, block_size: 32}
    gated_mlp_implementation:
      name: torch_npu
      kwargs: {dtype: fp8, recipe: rowwise_with_gw_hp}
```

Both operators accept `dtype`, `recipe` and `block_size`. The format defaults
to MXFP8. Each recipe selects the scaling and operand types. The Gated MLP
uses one recipe for gate, up and down. Gate and up share the quantized
input during forward and reuse the same input layout for their weight
gradients. Each projection keeps its own weight, bias and output gradient.
The down projection quantizes its own input after activation and gating.

| `dtype` | `recipe` | Forward and backward |
| --- | --- | --- |
| `mxfp8` | `default` (implicit) | E4M3 inputs, weights and output gradients with one E8M0 scale per 32 values. |
| `mxfp8` | `hybrid` | Keep inputs and weights in E4M3 and use E5M2 for the output gradient in both backward GEMMs. |
| `fp8` | `tensorwise` (implicit) | One scale per tensor. Use E4M3 for inputs and weights and E5M2 for the output gradient. |
| `fp8` | `rowwise` | E4M3 with one scale per left row and right column of each GEMM. |
| `fp8` | `rowwise_with_gw_hp` | Rowwise forward. Use a single weight scale for the input gradient and compute the weight gradient in BF16. |
| `fp8` | `blockwise` | E4M3 with 1×128 blocks on the left and 128×128 blocks on the right of each GEMM. |
| `hifp8` | `default` (implicit) | One HiFloat8 scale per tensor. Input, weight and output-gradient targets are 15, 15 and 224. |

Both rowwise recipes round each quantization multiplier down to a power
of two, matching TorchAO. The GEMM uses its reciprocal for dequantization.

`block_size` is optional. Only MXFP8 (32) and FP8 `blockwise` (128)
accept it. MXFP8 uses RCEIL internally. Both feature widths must be
multiples of 32 for MXFP8. Token counts can vary because the implementation
pads the token reduction and trims the output.

Both MXFP8 recipes use `npu_dynamic_mx_quant` one axis at a time.
Forward and checkpoint replay quantize the input and weight along their
last dimension. Backward quantizes the original weight for the input
gradient and the saved BF16 input for the weight gradient. Each output
gradient is quantized separately for the reductions that need it.
Gate and up share the input quantization in each pass.

All native recipes quantize the original weight again when computing
the input gradient. They retain no quantized weight or weight scale for
backward. With `reshard_after_forward: true`, FSDP2 releases the original
weight storage after forward and restores it before backward. Tensorwise
FP8 and HiFloat8 still reuse the quantized input for the weight gradient.

Overrides that keep `name: torch_npu` inherit the base kwargs. To switch
from the example's MXFP8 Linear to tensorwise FP8 at one site, use
`kwargs: {dtype: fp8, recipe: null, block_size: null}`.
Incompatible options raise an error when the projection runs.

Use plain Linear modules with local BF16 operands, or FP32 under BF16
autocast. The result is BF16. Keep ordinary FSDP2 parameter gathering.
Binding the implementation checks for Ascend 950. Direct `nn.Linear` calls
are unaffected. Routed experts use the independent `moe_implementation` field.

A global selection raises `KeyError` when the model binds a `linear/grouped`
or `gated_mlp/geglu` site. Keep GeGLU on `eager`. For DeepSeek-V4, override
the grouped output projection under `model.ops_implementation`.

```yaml
linear_implementation:
  name: torch_npu
  kwargs: {dtype: mxfp8}
  overrides:
    - site: 'layers\.\d+\.o_a_proj'
      name: eager
```

Run `pytest -q tests/ops/test_npu_quant.py -k native` on a 950 to check
the native forward and backward kernels.

## FP8 QAT on Ascend 950

With Triton-Ascend installed, select `qat` independently for standard or grouped
Linear and standard Gated MLP. These operators round BF16 activations and
weights to FP8 E4M3FN and convert them back to BF16 before matrix multiplication.
The default block sizes are 1×128 for activations and 128×128 for weights.
Gradients pass through each rounding step unchanged.

```yaml
model:
  ops_implementation:
    linear_implementation: qat
    gated_mlp_implementation: qat
```

## Install

The `torchao` backend (used by `linear_implementation: torchao` and
`gated_mlp_implementation: torchao` for FP8, MXFP8, and FP4 QAT) is an optional
extra so jobs that do not select it avoid pulling it in:

```bash
uv sync --locked --extra gpu --extra float8 --dev
source .venv/bin/activate      # train.sh resolves torchrun from PATH
```

Selecting `torchao` without `torchao` installed raises an explicit error at
model construction. The FP8 and MXFP8 implementations also check the installed
torchao version at runtime because they use version-specific APIs.

> **PEFT interop note**: `peft==0.18.1` (from the `gpu` extra) imports
> `LinearActivationQuantizedTensor` from torchao when torchao is installed,
> which torchao 0.18.0 removed. Native `veomni.lora` does not import PEFT; use
> an environment without the `float8` extra when running PEFT interop tests.

---

## TorchAO Dynamic Float8 (`dtype: fp8`)

The `torchao` row runs torchao's dynamic float8 forward and backward GEMMs
(`aten::_scaled_mm`, default `emulated: false`) directly inside `linear` and
`gated_mlp`.

```yaml
model:
  ops_implementation:
    linear_implementation:
      name: torchao
      kwargs: {dtype: fp8, recipe: rowwise}
    gated_mlp_implementation:
      name: torchao
      kwargs: {dtype: fp8, recipe: rowwise}
  accelerator:
    init_device: meta
    fsdp_config:
      fsdp_mode: fsdp2
      mixed_precision:
        enable: true
        param_dtype: bfloat16
        reduce_dtype: float32
```

### Float8 recipes

- **`tensorwise`** (default): Per-tensor dynamic scaling across all three GEMMs (`output`, `dX`, `dW`).
- **`rowwise_with_gw_hp`**: Token-wise activation scaling and channel-wise weight scaling for forward, token-wise `grad_output` scaling with tensorwise weight scaling for `dX`, and high-precision operands for `dW`.
- **`rowwise`**: Rowwise scaling across all three GEMMs (`output`, `dX`, `dW`).

### Requirements

- **Hardware**: Native (`emulated: false`) requires NVIDIA CUDA SM89+ (Ada, Hopper, Blackwell). Emulated (`emulated: true`) runs on CPU or CUDA SM80+.
- **Shapes**: Plain `nn.Linear` projections with `in_features` and `out_features` divisible by 16.
- **Implementation**: [`veomni/ops/torchao.py`](../../veomni/ops/torchao.py), invoked by [`veomni/ops/kernels/linear/standard/torchao.py`](../../veomni/ops/kernels/linear/standard/torchao.py) and [`veomni/ops/kernels/gated_mlp/standard/torchao.py`](../../veomni/ops/kernels/gated_mlp/standard/torchao.py).

### Tensorwise FP8 parameter AllGather

Set `recipe: tensorwise` (the default for `dtype: fp8`) on the torchao
projections above and add `low_precision_all_gather: [fp8]` under
`model.accelerator.fsdp_config`. The `auto` mode also selects these weights.
With an empty list, FSDP2 keeps ordinary mixed-precision AllGather.
The rowwise recipes keep ordinary AllGather.

For each unshard, each rank casts its local master weight to BF16. A
scalar MAX AllReduce on the shard mesh gives all ranks the same absolute
maximum for that projection. Each rank quantizes with the common scale
and gathers one E4M3 byte per element. Forward and input gradients share
the same weights and scalar scale. This halves the weight payload relative
to BF16 before padding.

The extra MAX AllReduce per projection adds latency on every unshard.
For short sequences, that latency can outweigh the savings from the
smaller payload. Benchmark against BF16 AllGather on your target workload.

Use eager native FSDP2 with BF16 mixed precision, even dim-0 sharding,
no tensor parallelism, no partial resharding and no parameter offload.
Shared consumers must use the same recipe and emulation mode in the same
FSDP unit. Optimizers and checkpoints still use the original master shards.

### Rollout parity of float8 checkpoints

A float8 checkpoint holds plain floating-point weights, so a rollout backend that serves it in FP8
quantizes them **online**, when it loads the model, under its own convention. The table states that
convention for vLLM 0.34.0 next to what the training forward does, read from both sources.

| | Training forward (`torchao` row, `dtype: fp8`) | vLLM `quantization: fp8_per_tensor` | vLLM `quantization: fp8_per_channel` |
|---|---|---|---|
| Weight scale | recomputed on every forward from the BF16 weight and never stored: `tensorwise` one per projection; `rowwise` one per output channel, rounded down to a power of two | one per **layer weight**, computed once at load. vLLM fuses q / k / v into one layer and gate / up into another, so a single scale spans each fused block | one per output channel, computed once at load and floored at `1 / (448 · 512)` |
| Activation scale | dynamic: per tensor (`tensorwise`) or per token (`rowwise`) | dynamic: per token where the CUTLASS FP8 kernel is available, per tensor otherwise | dynamic, per token |
| Weight cast | `tensorwise`: `float32(W) * (448 / amax)`; `rowwise`: `float32(W) * 2^floor(log2(448 / amax))` | `W * reciprocal(amax / 448)` | `W / max(amax / 448, 1 / (448 · 512))`, so a channel whose amax is below `1 / 512` does not reach 448 |
| Coverage | all `q / k / v / o` and `gate / up / down`; never `lm_head` | the same projections; `lm_head` and the embedding stay BF16 | the same |

For a checkpoint without a quantization config, the older vLLM name `fp8` still resolves to
`fp8_per_tensor` in 0.34.0, with a deprecation warning.

How the recipes line up with the two vLLM schemes:

- `tensorwise` and `fp8_per_tensor` derive the same scale, `448 / amax`. A projection that vLLM does
  not fuse (`o_proj`, `down_proj`) therefore gets the same weight rounding on both sides; inside a
  fused block only the part that carries the block's amax does. The two casts are separate float32
  roundings of the same multiplier, so they can only part ways where the exact scaled weight sits
  on, or within a few float32 ulps of, an E4M3 midpoint.
- `rowwise` and `fp8_per_channel` have the same granularity but not the same scale: the rowwise
  recipes round it down to a power of two (torchao's `ROWWISE` and `ROWWISE_WITH_GW_HP` recipes set
  `round_scales_to_power_of_2`), so their weight codes are not shared with an engine that scales by
  `amax / 448`. The power of two makes the cast itself exact: the codes are the round-to-nearest-even
  of `W * 2**k`.

The two tests `test_float8_tensorwise_weight_codes_match_rollout_per_tensor_fp8` and
`test_float8_rowwise_weight_codes_use_power_of_two_scales` in
[`tests/models/test_low_precision_training.py`](../../tests/models/test_low_precision_training.py) pin these
relationships on the training side: each one compares the codes the training forward casts with a
reference cast written in the test, not with vLLM itself, so a change in vLLM is not caught by them.

Measured on Qwen3-0.6B and Qwen3-1.7B: pretrained weights, 64 prompts / 7,615 scored response
tokens, one sequence per forward, BF16 KV cache, vLLM 0.34.0 (torch 2.14.0) against VeOmni on
torch 2.11.0, on one RTX PRO 6000 Blackwell. KL is the exact full-vocabulary divergence in nats
per token; brackets are 95% bootstrap intervals over prompts, written with the exponent of their
mean. The first table scores each path against the VeOmni BF16 forward (`KL(VeOmni BF16 ‖ path)`):

| Path | mean KL, 0.6B | mean KL, 1.7B |
|---|---|---|
| VeOmni float8, `tensorwise` | 1.91e-2 [1.79e-2, 2.05e-2] | 2.14e-2 [1.96e-2, 2.32e-2] |
| VeOmni float8, `rowwise` | 1.90e-2 [1.78e-2, 2.01e-2] | 1.83e-2 [1.71e-2, 1.96e-2] |
| vLLM FP8, `quantization: fp8_per_tensor` | 1.76e-2 [1.65e-2, 1.87e-2] | 1.81e-2 [1.68e-2, 1.97e-2] |
| vLLM FP8, `quantization: fp8_per_channel` | 1.72e-2 [1.62e-2, 1.83e-2] | 1.76e-2 [1.62e-2, 1.91e-2] |
| vLLM BF16 | 1.08e-3 [1.02e-3, 1.13e-3] | 1.14e-3 [1.09e-3, 1.21e-3] |

The second table pairs a training forward with a rollout forward (`KL(training ‖ rollout)`):

| Training forward ‖ Rollout forward | mean KL, 0.6B | mean KL, 1.7B |
|---|---|---|
| VeOmni BF16 ‖ vLLM BF16 | 1.08e-3 [1.02e-3, 1.13e-3] | 1.14e-3 [1.09e-3, 1.21e-3] |
| VeOmni float8 `tensorwise` ‖ vLLM `fp8_per_tensor` | 2.33e-2 [2.17e-2, 2.50e-2] | 2.48e-2 [2.29e-2, 2.69e-2] |
| VeOmni float8 `tensorwise` ‖ vLLM `fp8_per_channel` | 3.51e-2 [3.30e-2, 3.75e-2] | 3.87e-2 [3.56e-2, 4.19e-2] |
| VeOmni float8 `rowwise` ‖ vLLM `fp8_per_channel` | 3.48e-2 [3.26e-2, 3.74e-2] | 3.06e-2 [2.86e-2, 3.27e-2] |
| VeOmni float8 `rowwise` ‖ vLLM `fp8_per_tensor` | 3.51e-2 [3.29e-2, 3.75e-2] | 3.42e-2 [3.20e-2, 3.66e-2] |

How many weights the two sides of a pairing cast to the same E4M3 code (layer 0, seven
projections; the other layers use the same two casts):

| Weight cast pair | same code, 0.6B | same code, 1.7B |
|---|---|---|
| `tensorwise` ‖ `fp8_per_tensor` with one scale per fused block, as vLLM computes it | 0.774 | 0.625 |
| `tensorwise` ‖ per-tensor cast from each projection's own amax | 1.000 | 0.9996 |
| `rowwise` ‖ per-channel cast with the multiplier rounded down to a power of two | 1.000 | 1.000 |
| `rowwise` ‖ `fp8_per_channel` | 0.106 | 0.062 |

- Float8 costs 1.7–2.1e-2 nats per token against BF16 in either engine, on both models. The BF16
  gap between the two engines (different attention and norm kernels, different torch builds) is
  1.1e-3, about 15–20 times smaller.
- `tensorwise` paired with `fp8_per_tensor` is the closest pairing on both models (2.3e-2 and
  2.5e-2). The two sides round a weight the same way wherever they share the scale: `o_proj`,
  `down_proj`, and the projection of each fused block that carries its amax. The three other
  pairings share at most 0.11 of their weight codes and land at 3.1e-2 to 3.9e-2, within 15% of the
  sum of their two single-path errors.
- Equal granularity alone does not close the gap. `rowwise` and `fp8_per_channel` both scale per
  output channel, but the power of two sets their scales apart, and that pairing stays at 3.1e-2
  to 3.5e-2.
- The change is concentrated on few tokens: the median \|Δlog p\| of the float8 paths is 0.02–0.06
  against a mean of 0.14–0.21.

`tensorwise` paired with `fp8_per_tensor` stays the closest pairing after a pass through the
trainer. Qwen3-0.6B took 30 SFT steps with the `rowwise` recipe in `tasks/train_text.py` (AdamW,
lr 1e-4, global batch 8, ultrachat_200k `train_sft`), and the HF export written at train end was
scored the same way:

| Training forward ‖ Rollout forward | mean \|Δlog p\| | mean KL |
|---|---|---|
| VeOmni BF16 ‖ vLLM BF16 | 0.030 [0.028, 0.031] | 8.52e-4 [8.17e-4, 8.87e-4] |
| VeOmni float8 `tensorwise` ‖ vLLM `fp8_per_tensor` | 0.132 [0.126, 0.138] | 1.65e-2 [1.53e-2, 1.77e-2] |
| VeOmni float8 `tensorwise` ‖ vLLM `fp8_per_channel` | 0.152 [0.145, 0.160] | 2.20e-2 [2.06e-2, 2.36e-2] |
| VeOmni float8 `rowwise` ‖ vLLM `fp8_per_channel` | 0.157 [0.148, 0.165] | 2.21e-2 [2.06e-2, 2.37e-2] |
| VeOmni float8 `rowwise` ‖ vLLM `fp8_per_tensor` | 0.158 [0.150, 0.164] | 2.29e-2 [2.13e-2, 2.45e-2] |

The other three pairings stay close together at 2.2e-2 to 2.3e-2. On this checkpoint every float8
KL is lower than on the pretrained weights (the single float8 paths score 1.09e-2 to 1.28e-2 against
its BF16 forward), while that BF16 forward itself has moved: it differs from the pretrained one by
0.94 mean \|Δlog p\| on the same prompts. The run was a standalone single-GPU job: the stock Qwen3
SFT recipe with the [single-rank settings](arguments.md#single-rank-runs) (`fsdp_mode: ddp`,
`init_device: cuda`, mixed precision off), so the weights stayed BF16 instead of an FSDP float32
master copy.

These are forward-path numbers for two small models, one prompt set and one GPU generation; the
multi-GPU FSDP2 setup was not measured. A QAT recipe trains against its own rounding and is not
covered by these tables.

---

## TorchAO MXFP8 (`dtype: mxfp8`)

Select MXFP8 on either dense op family. For example, this configuration runs
the attention projections and all three MLP projections in Qwen3 with MXFP8:

```yaml
model:
  ops_implementation:
    linear_implementation:
      name: torchao
      kwargs: {dtype: mxfp8}
    gated_mlp_implementation:
      name: torchao
      kwargs: {dtype: mxfp8}
```

Native MXFP8 requires NVIDIA SM100+ and `torchao==0.18.0`. Set `emulated: true`
in a row's `kwargs` for emulation. The input and output feature dimensions must
both be multiples of 32. Token counts may be ragged or zero.

Native numerical and two-GPU FSDP2 results have been verified manually on
B200. The GPU unit job runs on an SM89 (L20) fleet, so native MXFP8 has **no CI
coverage** today: the native cases are selected there and skip themselves — as
they do whenever `torchao` is absent or fewer than two SM100+ devices are
visible — so a green run says nothing about the native path. They stay in-tree,
next to their emulated twins, so pointing `gpu_unit_tests_v5` at an SM100+ runner
would exercise them without a workflow change; run them by hand on such a host in
the meantime. `pytest -rs` in that step lists each skip reason. The regular GPU suite exercises emulated MXFP8
with ordinary FSDP2 AllGather after installing the `float8` extra.

Each group of 32 elements shares an E8M0 scale. The cuBLAS MXFP8 RCEIL
recipe rounds the block maximum magnitude divided by 448 up to a power of
two so the largest value fits in E4M3FN. MXFP4 QAT keeps torchao's
OCP-style FLOOR recipe to match the E2M1 deployment format. Forward and
input-gradient GEMMs quantize the supplied weight independently along their
reduction dimensions. The weight-gradient GEMM quantizes the input and output
gradient along the token dimension. The `torchao_mxfp8_linear` primitive
returns BF16. Under BF16 or FP16 autocast the quantizer reads BF16 activations
and keeps the supplied BF16 or FP32 weight precision. The model-facing
projection returns the active autocast dtype, or the input dtype when autocast
is off. This also allows an FP32 model
to enable MXFP8 on a single attention projection. FSDP2 uses its ordinary
floating-point AllGather by default.

A manual B200 comparison with PyTorch 2.11 found that CUDA Inductor
preserved the MXFP8 linear weight and input gradients. Fusing the bias
addition can change BF16 rounding. For gated MLPs, the bias-free
down-projection weight gradient differed from eager in both native and
emulated execution. Use eager or `backend: aot_eager` for that row. For native
MXFP8 on a Janus LLM with variable-length inputs, keep that module eager to
avoid Dynamo's recompilation limit. CPU Inductor lacks the E8M0 scale lowering. See the
[compiler measurements and reproducer](../key_features/torch_compile.md#what-stays-refused).

### Optional FSDP2 AllGather

To quantize weights before the collective, add this setting alongside the
MXFP8 op selections above.

```yaml
model:
  accelerator:
    fsdp_config:
      low_precision_all_gather: [mxfp8]   # or [auto] to match all supported low-precision ops
```

Only the dense weights consumed by a selected MXFP8 linear or gated MLP use
this transport. Biases, embeddings, the LM head and eager projections use
ordinary FSDP. The optimizer, distributed checkpoints and HF export see the
original master parameters. The frozen DPO reference uses ordinary AllGather.

Each rank rounds its local master shard to BF16 and independently quantizes
rows of the weight and its transpose. Forward uses the row layout, and the
input gradient uses the transposed layout. Both are gathered with their E8M0
scales. Together they carry 2.0625 bytes per weight element before collective
padding, compared with 2 bytes for BF16. This moves weight quantization onto
the local shard and avoids quantizing the gathered weight on each rank.

Use eager native FSDP2 (`fsdp_size > 1`) with BF16 mixed precision and
accelerator-resident parameters. Each weight must be evenly sharded on dimension
0, with both local dimensions divisible by 32. All aliases of a shared projection weight
must belong to the same FSDP unit and use MXFP8 with the same emulation setting.
Unselected tied embeddings and heads keep their ordinary FSDP behavior.
Partial resharding and model compilation are unsupported with this option.
Per-site MXFP8 selections still apply.

---

## TorchAO FP4 QAT (`dtype: nvfp4` / `mxfp4`)

The same `torchao` row provides emulated FP4 quantization-aware training for
`linear` (`standard` only) and `gated_mlp` (`standard`). It borrows torchao's
tensor round trips to match deployment rounding and multiplies in the model
dtype (straight-through backward), so it does **not** require Blackwell hardware.

| `dtype` | Element | Scale | Group width (`block_size`) |
| --- | --- | --- | --- |
| `nvfp4` | E2M1 | E4M3 block scale + FP32 per-tensor scale (two-level dynamic `amax`) | 16 |
| `mxfp4` | E2M1 | E8M0 power-of-two block scale, no per-tensor scale | 32 |

For FP4 layouts, `emulated` defaults to `true`. **`emulated: false` for FP4 is
not implemented yet** and raises `NotImplementedError` rather than silently
falling back to emulation.

```yaml
model:
  ops_implementation:
    linear_implementation:
      name: torchao
      kwargs: {dtype: nvfp4}   # or mxfp4
    gated_mlp_implementation:
      name: torchao
      kwargs: {dtype: nvfp4}
```

Start from [`configs/text/qwen3_nvfp4_qat.yaml`](../../configs/text/qwen3_nvfp4_qat.yaml),
set `model.model_path` and `data.train_path`, and run:

```bash
bash train.sh tasks/train_text.py configs/text/qwen3_nvfp4_qat.yaml
```

### FP4 QAT details and constraints

- **Operand dtypes**: Nonempty operands must be BF16 or FP32 (FP16 is rejected at runtime).
- **Group alignment**: Projections whose last dimension is not a multiple of the group width raise instead of padding.
- **Model coverage**: `torchao` is registered for `linear/standard` only. Models that also bind `linear/grouped` (such as DeepSeek-V4 `o_a_proj`) cannot select `linear_implementation: torchao` globally.
- **Activations**: Quantizing `gated_mlp` rows support `silu`, `swish`, `gelu`, and `gelu_pytorch_tanh` (with optional `swiglu_limit` clamping in model dtype) on the `qat` and `torchao` rows; `deepgemm` is narrower and serves only `silu` / `swish`, because it fuses the activation into its FP8 kernel. Unsupported activations raise instead of silently training unquantized.
- **Per-tensor `amax` (`nvfp4`)**: Computed over the rank-local activation tensor, so token packing, batch size, or sequence-parallel sharding can slightly shift the per-tensor scale.
- **Hardware**: CPU and CUDA SM80+ (native BF16 required for distributed CUDA training, enforced by `ops/qat/_hardware.reject_qat_without_native_bf16`). NPU and MLU reject `torchao` at config-parse time.
- **`torch.compile`**: `mxfp4` uses `float8_e8m0fnu` scales and is refused by `torch_compile`. `nvfp4` uses `float8_e4m3fn` scales (Inductor fails on pre-SM89 GPUs; on SM89 compiled vs eager can differ by ~0.5% of elements / ~1.2% relative L2, while SM120 is bit-identical).

---

## Blockwise QAT and DeepGEMM MoE

For models with MoE experts and stored KV/indexer caches (such as DeepSeek-V4):

- **TileLang `qat`** (`linear`, `gated_mlp`, `moe_experts`) applies blockwise
  fake quantization (1x128 activation blocks, 128x128 FP8 weight tiles or
  1x32 FP4 expert groups) on NVIDIA SM90+ with `tilelang`.
- **`kv_round_implementation: triton`** rounds stored KV / indexer activations
  (SM89+); `none` disables rounding.
- **`moe_implementation: deepgemm`** runs **native FP8** grouped GEMMs
  (forward, dgrad, wgrad) on Hopper SM90 / Blackwell SM100. Today `deepgemm`
  supports `dtype: fp8` only; requesting another `dtype` raises `ValueError`.
  It composes cleanly with `qat` or `torchao` on `linear_implementation` and
  `gated_mlp_implementation`, because those are separate GEMMs on separate
  fields. The same `deepgemm` row is also available on `linear_implementation`
  (`standard` and `grouped`) and `gated_mlp_implementation` (`standard`), so the
  attention projections and the shared expert can run native FP8 too rather than
  being limited to fake quantization.

See [`configs/text/deepseek_v4_qat.yaml`](../../configs/text/deepseek_v4_qat.yaml)
for an all-QAT configuration and [Op Selection](ops.md) / [Parallelism & Training Features](parallelism.md)
for DeepGEMM requirements, `expert_fsdp_shard_dim`, and optional
`low_precision_all_gather: [fp8]` (or `[auto]`; requires FSDP2, BF16 mixed precision, no CPU offload, and is incompatible with `torch.compile`).

---

## Per-Site Mixed-Precision `overrides`

Any of the four low-precision fields (`linear_implementation`,
`gated_mlp_implementation`, `moe_implementation`, `kv_round_implementation`)
accepts a mapping with `overrides` to run selected layers or projections on a
different row or kwargs (later rules win; `site` is matched with
`re.fullmatch`).

See [Op Selection](ops.md)
and the complete example in
[`configs/text/deepseek_v4_mixed_precision.yaml`](../../configs/text/deepseek_v4_mixed_precision.yaml).

---

## Distributed Behaviour, LoRA, and Checkpoints

- **FSDP2 / HSDP (decoder-layer wrapping)**: Supported. FSDP2 all-gathers each
  block's parameters before forward so quantizing rows see whole rank-local
  tensors. Activation DTensors may shard only non-quantized dimensions; stacked
  expert weights may use `Replicate` or `Shard(0)`. Sharded 2D weights are refused.
  The `torch_npu` projections require local tensors for all operands and
  reject DTensor inputs, weights and biases, including replicated ones.
- **`basic_modules: [Linear]` (per-projection wrapping)**: Not supported with
  `torchao`, `torch_npu` or `qat` (`FSDPLinear` subclasses cannot have their weights read
  directly); use `eager` (or per-site `overrides`) for those layers.
- **Sequence / context parallel & CPU offload**: Supported (see the `nvfp4`
  rank-local `amax` note above). Optional tensorwise FP8 and MXFP8 AllGather require master
  shards on the accelerator.
- **LoRA**: Quantizing rows (`torchao`, `torch_npu`, `qat`, `deepgemm`) read base weights
  directly and refuse LoRA-wrapped projections (`LoraLinear` / MoE-LoRA) rather
  than silently bypassing adapters. Use `eager` (or `liger_kernel` for
  `gated_mlp`, `fused_triton` for MoE) on adapted layers, or exclude them via
  per-site `overrides`.
- **Checkpoints & resume**: Weight names and formats are unchanged, so DCP
  resume and HF safetensors export/reload work out of the box (exported weights
  are standard floating-point, not packed FP8/FP4). **Always re-specify your
  `ops_implementation` fields on resume**, as the trainer's `OpsImplementationConfig`
  takes precedence over the checkpoint's `config.json`.

---

## Tests and CI Coverage

Config round-tripping, per-site handle resolution, lazy-import guards,
shape/recipe validation, hardware checks, and missing/mismatched-torchao errors
run on CPU without `torchao`. GPU tests (native `aten::_scaled_mm`, FSDP2
training, DCP resume, HF export, rollout weight-code parity) require the `float8` extra and skip when
`torchao` is absent:

```bash
uv sync --locked --extra gpu --extra float8 --dev
pytest tests/models/test_low_precision_training.py tests/models/test_qat_fsdp.py tests/models/test_low_precision_fsdp.py \
  tests/ops/linear/ tests/ops/gated_mlp/ tests/models/transformers/qwen/test_qwen3.py -q
```
