# Op Selection in VeOmni

VeOmni selects implementations for attention, RMSNorm, RoPE, gated MLP, MoE,
cross-entropy, load-balancing loss, GatedDeltaNet ops, DSA, mHC, and Qwen4-Exp QSA through
`OpsImplementationConfig`. Modeling constructs instance-local `VeomniOp`
handles. There is no process-global bind and no silent eager fallback after
an optimized row is selected.

Quantization-aware training is not a separate recipe. Each family that can round
its operands owns a `qat` row, and stored KV/indexer activations round through the
`kv_round` family. Selecting them is independent per family, so a run can quantize
only the GEMMs, only the stored activations, or both.

## Quick Reference

Every configurable op lives under `model.ops_implementation.*` in YAML and
maps to a field on `OpsImplementationConfig` (`veomni/arguments/arguments_types.py`).
If a field is not in this table, it is not an op-selection knob.

| Op | Config field | Available values | Default | Selection time |
|--------|-------------|------------------|---------|----------------|
| Attention | `attn_implementation` | `eager`, `sdpa`, `flash_attention_2`, `flash_attention_3`, `flash_attention_4`, `flex_attention`, `aiter`, `magi_attention`, `sage_attention`, `native-sparse` | `"flash_attention_2"` | Config `__post_init__` rewrite + model `__init__` via `VeomniOp("attention", "standard", config.ops_config.attn_implementation)` stored on the attention module |
| DSA indexer | `dsa_indexer_implementation` | `eager`, `cudnn` (GLM-DSA), `tilelang` (DeepSeek-V4), `cann` (DeepSeek-V4) | `"eager"` | Model `__init__` via an instance-local `VeomniOp` |
| DSA attention | `dsa_attention_implementation` | `eager`, `flashmla_cudnn` (GLM-DSA), `tilelang` (DeepSeek-V4), `triton` (DeepSeek-V4), `cann` (DeepSeek-V4) | `"eager"` | Model `__init__` via an instance-local `VeomniOp` |
| mHC | `mhc_implementation` | `eager`, `tilelang` (DeepSeek-V4, SM90+), `cann` (DeepSeek-V4, Ascend) | `"eager"` | Model `__init__` via three instance-local `VeomniOp`s (`pre`, `post`, `head`) |
| QSA attention | `qsa_attention_implementation` | `eager`, `tilelang` (Qwen4-Exp, NVIDIA CUDA), `torch_npu` (Qwen4-Exp, Ascend NPU) | `"eager"` | Model `__init__` via an instance-local `VeomniOp` |
| QSA indexer | `qsa_indexer_implementation` | `eager` | `"eager"` | Model `__init__` via an instance-local `VeomniOp` on the QSA indexer |
| MiniMax sparse attention | `minimax_sparse_attention_implementation` | `eager`, `torch_npu` | NPU: `torch_npu`; otherwise: `eager` | Sparse layers bind `minimax_sparse_indexer/standard` for block selection and `minimax_sparse_attention/standard` for attention. Explicit `eager` uses PyTorch on every device. |
| Cross-entropy loss | `cross_entropy_loss_implementation` | `eager`, `liger_kernel`, `chunk_loss` | `"liger_kernel"` (GPU, MLU), `"chunk_loss"` (NPU) | Model `__init__` via an instance-local `VeomniOp` |
| RMSNorm | `rms_norm_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` (per-model; DeepSeek-V3) | `"liger_kernel"` (GPU, MLU), `"torch_npu"` (NPU) | Model `__init__` via an instance-local `VeomniOp` |
| Gated MLP | `gated_mlp_implementation` | `eager`, `liger_kernel`, `qat` (`dtype=fp8`, SM90+ or ROCm gfx942/gfx950), `torchao` (`dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`), `deepgemm` (native FP8 GEMM, `dtype=fp8`, SM90/SM100) | `"liger_kernel"` (GPU, MLU), `"eager"` (NPU) | Model `__init__` via an instance-local `VeomniOp`. The activation is a **call argument** (`activation=config.hidden_act`), so a `gelu` model quantizes like a `silu` one; `liger_kernel` computes SiLU only on the `standard` variant and is skipped for anything else (the `geglu` variant is not selectable here; Gemma3 binds it in code, and there `liger_kernel` computes GELU-tanh) |
| Dense projection | `linear_implementation` | `eager`, `qat` (`dtype=fp8`, SM90+ or ROCm gfx942/gfx950), `torchao` (`dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`, `standard` only), `deepgemm` (native FP8 GEMM, `dtype=fp8`, SM90/SM100) | `"eager"` | Model `__init__` via an instance-local `VeomniOp` (`standard` and `grouped` variants). Consumers: DeepSeek-V4 (`standard` + `grouped`), Qwen3 (`standard`), and Llama (`standard`) |
| KV / indexer storage round | `kv_round_implementation` | `none`, `eager`, `triton` (NVIDIA SM89+; `fp4` is NVIDIA-only, `standard` / `deepseek_v4` also cover ROCm) | `"none"`; there is no host default | Model `__init__` via an instance-local `VeomniOp` on the variant that owns its geometry *and* element format: `deepseek_v4` fixes the model's two FP8 geometries, `fp4` stores E2M1, and `standard` is model-agnostic and takes them as call arguments. **DeepSeek-V4 is the only consumer** |
| Rotary embedding | `rotary_pos_emb_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` (per-model; DeepSeek-V3, DeepSeek-V4, Wan) | `"liger_kernel"` (GPU, MLU), `"torch_npu"` (NPU) | Model `__init__` via an instance-local `VeomniOp` |
| Vision-layout full rotary embedding | `rotary_pos_emb_vision_implementation` | `eager`, `torch_npu` | `"eager"` | Same `rope/full` op with an independent model-side implementation choice |
| Gated RMSNorm | `rms_norm_gated_implementation` | `eager`, `fla`, `torch_npu` | `"fla"` (GPU) | Qwen3.5 model `__init__` via an instance-local `VeomniOp` |
| Causal Conv1D | `causal_conv1d_implementation` | `eager`, `fla`, `triton` | `"fla"` (GPU) | Qwen3.5 model `__init__` via an instance-local `VeomniOp` |
| Gated delta rule | `chunk_gated_delta_rule_implementation` | `eager`, `fla`, `flash_qla` (SM90), `triton`, `fla_npu` | `"fla"` (GPU) | Qwen3.5 model `__init__` via an instance-local `VeomniOp` |
| Kimi K3 chunked KDA | `chunk_kda_implementation` | `eager`, `ascendc` (Ascend NPU), `fla` (CUDA) | `"ascendc"` (NPU), `"eager"` (GPU) | Kimi K3 model `__init__` via an instance-local `VeomniOp`; `eager` is the `chunk_kda_naive` reference, `ascendc` runs guarded routing (SHA-pinned chunk indices, version assertions), `fla` refuses builds without the K3 gating contract |
| Kimi K3 SituGLU | `situ_and_mul_implementation` | `eager`, `triton` (Triton-Ascend) | `"triton"` (NPU), `"eager"` (GPU) | Kimi K3 model `__init__` via an instance-local `VeomniOp`; the `eager` fp32 core is shared by the MoE expert loops |
| Load-balancing loss | `load_balancing_loss_implementation` | `eager`, `triton` (GPU) | `"triton"` (GPU), `"eager"` (NPU) | Model `__init__` via an instance-local `VeomniOp` |
| MoE experts | `moe_implementation` | `eager`, `fused_triton`, `fused_quack` (SM90+), `qat` (`dtype=fp8` on SM90+/ROCm; `dtype=fp4` on SM90+), `deepgemm` (native FP8 GEMM, `dtype=fp8`, SM90/SM100), `fused_npu`, `fused_mlu` | `"fused_triton"` (GPU), `"fused_npu"` (NPU), `fused_mlu` (MLU) | Model `__init__` via an instance-local `VeomniOp` |

### Quantization is chosen per op, not as a recipe

Every family that can round its operands owns a `qat` row, and each is selected on
its own field. There is no recipe name to switch on and no requirement that the
selections agree: one run can fake-quantize the dense projections while the routed
experts stay in the model dtype, or round the stored KV while every GEMM runs
full precision. Any subset is valid, and the resulting numerics are simply the
subset's.

That independence is the point. A deployment kernel rounds whatever that kernel
rounds, and the model's families are usually on different paths — the attention
projections, the shared expert's gated MLP, the routed experts and the KV cache are
four different kernels in inference, with four different granularities. Binding
them to one switch forces a training run to simulate rounding it does not have.

The geometry is independent too, at two levels.

**Across rows:** every row carries its own keyword argument with its own default,
so the three GEMM families and the storage round trip can each run a different
width in the same job. Nothing links them: `linear` at 128 and `kv_round` at 64 is
an ordinary combination.

**Across call sites of one row:** the argument travels with the call, not with the
implementation name, so one model can round the same row differently in different
places. DeepSeek-V4 does exactly that: a stored KV entry passes
`rope_features=qk_rope_head_dim`, which selects 64-wide groups over the NoPE prefix
and leaves the RoPE tail in the model dtype, while an indexer activation passes
`rope_features=None` and rounds its whole head in 128-wide groups — both through the
same `kv_round`/`deepseek_v4` row. The variant owns the two geometries, so the
numbers live in one place and neither call site repeats them; a row named after a
width would have needed a second row for the second site without changing what the
kernel does.

| Argument | Row | What it selects |
| --- | --- | --- |
| `block_size` | `linear`, `gated_mlp`, `moe_experts` (`qat`) | Channels sharing one scale. One number drives **both** operands: the `1 x block_size` activation blocks and the square `block_size x block_size` weight tiles |
| `block_size` | `kv_round` (`standard`) | Group width over the last dimension |
| `quant_features` | `kv_round` (`standard`) | How many leading channels to round, so a call can stop partway through the last dimension |
| `rope_features` | `kv_round` (`deepseek_v4`) | Which of the model's two geometries applies: pass the trailing RoPE channels for a KV entry, or `None` to round a whole indexer head |
| `expert_dtype` | `moe_experts` (`qat`) | `fp8` tiles or `fp4` groups, following the checkpoint |

One limitation worth stating plainly: on the GEMM rows a single `block_size` sets
the activation block *and* the weight tile, because the deployment recipe ties them
(the FP8 GEMM indexes a weight's scale by the same block counter as the
activation's). A recipe that used different widths for the two operands would need
the row to take them separately; none does today.

[Low-precision training](../usage/low_precision_training.md) lives on the same `torchao` row
(`dtype: fp8`, with `recipe: tensorwise|rowwise|rowwise_with_gw_hp` and
`emulated: false` by default). It calls torchao's functional
`matmul_with_hp_or_float8_args` directly from plain `nn.Linear` weights without
swapping modules or adding float8 hooks to `mixed_precision` or trainers.

These arguments are **not** `model.ops_implementation` fields. They are parameters
of the registered row, resolved at the call site, so changing one is a modeling
change rather than a config change. What the config decides is *which row runs*.

The `linear` rows take the projection **module** rather than a weight tensor, so a
model writes `self.veomni_q_a_proj(self.q_a_proj, x)`. Whether a projection can be
driven by its weight, or has to run its own `forward`, is decided once inside the
family (`veomni/ops/kernels/linear/_module.py`). Adapters are why: a `LoraLinear`
keeps the real layer at `base_layer` and owns no `weight`, so a weight-taking call
site would break the moment someone attached an adapter. A reference row calls the
wrapped module; a quantizing row refuses rather than training at full precision
under a config that claimed otherwise.

Selecting every family is a legitimate configuration — it makes training see
exactly what an FP8 deployment computes — and `configs/text/deepseek_v4_qat.yaml`
is that example:

```yaml
ops_implementation:
  linear_implementation: qat          # attention and indexer projections
  gated_mlp_implementation: qat      # the shared expert's fused gated MLP
  moe_implementation: qat             # routed experts, per the checkpoint's expert_dtype
  kv_round_implementation: triton     # stored KV and indexer logits
```

Leaving any of them at its reference row trains that family in the model dtype.
`kv_round_implementation` is the one field with an explicit `none` value, because
its reference row rounds: every other family spells "off" as `eager`, which there
already does nothing. Registering `none` as a row rather than asking callers to skip
a missing handle keeps the field shaped like the rest — the model always builds its
handle and the row decides. The variant is `deepseek_v4` whenever a model selects
this row: the model names its own variant, and the config only chooses the
implementation.

One thing is rejected rather than run: a row's hardware and package `requires` are
checked when its handle is built, so an unavailable selection raises instead of
falling back to `eager`.

A second rejection covers the paths a row cannot serve. A fake-quantizing row reads
the weights it is handed, so a branch that bypasses it would train at full precision
while the config still said QAT. Two of them refuse instead of falling through:

- **A projection that is not an exact `nn.Linear`** is refused by
  `gated_mlp._module.render`: a projection wrapped after construction (LoRA keeps
  the base weights at `base_layer`, so there is no `weight`), or an `nn.Linear`
  subclass such as `FSDPLinear` from FSDP2 `basic_modules`, whose own forward
  unshards or computes extra math.
- **Expert LoRA on a quantizing experts row** is refused by `_moe_lora_op`,
  because no adapter forward would quantize the base weights.

Only quantizing rows are affected — every reference row keeps its fallback.

### The activation travels with the call

The gated-MLP rows take the activation as an argument, so a model's `hidden_act`
decides what its MLP computes whether or not the row quantizes. `veomni/ops/activation.py`
serves a fixed set of four, delegating to transformers' own implementation of each.
`gelu` and `gelu_pytorch_tanh` are *different* functions, so they are not normalized
onto one formula. SiLU keeps its ATen
spelling so the quantizing row reuses `eager`'s gradient bit for bit.

| Name | Why it is in the set |
| --- | --- |
| `silu`, `swish` | what every model in the repository actually passes today; `swish` is HF's own alias for `silu` |
| `gelu` | the exact-erf form, the most likely hand-edited value |
| `gelu_pytorch_tanh` | the tanh approximation Gemma uses; distinct from `gelu`, and the only GELU form `aten.gelu_backward` reproduces bit for bit |

The set is explicit rather than derived from `ACT2FN`. Deriving means every
activation transformers ships becomes a capability claimed here, and most of
`ACT2FN` has no configuration in this repository to exercise it — including `mish`,
whose fused ATen backward cannot be reproduced by any decomposed derivative
(1.56e-2 absolute on ~25% of elements in bf16).

A name outside the set is not an error for the reference row: `eager` runs the
model's projection modules and calls the block's own `act_fn`, which is the
expression the model used before this family existed and is exact for any
activation. A *quantizing* row refuses instead, because falling back there would
train at full precision under a config that claimed otherwise.

A row takes the **MLP module**, not six weight tensors, so a model's forward is a
single handle call with no branch. The row decides for itself how to run the block:
`gated_mlp._module.render` returns either the six weight tensors (when all three
projections are exact `nn.Linear` and the row serves the activation) or the three
projection modules. A row that has to fall back to the modules runs them through
their own `forward`, which is the path the model took before this family existed.
Row support is part of the row's contract, and the checks below are about the
**`standard`** variant. `geglu` is a fixed-function variant: it computes
`gelu_pytorch_tanh` and takes `activation=` only to recognise when it is the wrong
row, falling back to the block's `act_fn` for anything else. It registers no
quantizing row, so the "refuses instead of falling back" rules do not apply to it.

| Row (`standard`) | Activations | When it cannot serve the call |
| --- | --- | --- |
| `eager` | the four names, plus anything else resolved through `ACT2FN` | never — it is the reference |
| `qat`, `torchao` | the four names | raises, because a fallback would train at full precision |
| `deepgemm` | `silu` / `swish` only (fused into its FP8 kernel) | raises, for the same reason |
| `liger_kernel` | SiLU only (Liger's `swiglu_forward`) | runs the projection modules instead |

The refusal is a **forward-time** decision, inside `render` — not a config-layer or
handle-construction check. A handle is built at `__init__`, where the selection is
still legal; only running the row knows whether it can serve the activation.

`liger_kernel` is the GPU default, so this matters in practice: a `gelu` model on
GPU would otherwise reach a SiLU-only kernel and fail on its first forward. It is
skipped, not entered. A quantizing row has no such option -- falling back would
train at full precision under a config that says otherwise -- so it raises, and
the error names `eager` as the way to keep the fallback.

The routed experts take the same argument, so a non-SiLU model keeps its activation
there too. Where it is evaluated depends on the row, and so does what happens when
the row cannot serve it:

| Row | Activation evaluated | A name it cannot serve |
| --- | --- | --- |
| `fused_triton`, `eager` | between the GEMMs | runs it — both resolve a name outside `activation.py` through `ACT2FN`, the table the model built its own `act_fn` from |
| `qat` | between the GEMMs | refuses — a fallback would train at full precision |
| `fused_quack`, `fused_npu`, `fused_mlu` | inside the kernel (SiLU only) | delegates to `eager`; these rows do bf16 math, so nothing is lost |
| `deepgemm` | inside the FP8 kernel (SiLU only) | refuses — delegating would skip the FP8 GEMMs |

The two dense families follow the same rule, with one addition: `deepgemm` there
declares `{silu, swish}` in `gated_mlp._module.ROW_ACTIVATIONS` rather than relying
on a default, because its Triton kernel fuses `aten.silu` in both directions. A row
missing from that map is held to `eager`'s behaviour, which would claim the row can
compute anything.

`fused_triton` and `qat` own a hand-written `autograd.Function` whose `forward` runs
under `no_grad`, which is why the derivative is explicit there.

There is no cross-family conflict to reject. `deepgemm` and `qat` are two values of
the same `*_implementation` field -- on `moe_implementation`, on
`linear_implementation`, and on `gated_mlp_implementation` -- so one GEMM cannot be
rounded twice. Across families nothing links them: pairing DeepGEMM experts with
`qat` dense projections is a valid recipe, because the routed-expert kernel takes
the experts' merged slab and the dense families are separate GEMMs with their own
fields.

torchao-backed formats register as further rows on the same families, on top of
this mechanism. Their rows are added by the PRs that own those formats.

**The nine general-purpose op fields default per host.** They default to
`None`, and config `__post_init__` fills each unset field from the host table.
`kv_round_implementation` is the exception: `None` there means *off*, not
"use the host default", so an unset field never turns storage rounding on.
On Ascend NPU, unset fields resolve to `torch_npu` for RMSNorm, rotary embedding and
its vision-layout selection; to `chunk_loss` for cross-entropy; to `fused_npu`
for MoE; and to `eager` for gated MLP, dense projection and load-balancing loss. Explicit
values are never rewritten, so an explicit GPU value such as `liger_kernel` or
`fused_triton` raises on NPU. Qwen3.5's three GatedDeltaNet fields are
model-specific and are not in the host table. Their `fla` default also registers on Ascend NPU. Set
them to their Ascend values to use the vendored Ascend kernels instead, not to
`eager`, because the causal-convolution and gated-delta-rule `eager` fallbacks
do not support dynamic-batch `cu_seqlens`.

**No implementation is named for the `npu` device.** An implementation name
says what a row calls, so an Ascend row is `torch_npu`, `triton` for vendored
Triton-Ascend, `cann` for `cann_ops_transformer`, or `fla_npu`. PyTorch math
that merely runs on NPU is `eager`. MoE keeps `fused_npu`, in line with the
other `fused_*` group-gemm backends. The
`unweighted` RMSNorm variant (Flux, LTX-2.3, DeepSeek-V4) supports only `eager`
on NPU. Leave `rms_norm_implementation` unset or select `eager`; explicit
`torch_npu` (including the deprecated `npu` alias) fails at module construction.
Any variant without a row for the selected value fails and lists its registered
implementations.

**MLU `liger_kernel` rows require the Cambricon liger build.** `rms_norm`,
`rope`, `gated_mlp`, and `cross_entropy_loss` register `liger_kernel`
rows for the `mlu` device that reuse the CUDA adapters — the
Cambricon fork keeps the upstream `liger_kernel.ops.*` API over MLU backends.
These rows use `MluKernelRequirement` for device matching and declare
`requires=("liger_kernel",)`. The registry additionally checks the
fork's `__mlu_version__` marker (`is_liger_kernel_mlu_available()`), so
upstream GPU liger installed on an MLU host neither becomes the unset-field
default nor passes an explicit selection.

The general per-op fields are typed as plain `str` (not `Literal`), so
third-party backends can call `register_op(...)` without modifying
`OpsImplementationConfig`.

Renamed values such as `veomni_*_with_sp`, `moe_implementation: fused`, and the
former `npu` implementation names still parse with a deprecation warning; see the deprecated-values table in
[Arguments](../usage/arguments.md#deprecated-values).

---

### Choosing different rows per site

A family field names a row for the whole model. Some deployments need less than
that: the first ten layers in the model dtype because the kernel does not cover
them, the routed experts quantized while the shared expert is not. Those are
per-*site* decisions, and a family field may be written as a mapping to express
them:

```yaml
linear_implementation:
  name: qat                     # default row for every site
  overrides:
    - site: 'layers\.0\..*'     # keep layer 0 in BF16
      name: eager
```

See [`configs/text/deepseek_v4_mixed_precision.yaml`](../../configs/text/deepseek_v4_mixed_precision.yaml)
for a complete standalone override example. A bare string stays valid and means
one row everywhere, which is what every existing config and checkpoint records.

**The row selects the kernel and `dtype` selects the format.** The `qat` rows use
TileLang on NVIDIA and Triton on supported AMD GPUs; they fake-quantize dense
projections to `fp8` and routed experts to `fp8` or `fp4` (FP4 remains NVIDIA-only).
For dense projections, `torchao` provides `fp8` and `mxfp8` GEMMs
and `nvfp4` and `mxfp4` fake quantization. The `deepgemm` row runs native
`fp8` GEMMs. To keep a site in the model dtype, select a reference row such
as `eager` in its override.

**The `emulated` argument selects the execution mode.** On the `torchao` row,
`fp8` and `mxfp8` default to native GEMMs. Set `emulated: true` to run their
emulated arithmetic. The FP4 formats (`nvfp4` and `mxfp4`) default to fake quantization.

```yaml
linear_implementation:
  name: torchao
  kwargs: {dtype: fp8, recipe: rowwise}       # native aten::_scaled_mm on SM89+
```

```yaml
linear_implementation:
  name: torchao
  kwargs: {dtype: nvfp4, emulated: true}      # round, then multiply in the model dtype
```

**`kwargs` semantics.** When an override keeps the same row (`name` omitted or
unchanged), its `kwargs` merge over the enclosing block's `kwargs`. When an
override switches `name` to a different row (for example `qat` -> `eager`), the
previous row's `kwargs` are cleared so unrelated arguments do not leak into the
new row. Config `kwargs` take precedence over call-site defaults supplied by the
modeling.

**Override semantics.** Only the keys a rule writes change; everything else is
inherited from the enclosing block. Later rules win over earlier ones, which is why
the broad rule goes first and the narrow exception after it. `site` is matched with
`re.fullmatch`, so `layers\.0\.mlp` does not match `layers.10.mlp`.

**Sites are chosen by the model.** A model publishes its own strings and passes one
when it builds a handle; the string is consumed at construction and not retained.
The resolved row *and* its arguments form the intern key, so two sites that resolve
to the same row with the same arguments still share one handle, while two sites
that need different arguments do not. DeepSeek-V4 publishes:

```
layers.<i>.q_a_proj    layers.<i>.q_b_proj    layers.<i>.kv_proj
layers.<i>.o_a_proj    layers.<i>.o_b_proj
layers.<i>.mlp         the shared expert
layers.<i>.experts     the routed experts
layers.<i>.window_kv   the main attention's stored KV
layers.<i>.hca_kv      the heavily-compressed attention's stored KV
layers.<i>.csa_kv      the compressed-sparse attention's stored KV
layers.<i>.indexer     the indexer's stored activations
layers.<i>.indexer_q_b_proj
mtp.0.main_proj        the first DSpark stage's main-state projection
```

`layers.<i>` includes both backbone layers and DSpark stages; DSpark indices
continue after `num_hidden_layers`.

Projections that do not go through a site-tagged `VeomniOp` (such as plain
`nn.Linear` router/compressor layers, or models that publish no sites) are
unaffected by `overrides`, and regexes that match no published site are simply
unused.

**`kv_round` also accepts per-site overrides.** It rounds *stored* tensors rather
than GEMM operands, so it has no format/dtype argument — `none` / `eager` /
`triton` is the whole space — and per-site overrides let a model enable or
disable rounding selectively across `window_kv`, `hca_kv`, `csa_kv`, and
`indexer`.

---

### Loading a config written before the per-family rows

Temporary. New saves never produce this shape, and the migration in
`veomni/models/legacy_qat_selections.py` will be removed.

A model config records whatever ops fields existed when it was written, so a
checkpoint exported before this refactor still carries `qat_implementation`.
`_resolve_ops()` translates it before validation — one choke point every path
reaches, so `from_pretrained`, a re-save and a caller override all behave alike.

| Retired value | Becomes |
|---|---|
| `qat_implementation: none` | *(dropped)* — "train in the model dtype" is an unset field today, so nothing else changes. This covers essentially every published checkpoint, because `none` was the default |
| `qat_implementation: fp8_blockwise` | `ValueError` naming the replacement fields. It cannot translate here: which rows apply depends on the model's families, and a Qwen3 checkpoint has neither routed experts nor a KV cache |

Select a quantized run explicitly instead:

```yaml
ops_implementation:
  linear_implementation: qat
  gated_mlp_implementation: qat
  moe_implementation: qat
  kv_round_implementation: triton
```

To drop the compatibility, delete `veomni/models/legacy_qat_selections.py` and the
one import in `configuration_base._resolve_ops` (search for
`legacy_qat_selections`). An old config then fails to load instead of migrating.

## Lifecycle Overview

```
import veomni                                 # (1) import time
  └─ import veomni.ops
       └─ apply_ops_patch()
            └─ apply_veomni_attention_patch()
                 ├─ register veomni_* names on ALL_ATTENTION_FUNCTIONS
                 └─ register matching mask builders

OpsImplementationConfig.__post_init__()       # (2) config parse time
  ├─ validate model-agnostic device/backend compatibility
  └─ rewrite public attn names to veomni_* adapters

VeOmniModelRuntime._build_model()             # (3) model build time
  └─ models.build_foundation_model(..., ops_implementation=ops)
       ├─ config._apply_ops_overrides(ops_implementation=ops)
       └─ model init + weight loading
            ├─ patched modules construct local VeomniOp handles from config.ops_config
            ├─ registry validates row hardware + optional packages
            ├─ VeomniOp("attention", "standard", config.ops_config.attn_implementation)
            ├─ self.veomni_ce = VeomniOp("cross_entropy_loss", ...)
            ├─ self.loss_function = partial(ForCausalLMLoss, op=self.veomni_ce)
            └─ RMSNorm / RoPE / gated MLP / MoE / DSA / mHC bind local handles

model.forward()                               # (4) runtime
  ├─ attention: self.veomni_attn -> registered attention row
  ├─ loss: self.loss_function(...) -> model helper -> instance-local VeomniOp
  ├─ RMSNorm / RoPE / gated MLP: instance-local VeomniOp
  ├─ mHC: instance-local VeomniOp handles (pre / post / head)
  └─ MoE: instance-local VeomniOp("moe_experts", variant, impl)
```

**No global loss mutation.** The current `models` stack does not replace
Transformers' `LOSS_MAPPING`. Each model resolves its configured CE row once,
stores an instance-local `VeomniOp`, and binds that handle to the model
helper with `functools.partial`; there is no per-forward implementation lookup.

**Ownership.** `models.build_foundation_model` attaches the supplied
`ops_implementation` onto the model `PretrainedConfig` (exposed as
`config.ops_config`) before constructing the model. Callers that provide neither
an explicit `ops_implementation` nor a `PretrainedConfig` with `ops_implementation`
populated receive `ValueError`; there is no silent all-eager fallback.

---

Configuration lifecycle, recursive HF adapters, override precedence, and model
entry-point contracts are documented in [Module-level configuration](module_config.md).
Importing VeOmni does not modify HF's `PretrainedConfig` methods. The
`ops_implementation` dictionary is the only attention selection state;
`_attn_implementation` and HF's private attention accessor read that dictionary.

## 1. Attention

### Config

```yaml
model:
  ops_implementation:
    attn_implementation: flash_attention_2    # default
```

**Field:** `OpsImplementationConfig.attn_implementation`

### Available implementations

| Public value | Implementation | Sequence Parallel | Requirements |
|-------|--------|:-:|---|
| `eager` | Pure-PyTorch `veomni_eager` (`standard/eager.py`) | Yes after rewrite to `veomni_eager` | — |
| `sdpa` | `F.scaled_dot_product_attention` | Yes after rewrite to `veomni_sdpa` | — |
| `flash_attention_2` | Flash Attention v2 | Yes after rewrite | `flash-attn` |
| `flash_attention_3` | Flash Attention v3 | Yes after rewrite | `flash-attn-interface` |
| `flash_attention_4` | Flash Attention v4 | Yes after rewrite | `flash-attn.cute` |
| `flex_attention` | PyTorch FlexAttention | Yes after rewrite | NVIDIA GPU; native `BlockMask`; SM90+ uses FA4 when available, otherwise Triton |
| `aiter` | AMD AITER FMHA-v3 | Yes after rewrite | AMD ROCm; `aiter` |
| `magi_attention` | MagiAttention FFA | Yes after rewrite | `--extra magi`; NVIDIA SM100+; model-provided `MagiAttentionMask` |
| `sage_attention` | SageAttention | Yes after rewrite | `sageattention` |
| `native-sparse` | Sparse attention | No | — |

When `MODELING_BACKEND=veomni` (the default), `__post_init__` rewrites these
public values to VeOmni adapters:

| Public value | VeOmni registry name |
|---|---|
| `flash_attention_2` | `veomni_flash_attention_2` |
| `flash_attention_3` | `veomni_flash_attention_3` |
| `flash_attention_4` | `veomni_flash_attention_4` |
| `flex_attention` | `veomni_flex_attention` |
| `aiter` | `veomni_flash_attention_aiter` |
| `magi_attention` | `veomni_magi_attention` |
| `sage_attention` | `veomni_sage_attention` |
| `sdpa` | `veomni_sdpa` |
| `eager` | `veomni_eager` |

`apply_veomni_attention_patch()` registers those names and matching mask
builders on Transformers' `ALL_ATTENTION_FUNCTIONS` /
`ALL_MASK_ATTENTION_FUNCTIONS`. Patched modeling constructs
`VeomniOp("attention", "standard", config.ops_config.attn_implementation)` in
`__init__` (or `modify_init`) and stores `self.veomni_attn`. `forward` calls
that handle. The registered row looks up the same Transformers interface.

The AITER adapter requires `MODELING_BACKEND=veomni`. Its row has an explicit
ROCm-only GPU requirement and does not resolve on NVIDIA, Ascend, or MLU. Both
`aiter` and its normalized
`veomni_flash_attention_aiter` name are rejected on Ascend before Transformers
can select its NPU attention path.

The `veomni_eager` row implements pure-PyTorch scaled dot-product attention
(including GQA, softcap, sliding window, attention sinks `s_aux`, additive
`position_bias`, packed-sequence splitting, and Ulysses SP exchanges) in
`veomni/ops/kernels/attention/standard/eager.py`. Under
`MODELING_BACKEND=veomni`, `eager` normalizes to `veomni_eager` on
`OpsImplementationConfig`, while direct `eager` lookup runs the same
pure-PyTorch kernel locally with `skip_ulysses=True`. Modeling reads
`config.ops_config.attn_implementation` directly. Masked calls with a mask-less
backend use a separate `veomni_sdpa` handle.

FlexAttention requires a model-provided native `BlockMask`; VeOmni does not
construct model-specific visibility. With Ulysses enabled, the mask must be
head-broadcast (`BlockMask.shape[1] == 1`) because rank-local head indices are
not rebased for head-specific masks. See
`docs/transformers_v5/veomni_attention_interface.md` for the full contract.

### Key files

- Config: `veomni/arguments/arguments_types.py` — `OpsImplementationConfig`
- Installation: `veomni/ops/install.py` — `apply_ops_patch()` / `apply_veomni_attention_patch()`
- Plumbing: `veomni/models/auto.py` — `build_foundation_model(ops_implementation=...)`

### Qwen4-Exp QSA

`qsa_indexer_implementation` is `eager`. It selects visible compressed blocks
from ReLU scores. The model still owns the projections, RoPE, packed metadata,
and compressed-row gather.

`qsa_attention_implementation` accepts `eager`, `tilelang`, and `torch_npu`.
`eager` expands the compact token selection into the dense reference path and
remains available across devices; `tilelang` gathers selected K/V rows without
materializing the quadratic score tensor and requires NVIDIA CUDA and BF16
inputs; `torch_npu` prunes per-query-chunk KV intervals with an `int8` scatter
mask and runs `torch_npu.npu_fusion_attention` on Ascend NPUs.

```yaml
model:
  ops_implementation:
    qsa_attention_implementation: torch_npu   # Ascend NPU; use "tilelang" on NVIDIA CUDA
```

Its tensor contract mirrors the compact-index QSA path:

- `query` is `[B, H_q, S, D]`, `key` and `value` are `[B, H_kv, S_kv, D]`,
  and `selected_indices` is `[B, S, K]`. `H_q` must be divisible by `H_kv`,
  and no KV heads are expanded in memory. Query, key, and value must be BF16
  on the same device. Indices are `int32`/`int64` global KV positions. `-1` is
  the only permitted padding or empty-row sentinel; every non-sentinel index
  must remain in `[0, S_kv)`. `K` must be nonzero even when every row is empty.
- The return value is `([B, S, H_q, D], None)`. In `torch_npu`, each query
  block (`query_chunk_size=2048`) builds one contiguous KV interval, aligns its
  bounds to 128 tokens without excluding a selected token, and constructs an
  `int8` scatter mask for that interval. Attention remains dense inside each
  interval; backward rebuilds the interval masks from saved softmax statistics
  (`once_differentiable`), accumulates key/value gradients in FP32, and
  explicitly zeros fully masked query rows and empty-batch KV gradients.
- Both `tilelang` and `torch_npu` raise on an `attention_mask`, have no KV-cache
  path, and fall back to `eager` with a one-time warning when `dropout > 0`.

### DeepSeek V4 DSA and mHC

DeepSeek V4 exposes three independent model-specific selections. The TileLang
indexer and sparse attention backends support packed dynamic batches; the
TileKernels mHC backend replaces the pre/Sinkhorn/collapse, residual post-mix,
and final head collapse through three instance-local `VeomniOp` handles:

```yaml
model:
  ops_implementation:
    dsa_indexer_implementation: tilelang
    dsa_attention_implementation: tilelang
    mhc_implementation: tilelang
```

All three `tilelang` paths require NVIDIA SM90 or later. `mhc_implementation` defaults
to `eager` and never silently falls back after `tilelang` is selected. The mHC
implementation is provided by the `tile-kernels` package.
TileKernels' training path supports forward and backward with BF16 activations
and DeepSeek V4's `hc_mult=4` layout.

On AMD ROCm GPUs, `dsa_attention_implementation: triton` selects the same
DeepSeek-V4 sparse MQA contract. The indexer and mHC remain independent;
the optional indexer-loss teacher still requires both TileLang selections.

The same three fields select `cann` on Ascend, which requires
`cann_ops_transformer`:

```yaml
model:
  ops_implementation:
    dsa_indexer_implementation: cann
    dsa_attention_implementation: cann
    mhc_implementation: cann
```

The `cann` indexer and sparse attention cover unpacked batches and packed
batches whose `position_ids` restart at 0 in every segment, without Ulysses
parallelism or decode. Sparse attention does not implement a padding mask: a call
that carries an `attention_mask` runs in eager, so padded batches work but take
that row. Both also serve context parallelism:
each narrows the replicated compressed/KV buffers to the prefix its local
queries can see and lets the kernel's `kv_len - q_len` row inference number the
shard's queries from their global rows. A packed batch under context
parallelism issues one call per packed sample that intersects the shard, because
the global slices cannot express a local query shard in a single TND call; the
indexer narrows each such sample to its own compressed rows and sparse attention
makes the same split. Sparse attention runs layers that have no compressed rows
in eager. `mhc_implementation: cann` fuses the pre and post kernels and keeps
the final head collapse in eager PyTorch, since CANN has no head kernel.

---

## 2. Cross-Entropy Loss

### Config

```yaml
model:
  ops_implementation:
    cross_entropy_loss_implementation: liger_kernel   # default; set to "chunk_loss" / "eager" on NPU
```

**Field:** `OpsImplementationConfig.cross_entropy_loss_implementation`

### Available implementations

| Value | Implementation | Requirements |
|-------|---------------|---|
| `liger_kernel` | Fused linear + CE raw forward/backward | `liger-kernel` package + CUDA/MLU |
| `chunk_loss` | Chunked `F.linear` + CE with one global denominator | — |
| `eager` | PyTorch `F.linear`/`F.cross_entropy` | — |

All registered rows implement the same token-level `standard` contract:
`(hidden_or_logits, labels, weight, *, ignore_index, num_items_in_batch)`.
An empty weight marks a logits input and is supported by eager; the fused rows
require a projection weight. Causal shifting, sequence-classification label
policy, and SP reduction are outside the op in
`models/loss_utils/cross_entropy_loss.py`, so chunked CE is no longer
causal-only.

On Ascend NPU, `chunk_loss` compacts ignored rows before projection and uses
native FP32 cross-entropy with first-order gradients for supported FP16, BF16,
and FP32 inputs. It uses eager CE for logits bias, per-token loss observation,
compilation, or inputs outside the native kernel contract, such as chunks with
more than 200,000 flattened rows before compaction.

Selecting `liger_kernel` requires that the model's forward pass provide
`hidden_states=` and `weights=self.lm_head.weight` through
`self.loss_function(...)` — the Liger fused linear+CE implementation does the
projection itself and has no full logits tensor to fall back on. VeOmni's
standalone modeling files (`modeling_*.py`) already do this. If a model
whose forward was not patched calls `self.loss_function` without these
kwargs while `cross_entropy_loss_implementation="liger_kernel"`, the Liger
row raises `RuntimeError` with a pointer to the patch pattern — it does
**not** silently fall back to eager. Switch the field to `eager` if the
model cannot be patched.

### Key files

- Registration: `veomni/ops/kernels/loss/__init__.py`
- Implementations: `veomni/ops/kernels/loss/cross_entropy_loss/standard/`
- Model policy: `veomni/models/loss_utils/cross_entropy_loss.py`

### Per-Token Log-Probabilities and Chunked RL / Distillation (`token_logprobs`)

When `ForCausalLMLoss` runs with `return_log_probs=True` (PPO/GRPO log-prob and
entropy recompute, or top-k forward-KL distillation), it delegates to
`chunk_logprobs_function` and `chunk_topk_distill_function` in
`veomni/models/loss_utils/`. The tensor-level chunked `torch.autograd.Function`
kernels (`_ChunkedLinearLogProbs`, `_ChunkedLinearTopkDistill`) live in
`veomni/ops/kernels/loss/token_logprobs/chunked.py`, while the per-token
log-probability step dispatches through the `("token_logprobs", "standard")`
operation family on `OP_REGISTRY`:

| Value | Implementation | Default device | Requirements |
|-------|---------------|----------------|---|
| `flash_attn` | `flash_attn.ops.triton.cross_entropy.cross_entropy_loss` | GPU (`cuda`) | `flash_attn.ops.triton.cross_entropy` on GPU |
| `torch_npu` | `torch_npu.npu_cross_entropy_loss` | Ascend NPU (`npu`) | Ascend NPU |
| `eager` | PyTorch `clamp + log_softmax + gather + where` | CPU / fallback | — |

Selection and fallback semantics:

- **Device defaults (`impl=None`)**: On GPU, automatic selection chooses
  `flash_attn` when `flash_attn.ops.triton.cross_entropy` is available and
  importable, and otherwise falls back to `eager` (including when the package is
  discoverable via `find_spec` but its compiled extension raises `ImportError`
  at runtime). On Ascend NPU, automatic selection chooses `torch_npu` and falls
  back to `eager` if `torch_npu.npu_cross_entropy_loss` is unavailable.
- **CPU tensor behavior**: When `impl=None` and the input tensor is on `"cpu"`,
  `resolve_token_logprobs_op` selects `eager` directly so CPU unit tests and
  host tensors on GPU/NPU machines do not dispatch into accelerator-only
  kernels.
- **Explicit implementation (`impl="flash_attn" | "torch_npu" | "eager"`)**:
  Explicit selection is strict and never falls back. Unmet hardware or package
  requirements raise `RuntimeError` during `OP_REGISTRY` resolution, and broken
  runtime imports raise `ImportError`.

```python
from veomni.models.loss_utils import chunk_logprobs_function, chunk_topk_distill_function
from veomni.ops.kernels.loss.token_logprobs.chunked import resolve_token_logprobs_op

# Direct per-token log-probabilities op handle:
token_logprobs_op = resolve_token_logprobs_op(device_type=logits.device.type)
log_probs = token_logprobs_op(logits, labels, ignore_index=-100)

# Model-facing chunked fused-linear helpers (optional impl or op override):
log_probs, entropy = chunk_logprobs_function(
    hidden_states, weights, labels, chunk_size=1024, impl=None
)
log_probs, entropy, distill, student_mass, teacher_mass = chunk_topk_distill_function(
    hidden_states, weights, labels, teacher_topk_ids, teacher_topk_log_probs, chunk_size=1024, impl=None
)
```

Key files:

- Registration: `veomni/ops/kernels/loss/__init__.py`
- Row implementations: `veomni/ops/kernels/loss/token_logprobs/standard/{eager,flash_attn,torch_npu}.py`
- Chunked autograd kernels: `veomni/ops/kernels/loss/token_logprobs/chunked.py`
- Model-facing policy (SP guard, causal shift, trailing zero pad): `veomni/models/loss_utils/{chunk_logprobs,chunk_topk_distill}.py`

---

## 3. Per-Model Ops (RMSNorm, RoPE, Gated MLP)

Each operation can be independently controlled. These fields are not
Liger-only: they also accept `torch_npu` and model-specific `triton` registry rows
(for example DeepSeek-V3 batch-invariant RMSNorm and deterministic RoPE).

### Config

```yaml
model:
  ops_implementation:
    rms_norm_implementation: liger_kernel       # default; pin to "torch_npu" / "eager" on NPU
    gated_mlp_implementation: liger_kernel     # default; pin to "eager" on NPU (no NPU backend)
    rotary_pos_emb_implementation: liger_kernel # default; pin to "torch_npu" / "eager" on NPU
```

### Available implementations

#### `rms_norm_implementation`

| Value | Implementation | Requirements |
|-------|---------------|---|
| `liger_kernel` | Registered Liger RMSNorm row | `liger-kernel` package |
| `npu` | Registered `torch_npu.npu_rms_norm` row for `standard`, `offset`, and `deepseek_v4`; rejected for `unweighted` | `torch_npu` |
| `triton` | Registered model-specific Triton row (for example DeepSeek-V3 batch-invariant RMSNorm) | `triton` |
| `eager` | Registered PyTorch reference row | — |

Qwen3.5-family `(1 + weight)` RMSNorms use the `offset` variant, which was
named `qwen3_5` in the former `OpSlot` registry. Kernel registrations must use
`variant="offset"`.

#### `rotary_pos_emb_implementation`

| Value | Implementation | Requirements |
|-------|---------------|---|
| `liger_kernel` | Registered Liger RoPE row | `liger-kernel` package |
| `npu` | Registered `torch_npu.npu_rotary_mul` row | `torch_npu` |
| `triton` | Registered model-specific Triton row (DeepSeek-V3 deterministic RoPE, DeepSeek-V4 fused partial-interleaved RoPE, Wan DiT) | `triton` |
| `eager` | Registered PyTorch reference row | — |

#### `gated_mlp_implementation`

| Value | Implementation | Requirements |
|-------|---------------|---|
| `liger_kernel` | Registered Liger SwiGLU row (SiLU only) | `liger-kernel` package |
| `qat` | Registered blockwise FP8 fake-quant row | TileLang on NVIDIA SM90+; Triton on AMD gfx942/gfx950 |
| `torchao` | Registered FP8 and MXFP8 GEMMs and FP4 fake quantization, `dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4` ([Low-Precision Training](../usage/low_precision_training.md)) | `torchao` package |
| `deepgemm` | Real FP8 tensor-core forward, dgrad and wgrad through DeepGEMM (`dtype=fp8` only) | `deep_gemm` + `triton`, NVIDIA SM90 or SM100 |
| `eager` | Registered PyTorch reference row | — |

#### `linear_implementation`

| Value | Implementation | Requirements |
|-------|---------------|---|
| `eager` | Registered row that calls the projection module | — |
| `qat` | Registered blockwise FP8 fake-quant row | TileLang on NVIDIA SM90+; Triton on AMD gfx942/gfx950 |
| `torchao` | Registered FP8 and MXFP8 GEMMs and FP4 fake quantization (`standard` only, `dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`; [Low-Precision Training](../usage/low_precision_training.md)) | `torchao` package |
| `deepgemm` | Real FP8 tensor-core forward, dgrad and wgrad through DeepGEMM (`dtype=fp8` only; `standard` and `grouped`) | `deep_gemm` + `triton`, NVIDIA SM90 or SM100 |

The quantizing rows refuse to run on a projection substituted after
construction (LoRA keeps the base layer at `base_layer` and owns no `weight`):
they raise instead of forwarding the unquantized base, because a graceful
fallback would leave the config claiming quantization-aware training.

### What gets patched

Standalone HF modeling constructs a model-local `VeomniOp` handle and
calls it from the relevant method. Every implementation of a variant shares
that tensor contract. Consumer-specific arguments such as an optional RMSNorm
weight stay on the model side.

| Config field | HF original | VeOmni consume |
|---|---|---|
| `rms_norm_implementation` | `{Model}RMSNorm` | `VeomniOp("rms_norm", variant, impl)` |
| `rotary_pos_emb_implementation` | `apply_rotary_pos_emb` | `VeomniOp("rope", variant, impl)` |
| `gated_mlp_implementation` | `{Model}MLP.forward` | `VeomniOp("gated_mlp", "standard", impl)` |
| `linear_implementation` | `{Model}Attention.q/k/v/o_proj` | `VeomniOp("linear", "standard", impl)` |

The selected registry row determines the callable and validates its hardware
and optional-package requirements when the handle is constructed.

### Models with Liger support

Qwen2, Qwen3, Qwen3-MoE, Qwen2-VL, DeepSeek-V3, DeepSeek-V4, Llama,
Seed-OSS. DeepSeek-V4 supports weighted and unweighted RMSNorm plus a
clamp-preserving Liger silu*mul path for shared experts. Its partial
interleaved RoPE has no Liger or `torch_npu` equivalent, so `liger_kernel` and
`torch_npu` are rejected for `rotary_pos_emb_implementation` on that model; the
supported values are `triton` and `eager`.

### Key files

- Config base class: `veomni/models/configuration_base.py` — `VeOmniPretrainedConfig`, `config.ops_config`
- Unified registry: `veomni/ops/registry.py` — `register_op()`, `resolve_op()`, `VeomniOp`
- Backend registration: `veomni/ops/kernels/{rms_norm,rope,gated_mlp,linear}/__init__.py`
- Model integration: `veomni/models/transformers/{model}/modeling_{model}.py`

---

## 4. Qwen3.5 GatedDeltaNet Ops

Qwen3.5 exposes three additional model-specific op fields. They default to
`fla`, which registers CUDA, MLU, and Ascend NPU rows. To use the vendored
Ascend kernels, select them explicitly:

```yaml
model:
  ops_implementation:
    rms_norm_gated_implementation: torch_npu
    causal_conv1d_implementation: triton
    chunk_gated_delta_rule_implementation: triton
```

| Field | GPU values | NPU value | Eager limitation |
|---|---|---|---|
| `rms_norm_gated_implementation` | `fla` | `fla`, `torch_npu` | HuggingFace reference implementation |
| `causal_conv1d_implementation` | `fla` | `fla`, `triton` | No `cu_seqlens` path |
| `chunk_gated_delta_rule_implementation` | `fla`, `flash_qla` (NVIDIA SM90-SM100) | `fla`, `triton`, `fla_npu` | No `cu_seqlens` path |

The Ascend gated RMSNorm uses `torch_npu`. The Ascend causal Conv1D and gated
delta-rule implementations are vendored MindSpeed-MM Triton kernels named
`triton` and additionally require `triton-ascend`. The gated delta rule has a
second Ascend backend, `fla_npu`, a fused AscendC path called through
`fla_npu.ops.ascendc` that requires a manual `fla_npu` install. Registrations
live in `veomni/ops/kernels/gated_delta_rule/__init__.py`; field defaults and
allowed values are documented by `OpsImplementationConfig`.

---

## 5. Load-Balancing Loss

### Config

```yaml
model:
  ops_implementation:
    load_balancing_loss_implementation: triton   # GPU
    # load_balancing_loss_implementation: eager  # NPU
```

**Field:** `OpsImplementationConfig.load_balancing_loss_implementation`

### Available implementations

| Value | Implementation | Requirements |
|-------|---------------|---|
| `triton` | Fused tensor-native `[N, E]` implementation | `triton` on GPU |
| `eager` | Pure-PyTorch tensor-native `[N, E]` reference | — |

The default is `triton` on GPU and `eager` on NPU and MLU. The optimized
`triton` implementation is GPU-only, so an explicit `triton` raises at config
validation on NPU.

This loss has no compatibility facade or process-global dispatch. Each MoE model creates
`VeomniOp("load_balancing_loss", "standard", impl)` in `__init__`, then
binds the model-facing helper with `partial(load_balancing_loss,
op=self.veomni_lb)`. The helper preserves the HF-shaped API and converts
the tuple of per-layer router logits into the raw op's `[N, E]` input.

### Key files

- Model helper: `veomni/models/loss_utils/load_balancing_loss.py`
- Triton impl: `veomni/ops/kernels/loss/load_balancing_loss/standard/triton.py`
- Eager impl: `veomni/ops/kernels/loss/load_balancing_loss/standard/eager.py`
- Registration: `veomni/ops/kernels/loss/__init__.py`

---

## 6. MoE Experts Op

### Config

```yaml
model:
  ops_implementation:
    moe_implementation: fused_triton   # Triton group-gemm (GPU, SM70+ or MLU)
    # moe_implementation: fused_quack  # Quack CUTLASS/CuTe (NVIDIA SM90+)
    # moe_implementation: deepgemm  # Native FP8 training (Hopper SM90 / Blackwell SM100)
    # moe_implementation: fused_npu    # NPU group-gemm (Ascend)
    # moe_implementation: fused_mlu    # Apex grouped-GEMM (MLU)
    # moe_implementation: eager   # Reference PyTorch loop (very slow, debug only)
```

**Field:** `OpsImplementationConfig.moe_implementation`
**Default:** when the field is unset, `"fused_triton"` on GPU, `"fused_npu"`
on NPU, and `"fused_mlu"` on MLU with Apex (`"fused_triton"` without it). Explicit values are never rewritten; incompatible ones such as
`"fused_triton"` or `"fused_quack"` on NPU raise at config validation time.

The mode and op backend are expressed as a single field. After the
default-value compatibility normalization above, remaining hardware mismatches
raise during config validation or op binding.

| Value | Implementation | Hardware | EP support |
|-------|--------|----------|:----------:|
| `eager` | PyTorch expert loop | Any | Yes |
| `fused_triton` | Triton group-gemm | GPU, SM70+ or MLU | Yes |
| `fused_quack` | Quack CUTLASS/CuTe | GPU, SM90+ (H100+) | Yes |
| `qat` | Blockwise FP8/FP4 fake quantization over the Triton group-gemm | FP8: NVIDIA SM90+ with TileLang or AMD gfx942/gfx950 with Triton; FP4: NVIDIA only | Yes |
| `deepgemm` | DeepGEMM FP8 forward/dgrad/wgrad | NVIDIA Hopper SM90 / Blackwell SM100 | Yes |
| `fused_npu` | NPU group-gemm | Ascend NPU | Yes |
| `fused_mlu` | Apex grouped-GEMM | Cambricon MLU | Yes |

The table above lists the **`standard`** variant's rows, which serve every MoE model in
this repository. The `gpt_oss` variant registers its own `eager` and `fused_quack`
rows instead, because GPT-OSS interleaves gate and up in one tensor and clamps them
before a sigmoid gate. Both of those rows dispatch for EP through the same
`dispatch_to_ep_class` as everything else; only their per-rank math stays local to
`gpt_oss/`, because that interleaved layout is GPT-OSS's own.

Patched experts modules construct `VeomniOp("moe_experts", variant, config.ops_config.moe_implementation)`
in `__init__` and always call that handle. On both variants `eager` is a registered row,
not a separate `ModuleList` fork. On `standard` it has no expert loop of its own: it
delegates to `merged_experts_act_fn_forward` in
`veomni.ops.kernels.moe_experts.shared.act_fn_experts` whatever the activation and
whichever weight layout it is handed, so there is exactly one implementation of
the reference path in the repository. That loop carries the EP dispatch, because
the weights it indexes are sharded per rank and a global expert id would index
past the shard.

Before, the dispatch existed only on the model side: the seven patched forwards
routed a non-SwiGLU activation to a shared fallback before ever constructing the
handle, and the `eager` row kept a second, non-EP copy of the loop that indexed
per-expert weights with global ids and raised `IndexError: index N is out of
bounds` under EP. Now that the activation is a call argument every model reaches
the row, so the model-side branch and the row's private loop are both gone.

`moe_experts_lora` is a **separate registered family** with its own rows
(`shared` / `independent` × `eager` / `fused_triton` / `fused_npu`), and the two
families are not interchangeable. MoE-LoRA follows the wrapped module's
`veomni_moe.impl` and falls back to its own `eager` row when no `moe_experts_lora`
row matches the device. All three of its rows support EP through the same
`dispatch_to_ep_class`; only the per-rank math differs (`fused_npu` runs Ascend grouped
GEMMs). Every `moe_experts_lora` row hard-codes SwiGLU regardless of `hidden_act`. See
[MoE-LoRA](../key_features/lora.md#5-moe-lora) for the per-row table and for how the
two adapter layouts shard under EP.

MiniMax M3 experts use the `swiglu_oai` variant, which registers `eager`,
`fused_triton` and `fused_npu` only. It shares the standard merged-fc1 Triton
and NPU paths (including EP) with `swiglu_alpha` and `swiglu_limit` arguments
that replace SiLU with MiniMax's clamped activation: `gate` is clamped to
`max=swiglu_limit` and `up` to `[-swiglu_limit, swiglu_limit]`, then the output
is `(up + 1) * gate * sigmoid(swiglu_alpha * gate)` on the clamped values.
Selecting an implementation without a row, such as `fused_quack`, fails at
model build.

DeepSeek-V4 keeps eager DSA indexer and attention as its defaults, with optional
SM90+ `tilelang` and Ascend `cann` indexer and attention implementations, plus
ROCm `triton` attention. Its MoE path uses the independent
`moe_implementation` selection and therefore defaults to `fused_triton` on GPU.
The v4-specific patched experts path passes the merged `gate_up_proj` tensor
directly to the local `VeomniOp` and forwards `swiglu_limit` so every
supported fused backend preserves V4's clamped SwiGLU pre-activation semantics.
On Ascend, `fused_npu` keeps the existing `torch_npu.npu_swiglu` path when no
limit is configured and uses a forward/backward `triton-ascend` implementation for the
clamped DeepSeek-V4 path when the Ascend backend is available. The import stays lazy, so
other NPU MoE models do not gain a Triton dependency. An NPU environment
without the Ascend Triton backend uses the eager clamp, SiLU, and multiply training
path instead. VeOmni's product-based Ascend images install and verify
`triton-ascend`; other environments can install a release compatible with their
CANN and `torch_npu` stack to enable the fused activation.

#### FP32 expert weight gradients on NPU

Qwen4-Exp SFT can opt into FP32 expert weight gradients with:

```yaml
model:
  accelerator:
    fsdp_config:
      low_precision_reduce_scatter_comm: false
      mixed_precision:
        enable: true
        param_dtype: bfloat16
        reduce_dtype: float32
        npu_expert_fp32_wgrad: true
```

The default is `false`. With the option enabled, expert master weights and their
FSDP unsharded representation stay FP32; the fused NPU MoE casts weights to
BF16 inside the custom autograd function for the forward and input gradient,
while its grouped weight-gradient GEMM and gradient reduction use FP32. This
avoids rounding each local expert gradient to BF16 before reduction; it does
not make the rest of the model's BF16 computation equivalent to FP32.

SeedOmni `ModuleRuntime` rejects the opt-in when enabled in its resolved
per-module accelerator configuration, regardless of `fsdp_scope`.

The current integration requires Qwen4-Exp SiLU `fused_npu`, FSDP2, TP=PP=1,
FP32 reduction, native communication, and `torch.compile` disabled. Each rank
validates its local precision settings and constructed expert modules before
FSDP wrapping. As with the rest of the trainer configuration, all ranks must
use the same settings. SeedOmni `ModuleRuntime` rejects the opt-in when enabled
in its resolved per-module accelerator configuration, regardless of `fsdp_scope`.
Composed Omni wraps and custom model parallelization also reject the opt-in. MoE
LoRA expert wrappers reject the opt-in because
their separate kernel is not covered. DPO keeps the option on the policy and
disables this weight-gradient-only option on its frozen reference model. Resume
configuration checks are not wired by this option yet. Keep the setting fixed
across checkpoint save and resume when comparing training trajectories.

FP32 expert all-gathers and temporary FP32 GEMM operands can increase memory,
communication and compute time. Measure them on the target model and topology
before adopting this experimental option in a production configuration.

### Key files

- Config: `veomni/arguments/arguments_types.py` — `OpsImplementationConfig`
- Registration: `veomni/ops/kernels/moe_experts/__init__.py`
- Config base class: `veomni/models/configuration_base.py` — `config.ops_config.moe_implementation`
- Model integration: `veomni/models/transformers/*/modeling_*.py`
- Plumbing: `veomni/models/auto.py` — `build_foundation_model(ops_implementation=...)`

---

## Environment Variables

| Env var | Default | Scope | Notes |
|---------|---------|-------|-------|
| `MODELING_BACKEND` | `"veomni"` | Global | `"veomni"` or `"hf"` — controls whether VeOmni ops patches are applied |

Op selection is otherwise driven by `OpsImplementationConfig` fields.
The `VEOMNI_USE_LIGER_KERNEL` and `USE_GROUP_GEMM` environment variables
have been removed in favor of the per-op config fields.

All remaining env vars are registered in `veomni/utils/env.py` with defaults and can be
overridden by setting the corresponding shell environment variable.

---

## 7. Comparison with Transformers v5 Kernel Selection

VeOmni targets Transformers 5.16.1. Transformers still exposes its own
kernel-selection APIs. This section compares VeOmni op selection
(Sections 1-6 above) with those four Transformers mechanisms, using
`Qwen3MoE` and `Qwen3.5MoE` as reference models.

### 7.1 Transformers v5 Mechanisms Overview

| # | Mechanism | Decorator / API | What it replaces | Scope |
|---|-----------|----------------|------------------|-------|
| 1 | Hub kernel layers | `@use_kernel_forward_from_hub("RMSNorm")` | `nn.Module.forward` | Per-class, via `kernels` library from HF Hub |
| 2 | Hub kernel functions | `@use_kernel_forward_from_hub("rotary_pos_emb")`, or `@use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")` when a torch fallback ships alongside | Standalone functions (e.g. `apply_rotary_pos_emb`, `causal_conv1d_fn`) | Per-function, via `kernels` library from HF Hub |
| 3 | Attention interface | `ALL_ATTENTION_FUNCTIONS.get_interface(...)` | Attention forward pass | Per-model via `config._attn_implementation` |
| 4 | Experts interface | `@use_experts_implementation` | MoE expert forward pass | Per-class via `config._experts_implementation` |

All four are defined in `transformers.integrations`:
- `hub_kernels.py` — mechanisms 1 & 2
- `moe.py` — mechanism 4
- `modeling_utils.py` — mechanism 3 (`ALL_ATTENTION_FUNCTIONS`)

### 7.2 Side-by-Side Comparison

#### RMSNorm

| | VeOmni | Transformers v5 |
|---|--------|----------------|
| **Mechanism** | An instance-local `VeomniOp` selects `liger_kernel`, `torch_npu`, or a model-specific `triton` row | `@use_kernel_forward_from_hub("RMSNorm")` decorator on `Qwen3MoeRMSNorm`; at `model.kernelize()` time the `kernels` library downloads and swaps in `LigerRMSNorm` from `kernels-community/liger_kernels` |
| **Config** | `OpsImplementationConfig.rms_norm_implementation` field (default `"liger_kernel"` on GPU) | `USE_HUB_KERNELS` env var + `model.kernelize()` call |
| **When** | Model `__init__` via an instance-local `VeomniOp` | Deferred — `kernelize()` after model init |
| **SP support** | N/A (norm is local) | N/A |
| **Qwen3.5 MoE gap** | Covered by the `rms_norm/offset` registry variant, including offset-aware Liger and NPU rows | **Not annotated.** `Qwen3_5MoeRMSNorm` uses `weight * (1.0 + self.weight)` (offset-by-1 convention, weight init to zeros) instead of the standard `self.weight * x` (weight init to ones). No `@use_kernel_forward_from_hub("RMSNorm")` decorator. Standard `LigerRMSNorm` cannot replace it without accounting for the `+1.0` offset. |

#### Rotary Position Embedding (RoPE)

| | VeOmni | Transformers v5 |
|---|--------|----------------|
| **Mechanism** | An instance-local `VeomniOp` selects `liger_kernel`, `torch_npu`, or a model-specific `triton` row | `@use_kernel_forward_from_hub("rotary_pos_emb")` on the `apply_rotary_pos_emb` function; `kernels` library downloads `apply_rotary_transformers` from `kernels-community/rotary`. The function is also attached to the Attention module via `@use_kernelized_func(apply_rotary_pos_emb)` so `kernelize()` can find it. |
| **Config** | `OpsImplementationConfig.rotary_pos_emb_implementation` field (default `"liger_kernel"` on GPU) | `USE_HUB_KERNELS` env var |
| **When** | Model `__init__` via an instance-local `VeomniOp` | Import time (decorator) + `kernelize()` |
| **Qwen3.5 MoE gap** | Covered on NPU by the `rope/partial` registry variant | **Partially annotated.** `apply_rotary_pos_emb` in `Qwen3_5MoeAttention` is annotated with `@use_kernelized_func` but **not** with `@use_kernel_forward_from_hub("rotary_pos_emb")`. This is because Qwen3.5 MoE uses *partial RoPE* (`partial_rotary_factor < 1.0`): it splits Q/K into rotary and pass-through parts, applies RoPE only to the rotary part, then concatenates. The standard hub kernel `apply_rotary_transformers` does not handle this split-and-concat pattern. A dedicated partial-RoPE kernel could still be used. |

#### Attention

| | VeOmni | Transformers v5 |
|---|--------|----------------|
| **Mechanism** | `apply_veomni_attention_patch()` registers SP-aware `veomni_*` names into `ALL_ATTENTION_FUNCTIONS`; patched models bind `VeomniOp("attention", "standard", config.ops_config.attn_implementation)` in `__init__` and call `self.veomni_attn` | Same `ALL_ATTENTION_FUNCTIONS` registry. Additionally supports hub-based attention kernels via `attn_implementation="kernels-community/flash-mla"` syntax (loaded by `load_and_register_attn_kernel()`). |
| **Config** | `OpsImplementationConfig.attn_implementation` | `config._attn_implementation` (set via `AutoModel.from_pretrained(attn_implementation=...)`) |
| **SP rewrite** | `__post_init__` rewrites `flash_attention_2/3/4`, `flex_attention`, `magi_attention`, `sage_attention`, and `sdpa` to `veomni_*` | No SP support — upstream Transformers does not handle Ulysses SP |
| **Compatibility** | VeOmni registers into the **same** `ALL_ATTENTION_FUNCTIONS` registry that Transformers uses, so the two are compatible by design |

#### MoE Experts

| | VeOmni | Transformers v5 |
|---|--------|----------------|
| **Mechanism** | Each patched experts module constructs `VeomniOp("moe_experts", variant, impl)` in `__init__` and always calls that handle in `forward`; the selected row may be eager, fused Triton, fused Quack, QAT, FP8 DeepGEMM, fused NPU, or fused MLU. | `@use_experts_implementation` decorator on `Qwen3MoeExperts` class; at forward time dispatches via `ALL_EXPERTS_FUNCTIONS.get_interface(config._experts_implementation, original_forward)`. Built-in implementations: `"batched_mm"` (BMM-based), `"grouped_mm"` (PyTorch `torch.nn.functional.grouped_mm`, requires PT 2.9+). |
| **Config** | `OpsImplementationConfig.moe_implementation` (`"eager"` / `"fused_triton"` / `"fused_quack"` / `"qat"` / `"deepgemm"` / `"fused_npu"` / `"fused_mlu"`) | `config._experts_implementation` (`"eager"` / `"batched_mm"` / `"grouped_mm"`) |
| **EP support** | Every row supports Expert Parallelism via VeOmni's EP sharding. The fused rows dispatch inside their fused kernel; `eager` detects sharded weights and dispatches through `merged_experts_act_fn_forward`, which carries the EP all-to-all | `batched_mm` handles invalid expert IDs (sentinel `>= num_experts`) for EP compatibility |
| **When** | Handle resolution in model `__init__`; dispatch at forward time | Decorator at class definition time; dispatch at forward time |

**Note:** Transformers v5 hardcodes two MoE experts implementations (`batched_mm` and `grouped_mm`) and does not expose a registration interface for external fused implementations, so VeOmni models call their local `VeomniOp` handles rather than routing through `ALL_EXPERTS_FUNCTIONS`.

### 7.3 Gaps — What Transformers v5 Does NOT Cover

The following areas have op selection in VeOmni but **no corresponding
mechanism** in Transformers v5:

#### 1. Fused Cross-Entropy Loss

Transformers v5 uses a `loss_function` property on `PreTrainedModel` that looks
up `LOSS_MAPPING[self.loss_type]` — this returns a standard PyTorch
`F.cross_entropy`-based loss. There is no decorator, no hub kernel, and no
env-var-based swap for the loss function.

VeOmni's `models` stack leaves that global mapping untouched. Generated
model classes construct a local `VeomniOp` and bind it to
`models.loss_utils.ForCausalLMLoss` (or the sequence-classification
helper). The fused Liger and chunked implementations compute loss without
materializing the full logits tensor, while wrapper-only input policy remains
outside the raw registry.

#### 2. MoE Load-Balancing Auxiliary Loss

Both Qwen3MoE and Qwen3.5MoE in Transformers v5 include a standalone
`load_balancing_loss_func()` that computes the Switch Transformer auxiliary
loss. This function is called directly in `Qwen3MoeForCausalLM.forward()` —
there is no selection surface, no registry, and no hub kernel for it.

VeOmni adds a configurable Triton implementation through an instance-local
`VeomniOp`. `models/loss_utils/load_balancing_loss.py` preserves the
HF input policy while the registered eager/Triton rows operate only on a
concatenated `[N, E]` tensor. Transformers itself still has no corresponding
selection surface for this function.

#### 3. Qwen3.5 MoE Variant-Specific Ops

Qwen3.5 MoE introduces architectural differences that prevent direct use of
the standard hub kernel annotations:

| Component | Qwen3 MoE | Qwen3.5 MoE | Why standard kernel fails |
|-----------|-----------|-------------|--------------------------|
| RMSNorm | `self.weight * x` (weight init ones) | `(1.0 + self.weight) * x` (weight init zeros) | LigerRMSNorm assumes no offset; applying it would produce incorrect results |
| RoPE | Full rotary on all dims | Partial rotary (`partial_rotary_factor`) — split, rotate, concat | Hub `apply_rotary_transformers` assumes full-dim rotation |
| RMSNormGated | N/A | `Qwen3_5MoeRMSNormGated` — norm then SiLU gate multiply | Upstream uses a hard-coded `fla` availability check (see below) |

**RMSNormGated: explicit `fla` library selection (not the hub kernel framework)**

Unlike RMSNorm and RoPE above, Qwen3.5 MoE's `RMSNormGated` **does** have a
fused path in Transformers — but it bypasses `@use_kernel_forward_from_hub`
entirely. Upstream `Qwen3_5MoeGatedDeltaNet.__init__` performs a hard-coded
conditional selection at model init time:

```python
# transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py

# At module top level:
if is_flash_linear_attention_available():
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
else:
    chunk_gated_delta_rule, fused_recurrent_gated_delta_rule = None, None
    FusedRMSNormGated = None

# In Qwen3_5MoeGatedDeltaNet.__init__:
self.norm = (
    Qwen3_5MoeRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
    if FusedRMSNormGated is None
    else FusedRMSNormGated(
        self.head_v_dim,
        eps=self.layer_norm_epsilon,
        activation=self.activation,
        device=torch.cuda.current_device(),
        dtype=config.dtype if config.dtype is not None else torch.get_default_dtype(),
    )
)
```

This is a fifth Transformers selection pattern — not covered by any of the four
v5 mechanisms. It is a simple `if library_available else fallback`
check, similar to how the same file selects between `causal_conv1d_fn` (from
the `causal-conv1d` library) and a pure-PyTorch `torch_causal_conv1d_update`
fallback, and between `chunk_gated_delta_rule` (from `fla.ops`) and
`torch_chunk_gated_delta_rule`.

Key characteristics of this upstream pattern:
- **No decorator, no registry, no env var** — purely hard-coded `if/else` in `__init__`
- **Library:** `flash-linear-attention` (`fla`) — a separate library from
  both Liger and the `kernels` hub
- **Scope:** Only the Gated DeltaNet linear attention layers in Qwen3.5 MoE;
  the standard full-attention `Qwen3_5MoeAttention` layers do not use this norm
- **Not configurable at runtime** — determined solely by whether `fla` is installed
- **`FusedRMSNormGated`** fuses the RMSNorm + SiLU gate multiply into a single
  Triton kernel, which the eager `Qwen3_5MoeRMSNormGated` does in two steps:
  `hidden = weight * (x / rms)` then `hidden = hidden * silu(gate)`

VeOmni does not follow that hard-coded check. Qwen3.5 constructs
`VeomniOp("rms_norm_gated", "standard", impl)` from
`rms_norm_gated_implementation` (`fla` / `torch_npu` / `eager`).

In Transformers v5, the remaining Qwen3.5 MoE ops (RMSNorm with `+1` offset,
partial RoPE) are left un-annotated — they always run the eager PyTorch
implementation. In theory, fused kernels could still be written for each (e.g.,
a Triton RMSNorm with `+1` offset, a partial-RoPE kernel), but no such kernels
currently exist in the `kernels-community` hub.

### 7.4 Summary Table

| Component | VeOmni mechanism | Transformers v5 mechanism | Compatible? | Gap |
|-----------|-----------------|--------------------------|:-----------:|-----|
| RMSNorm | Instance-local `VeomniOp` with variants | `@use_kernel_forward_from_hub` | Parallel — both can apply | VeOmni covers Qwen3.5's `+1` variant explicitly |
| RoPE | Instance-local `VeomniOp` with variants | `@use_kernel_forward_from_hub` + `@use_kernelized_func` | Parallel | VeOmni adds an NPU partial-RoPE variant |
| Gated MLP | Instance-local `VeomniOp` | Not annotated in MoE models (MLP is per-expert, not standalone) | VeOmni only | — |
| Attention | Instance-local `VeomniOp("attention", "standard", config.ops_config.attn_implementation)` plus shared `ALL_ATTENTION_FUNCTIONS` | `ALL_ATTENTION_FUNCTIONS` (same registry) | Yes | VeOmni adds SP wrapping |
| MoE experts | Instance-local `VeomniOp("moe_experts", ...)` | `@use_experts_implementation` (batched_mm/grouped_mm) | No — different dispatch paths | VeOmni uses registered fused rows; HF uses PyTorch native `grouped_mm` |
| Cross-entropy | Instance-local `VeomniOp` + model helper | `LOSS_MAPPING` (standard `F.cross_entropy`) | VeOmni only | HF has no fused loss selection |
| MoE aux loss | Instance-local eager/Triton `VeomniOp` + model helper | Eager `load_balancing_loss_func` | VeOmni only | HF has no fused selection surface |
| RMSNormGated | Instance-local `VeomniOp` (`fla`/`torch_npu`/`eager`) | Hard-coded `fla.modules.FusedRMSNormGated` if `fla` is installed, else eager | Different dispatch | VeOmni adds explicit hardware selection |

---

## Full Config Example

```yaml
model:
  ops_implementation:
    attn_implementation: flash_attention_2
    moe_implementation: fused_triton
    cross_entropy_loss_implementation: liger_kernel
    rms_norm_implementation: liger_kernel
    gated_mlp_implementation: eager           # disable Liger for MLP only
    rotary_pos_emb_implementation: liger_kernel
    load_balancing_loss_implementation: triton
```

## Related

- Fused MoE scatter/gather and backward launch bounds: [`fused_moe_ops.md`](fused_moe_ops.md)
- Package layout and registration: `veomni/ops/README.md`

### Coalescing GDN sequence-parallel exchanges

Qwen4-Exp, Qwen3.5 and Qwen3.5-MoE automatically exchange Q, K, V, beta and
decay in one packed collective when all five projection dtypes match. There is
no separate model or op-selection switch. Mixed dtypes use the previous five
collectives without casts. The recurrence, output projection, packed boundaries
and model-selected process group are unchanged.

Both key-head and value-head counts must remain divisible by that group's size.
Coalescing does not enable new topologies or remove the head-layout constraint.
Peer packets are padded to 512-byte boundaries and unpadded before restoring
tensor axes. Backward applies the inverse permutation without gradient scaling.

Q/K projection slices retain shared storage instead of being copied eagerly;
V retains a view when its grouped-head layout permits one. Beta and decay are
contiguous for their kernel consumers. Flattening multiple strided local heads
may still require a copy before the final convolution input is concatenated.
Temporary packing storage trades memory traffic for fewer collective launches.

`tests/models/test_qwen4_exp_gdn_exchange.py` covers exact CPU/Gloo permutations,
projection view storage, and native NCCL/HCCL model parity with same/mixed dtypes.
CPU tests do not establish native throughput or numerical acceptance.

### EP-weighted token combine

The shared EP dispatcher uses `moe_unpermute/standard/triton` on NVIDIA GPUs
and `moe_unpermute/standard/eager` elsewhere or when deterministic algorithms
are enabled. This internal device selection
applies to BF16 and FP8 MoE backends and has no separate YAML switch. The fused
implementation requires Triton and does not silently fall back if it is
unavailable. It preserves promoted-dtype multiplication followed by FP32
scatter accumulation; the EP dispatcher casts the combined result back to the
original token dtype. See [FP8 MoE](deepgemm_moe.md#whole-expert-fsdp-sharding-and-ep-combine).
