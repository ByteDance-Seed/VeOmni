# `veomni.ops`

`veomni.ops` owns VeOmni's tensor-level operation registry and concrete kernel
implementations. Model-specific input normalization, Hugging Face-compatible
signatures, and loss policy belong in `veomni.models`.

Importing `veomni.ops` registers every built-in op family and applies
the process-wide attention integration from `install.py`.

## Layout

```text
veomni/ops/
├── __init__.py          Register built-in families and apply global integrations
├── registry.py          OpEntry, register_op, resolve_op, VeomniOp
├── platform/            GPU platform constraints plus GPU, NPU, and MLU requirements
├── compound.py          Saved-state helpers for ops that call other raw ops
├── config.py            Installed op-selection config read during model construction
├── install.py           Idempotent process-wide attention integration
├── batch_invariant/     Opt-in ATen patch; not a registered op family
├── layout/              Tensor layout helpers; not a registered op family
└── kernels/             Tensor-level implementations and registrations
```

Python modules maintained by VeOmni document every module, class, and
callable. Directories named `vendor/` mirror external implementations and
retain their upstream source layout and documentation style.

Registered rows use the identity:

```text
(op, variant, implementation, device)
```

Callers select the public `(op, variant, implementation)` triple. The
registry derives `device` from the row's requirement and resolves the current
device first, followed by a device-agnostic row. A row's `requires` metadata
is then checked for discoverable optional module paths without importing vendor
code. This is a static discovery check; actual vendor initialization happens
when the selected implementation runs.

## Built-in families

| Op | Variants | Implementations |
|---|---|---|
| `attention` | `standard` | `eager`, `veomni_eager`, `sdpa`, `veomni_sdpa`, and FlashAttention/AITER/FlexAttention/MagiAttention/SageAttention names |
| `async_ulysses_qkv`, `async_ulysses_o` | `standard`, `dit`, `bagel` | `eager` orchestration |
| `rms_norm` | `standard`, `deepseek_v4`, `unweighted`, `gemma4`, `offset`, `residual_add`, `residual_add_offset` | `eager`, `liger_kernel`, `torch_npu`, `triton`, and `deepinfer` (`deepseek_v4` / `unweighted`, inference-only Triton, optional fused FP8 quant on `deepseek_v4`) where supported. All variants accept an optional `group_size`. For grouped `offset`, `torch_npu` uses native FP32 normalization and per-channel scaling for nonempty BF16 or FP32 tensors on Ascend. It falls back to `eager` otherwise. `residual_add` and `residual_add_offset` fuse `s = residual + x` with standard/offset RMSNorm and return `(normed, s)` |
| `layer_norm` | `standard` | `eager`, `apex` (`fused_layer_norm_cuda`); nested by async Ulysses QKV when `norm_type="layernorm"` |
| `rope` | `full`, `partial`, `interleave`, `mrope`, `deepseek_v4`, `wan` | `eager`, `liger_kernel`, `torch_npu`, `triton`, and `deepinfer` (`deepseek_v4`, inference-only Triton interleaved RoPE) where supported; `full` also accepts rank-3 vision layout |
| `gated_mlp` | `standard`, `geglu` | `eager`, `liger_kernel`; `qat` (`dtype=fp8`, SM90+), `torchao` (`dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`), `deepgemm` (native FP8 GEMM, `dtype=fp8`, SM90/SM100), and `deepinfer` (pre-quantized FP8 inference, SM90+) are `standard` only. `liger_kernel` computes SiLU on `standard` and GELU-tanh on `geglu` — the variant fixes the activation, so it is not a choice on that row. `standard` rows take the MLP **module** (`op(self, x, activation=..., swiglu_limit=..., clamp_dtype=...)`) and pick weights or projections themselves. Optional `swiglu_limit` / `clamp_dtype` (`fp32` default for DeepSeek-V4 eager/`deepinfer`, or `input` for HF GLM-5) are **`standard` only** — `geglu` wrappers accept only `activation=` and raise on those clamp kwargs. Quantizing `standard` rows (`qat`, `torchao`) default to `clamp_dtype="input"` (model dtype) while honoring explicit `clamp_dtype="fp32"`; `deepgemm` always clamps in the model dtype and refuses `clamp_dtype!="input"` when `swiglu_limit` is set |
| `linear` | `standard`, `grouped` | `eager`, `qat` (`dtype=fp8`, SM90+), `torchao` (`dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`, `standard` only), `deepgemm` (native FP8 GEMM, `dtype=fp8`, SM90/SM100), `deepinfer` (pre-quantized FP8 inference, SM90+). Rows take the projection **module** (`op(self.q_a_proj, x)`), not a weight tensor. A non-quantizing row calls the module, so adapters work; `qat`, `torchao`, `deepgemm`, and `deepinfer` read `weight` directly (and therefore **refuse** a LoRA-wrapped projection — use `eager` for adapter training; `deepinfer` requires pre-quantized FP8 `weight` + `weight_scale`) |
| `moe_experts` | `standard`, `gpt_oss`, `kimi_k3`, `swiglu_oai` | `eager`, `fused_triton`, `fused_quack`, `qat` (`dtype=fp8` or `fp4`), `deepgemm` (standard, SM90/SM100), `deepinfer` (standard, pre-quantized FP4 inference, SM90+), `fused_npu` (also the `kimi_k3` Situ experts), `fused_hyper_megamoe` (standard, Ascend), `fused_mlu` as supported by the variant |
| `moe_experts_lora` | `independent`, `shared` | `eager`, `fused_triton`, `fused_npu` |
| `cross_entropy_loss` | `standard`, `weighted` | `eager`, `chunk_loss`, `liger_kernel` (`standard` only), [`cce`](../../docs/usage/ops.md#cut-cross-entropy-on-ascend) (`standard` only, Ascend NPU, BF16) |
| `token_logprobs` | `standard` | `eager`, `flash_attn` (GPU Triton cross-entropy), `torch_npu` (Ascend NPU cross-entropy) |
| `load_balancing_loss` | `standard` | `eager`, `triton` |
| `rms_norm_gated` | `standard` | `eager`, `fla` (CUDA, MLU, NPU), `torch_npu`, [`triton`](../../docs/usage/gdn_gated_rmsnorm_triton.md) (Triton-Ascend) |
| `causal_conv1d` | `standard` | `eager`, `fla` (CUDA, MLU, NPU), `triton` (Triton-Ascend), [`fla_npu`](../../docs/usage/ops.md#qwen4-exp-gdn-convolution-on-ascend) (Ascend NPU, requires `fla_npu`) |
| `chunk_gated_delta_rule` | `standard` | `eager`, `fla` (CUDA, MLU, NPU), `flash_qla`, `triton` (Triton-Ascend), `fla_npu` |
| `qhc` | `standard` | `eager`, [`cann`](../../docs/usage/ops.md#qwen4-exp-gated-residual-mixing) (Ascend NPU) |
| `qhc_inject` | `standard` | `eager`, [`triton`](../../docs/usage/ops.md#qwen4-exp-residual-injection) (Triton-Ascend) |
| `chunk_kda` | `kimi_k3` | `eager` (the `chunk_kda_naive` reference), `ascendc` (fused AscendC NPU, guarded routing), `fla` (CUDA, version-asserted against the K3 gating contract) |
| `situ_and_mul` | `kimi_k3` | `eager` (fp32 core, shared by the MoE expert loops), `triton` (Triton-Ascend NPU) |
| `dsa_indexer`, `dsa_attention` | `deepseek_v4`, `deepseek_v41` (indexer), `glm`, `glm5_next` (indexer) | `eager`, `tilelang`, `triton` (DeepSeek-V4 ROCm), `deepinfer` (inference-only Triton: `deepseek_v4` attention & `deepseek_v41` indexer), `cann`, `cudnn`, or `flashmla_cudnn` by variant; `glm5_next` uses `cann` `pool_key_indexer` |
| `kv_round` | `standard`, `deepseek_v4`, `fp4` | `none` (leave stored tensors alone), `eager`, `triton` (NVIDIA SM89+ and Ascend NPU; `standard` and `deepseek_v4` also on ROCm, `fp4` is NVIDIA SM89+ and Ascend NPU). `standard` rounds to FP8 E4M3 and takes block width and quantized prefix as call arguments; `deepseek_v4` fixes the model's two FP8 geometries and takes `rope_features`; `fp4` stores E2M1 and takes `block_size` plus `scale_fmt` (`e4m3` or `ue8m0`) |
| `mhc` | `pre`, `post`, `head`, `collapse` | `eager`, `tilelang` (TileKernels on SM90+ and Ascend NPU), `triton` (ROCm, DeepSeek-V4 `pre`, `post`, `head` only), `deepinfer` (DeepSeek-V4.1 `pre`, `collapse`, `post` only, inference-only Triton; no DeepSeek-V4 `head` impl), `cann` (`head` / `collapse` and `pre(..., collapse=False)` run eager math) |
| `qsa_attention` | `standard` | `eager`, `tilelang` (NVIDIA CUDA), `torch_npu` (Ascend NPU) |
| `qsa_indexer` | `standard` | `eager` |
| `minimax_sparse_indexer` | `standard` | `eager` |
| `minimax_sparse_attention` | `standard` | `eager`, `torch_npu` (Ascend default) |

### Hyper MegaMoE

Install and activate HyperMulticore as described in the [MegaMoE setup guide](../../docs/usage/ops.md#hyper-megamoe).

Select MegaMoE in the training YAML and use the usual VeOmni launch command.

```yaml
model:
  ops_implementation:
    moe_implementation: fused_hyper_megamoe
```

This backend supports BF16 SwiGLU experts with merged gate/up weights and no
clamping on Ascend. This integration requires EP > 1.

### Other backend notes

The MLU `liger_kernel` rows reuse the CUDA adapters and use
`MluKernelRequirement` with `requires=("liger_kernel",)`: the Cambricon
liger build keeps the upstream `liger_kernel.ops.*` API, and the registry
checks its `__mlu_version__` marker so upstream GPU liger on an MLU host is
never selected.

DeepSeek-V4 `dsa_attention` takes the full-resolution and compressed KV
separately, plus `position_ids` and the compressor's `CompressedCandidates`,
and derives visibility itself rather than reading a dense mask. Each row
expands that contract its own way: `eager`, `tilelang`, and `triton` build explicit
candidate slots, where repeated valid indices participate once per occurrence
and sentinel entries contribute no attention mass, while `cann` passes mask
modes to the kernel. With `return_lse=True`, `eager`, `tilelang`, and `triton` return a
detached base-2 log-sum-exp tensor. The `triton` row is ROCm-only.

Qwen4-Exp `qsa_attention` takes the indexer's compact `[B, S, K]` selection of
global K/V token indices, where `-1` marks an unused slot. The selection
already encodes causality and packed-sample boundaries, so the model computes
it and runs any Ulysses exchange before calling the op. `eager` expands the
selection to a dense mask and is the portable reference. `tilelang` gathers the
selected rows without materializing the quadratic score tensor, which is what
makes 16K-token training feasible. It raises on an attention mask and falls
back to `eager` with a one-time warning for nonzero dropout. Its dK/dV backward
uses KV-owned reduction over sorted reverse CSR tiles instead of floating-point
atomic scatter, at the cost of sorting and a partial-gradient workspace.
`torch_npu` prunes each query chunk's `[lo, hi)` KV interval (128-token
aligned), builds a local boolean mask via `int8` scatter, and calls
`torch_npu.npu_fusion_attention` / `npu_fusion_attention_grad` without forward
replay. The optional `use_triton_mask` row kwarg fuses slot preparation for
contiguous rows on Ascend and reinterprets contiguous 0/1 bytes as booleans.
The operator configuration fixes this choice before the first forward pass. See the
[QSA mask configuration](../../docs/usage/ops.md#qwen4-exp-qsa-mask-on-ascend).

`qsa_indexer` is the block top-k in front of that selection. It receives
ReLU block scores and a visibility mask. Projections, RoPE, packed metadata,
and the compressed-row gather stay in the model. `eager` fills invisible
blocks with `-1.0`, which stays below ReLU scores (`>= 0`) and avoids the
`-inf` rows that fault Ascend `TopKV2`. The NPU validity gather uses `int8`.

MiniMax M3 uses two packed TND ops with `cu_seqlens` and `max_seqlen`.
`minimax_sparse_indexer` returns sequence-local int32 block indices
`[T, G, topk]` per query and KV group, with unused slots set to -1.
`minimax_sparse_attention` consumes these indices and enforces token-level
causality. Set `minimax_sparse_attention_implementation` to `eager` for the
PyTorch reference or `torch_npu` for Ascend fusion with matching FP16/BF16 Q/K/V.
An omitted selection uses `torch_npu` on Ascend and `eager` elsewhere. Dense
MiniMax layers select standard attention through `attn_implementation`. MoE
`swiglu_oai` keeps the merged gate/up layout and replaces SiLU with the clamped
`(up + 1) * gate * sigmoid(alpha * gate)` activation on the standard fused
Triton and NPU paths, including EP.

The registry is the source of truth for the exact rows available in a given
revision:

```python
from veomni.ops import OP_REGISTRY

OP_REGISTRY.list_registered("rms_norm", "standard")
OP_REGISTRY.list_available("rms_norm", "standard")
OP_REGISTRY.list_entries("rms_norm", "standard")
```

`list_registered` includes every known implementation. `list_available`
filters those rows using the current device, hardware requirement, and
discoverable optional-module requirements.
`list_entries` returns the complete device-specific rows, including their
descriptions, hardware requirements, and package requirements; an
implementation registered for multiple devices therefore appears more than
once.

FlexAttention is registered for NVIDIA GPUs. Its adapter selects FA4 on SM90+
when supported and otherwise uses Triton. MagiAttention requires NVIDIA SM100+
and is optional; install it with:

```bash
uv sync --extra gpu --extra magi --dev
```

The opt-in `deepgemm` MoE backend uses native FP8 grouped GEMMs
for forward, input gradients and weight gradients on Hopper and Blackwell SM100.
Its hidden states and weight interface remain BF16; under native FSDP2 with
BF16 mixed precision, automatic FP8 parameter all-gather supplies
block-quantized expert payloads directly from FP32 master shards. Routing
weights retain their supplied dtype. Hopper uses a bounded FP32 wgrad workspace; SM100 writes BF16
gradients directly from the FP32 accumulator in the GEMM epilogue. Recomputing
Triton SwiGLU limits temporary storage. See [FP8 MoE training](../../docs/usage/low_precision_training.md)
for dependency installation, configuration, precision and distributed coverage.

The common EP combine uses the registered `moe_unpermute/standard` op:
`triton` on NVIDIA GPUs and `eager` elsewhere. Both paths are deterministic. It accepts routed tokens
`[R,H]`, route weights `[R]`, valid destination indices `[R]`, and the output
token count. The Triton implementation fuses weighting with FP32 scatter
accumulation and computes both token and router-weight gradients without
expanded intermediate tensors. This optimization also applies to BF16 GEMMs.
Ascend `fused_npu` EP callers explicitly pass `token_permute_impl="torch_npu"`
into `dispatch_to_ep_class` to run the paired `moe_token_permute/standard` and
`moe_token_unpermute/standard` (`torch_npu`) ops on `[N, top_k]` routing tensors
with `bincount` preprocessing on the same shared EP pipeline, while `eager` rows
keep the default `token_permute_impl="eager"` (delegating to `moe_utils` /
`moe_unpermute`) and stay pure PyTorch even on NPU hosts.

For active replicas, `moe_unpermute/alias` takes physical expert rows,
`[tokens, top_k]` weights and two occurrence permutations. The registered
CUDA and Ascend Triton implementations combine aligned BF16 rows directly.
Other layouts restore logical order before the standard backend reduction.

## Registering an op

Each row provides either:

- a raw `forward` and `backward` pair, from which the registry generates a
  `torch.autograd.Function` wrapper; or
- one opaque `wrapper`, for eager PyTorch or a library API that already owns
  its autograd behavior.

Do not provide both forms for one row.

```python
from veomni.ops import register_op
from veomni.ops.platform import GpuKernelRequirement, NvidiaGpuPlatform

register_op(
    "example",
    "standard",
    "eager",
    description="PyTorch reference implementation of the example operation",
    wrapper=eager_example,
)

register_op(
    "example",
    "standard",
    "triton",
    forward=triton_forward,
    backward=triton_backward,
    description="Triton implementation of the example operation",
    requirement=GpuKernelRequirement(platforms=(NvidiaGpuPlatform(min_cc=80),)),
    requires=("triton",),
)
```

Descriptions identify the implementation source, algorithm, layout, or other
stable semantic differences. Device and compute-capability support belong in
the hardware requirement, while optional import packages belong in `requires`,
so availability metadata cannot drift into the description.

Implementation names identify the implementation source, not the device it
runs on, so no row is named for the `npu` device alone. An Ascend row is named
after what it calls: `torch_npu`, `triton` for vendored Triton-Ascend, `cann`
for `cann_ops_transformer`, or `fla_npu`. PyTorch math that only runs on NPU is
`eager`. MoE keeps the `fused_npu` name to match the other `fused_*`
group-gemm backends. A library that runs on several devices, such as `fla`,
registers one row per device under its library name.

For a raw pair, `forward` returns `(output, SavedState)`, and `backward`
returns one gradient entry for every positional tensor passed to the generated
wrapper. Tensor inputs must therefore be positional; non-tensor attributes
must be keyword arguments.

```python
from veomni.ops.registry import SavedState


def raw_forward(x, *, scale):
    return x * scale, SavedState((), scale)


def raw_backward(grad_output, saved):
    return (grad_output * saved.metadata,)
```

An explicit non-eager selection never silently falls back. Unknown rows raise
`KeyError`; rows for the wrong device, unmet hardware requirements, or missing
optional packages raise `RuntimeError` during resolution.

## Calling an op from modeling

Models construct a local handle once from `config.ops_config` and call it directly:

```python
from veomni.ops import VeomniOp


rms_norm_impl = config.ops_config.rms_norm_implementation if config is not None else "eager"
self.veomni_rms_norm = VeomniOp("rms_norm", "standard", rms_norm_impl)

hidden_states = self.veomni_rms_norm(hidden_states, self.weight, eps=self.variance_epsilon)
```

`VeomniOp` resolves its row at construction, is interned by the resolved
triple, and always calls the row's wrapper. `models.build_foundation_model`
attaches `ops_implementation` onto the model `PretrainedConfig` (exposed as
`config.ops_config: OpsImplementationConfig`) before constructing the model.
Changing `config.ops_implementation` later does not retarget handles that
already exist.

Unset fields on `OpsImplementationConfig` remain `None`, and
`resolve_op(op, variant, None)` / `VeomniOp(op, variant, None)` selects the
host default for that `(op, variant)` from `OP_REGISTRY.default_impl`: the
first `default=True` row on the active device whose hardware and software
requirements are satisfied, or explicitly `eager` when no default candidate
is available. Registration order only determines priority among available
default candidates. An explicit implementation never falls back when its
requirements are unmet. For example, `rms_norm/unweighted` has no Ascend kernel,
so an unset `rms_norm_implementation` resolves `rms_norm/standard` to
`torch_npu` and `rms_norm/unweighted` to `eager` on NPU.

Consumers read `config.ops_config.<field>` directly. On NPU, `unweighted`
RMSNorm supports only `eager`; an explicit `torch_npu` or deprecated `npu`
selection raises at module construction. Leave the selection unset to use each
variant's device default.

The `veomni_eager` row implements pure-PyTorch eager attention with Ulysses SP
support under `veomni/ops/kernels/attention/standard/eager.py`. Under
`modeling_backend="veomni"`, `OpsImplementationConfig` normalizes `eager` to
`veomni_eager`, while direct `eager` lookup runs the same pure-PyTorch kernel
locally with `skip_ulysses=True`.

Full RoPE's eager and Liger implementations store fixed cos/sin tables in the
query dtype for backward. Forward computation still receives the original
tables. This keeps saved metadata stable when FSDP2 casts vision tables on the
first forward but non-reentrant checkpoint recomputation sees FP32 tables.
Trainable tables continue through the eager path with table gradients.

The registry wrapper is the canonical tensor contract for an op variant;
it is not a collection of model-specific adapters. Transformations that vary
by consumer stay with that consumer. For example:

- causal shifting and sequence-parallel loss reduction live in
  `models/loss_utils/cross_entropy_loss.py`;
- concatenating per-layer router logits and applying attention masks live in
  `models/loss_utils/load_balancing_loss.py`;
- generated model patches construct the appropriate variant and translate
  model-owned parameters into its tensor contract.

## Compound ops

A compound raw op must call another row's raw `forward`/`backward`, not its
autograd wrapper. `compound.py` provides `resolve_inner_op`, `append_inner`,
and `take_inner` so nested `SavedState` tensors and metadata can be flattened
into the outer custom-autograd state.

## Process-wide integrations

The `sdpa` and `veomni_sdpa` attention rows accept ordinary dense attention
masks, while the underlying
[`torch.nn.functional.scaled_dot_product_attention` signature](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
has `attn_mask` and no `cu_seqlens` arguments. `packed_causal_mask`
composes segments into a dense block-diagonal mask for these
implementations. Their attention calls and the VeOmni SDPA mask builder drop
cumulative-length and varlen maximum-length metadata when it describes at most
one segment per batch row, or when the call carries a 3-D/4-D dense mask. When
an `sdpa`, `veomni_sdpa`, `eager`, `veomni_eager`, or `veomni_sage_attention`
attention call has `attention_mask=None` and `batch_size == 1` with multiple
segments, the wrapper splits `Q/K/V` along the sequence dimension by the segment
lengths derived from `cu_seqlens` (after any Ulysses gather) and concatenates
the per-segment outputs. Multi-segment metadata with a 2-D mask or
`batch_size != 1` raises, as does multi-segment metadata passed to
`sdpa_attention_mask_builder` or `eager_attention_mask_builder`. Opaque dense
masks are not inspected to infer whether they encode sequence boundaries.

The VeOmni SDPA mask builder only honors causal mask-elision hints for the
canonical causal predicate with equal Q/K lengths and offsets. Bidirectional
elision requires the canonical bidirectional predicate and an explicit hint.
Sliding-window and custom predicates always retain an explicit mask, including
when callers enable skip hints. Transformers still checks padding before any
permitted elision. Eager shape masks always request an explicit mask.

`install.py` contains idempotent process-wide integration only. Currently it
registers `veomni_*` attention names and mask builders on Transformers registries
and patches the Transformers hub-kernel loader for local FlashAttention
implementations without overriding native HuggingFace attention names.

`batch_invariant/` is deliberately separate from `kernels/`: it temporarily
patches ATen implementations through `set_batch_invariant_mode(...)` and is not
selected through `VeomniOp`. `layout/` is separate for the same reason.
`confusion_transpose` follows the tensor device and is not a `VeomniOp` row.

## Tests and further documentation

- Registry and generated-autograd contract: `tests/ops/base/test_op_entry.py`
- Per-family math and hardware behavior: `tests/ops/<family>/`
- Model-facing integration and helpers: `tests/models/`
- User-facing selection and lifecycle: `docs/usage/ops.md`

When adding a row, test its numerical contract, registration, hardware
requirement, and optional-package requirements. When adding model-specific
argument policy, test it in `tests/models` rather than duplicating it in
the raw-kernel suite.

### Qwen4-Exp residual injection

`qhc_inject/standard` provides an eager reference and an opt-in Ascend Triton
implementation. The fused forward writes the updated residual directly.
Backward reuses the upstream residual gradient and computes the requested
hidden and gate gradients together without cross-program atomics.
See [HC injection selection](../../docs/usage/ops.md#qwen4-exp-residual-injection).

### GDN projection exchange

Qwen4-Exp, Qwen3.5 and Qwen3.5-MoE automatically coalesce same-dtype Q/K/V,
beta and decay projections before their explicit-group sequence exchange.
Mixed projection dtypes retain five separate collectives without casting.
The packed width retains the key/value head ratio. Peer packets are padded to
512 bytes, then unpadded before interpreting the sequence; backward inverts the
same permutation without rescaling. Output exchange, recurrence and packed
boundaries are unchanged, and existing head-divisibility requirements remain.
No `OpsImplementationConfig` flag is needed for this layout optimization.

### Opt-in Ascend GDN gated RMSNorm fusion

Set `model.ops_implementation.rms_norm_gated_implementation: triton` to fuse
RMSNorm, affine scaling, and the SiLU/sigmoid gate, including backward.
This does not change GroupRMSNorm or other GDN backend selections. Existing
configuration defaults are unchanged. Requires `triton-ascend`, NPU tensors,
a last dimension from 1 to 4096, and FP16/BF16/FP32 inputs with same-dtype or
FP32 weights. Unsupported inputs fail explicitly. See
`docs/usage/gdn_gated_rmsnorm_triton.md` for usage and verification.

### Qwen4-Exp gated residual mixing

`qhc/standard` registers `eager` and `cann`. The default `eager` path
preserves the original module calls. On Ascend, `cann` uses CANN
TextGatedResidual and TextGatedResidualGrad for BF16 and FP16.
See [QHC selection](../../docs/usage/ops.md#qwen4-exp-gated-residual-mixing).
