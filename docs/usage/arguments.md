# Arguments API Reference

Training arguments use nested dataclasses defined in `veomni.arguments.arguments_types`.
The root config `VeOmniArguments` assembles three top-level groups — **model**, **data**, and **train** —
each of which contains further nested sub-configs.

Example YAML structure:

```yaml
model:
  model_path: Qwen3-8B-Base
  optimizer:
    type: adamw
    lr: 1.0e-4
  accelerator:
    init_device: meta
    fsdp_config:
      fsdp_mode: fsdp2
train:
  global_batch_size: 8
  wandb:
    enable: true
    project: VeOmni
  checkpoint:
    manager: dcp
```

Every knob that describes *how a model is placed on the hardware* — and the
optimizer that steps it — lives under `model.*`, not `train.*`. Both are
per-model decisions, so an omni model gives each module its own pair under
`model.modules.<name>.accelerator.*` / `.optimizer.*` with the same shape, and
the two merge through one code path. Anything that describes the *job* — batch
sizes, schedules, checkpointing, logging — stays on `train.*`, which is singular
no matter how many modules the model has.

Unknown keys are rejected. A config carrying a key that no dataclass declares
fails at parse time rather than being silently dropped. There is no compatibility
alias.

---

## Configuration

Top-level configuration that assembles all argument groups.

* `VeOmniArguments` — Root config: `model` + `data` + `train`
* `VeOmniVLMArguments` — VLM extension of `VeOmniArguments`
* `VeOmniDiTArguments` — diffusion-transformer extension of `VeOmniArguments`

---

## Model

Model architecture, paths, and multimodal encoder / decoder setup.

* `ModelArguments` — `model.*` (root and per-module overlay share this shape)
    * `OpsImplementationConfig` — `model.ops_implementation.*`
    * `broadcast_model_weights_from_rank0` / `extra_parallel_stream_load` — weight-load policy
    * `tokenizer_path` / `safetensor_idx_path` — identity paths on `BaseModelArguments` (a tower that never tokenizes simply does not call them)
    * `OptimizerConfig` — `model.optimizer.*`
    * `AcceleratorConfig` — `model.accelerator.*`
        * `FSDPConfig` — `model.accelerator.fsdp_config.*`
            * `MixedPrecisionConfig` — `model.accelerator.fsdp_config.mixed_precision.*`
        * `OffloadConfig` — `model.accelerator.offload_config.*`
        * `GradientCheckpointingConfig` — `model.accelerator.gradient_checkpointing.*`
        * `TorchCompileConfig` — `model.accelerator.torch_compile.*`

### VLM Extensions

* `VLMMModelArguments` — extends `ModelArguments` with encoder data-balancing options

### DiT Extensions

* `DiTModelArguments` — extends `ModelArguments` with condition-model settings

---

## Data

Dataset paths, tokenization, and batching configuration.

* `DataArguments` — `data.*`
* `DataloaderConfig` — `data.dataloader.*`

### VLM Extensions

* `VLMMDataArguments` — extends `DataArguments` with multimodal configs (`mm_configs`)

### DiT Extensions

* `DiTDataArguments` — extends `DataArguments` with diffusion input and offline-embedding settings

---

## Training

Training loop, checkpointing, profiling, and logging. Optimizer and parallelism
live on `model.*` — see the **Model** section above.

* `TrainingArguments` — `train.*`
    * `WandbConfig` — `train.wandb.*`
    * `ProfileConfig` — `train.profile.*`
    * `ChannelLossConfig` — `train.channel_loss.*`
    * `CheckpointConfig` — `train.checkpoint.*`

### VLM Extensions

* `VLMTrainingArguments` — extends `TrainingArguments` with ViT / audio freeze & learning-rate options

### DiT Extensions

* `DiTTrainingArguments` — extends `TrainingArguments` with the diffusion training workflow

---

## DPO

DPO-specific hyperparameters, accessed via `dpo_config.*`.  
Root config: `VeOmniDPOArguments` (extends `VeOmniArguments`).

* `DPOConfig` — `dpo_config.*`. The frozen reference always copies `model`; a custom `reference_model` config is not supported.

---

## Inference

Standalone inference configuration.

* `InferArguments`

---

## Detailed Reference

### VeOmniArguments

Root config — assembles `model`, `data`, and `train`.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| model | `ModelArguments` | — | Model configuration |
| data | `DataArguments` | — | Data configuration |
| train | `TrainingArguments` | — | Training configuration |

### ModelArguments

`model.*` — Model architecture, paths, and multimodal encoder / decoder setup.
Root ``model.*`` and a per-module overlay share this class; every unit needs
`model_path` or `config_path`. Omni towers may carry `tokenizer_path` /
`safetensor_idx_path` without calling them; an independent module can set its
own `safetensor_idx_path`.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| config_path | `Optional[str]` | `None` | Path to the model HuggingFace config (e.g. `config.json`). Defaults to `model_path`. |
| model_path | `Optional[str]` | `None` | Path to the pre-trained model weights. If unset, random init is used. |
| model_config | `Optional[Dict]` | `{}` | Values used to override the loaded foundation-model config. |
| processor_config | `Optional[Dict]` | `{}` | Kwargs used to override the loaded processor / tokenizer config. See below. |
| tokenizer_path | `Optional[str]` | `None` | Path to the tokenizer. Defaults to `config_path`. |
| chat_template | `Optional[str]` | `None` | Registered chat-template name used to lay conversations out into training samples. Leave unset for data with no conversation structure (plaintext, diffusion) or for a model that formats prompts through its own processor (Qwen-Omni). |
| safetensor_idx_path | `Optional[str]` | `None` | Path to `model.safetensors.index.json`. |
| basic_modules | `Optional[List[str]]` | `[]` | Additional modules beyond `_no_split_modules` to shard in FSDP. |
| lora_config | `Optional[Dict]` | `{}` | Native VeOmni LoRA configuration. See the LoRA feature guide. |
| ops_implementation | `OpsImplementationConfig` | — | Attention / MoE op configuration. |
| broadcast_model_weights_from_rank0 | `bool` | `True` | Only rank 0 reads weights from disk; other ranks receive via broadcast. |
| extra_parallel_stream_load | `bool` | `False` | Opt-in fast/low-memory loader: each rank reads only its dim-0 ExtraParallel slice from the checkpoint. Covers every ExtraParallel dimension the plan declares, not just experts — an `ep` expert stack (for an HF per-expert MoE checkpoint, only its own experts' tensors, when the model's checkpoint converter supports it, e.g. Qwen3-MoE / Qwen3.5-MoE / DeepSeek-V3 / GLM-5 / DeepSeek-V4, including DeepSeek-V4's FP4/FP8 experts), an `emb` vocabulary table (including one whose per-row block scales must be read with the same row range), or a `ple` table. Requires `broadcast_model_weights_from_rank0=False` and a model with an ExtraParallel parallel_plan. |
| optimizer | `OptimizerConfig` | — | Optimizer and learning-rate schedule for this model. |
| accelerator | `AcceleratorConfig` | — | Parallelism, sharding, and placement for this model. |

`processor_config` is to the preprocessor what `model_config` is to the architecture: its keys are forwarded to `AutoProcessor.from_pretrained`, overriding what the checkpoint ships. Leave it empty and the repository's own `preprocessor_config.json` is authoritative. Pixel budgets belong in `data.mm_configs`.

```yaml
model:
  processor_config:
    size:
      shortest_edge: 3136
      longest_edge: 602112
```

> Do not use the legacy `max_pixels` / `min_pixels` keys. Transformers v5 accepts them only for backward compatibility and maps them onto `size`, mutating the image-processor class attribute in place — every processor of that class built later in the same process inherits the value.

### OpsImplementationConfig

`model.ops_implementation.*` — Attention, MoE, and fused op implementation.

Each `*_implementation` field selects the op implementation for that operation.
The type is `str` (not `Literal`) so third-party backends can be registered
without modifying the config class.

**Defaults depend on the host and variant.** The nine general-purpose fields
below default to `None` on `OpsImplementationConfig`, and `resolve_op` /
`VeomniOp` selects the host default for each `(op, variant)` from
`OP_REGISTRY.default_impl`:

Default candidates are checked in registration order against both hardware
and package requirements. If none is available, the fallback is explicitly
`eager`. Explicit implementations remain strict and raise when unavailable,
apart from the compatibility aliases documented below.

| Field | GPU | Ascend NPU | Cambricon MLU |
|---|---|---|---|
| `moe_implementation` | `fused_triton` | `fused_npu` | `fused_mlu` |
| `cross_entropy_loss_implementation` | `liger_kernel` | `chunk_loss` | `liger_kernel` |
| `rms_norm_implementation` | `liger_kernel` | `torch_npu` (`eager` for `unweighted`) | `liger_kernel` |
| `gated_mlp_implementation` | `liger_kernel` | `eager` | `liger_kernel` |
| `linear_implementation` | `eager` | `eager` | `eager` |
| `kv_round_implementation` | `none` | `none` | `none` |
| `rotary_pos_emb_implementation` | `liger_kernel` | `torch_npu` | `liger_kernel` |
| `rotary_pos_emb_vision_implementation` | `liger_kernel` | `torch_npu` | `liger_kernel` |
| `load_balancing_loss_implementation` | `triton` | `eager` | `eager` |

**Note:** `moe_implementation=fused_mlu` on MLU requires the Cambricon MLU Apex build, else fallback to `fused_triton`;
`liger_kernel` on MLU requires the Cambricon MLU liger_kernel build (the `liger_kernel` wheel
versioned `+mlu*`). Without it, MLU fields default to `eager`.

Explicit values are never rewritten, including explicit GPU values on NPU.
Unsupported NPU values such as `liger_kernel` or `fused_triton` raise during
validation, so a GPU YAML that pins them must drop those keys or replace them
for NPU runs. Qwen3.5's model-specific GatedDeltaNet fields are not in this
table and must be set to their Ascend values (`torch_npu`, `triton`, or
`fla_npu`) explicitly on NPU.

NPU validation runs at two times:

- **Config-parse time** (`OpsImplementationConfig.__post_init__`) for the
  nine general-purpose ops (`moe`, `cross_entropy_loss`, `rms_norm`,
  `gated_mlp`, `linear`, `kv_round`, `rotary_pos_emb`, `rotary_pos_emb_vision`,
  `load_balancing_loss`) and the Kimi K3 fields
  (`chunk_kda_implementation`, `situ_and_mul_implementation`). Errors fire
  immediately with a model-agnostic allow-list.
- **Model-build time** (instance-local `VeomniOp` resolution via the
  registry row's hardware requirement) for Qwen3.5-only ops (`rms_norm_gated`,
  `causal_conv1d`, `chunk_gated_delta_rule`). Validating these at config
  parse would force every NPU user to override them even when training
  non-Qwen3.5 models, so the check fires only when Qwen3.5 constructs its
  local handles. Qwen3.5 on NPU should select the Ascend backend of each of
  these three operations (`"torch_npu"`, `"triton"`, or `"fla_npu"`).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| attn_implementation | `Optional[Literal[...]]` | `"flash_attention_2"` | Attention implementation. Supported public values include `eager`, `sdpa`, `flash_attention_2/3/4`, `flash_attention_2_hub`, `flash_attention_3_hub`, `flex_attention`, `aiter`, `magi_attention`, `sage_attention`, and `native-sparse`. Under the VeOmni modeling backend, Eager, Flash, Flex, AITER, Magi, Sage, and SDPA values rewrite to the matching `veomni_*` registry names. The opt-in Hub backends require `MODELING_BACKEND=veomni`, `kernels==0.16.0`, and a compatible version-1 artifact from `kernels-community/flash-attn2` or `kernels-community/flash-attn3`. Both short and normalized Hub names are rejected on Ascend NPU before HF preloading; dependency/download errors do not fall back to local kernels. AITER is an AMD ROCm-only row that requires the `aiter` package; both `aiter` and `veomni_flash_attention_aiter` are rejected on Ascend before HF preloading. Local FA2/FA3 remain the defaults. FlexAttention requires NVIDIA CUDA and a model-provided native `BlockMask`; Ulysses currently requires it to be head-broadcast. SM90+ selects FA4 when supported, with Triton fallback for unsupported inputs; the registered mask builder uses 256×128 blocks on SM100+ and 128×128 elsewhere. MagiAttention requires the optional `--extra magi` install (`uv sync --extra gpu --extra magi`), a model-provided `MagiAttentionMask`, physical batch size 1, `cp_size == 1`, and zero attention dropout; it does not support KV-cache offsets. It requires NVIDIA SM100+ and uses CUTE DSL/JIT. SageAttention is inference-only and does not take a dense mask. |
| moe_implementation | `Optional[str] \| OpsSelection` | host default | MoE experts forward implementation. `fused_triton` uses Triton group-gemm (GPU, SM70+ or MLU); `fused_quack` uses Quack CUTLASS/CuTe (GPU, SM90+); `qat` runs the same fused GEMM with fake-quantized operands (`dtype=fp8` on SM90+ or AMD gfx942/gfx950; `dtype=fp4` remains SM90+ TileLang only); `deepgemm` runs native FP8 expert forward/dgrad/wgrad (Hopper SM90 / Blackwell SM100; see [requirements](../design/deepgemm_moe.md)); `fused_npu` uses the NPU group-gemm kernel; `fused_mlu` uses Apex grouped-GEMM on MLU; `eager` is the reference loop. Accepts a bare row name or a per-site `OpsSelection` mapping. Unset resolves to `fused_npu` on NPU, `fused_mlu` on MLU with Apex, and `fused_triton` otherwise; explicit incompatible values raise. |
| cross_entropy_loss_implementation | `Optional[str]` | host default | Cross-entropy loss. `liger_kernel` (GPU/MLU default) fuses `lm_head` linear + CE; requires VeOmni-patched modeling files that pass `hidden_states=`/`weights=` to `self.loss_function(...)` — unpatched HF models that pass logits will RuntimeError. `chunk_loss` is the hardware-agnostic chunked F.linear+CE (CUDA + NPU). `eager` is `F.cross_entropy`. |
| rms_norm_implementation | `Optional[str]` | host default | RMSNorm. Known values: `liger_kernel` (GPU/MLU default), `torch_npu` (NPU default for weighted variants; `unweighted` supports only `eager` on NPU and rejects explicit `torch_npu`/`npu`), `triton` (DeepSeek-V3 only; GPU only), `eager`. |
| gated_mlp_implementation | `Optional[str] \| OpsSelection` | host default | Gated MLP (`act(gate(x)) * up(x)`). Known values: `liger_kernel` (GPU/MLU default, SiLU only), `qat` (`dtype=fp8`, SM90+ or AMD gfx942/gfx950), `torchao` (`dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`; requires the optional `torchao` package, see [Low-Precision Training](low_precision_training.md)), `deepgemm` (real FP8 tensor-core forward/dgrad/wgrad; `dtype=fp8` only, SiLU/`swish` only, SM90/SM100), `eager`. Accepts a bare row name or a per-site `OpsSelection` mapping. There is no NPU backend, so unset resolves to `eager` on NPU. |
| linear_implementation | `Optional[str] \| OpsSelection` | host default | Dense projection for models that own their projections individually. Known values: `qat` (`dtype=fp8`, SM90+ or AMD gfx942/gfx950), `torchao` (`dtype=fp8`, `mxfp8`, `nvfp4`, or `mxfp4`, `standard` variant only; requires the optional `torchao` package, see [Low-Precision Training](low_precision_training.md)), `deepgemm` (real FP8 tensor-core forward/dgrad/wgrad; `dtype=fp8` only, `standard` and `grouped`, SM90/SM100), `eager`. Accepts a bare row name or a per-site `OpsSelection` mapping. Unset resolves to `eager`. Independent of `gated_mlp_implementation`, which covers models that run the fused gated-MLP row. |
| rotary_pos_emb_implementation | `Optional[str]` | host default | Rotary pos emb. Known values: `liger_kernel` (GPU/MLU default), `torch_npu` (NPU default), `triton` (per-model: DeepSeek-V3, DeepSeek-V4, Wan; GPU only), `eager`. Variants without a default row (such as `deepseek_v4`, `wan`, `interleave`, `mrope`) resolve to `eager` when unset. |
| rotary_pos_emb_vision_implementation | `Optional[str]` | host default | Independent implementation choice for the rank-3 vision layout of `rope/full`. Known values: `liger_kernel` (GPU/MLU default), `torch_npu` (NPU default). |
| load_balancing_loss_implementation | `Optional[str]` | host default | MoE load-balancing loss. `triton` (GPU default) uses the fused GPU kernel; `eager` (NPU and MLU default) is the pure-PyTorch reference. |
| rms_norm_gated_implementation | `str` | `"fla"` | Gated RMSNorm (Qwen3.5/Qwen4-Exp GatedDeltaNet `self.norm`). Known values: `eager`, `fla` (FLA `FusedRMSNormGated`; GPU, MLU, NPU), `torch_npu` (`npu_swiglu` for SiLU, eager gate multiply for sigmoid). |
| causal_conv1d_implementation | `str` | `"fla"` | Varlen depthwise causal conv1d (Qwen3.5 GatedDeltaNet pre-mixer). Known values: `eager`, `fla` (GPU, MLU, NPU), `triton` (vendored Triton-Ascend; requires `triton-ascend`). `eager` does not support the varlen path. |
| chunk_gated_delta_rule_implementation | `str` | `"fla"` | Chunk gated delta-rule kernel for Qwen3.5 linear attention. Known values: `eager`, `fla` (GPU, MLU, NPU), `flash_qla` (NVIDIA SM90-SM100), `triton` (vendored Triton-Ascend; requires `triton-ascend`), `fla_npu` (AscendC fused, through `fla_npu.ops.ascendc`; requires `fla_npu` + `triton-ascend`). `eager` does not support varlen training. |
| chunk_kda_implementation | `Optional[str]` | host default | Kimi K3 chunked KDA linear attention. Known values: `eager` (the `chunk_kda_naive` pure-PyTorch reference), `ascendc` (fused AscendC NPU with guarded routing, SHA-pinned chunk indices and version assertions; requires the out-of-tree `fla_npu` + `triton-ascend-kernels` builds), `fla` (CUDA `flash-linear-attention`; version-asserted against the K3 gating contract — refuses builds that carry the gating parameters only through `**kwargs`). Unset resolves to `ascendc` on NPU (falling back to `eager` when the packages are missing) and to `eager` elsewhere. |
| situ_and_mul_implementation | `Optional[str]` | host default | Kimi K3 SituGLU activation. Known values: `eager` (fp32 core, shared by the MoE expert loops), `triton` (fused Triton-Ascend NPU; requires `triton-ascend`). Unset resolves to `triton` on NPU (falling back to `eager` when the package is missing) and to `eager` elsewhere. |
| dsa_indexer_implementation | `Literal["eager", "cudnn", "cann", "tilelang"]` | `"eager"` | DeepSeek sparse-attention top-k indexer implementation. `tilelang` selects the DeepSeek-V4 Lightning Indexer kernel and requires an SM90+ CUDA GPU. `cann` selects the DeepSeek-V4 Ascend CANN Lightning Indexer and requires `cann_ops_transformer`; it covers unpacked and packed batches whose `position_ids` restart at 0 in every segment, plus context parallelism (a packed CP batch issues one call per intersected sample), and does not cover Ulysses parallelism or decode. The kernel does not compare `position_ids`. On the plain path the indexer tells it the query rows own the whole KV buffer, including an empty-cache prefill, and refuses decode. |
| dsa_attention_implementation | `Literal["eager", "flashmla_cudnn", "cann", "tilelang", "triton"]` | `"eager"` | DeepSeek sparse-attention implementation. `tilelang` selects the DeepSeek-V4 sparse MQA kernel and requires an SM90+ CUDA GPU. `triton` selects the same DeepSeek-V4 candidate contract on AMD ROCm; the optional indexer-loss teacher remains TileLang-only. `cann` selects the DeepSeek-V4 Ascend CANN sparse FlashMLA and requires `cann_ops_transformer`; it covers the same unpacked and packed batches as the `cann` indexer, runs any call that carries an `attention_mask` or explicit `topk_idxs` in eager (padded batches work, but those calls take the eager row), and runs layers that have no compressed rows in eager. The compressed selection must either span the local compressed table or be 512/1024 wide, the widths the kernel is built for, so an `index_topk` outside {512, 1024} must cover the whole compressed table; anything narrower is refused. |
| mhc_implementation | `Literal["eager", "cann", "tilelang"]` | `"eager"` | DeepSeek V4 manifold-constrained Hyper-Connection implementation. `tilelang` enables the forward/backward path provided by the `tile-kernels` package and requires an SM90+ CUDA GPU. `cann` selects the Ascend CANN fused pre/post kernels with a PyTorch final-head collapse and requires BF16 activations and `cann_ops_transformer`. |
| minimax_sparse_attention_implementation | `Optional[Literal["eager", "torch_npu"]]` | `None` | MiniMax sparse language attention. Defaults to fusion on Ascend and PyTorch elsewhere. Select `eager` to use PyTorch on Ascend. |
| qsa_attention_implementation | `Literal["eager", "tilelang", "torch_npu"]` | `"eager"` | Qwen4-Exp QSA sparse attention over the indexer's compact global token selection. `eager` expands the selection to a dense mask and is the numerical reference. `tilelang` gathers the selected K/V rows without the quadratic score tensor and requires `tilelang`, BF16 inputs, and an NVIDIA CUDA GPU. `torch_npu` prunes per-query-chunk KV intervals with an int8 scatter mask and runs `torch_npu.npu_fusion_attention` on Ascend NPUs (BF16). Both fused backends raise on an attention mask, have no KV-cache path, and fall back to `eager` with a warning for nonzero attention dropout. |
| qsa_indexer_implementation | `Literal["eager"]` | `"eager"` | Qwen4-Exp QSA block top-k. `eager` masks invisible blocks with finite `-1.0` and runs PyTorch top-k. Visible scores are ReLU outputs (`>= 0`), so `-1.0` stays below them without an `-inf` sentinel that faults Ascend TopKV2. On NPU the validity gather uses `int8`. Projections, RoPE, and the compressed-row gather stay in the model. |
| kv_round_implementation | `Optional[str] \| OpsSelection` | `"none"` | KV-cache and indexer-activation **storage** rounding. `none` leaves stored tensors unchanged and is the default; `eager` and `triton` round them to the inference storage dtype on every forward, which is what quantization-aware training needs to see. Accepts a bare row name or a per-site `OpsSelection` mapping. **`eager` here is not "off"** — unlike every other field, this family has no reference row that rounds nothing, which is why `none` exists. There is no host default. The model selects the `deepseek_v4` variant, which owns that model's two geometries (64-wide over the NoPE channels of a KV entry, 128-wide over a whole indexer head); `rope_features` at the call site picks between them. The `standard` variant is model-agnostic and takes the geometry as call arguments. |

#### Deprecated values

Values renamed by the move to instance-local `VeomniOp` handles still parse.
`OpsImplementationConfig` resolves them to the current name and logs a
deprecation warning. Set the new name explicitly; the old values will be removed
in a future release.

| Field | Deprecated value | Resolves to |
|---|---|---|
| `attn_implementation` | `veomni_<name>_with_sp` (FA2/FA3/FA4, their Hub forms, Flex, Magi) | `veomni_<name>`; Ulysses is applied inside the adapter |
| `moe_implementation` | `fused` | `fused_quack` on GPU, `fused_npu` on Ascend NPU, `fused_mlu` (with Apex) or `fused_triton` on MLU |
| `moe_implementation` | `fused_mlu_triton` | `fused_triton`, the same group-gemm kernel |
| `cross_entropy_loss_implementation` | `npu` | `chunk_loss`; the former `npu` name never had a third-party NPU kernel |
| `rms_norm_implementation`, `rotary_pos_emb_implementation`, `rotary_pos_emb_vision_implementation`, `rms_norm_gated_implementation` | `npu` | `torch_npu` |
| `causal_conv1d_implementation`, `chunk_gated_delta_rule_implementation` | `npu` | `triton`, the vendored Triton-Ascend kernel |
| `chunk_gated_delta_rule_implementation` | `npu_ascendc` | `fla_npu` |

An implementation name says which implementation a row calls, not which device
it runs on, so no value is named for the `npu` device alone. An Ascend row is
`torch_npu`, `triton` for vendored Triton-Ascend, `cann` for
`cann_ops_transformer`, or `fla_npu`. PyTorch math that only runs on NPU is
`eager`; MoE keeps the `fused_npu` name.
When `rms_norm_implementation` is left unset, each RMSNorm variant resolves its
own host default from `OP_REGISTRY`: weighted variants select `torch_npu` on
NPU while `unweighted` (Flux, LTX-2.3, DeepSeek-V4) selects `eager`.
An explicit `torch_npu` (including the deprecated `npu` alias) is rejected for
`unweighted`. Set its owning module's `rms_norm_implementation` to `eager`, or
leave the field unset to select the per-variant device default.

`rms_norm_implementation: qwen3_5` is rejected at parse time. `qwen3_5` was the
Qwen3.5 RMSNorm variant name, now `offset`, and never an implementation. Other
unknown values fail at model build with the registered implementations listed.

#### The Lightning Indexer KL objective (`dsa_indexer_loss`)

Set under **`model.model_config`**, not under `model.ops_implementation`. The
distinction matters because the YAML parser drops keys that are not fields of the
dataclass they land in, without complaining: a config that puts either name under
`ops_implementation` parses cleanly, trains the language-model objective alone and
reports no indexer metric.

```yaml
model:
  model_path: DeepSeek-V4-Flash-Base
  model_config:
    dsa_indexer_loss: true
    dsa_indexer_loss_coef: 1.0
  ops_implementation:
    dsa_indexer_implementation: tilelang
    dsa_attention_implementation: tilelang
```

The two are fields of DeepSeek-V4's own config, beside the
`output_router_logits` / `router_aux_loss_coef` pair that configures the model's
other auxiliary objective — a training objective is a property of the model,
while `ops_implementation` selects op implementations. They are therefore
DeepSeek-V4-only by construction: no other model's config declares them.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| dsa_indexer_loss | `bool` | `False` | Train the DeepSeek sparse attention Lightning Indexer with the DeepSeek-V3.2 eq. (4) sparse KL objective. Requires `dsa_indexer_implementation: tilelang` and `dsa_attention_implementation: tilelang`, both refused at model build before any weight is read, and `ulysses_size: 1` with `cp_size: 1`, refused on the first forward. GPU-only; NPU refuses it. No unsupported combination is silently downgraded. |
| dsa_indexer_loss_coef | `float` | `1.0` | Weight on the indexer KL when it is folded into the total loss. `0.0` switches the objective off entirely: no teacher is recomputed, no gradient reaches the indexer and no metric is reported, so it costs exactly what `dsa_indexer_loss: false` costs. Negative and non-finite values are refused. It is not a learning-rate knob for the indexer — see below before tuning it. |
| dspark_block_size | `int` | `0` | Speculative draft block size for DeepSeek-V4 DSpark (`mtp.*`) stages. `0` leaves DSpark disabled; set to a positive integer (e.g. `5` in released DeepSeek-V4-Flash checkpoints) alongside `num_nextn_predict_layers > 0` to build and train the `model.mtp` stages. |
| dspark_noise_token_id | `int` | `128799` | Noise token ID used to fill draft slots past slot 0 during speculative decoding. |
| dspark_target_layer_ids | `list[int] \| None` | `None` | Backbone decoder layer indices whose stream averages feed stage 0's `main_proj`. Defaults to the last 3 backbone layers (`[num_hidden_layers - 3, ..., num_hidden_layers - 1]`). |
| dspark_markov_rank | `int` | `256` | Bottleneck rank of the last DSpark stage's `DSparkMarkovHead` (`embed` + `head` residual over the shared LM head). |
| dspark_n_routed_experts | `int \| None` | `None` | Number of routed experts in each `mtp.*` stage; defaults to `n_routed_experts` when `None`. |
| dspark_num_experts_per_tok | `int \| None` | `None` | Top-k routed experts per token in each `mtp.*` stage; defaults to `num_experts_per_tok` when `None`. |
| mtp_loss_coef | `float` | `1.0` | Weight on the teacher-forced DSpark slot-0 cross-entropy loss (`aux_metrics["mtp_loss"]`) folded into the total loss. Must be finite and `>= 0`; `0.0` disables the MTP loss term. |
| freeze_mtp | `bool` | `False` | When `True`, freezes all `model.mtp` parameters and skips the MTP forward/loss during training. |

Both fields are serialised into the checkpoint's `config.json`, so a checkpoint
produced by a flag-on run reports `dsa_indexer_loss: true` when it is reloaded. To
serve such a checkpoint on an eager DSA stack, switch the objective off with
`dsa_indexer_loss: false` or `dsa_indexer_loss_coef: 0.0` under `model_config`;
otherwise the prerequisite check refuses the build.

The objective minimises `KL(target ‖ softmax(index_score))` over the compressed
candidates the sparse attention selected, where `target` is a teacher
distribution recomputed in the forward from that attention's own LSE. It is
summed over CSA layers, normalised per query token, scaled by
`dsa_indexer_loss_coef` and added to the total loss. Gradients from the KL reach the Lightning Indexer only — no language-model
parameter is on its backward path, which
`test_the_indexer_objective_moves_only_the_indexer` pins. That is a narrower claim
than "a flag-on run tracks a flag-off baseline step for step", which it does not;
see `dsa_indexer_loss_coef` below.

**The top-k has to actually bind, or this is not the paper's objective.** Eq. (4)
is a KL over the *selected* candidates, which is only a selection when a query row
has more causally visible compressed slots than `index_topk`. When it has fewer,
every visible slot is selected and the objective degenerates to the dense eq. (3).
Two things decide this and both are easy to get wrong:

- `max_seq_len / compress_rate` must comfortably exceed `index_topk`. At
  `max_seq_len: 2048` with a rate-4 CSA layer and `index_topk: 512` the two are
  exactly equal — the degenerate boundary, not a margin.
- The visible-slot count is per **sample**, not per packed row: compression
  windows and causal ranges restart at every `cu_seq_lens` boundary, so a query
  row only ever sees its own sample's slots. On a short-conversation SFT mixture
  the top-k never binds however large `max_seq_len` is. Long documents are what
  escape this, not a longer packed row.

`configs/text/deepseek_v4_indexer_loss.yaml` derives both numbers for a concrete
dataset and is the place to start from.

Four metrics are reported, all per micro-batch means:

| Metric | Meaning |
| --- | --- |
| `training/indexer_kl` | The objective itself, as a **per-layer** mean so runs with different CSA layer counts are comparable. The loss keeps the layer sum; only the metric is divided. |
| `training/indexer_kl_uniform` | `log(n_candidates) − H(target)`, the KL a student would pay knowing the candidate set and nothing about which slot matters. The scale `indexer_kl` has to be read against — it is not interpretable alone. |
| `training/indexer_kl_captured` | `1 − indexer_kl / indexer_kl_uniform`, formed per micro-batch and then averaged like any other auxiliary metric, so it is close to but not exactly that expression applied to the two values logged beside it. 1.0 reproduces the teacher, 0.0 is that zero-information student. A pretrained indexer sits at ~0.96 on the 4-layer reference checkpoint and ~0.99 on the 43-layer base one, from step 1 and flat: it arrives near-optimal, and the residual does not shrink because the teacher moves with the LM. This is the metric to watch — `indexer_kl`'s absolute scale also tracks how full the packing buffer is, so it ramps over the first few steps while this one does not. |
| `training/lm_loss_before_indexer_kl` | The language-model loss from before the KL was folded in, so a flag-on run has a curve comparable to a flag-off baseline. `training/foundation_loss` includes the KL. |

#### What `dsa_indexer_loss_coef` controls, and what it does not

It scales the KL where the loss is assembled, so it moves two things: the value of
`training/foundation_loss`, and the indexer's share of the global gradient norm —
hence how often `model.optimizer.max_grad_norm` clips. The four metrics above are
coefficient-free, so tuning it does not change how they read.

It is **not** a learning-rate knob for the indexer. Muon orthogonalises its update
and Adam divides by `sqrt(v)`, so both are invariant to a constant rescale of a
parameter's gradient: quartering the coefficient does not quarter how fast the
indexer moves. Only extreme values break that invariance, by pushing gradients under
Adam's `eps` or degrading the Newton-Schulz conditioning. Read it as "how much the
indexer objective may perturb the LM update", not "how hard the indexer trains".

That perturbation is measurable. A 43-layer DeepSeek-V4-Flash SFT run at
`dsa_indexer_loss_coef: 1.0` and `max_grad_norm: 1.0`, against three flag-off
baselines on bitwise-identical batches, over its first 375 steps:

| | flag off (3 runs) | flag on |
| --- | --- | --- |
| `grad_norm`, steps 60–100 | 0.245, over 1.0 on 0% of steps | 1.211, on 63% |
| `grad_norm`, steps 150–375 | 0.192 | 0.33 |
| MFU, steps 100–375 | 0.0373 / 0.0389 / 0.0394 | 0.0380 |
| LM loss, paired per step | within ±0.02% of each other | +0.5% to +1.9% |

The throughput cost sits inside the baselines' own ±2.9% spread, so the objective is
free on step time. The LM-loss offset is not noise: the three baselines agree to
0.02% on identical batches. Two channels produce it — the clip coefficient now
depends on the indexer's gradient, and a moving indexer selects different candidates
wherever the top-k binds — and neither is a gradient leak, which the test named above
rules out. Lowering the coefficient is the in-semantics lever against the first
channel only; the indexer's motion, and so the second channel, is coefficient-
invariant for the reason above.

Megatron-LM shares both channels and mitigates neither: `rg -in "indexer|dsa"` over
its `core/optimizer/__init__.py` and `core/optimizer/clip_grads.py` is empty — no
indexer param group, no clip exemption, no indexer learning rate. A per-indexer clip
group or learning rate is therefore a recipe choice beyond the reference, not a fix.

### DataArguments

`data.*` — Dataset paths, tokenization, and batching.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| train_path | `str` | **Required** | Path of the training dataset. Use comma to separate multiple datasets. Directories are scanned for `parquet` / `jsonl` / `json` / `csv` / `arrow` files; shards under one `train_path` must share a single format. Unsupported files and HuggingFace metadata files (`dataset_info*.json`, `state.json`, `metadata.jsonl`) are skipped with a rank-0 warning, and an explicitly listed unsupported file raises. Point `train_path` at the directory that holds the shards, not at a parent that also holds other layouts. |
| eval_path | `Optional[str]` | `None` | Path of the evaluation dataset. |
| train_size | `int` | `10_000_000` | Number of tokens for training (used to compute steps under dynamic batch). |
| train_sample | `int` | `10_000` | Number of samples for training (used to compute steps under non-dynamic batch). |
| data_type | `Literal["plaintext", "conversation", "diffusion", "classification", "dpo"]` | `"conversation"` | Type of the training data. |
| datasets_type | `str` | `"mapping"` | Single-source builder for a non-YAML `train_path`. Built-in values: `"mapping"`, `"iterable"`. |
| dataset_repeat | `bool` | `false` | Iterable-only. If true, replay the stream so one epoch can reach `train.max_steps` when the dump is shorter than that cap. If false, one pass ends the epoch. Each pass drops the last incomplete DP round. Mapping ignores this; `veomni_weighted_multisource` uses `stopping_strategy` instead. |
| multisource_datasets_type | `str` | `"interleave"` | Dataset builder when `train_path` is a YAML. Built-in value: `"interleave"`. |
| source_name | `str` | `None` | Dataset name. Loaded from multisource YAML if multisource is enabled. |
| dyn_bsz_buffer_size | `int` | `200` | Buffer size for dynamic batch size. |
| text_keys | `str` | `None` | Key to retrieve text from data. Auto-resolved: `"content_split"` for plaintext, `"messages"` for conversation, `"text"` for classification, `"chosen"` for DPO. |
| max_seq_len | `int` | `2048` | Maximum sequence length. |
| silent_exception | `bool` | `False` | Whether to ignore exceptions when loading data. |
| dataloader | `DataloaderConfig` | — | DataLoader construction parameters. |

### DataloaderConfig

`data.dataloader.*` — DataLoader construction parameters.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| type | `str` | `"native"` | Type of the dataloader. |
| num_workers | `int` | `2` | Number of workers for data loading. |
| prefetch_factor | `int` | `2` | Number of batches loaded in advance per worker. |
| persistent_workers | `bool` | `False` | Keep DataLoader worker processes alive between iterator recreations. |
| in_order | `bool` | `True` | Return worker-loaded batches in first-in, first-out order. Set `False` to avoid slow worker head-of-line blocking for uneven sample decode costs; checkpoint/resume ordering is not guaranteed in this mode. |
| drop_last | `bool` | `True` | Whether to drop the last incomplete batch. DiT `offline_embedding` forces `False`. |
| shuffle | `bool` | `True` | Shuffle the training data. Mapping datasets shuffle the sampler order, reseeded from `train.seed` each epoch; iterable datasets (including iterable multisource sources) shuffle through a streaming buffer. Energon datasets ignore it. DiT `offline_embedding` forces `False`. |
| pin_memory | `bool` | `True` | Whether to pin memory for the dataloader. |
| worker_num_threads | `Optional[int]` | `None` | Number of PyTorch threads used by each DataLoader worker. |
| use_background_prefetcher | `bool` | `False` | Enable background prefetching around the DataLoader. |

### TrainingArguments

`train.*` — Top-level training configuration.

| Field | Type | Default | Description |
| --- | --- | --- | --- |

| dyn_bsz | `bool` | `True` | Enable dynamic batch size for padding-free training. |
| dyn_bsz_runtime | `Literal["main", "worker"]` | `"main"` | Where dynamic batching runs. `"main"` keeps the legacy main-process batching path; `"worker"` batches inside DataLoader workers to support exact `StatefulDataLoader` resume. |
| dyn_bsz_count_mode | `Literal["total", "effective"]` | `"total"` | How dynamic batching counts tokens. `"total"` uses `attention_mask.sum()` (legacy behavior); `"effective"` counts only `labels != IGNORE_INDEX` for balancing while still applying a physical-token cap. |
| dyn_bsz_physical_overflow_ratio | `float` | `1.5` | Physical-token cap multiplier used with `dyn_bsz_count_mode="effective"`: `ceil(micro_batch_size * max_seq_len * ratio)`. Values above `1.0` allow controlled physical overflow so effective-token batching does not degenerate into total-token batching. |
| micro_batch_size | `int` | `1` | Number of samples per iteration on each device. |
| global_batch_size | `Optional[int]` | `None` | Global batch size. If `None`, uses `micro_batch_size × dp_size`. |
| loss_reduction | `Literal["sample_mean", "token_mean"]` | `"sample_mean"` | *SeedOmni (`OmniTrainingArguments`) only.* How a gradient-accumulation window is averaged: `"sample_mean"` weights every micro-batch equally; `"token_mean"` weights each micro-batch by the loss node's reported `_loss_tokens` count and normalizes gradients by the window total. |
| num_train_epochs | `int` | `1` | Number of training epochs. |
| pad_to_length | `bool` | `False` | Pad packed sequences to a fixed length (requires `dyn_bsz`). |
| bsz_warmup_ratio | `float` | `0` | Ratio of batch size warmup steps. |
| bsz_warmup_init_mbtoken | `int` | `200` | Initial number of tokens in a batch during warmup. |
| enable_full_determinism | `bool` | `False` | Seed everything and disable nondeterministic kernels. Bitwise repeatability additionally needs `VEOMNI_DETERMINISM_STRICT=1`; see [Reproducibility](#reproducibility). |
| enable_batch_invariant_mode | `bool` | `False` | Enable batch invariant mode. |
| sync_each_train_step | `bool` | `True` | Synchronize the accelerator before each training step's forward/backward work. Disable to allow async dataloader and H2D work to overlap with the next step. |
| empty_cache_steps | `int` | `500` | Steps between device-cache cleanup calls. A non-positive value disables scheduled cleanup. |
| gc_steps | `int` | `500` | When positive, disable automatic Python GC and run `gc.collect()` every N steps. A non-positive value leaves automatic GC enabled and disables scheduled collection. |
| eval_steps | `int` | `0` | Steps between evaluations. `0` to disable. |
| eval_epochs | `int` | `1` | Epochs between evaluations. `0` to disable. |
| seed | `int` | `42` | Random seed. |
| max_steps | `Optional[int]` | `None` | Max training steps per epoch (debug only). |
| moe_load_balance_monitor_interval | `int` | `0` | Log a globally reduced MoE expert-load heatmap every N steps. `0` disables monitoring. |
| wandb | `WandbConfig` | — | Weights & Biases logging. |
| profile | `ProfileConfig` | — | Torch profiler settings. |
| channel_loss | `ChannelLossConfig` | — | Detached per-channel causal-LM loss logging. |
| checkpoint | `CheckpointConfig` | — | Checkpoint saving and loading. |

### Reproducibility

`enable_full_determinism: true` seeds Python, NumPy, Torch and the accelerator,
and disables cuDNN autotuning. It does **not** change which SDPA backend runs,
and it is **not** sufficient for a bitwise-reproducible run on its own.

Determinism has two strengths, and only one of them enforces anything:

| Mode | How to enable | Behaviour on an operator with no deterministic kernel |
| --- | --- | --- |
| Default | `enable_full_determinism: true` | prints a warning, then runs the **nondeterministic** kernel |
| Strict | the above **plus** `VEOMNI_DETERMINISM_STRICT=1` | raises, or picks a deterministic kernel where one exists |

The SDPA backwards have nondeterministic kernels, and `enable_full_determinism`
does not narrow the SDPA backend list, so on a path that lands there the default
mode leaves low-order bits of e.g. an attention projection's gradient varying
between runs; the difference compounds over steps. FlashAttention is a separate
story: `enable_full_determinism` asks for its deterministic kernel in both modes
(see below), so it stops contributing here unless a caller overrides that.
Strict mode is opt-in because the deterministic kernels are slower.

`FLASH_ATTENTION_DETERMINISTIC` is set by `enable_full_determinism` in **both**
modes — it is not switched on by strict mode. It selects the *kernel*: the
adapter in `veomni/ops/kernels/attention/standard/flash.py` reads it per call and
forwards `deterministic=` to FlashAttention. Strict mode selects the
*enforcement* (`warn_only`), i.e. what happens elsewhere when no deterministic
kernel exists.

Both are overridable at the call site, and an explicit value always beats the
environment:

| Setting | Environment | Explicit argument |
| --- | --- | --- |
| Enforcement | `VEOMNI_DETERMINISM_STRICT=1` | `enable_full_determinism(seed, strict=True)` |
| Flash kernel | `FLASH_ATTENTION_DETERMINISTIC=1` | `deterministic=` passed to the attention call |

`enable_full_determinism(seed, strict=True)` and `VEOMNI_DETERMINISM_STRICT=1`
produce the same result; the keyword exists so a launcher that cannot set
environment variables still gets strict mode. `wan` resolves the flash flag
itself and passes `deterministic=` explicitly, which is why that value wins over
the variable.

Two things strict mode does not do:

- It does not narrow the SDPA backend list. A masked-attention path that lands
  on a nondeterministic backend simply raises under `strict` rather than
  silently degrading, so a configuration that needs bitwise equality there has
  to narrow the backends itself.
- It does not cover every custom kernel. MoE expert routing and the scatter-add
  style reductions in `veomni/ops/` have their own atomic-accumulation kernels
  with no deterministic variant; strict mode cannot make those bitwise.
  `enable_batch_invariant_mode` is a different guarantee (one token's result does
  not depend on what else shares its batch), not a substitute for this one.

So running a config twice under strict mode reproduces bit for bit **only if
every kernel the run executes has a deterministic path** — true for the
mask-attention and dense-MLP families exercised in CI, not guaranteed for a
configuration that routes through one of the kernels above. When it does hold,
`loss` and `grad_norm` match exactly rather than approximately, which is what
makes them usable as a refactoring check.

### TorchCompileConfig

`model.accelerator.torch_compile.*` — per-block `torch.compile` options. A model
wraps the blocks it declares eligible, so `enable: true` is all a supported model
needs; SeedOmni adds a per-module gate on top. See
[Per-Block torch.compile](../key_features/torch_compile.md) for which blocks
compile, the difference between the two trainers, and the measured payoff.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable | `bool` | `False` | Compile the blocks this model declares. |
| backend | `Optional[str]` | `"inductor"` | Backend passed to `torch.compile`. |
| mode | `Optional[str]` | `None` | Mode passed to `torch.compile`. `None` uses the `inductor` default. `"reduce-overhead"` enables CUDA Graphs and requires `model.accelerator.fsdp_config.reshard_after_forward=False`; must be `None` when `backend="cudagraphs"`. |
| fullgraph | `bool` | `True` | Whether to pass `fullgraph=True` to `torch.compile`. |
| dynamic | `bool` or unset | unset | Whether to pass `dynamic` to `torch.compile`. Leave it unset: torch compiles a static first graph and promotes it when a shape changes. `False` turns that promotion into a hard `FailOnRecompileLimitHit` once `torch._dynamo.config.cache_size_limit` (8) is exhausted — `pad_to_length` pins the text token count but not a vision tower's patch count. `True` traces symbolically from the first call and breaks custom autograd `Function`s that chain two Triton kernels (the fused-Triton MoE experts). |

### OptimizerConfig

`model.optimizer.*` — Optimizer and learning-rate schedule.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| type | `Literal["adamw", "adafactor", "anyprecision_adamw", "muon", "hyper_muon", "master_fp32_adamw", "full_fp32_adamw", "cpu_offload_adamw", "qwen38_muon"]` | `"adamw"` | Optimizer type. The FP32 variants use FP32 master weights; `cpu_offload_adamw` supports selective CPU state offload. `muon` and [`qwen38_muon`](qwen38_muon.md) combine Muon with AdamW. `hyper_muon` uses HyperParallel Muon and AdamW. `adafactor` builds `DistributedAdafactor`. Hyper FSDP does not support `anyprecision_adamw` or `adafactor`. |
| lr | `float` | `5e-5` | Maximum / default learning rate. |
| lr_min | `float` | `1e-7` | Minimum learning rate. |
| lr_start | `float` | `0.0` | Starting learning rate for warmup. |
| lr_warmup_ratio | `float` | `0` | Ratio of learning rate warmup steps. |
| lr_decay_style | `str` | `"constant"` | Learning rate scheduler (`"constant"`, `"linear"`, `"cosine"`). |
| lr_decay_ratio | `float` | `1.0` | Ratio of learning rate decay steps. |
| weight_decay | `float` | `0` | Weight decay. AdamW applies it decoupled (`p *= 1 - lr * weight_decay` each step), outside the gradient. |
| no_decay_modules | `List[str]` | `[]` | Modules excluded from weight decay (e.g. `RMSNorm`). |
| no_decay_params | `List[str]` | `[]` | Parameters excluded from weight decay (e.g. `bias`). |
| max_grad_norm | `float` | `1.0` | Gradient clipping norm. |
| grad_clip_scope | `Literal["per_module", "global"]` | `"per_module"` | How OmniTrainer applies `max_grad_norm` across OmniModules. `"per_module"` clips each module independently; `"global"` measures each module unclipped then scales all modules by one coefficient. A single-model job has one module, so the two agree. |
| betas | `Tuple[float, float]` | `(0.9, 0.95)` | AdamW betas (`beta1`, `beta2`). |
| muon_lr | `Optional[float]` | `None` | Learning rate for Muon-managed 2-D/3-D weights. Unset: inherits `lr` under `match_rms_adamw`, else `25×lr` under `original`. |
| muon_momentum | `float` | `0.95` | Momentum factor for Muon. |
| muon_nesterov | `bool` | `True` | Enable Nesterov momentum for Muon. |
| muon_weight_decay | `float` | `0.0` | Decoupled weight decay for Muon parameter groups. |
| muon_ns_steps | `int` | `5` | Number of Newton–Schulz iterations. |
| muon_ns_coefficients | `List[float]` | `[3.4445, -4.7750, 2.0315]` | Quintic Newton–Schulz polynomial coefficients. |
| muon_eps | `float` | `1e-7` | Numerical-stability epsilon used in spectral-norm normalization. |
| muon_adjust_lr_fn | `Literal["original", "match_rms_adamw"]` | `"match_rms_adamw"` | Per-matrix learning-rate adjustment strategy. |
| muon_head_group_size | `int` | `0` | Attention heads per Newton–Schulz block ("Muon Split"). `0` orthogonalizes each projection as one matrix, `1` is per-head, `g>1` groups `g` heads. Any value `>= 1` requires `muon_head_split_modules`. |
| muon_head_split_modules | `List[str]` | `[]` | Projections to head-split, each a leaf module name or a dotted path suffix, e.g. `[self_attn.q_b_proj]`. An entry that would split two *nested* projections is rejected with the qualified names to use instead. No default — required when `muon_head_group_size >= 1`. |
| muon_expert_zero_comm | `bool` | `False` | Use whole-expert `Shard(0)` when the FSDP+ExtraParallel topology permits zero-communication expert Muon updates. Falls back to `Shard(1)` when the topology does not permit it. |
| muon_expert_ns_max_experts | `int` | `-1` | Chunked Newton–Schulz for a local-expert stack on device (the `muon_expert_zero_comm` path). `-1` (default) **disables** chunking: the whole stack is orthogonalized in one call, which is fastest and needs the most NS workspace. A positive value bounds the workspace at `max_experts × min(M, K)²` instead of `local_experts × min(M, K)²`, using balanced slices of at most that many experts. Costs a few percent of step time; enable it only when the unchunked workspace would OOM. This is a constructor-level switch, not resumable state: it is not written to the optimizer checkpoint, so a resume always uses the value the current run configured. |
| muon_ns_implementation | `Literal["std", "gram", "gram_quack"]` | `"gram_quack"` | Newton–Schulz backend: standard, pure-PyTorch Gram-NS, or Gram-NS with quack kernels (default; falls back to `gram` if unavailable). |
| muon_gram_ns_reset_iterations | `List[int]` | `[2]` | Restart indices for Gram Newton–Schulz (ignored by `std`). |
| state_offload | `Literal["none", "cpu"]` | `"none"` | Optimizer-managed state offload. `none` disables it (training state may still be offloaded by `model.accelerator.fsdp_config.offload`); `cpu` keeps the moment states in host buffers, lowering peak device memory (supported for `type="adamw"` and `type="muon"`: `adamw` swaps its two moments in batches, and `muon` streams its single momentum buffer one parameter at a time while its AdamW leaf swaps in batches). It cannot be combined with selective ExtraParallel parameter CPU offload. |
| state_offload_device_memory_fraction | `float` | `0.8` | With `state_offload="cpu"`, fraction of currently free device memory used to size one streamed batch of `SwapAdamW` optimizer states (for `type="adamw"`, and for the AdamW sibling leaf under `type="muon"`). It is recomputed every step; an AdamW parameter whose states exceed it cannot be swapped in and `step()` raises. Muon's own momentum streaming is not capped by this setting. |
| state_offload_pin_memory | `bool` | `True` | With `state_offload="cpu"`, pin the host-side optimizer state buffers. Disable if page-locked memory is scarce. A failed pinned allocation degrades to pageable buffers (rank-0 warning) instead of failing the run. |

### WandbConfig

`train.wandb.*` — Weights & Biases logging.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable | `bool` | `False` | Enable W&B logging. |
| project | `str` | `"VeOmni"` | W&B project name. |
| name | `Optional[str]` | `None` | W&B experiment name. |
| id | `Optional[str]` | `None` | W&B run ID for resuming a previous run. |

### ProfileConfig

`train.profile.*` — Torch profiler settings.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable | `bool` | `False` | Enable profiling. |
| start_step | `int` | `1` | Start step for profiling. |
| end_step | `int` | `2` | End step for profiling. |
| trace_dir | `str` | `"./trace"` | Directory to save profiling traces. |
| record_shapes | `bool` | `True` | Record input tensor shapes. |
| profile_memory | `bool` | `True` | Record memory usage. |
| with_stack | `bool` | `True` | Record stack traces. |
| with_modules | `bool` | `False` | Record module hierarchy in profiler traces. |
| rank0_only | `bool` | `True` | Profile rank 0 only. |

### ChannelLossConfig

`train.channel_loss.*` — Detached per-channel causal-LM loss logging.

This is an observability-only side channel. It computes detached per-token CE
from the model loss inputs, aggregates by packed-sequence source metadata, and
adds metrics such as `channel_loss/<source-id>__<source>` to the normal step metrics. It does
not change the returned training loss or gradients. Fused-loss backends may
recompute the LM-head projection on sampled steps, so the default interval is
10 steps; set `interval=1` for per-step metrics. DiT trainers and
`data.data_type="classification"` are not supported because they do not optimize
a causal-LM objective. `BaseRLTrainer` is unsupported because it packs source
alignment metadata after the common step lifecycle. In DPO training, only the policy-model forward is observed; the
reference-model forward is excluded, and the chosen/rejected segments both use
their preference pair's source metadata. If distinct source names sanitize to
the same metric key, the stable source-ID prefix keeps their time series
distinct from the first emission.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable | `bool` | `False` | Enable channel loss logging. |
| interval | `int` | `10` | Compute and log channel loss every N optimizer steps. |
| source_id_keys | `List[str]` | `["channel_id", "source_id", "dataset_id", "ds_idx"]` | Batch metadata keys to read as channel/source IDs. |
| source_name_keys | `List[str]` | `["channel_name", "source_name", "dataset_name", "data_name"]` | Batch metadata keys to read as display names. |
| extra_strip_keys | `List[str]` | `["cur_token_num"]` | Extra metadata keys removed before model forward. |
| loss_metric_prefix | `str` | `"channel_loss"` | Prefix for average CE metrics. |
| weighted_loss_metric_prefix | `str` | `"channel_loss_weighted"` | Prefix for loss-sum divided by all logged step tokens. |
| token_count_metric_prefix | `str` | `"channel_tokens"` | Prefix for supervised token-count metrics. |
| log_weighted_loss | `bool` | `True` | Log weighted loss metrics. |
| log_token_count | `bool` | `True` | Log token-count metrics. |
| strict | `bool` | `False` | Raise when source metadata is missing or cannot be aligned with packed segments; otherwise skip invalid batches. |

Sampled steps also report `samples/<source>`, `input_tokens/<source>`, and
`label_tokens_per_sample/<source>`, using the same source-qualified suffix as
channel loss. Counts accumulate over micro-batches,
merge segments across SP (Ulysses/CP), and sum across DP; padding is excluded.
`label_tokens_per_sample` divides the summed supervised tokens by samples,
not by packed batches. The existing `source_repeat` divides repeated sample
counts (for example, chosen/rejected segments represent one preference pair).
These are detached data metrics; DPO objective and completion masking are separate.

### GradientCheckpointingConfig

`model.accelerator.gradient_checkpointing.*` — Activation recomputation settings.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable | `bool` | `True` | Enable gradient checkpointing. Master switch: with it off, the fields below have no effect. |
| debug | `bool` | `False` | Enable [checkpoint debugging](https://docs.pytorch.org/docs/stable/checkpoint.html#torch.utils.checkpoint.set_checkpoint_debug_enabled). |
| enable_reentrant | `bool` | `False` | Use reentrant gradient checkpointing. Reentrant checkpointing cannot carry a recompute context or run SAC. MiniMax-H3 rejects this option when enabling checkpointing. |
| early_stop | `bool` | `True` | Stop non-reentrant checkpoint recomputation as soon as all needed tensors are computed. PyTorch ignores this option when `enable_reentrant=True`. |
| recompute_layers | `int` | `-1` | How many blocks recompute, counted from the end of the stack: `-1` = all, `N` = the last `N`, `0` = none. See [Layer-scoped recomputation](#layer-scoped-recomputation). |
| selective_recompute_layers | `int` | `0` | How many of those blocks run selective activation checkpointing (SAC) instead, counted from the front of the recomputed range. Needs `enable_reentrant=False`. |
| save_ops | `List[str]` | `[]` | Operators SAC keeps instead of recomputing, on top of the attention set it always keeps. Empty means that attention set alone. |

#### Layer-scoped recomputation

`recompute_layers`, `selective_recompute_layers` and `save_ops` pick *which*
blocks recompute, without touching model code. The framework finds the stack
itself, from `model.basic_modules` plus `model._no_split_modules` — the same
class set FSDP2 shards on, so both agree on what a block is. Every
`nn.ModuleList` / `nn.Sequential` holding at least two matching children is a
candidate; candidates sharing a parent are folded into one sequence in
registration order (Flux: `blocks` + `single_blocks` = 57 blocks, the order the
model runs them). The parent that wins is the one named by a class in
`model.basic_modules`, else the one holding trainable parameters, else the one
with more blocks. Candidates under another parent — a vision tower beside the
decoder — are reported and stay outside the counts, since one "last N blocks"
cannot speak about two independent stacks. A model declaring neither list falls
back to the `gradient_checkpointing` marker HF puts on checkpointed blocks.

Counting is always from the end, so the recomputed range is the last
`recompute_layers` blocks, and the blocks in front of it keep their activations
— that is the dial: fewer recomputed blocks, more activation memory. Inside the
range the first `selective_recompute_layers` blocks run SAC, keeping the
operators named in `save_ops` (plus the attention set every SAC run keeps) and
recomputing the rest; the blocks after them recompute in full. A count larger
than the stack means the whole stack, and `recompute_layers: 0` keeps every
block's activations while checkpointing stays on.

When calling `build_parallelize_model` directly with an active
`RecomputePolicy`, its `use_reentrant` must match `enable_reentrant`; conflicting
settings raise before checkpointing is enabled. Model-specific restrictions
still apply, such as H3's requirement for non-reentrant checkpointing. The
framework installs its reentrant checkpoint function only after the model and
policy have accepted the setup.

When its context cannot be carried, SAC is dropped and the blocks in its range
recompute in full, with a warning naming the reason:

- `enable_reentrant=True` — torch takes no `context_fn` under reentrant
  checkpointing.
- Activation offload is on — the offload owns the checkpoint boundary.

A third case is not about SAC but about reaching the blocks at all: a model that
drives `torch.utils.checkpoint` itself (ltx2_3) leaves no entry point to
replace, and the framework reports that the blocks are not covered.

`torch.compile` together with SAC is allowed, and warns that the combination is
unverified.

The plan is logged once at rank 0, per layer: `stack=blocks+single_blocks (57
blocks, folded blocks=19, single_blocks=38); blocks 0-9 SAC, 10-56 full
recompute`.

#### The runtime recompute context

A model whose blocks run under their own parallel state (SeedOmni
`ModuleRuntime`) needs that state current in the replayed forward too, and the
recompute runs in backward, outside the `module_context` the forward was wrapped
in. The runtime hook `VeOmniModelRuntime._recompute_context()` supplies it: the
base returns `None` (torch's default context), while SeedOmni returns
`partial(use_parallel_state, self.module_name)`. What it returns is built into
the run's recompute policy, so the model's
`gradient_checkpointing_enable(context_fn=...)` and every block the policy binds
recompute inside the same context.

Because reentrant checkpointing cannot carry a context at all, a runtime whose
hook returns one rejects `enable=True` together with `enable_reentrant=True`
(`ValueError` naming `enable_reentrant`) rather than recomputing with the wrong
parallel state current.

### AcceleratorConfig

`model.accelerator.*` — Everything about how one model is placed on the hardware:
topology, device initialization, activation recomputation, and compilation.
Weight loading (`broadcast_model_weights_from_rank0`, `extra_parallel_stream_load`)
lives on `model.*`, not here.

The config resolves itself. `__post_init__` reads `WORLD_SIZE`, derives `dp_size`
from the non-DP dimensions, fills in whichever of `dp_replicate_size` /
`dp_shard_size` was left at `-1`, and enforces the init-device rules — no
surrounding `TrainingArguments` required. `world_size` and `dp_size` are exposed
as plain attributes rather than fields, so they are derived rather than
configured and never round-trip through a saved config.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| dp_replicate_size | `int` | `-1` | HSDP replicate degree for both dense and MoE parameters. `-1` derives it from `dp_size` and `dp_shard_size`. |
| dp_shard_size | `int` | `-1` | HSDP shard degree. `-1` derives it from `dp_size` and `dp_replicate_size`. Setting neither gives pure sharding (`dp_replicate_size=1`). |
| tp_size | `int` | `1` | Tensor parallel size. |
| ep_size | `int` | `1` | Expert parallel size, should be fit into dp_shard group if HSDP enabled |
| ep_outside | `bool` | `False` | Expert parallelism outside in EP-FSDP. |
| extra_parallel_sizes | `List[int]` | `[]` | Sizes of additional parallel dimensions; EP is appended automatically. |
| extra_parallel_placement_innermost | `List[bool]` | `[]` | Whether each additional parallel dimension is placed innermost relative to FSDP. |
| extra_parallel_names | `List[str]` | `[]` | Names of additional parallel dimensions; `ep` is appended automatically. |
| pp_size | `int` | `1` | Pipeline parallel size. |
| ulysses_size | `int` | `1` | Ulysses sequence parallel size. |
| enable_async | `bool` | `False` | Enable async Ulysses. |
| cp_size | `int` | `1` | Ring-attention context parallel size. |
| allow_hybrid_cp | `bool` | `False` | Explicit Qwen4-Exp opt-in for simultaneous Ulysses and context parallelism on compatible GPU/NPU backends. The combined degree must divide both GDN key and value head counts; other model families retain their capability guards. GDN uses sequence-to-head exchange, not recurrent-state context sharding. Hardware numerical and checkpoint-resume qualification remain profile-specific. |
| skip_sp_gather_between_modules | `bool` | `False` | Run-wide SeedOmni switch: every module's `post_forward` hands its sequence-parallel shard directly to the next module instead of all-gathering full-sequence tensors onto `conversation_list` (`encode`/`vision` -> `llm` and `llm` -> `decode`). Global to the run — per-module YAML overrides are ignored, since one side of a handoff gathering while the other does not would leave the backbone with a shard-sized input and full-length positions. |
| init_device | `Literal["cuda", "meta", "npu", "mlu"]` | `"meta"` | Device for model weight initialization. `"meta"` is required for FSDP2 and also works for multi-rank DDP; a run with no FSDP wrap (`fsdp_size == 1`) must name an accelerator. |
| fsdp_config | `FSDPConfig` | — | FSDP sharding configuration. |
| offload_config | `OffloadConfig` | — | Activation offload settings. |
| gradient_checkpointing | `GradientCheckpointingConfig` | — | Activation recomputation settings. |
| torch_compile | `TorchCompileConfig` | — | Per-block `torch.compile` settings. |

### FSDPConfig

`model.accelerator.fsdp_config.*` — FSDP sharding configuration.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| fsdp_mode | `Literal["ddp", "fsdp2", "hyper_fsdp2", "eager"]` | `"fsdp2"` | Data parallel mode. `"hyper_fsdp2"` selects HyperParallel FSDP/HSDP for training, excluding SeedOmni. `"eager"` skips every wrapper for the single-process Omni inference path (`_init_eager_inference`). |
| fsdp_scope | `Literal["module", "model"]` | `"module"` | SeedOmni: `"module"` wraps each OmniModule independently; `"model"` wraps the composed `OmniModel` once (one FSDP tree). Wrap targets are each child's `_no_split_modules` scoped as `{child}.{ClassName}`; leftover params unshard on `OmniModel.forward()`. Per-module DDP / ExtraParallel / `init_device` / SP-CP-TP-PP overlays are unused under `"model"` (module YAML is not rewritten); the top-level accelerator topology is used. |
| reshard_after_forward | `bool` | `True` | Reshard after forward (FSDP2). |
| reshard_after_backward | `bool` | `True` | Reshard after backward (FSDP2). |
| forward_prefetch | `bool` | `True` | Enable forward prefetch. |
| offload | `bool` | `False` | Enable CPU offload. Cannot be combined with `model.optimizer.state_offload="cpu"`: both move training state to host, and the combination is rejected at config parse time. |
| offload_pin_memory | `bool` | `True` | Pin the CPU offload buffers, matching torch's `CPUOffloadPolicy` default. Set `False` to keep offloaded shards pageable, so a large-MoE job is not charged non-reclaimable Shmem. |
| expert_fsdp_shard_dim | `Optional[int]` | `None` | Override EP expert FSDP2 placement: `0` shards whole experts, `1` splits matrix rows. `None` preserves the existing placement/Muon policy; explicit values override it. Dim 0 requires evenly divisible local expert stacks. Applies to BF16 and FP8; see [FP8 MoE](../design/deepgemm_moe.md#whole-expert-fsdp-sharding-and-ep-combine). |
| expert_weight_fp8_all_gather | `bool` | `False` | Gather DeepGEMM routed expert weights as E4M3 payloads and 128x128 block scales. Ignored when no experts use `deepgemm`. Selected experts require native FSDP2, BF16 mixed precision, block-aligned shards and no CPU offload. See [FP8 MoE](../design/deepgemm_moe.md#optional-fp8-parameter-all-gather). |
| low_precision_reduce_scatter_comm | `bool` | `False` | Use `mixed_precision.param_dtype` (BF16 or FP16) for node-local FSDP2 ReduceScatter communication while keeping FP32 accumulation. See the precision and topology tables below. |
| max_load_broadcast_size | `float` | `20.0` | Maximum size (in GB) of parameters broadcasted from rank 0 during loading weights (FSDP2). Parameters exceeding this threshold will be chunked according to the parallel plan before broadcasting. |
| mixed_precision | `MixedPrecisionConfig` | — | Mixed precision configuration. |
| hyper_parallel | `HyperParallelFSDPConfig` | — | Hyper FSDP communication and prefetch settings; see below. |

Set `low_precision_reduce_scatter_comm: true` to communicate gradients in `mixed_precision.param_dtype`
while keeping `mixed_precision.reduce_dtype: float32`. There is no separate communication-dtype setting;
use a YAML boolean, not a quoted string or dtype name.

```yaml
model:
  accelerator:
    fsdp_config:
      mixed_precision:
        enable: true
        param_dtype: bfloat16
        reduce_dtype: float32
      low_precision_reduce_scatter_comm: true
```

#### Which training layouts use it?

The following assumes a valid custom configuration on CUDA. A node means a physical machine, not a worker
process. VeOmni checks the actual ReduceScatter (RS) group, not the FSDP/HSDP strategy name.

| Training layout | RS behavior | Warning or error? |
| --- | --- | --- |
| Single-node FSDP with multiple GPUs | Communicate in `param_dtype`; sum in FP32 | No fallback warning |
| Multi-node FSDP whose RS group spans machines | Keep native PyTorch RS | Warning; training continues |
| HSDP with RS inside each node and AllReduce between nodes | Communicate RS in `param_dtype`; replica AllReduce stays FP32 | No fallback warning |
| HSDP whose RS group spans machines | Keep native communication for all replica-linked shard groups | Warning; training continues |
| Node identity cannot be determined | Keep native communication for all replica-linked shard groups | Warning; training continues |
| RS group contains only one rank | Keep native communication and scaling | No fallback warning |
| Option disabled, or supported parameter/reduction dtypes are equal | Keep native communication without topology checks | No fallback warning |

Fallback warnings are emitted by each affected shard group's rank zero when its decision is first cached
for a model initialization, not on every backward pass. Unsupported precision combinations still raise
configuration errors; real communication failures are not hidden by fallback.

#### How it works

When the option is enabled with BF16/FP16 parameters, FP32 reduction and eligible topology,
VeOmni converts the FP32 ReduceScatter input to `mixed_precision.param_dtype`, performs an all-to-all over
the shard group, and accumulates directly into the FP32 output. HSDP replica AllReduce stays native FP32;
parameter AllGather is unchanged.

![Native FP32 ReduceScatter compared with node-local BF16 or FP16 all-to-all transport followed by local FP32 sum and scaling. Both paths retain FP32 ReduceScatter input and output. HSDP replica AllReduce remains native FP32, using SUM on the custom path because full-mesh scaling is applied in the ReduceScatter hook. Parameter AllGather is unchanged.](../assets/reduce_scatter_transport.png)

PyTorch allocates and packs the full input in `reduce_dtype` before invoking the collective callback,
so this implementation retains the initial FP32 buffer. A separately tested Direct16 allocator prototype
avoids that FP32 staging, but is **not integrated**: the allocator API does not identify input versus output
allocations, so the prototype depends on a pinned PyTorch caller, source fingerprint and allocation order.
A supported role-aware allocation interface would be preferable to shipping that dependency.

At model initialization, VeOmni checks each module's actual ReduceScatter process group, including the
combined shard/sequence-parallel group and any expert-specific shard groups. Multi-rank groups are eligible
only when every member reports the same valid Linux kernel boot ID (`/proc/sys/kernel/random/boot_id`).
Container hostnames, local rank numbers and configured shard sizes are not used as evidence of node locality.
Isolated container boot IDs may conservatively cause a fallback even on one physical node.

HSDP replica-linked shard groups must all qualify, preventing replicas from mixing the custom force-SUM
scaling contract with native reduction scaling. Unrelated module meshes may choose different paths.
Decisions are cached by process group within one model initialization; no detection runs during backward.
Only named 1D shard meshes and 2D replica/shard meshes are supported; other dimensionalities are rejected
before process-group lookup rather than skipping replica consensus.

This is a conservative performance guard, not a guarantee of acceleration on every node-local interconnect
or bucket size. All-to-all can increase cross-node NIC traffic despite using a smaller dtype.

Budget two additional full-size low-precision buffers per in-flight reduction: one for the converted
input and one for the all-to-all receive data. For a 1 GiB BF16/FP16 gradient bucket, these add 2 GiB
of live tensor storage alongside the native-sized FP32 input and output buffers. Allocator/workspace
overhead and overlapping reductions can further affect peak device memory.

Modules excluded via `modules_to_ignore_in_mixed_precision` deliberately retain native FP32 communication:
their gradients are genuine FP32 values, so low-precision transport would discard the precision they preserve.

Finite gradients computed in the matching 16-bit dtype round-trip through the FP32 reduction buffer exactly.
The final reduction need not be bitwise identical to native FP32 ReduceScatter because addition order may differ.
Exact conversion also does not guarantee the same overflow behavior as native AVG: this path sums
before scaling, so extreme finite BF16 values can overflow an intermediate FP32 sum even when their
average is representable. Leave the option disabled when native AVG overflow behavior is required.

This exact-conversion argument does not cover externally modified FP32 gradients or delayed ReduceScatter
via PyTorch's `set_requires_gradient_sync(False)`, which may accumulate gradients in FP32 before transport.
VeOmni's gradient accumulation retains per-microbatch ReduceScatter and only defers HSDP AllReduce.

FP16 still has its usual finite range: values above `65504` may overflow during gradient computation. The
transport option does not make an overflowing FP16 workload safe.

The supported combinations are intentionally narrow:

| Option | `param_dtype` | `reduce_dtype` | Behavior |
| --- | --- | --- | --- |
| `false` | Any otherwise valid configuration | Any otherwise valid configuration | Native path; no topology checks |
| `true` | Same supported dtype as reduction | Same supported dtype as parameters | Native path; no topology checks |
| `true` | `bfloat16` | `float32` | BF16 communication and FP32 accumulation on eligible groups |
| `true` | `float16` | `float32` | FP16 communication and FP32 accumulation on eligible groups |
| `true` | Other combinations | Other combinations | Configuration error, not silent compression |

The custom rows additionally require enabled mixed precision and CUDA FSDP2. Equal-dtype native bypass
does not enable this custom path, even if mixed precision is disabled. Two unset dtypes are not a supported
equal-dtype configuration for an enabled flag.

#### Communication measurements

Tests on 2026-09-18 used VeOmni `ab25e073`, two nodes with eight H100 80GB GPUs each,
PyTorch 2.11.0+cu128 and NCCL 2.28.9. The node-local RS results below use eight-rank groups
and BF16 input sizes per rank. Each entry is the mean maximum-rank wall time over seven
shuffled paired rounds, with ten warmups and fifty timed operations per mode per round.
Two fresh-process repetitions are shown separately. Timing includes the custom conversion,
allocation and reduction, but excludes PyTorch's initial BF16-to-FP32 packing.

The automatic baseline retained platform tuning, with algorithm, protocol and tuner overrides
unset and `NCCL_NVLS_ENABLE=2`. Separate profiles confirmed that NCCL selected Ring.
Ring is the observed choice on these nodes, not a fixed NCCL default; NCCL selects
algorithms according to the collective, message size and available topology.

| BF16 MiB/rank | Repeat 1: native FP32 AVG -> custom (ms) | Repeat 2: native FP32 AVG -> custom (ms) |
| --- | --- | --- |
| 4 | 0.0587 -> 0.0831 | 0.0592 -> 0.0829 |
| 8 | 0.0850 -> 0.0914 | 0.0861 -> 0.0892 |
| 16 | 0.1312 -> 0.1228 | 0.1317 -> 0.1235 |
| 64 | 0.3930 -> 0.3461 | 0.3941 -> 0.3460 |
| 1024 | 5.3700 -> 4.5739 | 5.3659 -> 4.5739 |

Small buffers can regress: 4 MiB is slower here, and 8 MiB is near break-even. Across the
64-1024 MiB sweep, local RS improved by 11.9-14.8% in both repetitions. Keep the option
off for workloads where its overhead outweighs the benefit; there is no automatic size
threshold, since the crossover depends on hardware and workload.

NVLS was also tested explicitly. In this NCCL version, floating-point AVG becomes PreMulSum,
which is not NVLS-eligible. The control therefore uses native SUM followed by a timed output
division. Profiles confirmed actual NVLS selection with `NCCL_ALGO=reducescatter:NVLS`.
At 1024 MiB, matched native/custom measurements from each independent sweep were:

| Native FP32 configuration | Repeat 1: native -> custom (ms) | Repeat 2: native -> custom (ms) |
| --- | --- | --- |
| Auto-selected Ring, AVG | 5.3700 -> 4.5739 | 5.3659 -> 4.5739 |
| Auto-selected Ring, SUM + division | 5.5362 -> 4.5752 | 5.5360 -> 4.5726 |
| Forced NVLS, SUM + division | 6.1836 -> 4.5686 | 6.1828 -> 4.5703 |

**Forced NVLS was slower than the automatic Ring baseline**, including the matched SUM control.
The primary comparison remains the faster automatic AVG baseline: about 14.8% lower local RS
latency at 1024 MiB, not the larger percentage against forced NVLS. This is not an exhaustive
search of all NCCL tuning or buffer-registration settings.

Native BF16 was faster (about 2.76 ms at 1024 MiB), but changes reduction precision; its entire
gap cannot be attributed to conversion alone because the communication and accumulation
implementations also differ. These timings measure collective latency, not model throughput.

#### HyperParallelFSDPConfig

`model.accelerator.fsdp_config.hyper_parallel.*` — controls for `hyper_fsdp2`.
See [HyperParallel](../key_features/hyper_parallel.md) for installation and configuration.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| comm_fusion | `bool` | `False` | Fuse parameter and gradient communication buffers. |
| comm_fusion_vit | `Optional[bool]` | `None` | Override communication fusion for the visual tower; `None` inherits `comm_fusion`. |
| forward_prefetch_depth | `int` | `1` | Number of following blocks to prefetch when `forward_prefetch` is enabled. |
| backward_prefetch_depth | `int` | `1` | Number of blocks to prefetch in backward execution order. |
| reduce_comm_interval | `int` | `1` | Gradient-reduction communication wait interval. |

### MixedPrecisionConfig

`model.accelerator.fsdp_config.mixed_precision.*` — Mixed precision configuration.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable | `bool` | `True` | Enable mixed precision training. |
| param_dtype | `str` | `"bfloat16"` | Dtype for the unsharded parameter. |
| reduce_dtype | `str` | `"float32"` | Dtype for gradient reduction (i.e. reduce-scatter or all-reduce). |
| output_dtype | `str` | `None` | Dtype for casting floating-point forward outputs (FSDP2). |
| cast_forward_inputs | `bool` | `True` | Enable mixed precision cast forward inputs (FSDP2). |


### OffloadConfig

`model.accelerator.offload_config.*` — Activation offload settings.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| enable_activation | `bool` | `False` | Enable synchronous activation offload to CPU. |
| activation_gpu_limit | `float` | `0.0` | GB of activations allowed to remain on GPU. |
| enable_async_activation | `bool` | `False` | Enable async activation offload via stream-based D2H/H2D. Mutually exclusive with `enable_activation`. When `activation_offload_modules` is empty, discovery uses `model._activation_offload_target_classes` if set, otherwise `model._no_split_modules`. Missing or unmatched target classes raise an error. |
| activation_offload_modules | `List[str]` | `[]` | Optional module name patterns that take precedence over auto-discovery. Supports segment-aware glob (`model.layers.*` matches direct children only) and `{*}` for sequential groups (`model.layers.{*}`). |
| activation_offload_host_cache_limit_gb | `float` | `4.0` | Idle-cache cap of **one** host-buffer pool, in GB. The trainer applies offload once with this limit, so it is the cap for that call. Each extra `apply_async_activation_offload` given only this limit gets its own pool (caps add); pass the same `host_buffer_pool` to share one cap. Bounds the idle cache only — in-flight offloads may temporarily exceed it. Set to `0` to disable reuse. |

SeedOmni (`OmniTrainer`) applies async activation offload per module, from each
module's merged accelerator, under either `fsdp_scope`. Each module gets its own
pool, so `activation_offload_host_cache_limit_gb` caps each module and the caps
add. For a module without matching auto-discovery targets or explicit patterns,
set its `offload_config.enable_async_activation: false`.

Async activation offload is enabled for CUDA/NPU tensors only; CPU tensors pass
through unchanged. Only private, dense, contiguous activations are swapped so
shared-storage views are never resized. Host buffers are pooled, keyed by shape,
stride, and dtype, and evicted by least-recently-used layout to enforce the
pool's `max_cached_bytes`. Passing `host_cache_limit_bytes` (the trainer path)
builds one pool of that size for that `apply_async_activation_offload` call.
A caller that applies more than once may pass the same `host_buffer_pool` so
several schedules share the cap, or omit it so each call owns a pool and the
caps add. The manager is reset at every training-step
boundary, including before a step after a failed forward/backward, so stale
autograd keys cannot affect the next step. The path wraps selected module instances
and is not intended to be captured by `torch.compile`.

### CheckpointConfig

`train.checkpoint.*` — Checkpoint saving and loading. On-disk layout: [Checkpoint layout](checkpoint.md).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| output_dir | `str` | `"output"` | Path to save model checkpoints. |
| manager | `str` | `"dcp"` | Checkpoint manager. |
| save_async | `bool` | `False` | Save checkpoints asynchronously. |
| stage_dir | `Optional[str]` | `None` | Write the checkpoint here and copy it to `output_dir` afterwards, for a destination slow enough that writing straight to it blocks the training loop past the collective timeout. Nothing is probed: point it at a node-local filesystem that can hold every rank on the node writing the model plus its optimizer state. Cannot be combined with `save_async`. |
| save_timeout_seconds | `Optional[int]` | `None` | Collective timeout in seconds for the gloo groups that checkpoint saves run their own collectives on: a staged save's copy to `output_dir`, and each `save_async` write. Must outlast the work; unset keeps gloo's 30-minute default. |
| dcp_save_to_lowest_rank | `bool` | `False` | Write each replicated DCP shard from the lowest global rank that holds it instead of load-balancing across replicas. On a non-shared filesystem this concentrates the deduplicated copy onto the lowest-ranked replica group rather than scattering it across replicas; in the standard HSDP layout (shard within a node, replicate across nodes) that group is one node, which then holds a complete checkpoint. Only affects replicated data — unique expert/tensor/pipeline-parallel shards stay distributed. Leave `False` when `output_dir` is shared. |
| load_path | `Optional[str]` | `None` | Path to checkpoint for resuming training. Use `"auto"` for auto-detection. |
| save_steps | `int` | `0` | Steps between checkpoint saves. `0` to disable. |
| save_epochs | `int` | `1` | Epochs between checkpoint saves. `0` to disable. |
| hf_save_steps | `int` | `0` | Steps between HuggingFace weight saves. `0` to disable. |
| hf_save_epochs | `int` | `0` | Epochs between HuggingFace weight saves. `0` to disable. |
| save_hf_weights | `bool` | `True` | Save HuggingFace-format weights to the last checkpoint directory. |
| extra_parallel_canonical_layout | `bool` | `False` | Opt in to versioned canonical EP/PLE model checkpoint layout. See [layout compatibility and migration restrictions](checkpoint.md#versioned-extraparallel-layout). |

### InferArguments

Standalone inference configuration.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| model_path | `str` | **Required** | Path to the pre-trained model. |
| tokenizer_path | `Optional[str]` | `None` | Path to the tokenizer. Defaults to `model_path`. |
| seed | `int` | `42` | Random seed. |
| do_sample | `bool` | `True` | Enable sampling in decoding. |
| temperature | `float` | `1.0` | Sampling temperature. |
| top_p | `float` | `1.0` | Nucleus sampling top-p value. |
| max_tokens | `int` | `1024` | Maximum tokens to generate. |

---

## VLM Extensions

Additional fields for Vision-Language Model training, defined in `veomni.trainer.vlm_trainer`.

### VLMTrainingArguments

Extends `TrainingArguments` with ViT / audio tower controls.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| freeze_vit | `bool` | `False` | Freeze ViT parameters during full tuning. Ignored when LoRA is enabled. |
| freeze_audio_tower | `bool` | `False` | Freeze audio tower parameters during full tuning. Ignored when LoRA is enabled. |
| vit_lr | `float` | `1e-6` | Maximum learning rate for ViT parameters. |

### VLMMModelArguments

Extends `ModelArguments` with encoder data-balancing options.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| encoder_data_balance | `Optional[bool]` | `False` | Enable encoder data balancing (e.g. for Qwen3-VL). |
| encoder_data_balance_sorting_algo | `Optional[str]` | `"post_mbs_balancing_greedy_without_pad"` | Sorting algorithm for encoder data balancing. |

### VLMMDataArguments

Extends `DataArguments` with multimodal input configs.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| mm_configs | `Optional[Dict]` | `{}` | Multimodal input configuration. |

---

## DiT Extensions

Additional fields for diffusion-transformer training, defined in
`veomni.trainer.dit_trainer`. The root `VeOmniDiTArguments` combines the three
derived argument groups below.

### DiTModelArguments

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| condition_model_path | `Optional[str]` | `None` | Path to the condition model. |
| condition_model_cfg | `Optional[Dict]` | `{}` | Condition-model configuration. |

### DiTDataArguments

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| mm_configs | `Optional[Dict]` | `{}` | Multimodal input configuration. |
| offline_embedding_save_dir | `Optional[str]` | `None` | Directory used to save offline embeddings. |

### DiTTrainingArguments

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| training_task | `Literal["offline_training", "online_training", "offline_embedding"]` | `"online_training"` | Select offline training, online training, or offline embedding generation. |

---

## DPO Reference

(dpo-arguments)=
### DPOConfig

`dpo_config.*` — Direct Preference Optimization hyperparameters.

`dpo_config.explicit_segment_provenance` (default `true`) requires built-in DPO
segment metadata to distinguish one-token segments from padding. See the
[DPO guide](../examples/qwen3_dpo.md#experimental-explicit-segment-provenance)
for supported inputs, rank agreement, and checkpoint restrictions.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| beta | `float` | `0.1` | KL penalty coefficient. Controls deviation from the reference model. |
| label_smoothing | `float` | `0.0` | Label smoothing for DPO loss. Non-zero values assume noisy preference labels. |
| reference_free | `bool` | `False` | If `True`, ignore the reference model and use an implicit uniform reference. |
| loss_type | `"sigmoid" \| "ipo"` | `"sigmoid"` | DPO loss variant: `sigmoid` for standard DPO, `ipo` for Identity Preference Optimization. |
| average_log_prob | `bool` | `False` | If `True`, average log probs per token instead of summing. |
| refer_model_precision | `"float32" \| "bfloat16"` | `"bfloat16"` | dtype used to load the frozen reference model. |
| explicit_segment_provenance | `bool` | `True` | Required local packed-segment provenance and error coordination; same inputs across SP ranks are a caller contract. |
| audited_unpadded_tokenizer_sha256 | `str \| null` | `null` | Fingerprint of an explicitly audited fast tokenizer; see the DPO guide. |
| allow_legacy_data_resume | `bool` | `False` | Legacy compatibility field; it cannot bypass required provenance. |
| allow_legacy_objective_resume | `bool` | `False` | Legacy compatibility field; it cannot bypass the producer-contract checkpoint gate. |

The frozen reference always copies `model`. A custom `reference_model` config is not supported.
