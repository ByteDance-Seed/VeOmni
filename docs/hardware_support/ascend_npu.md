# VeOmni on Ascend NPU

VeOmni supports training and inference on **Atlas A2**, **Atlas A3**, and **Ascend 950PR/950DT** NPUs with PyTorch 2.10.0 and CANN 9.x.

```{toctree}
:maxdepth: 1

Get Started with Ascend NPU <ascend_npu/get_started_npu.md>
Docker images <ascend_npu/AscendDockerUsage/overview.md>
Environment variables <ascend_npu/npu_variables.md>
Precision troubleshooting <ascend_npu/precision_analysis.md>
Profiling <ascend_npu/profiling_analysis.md>
```

## Installation

Host installations use `torch-npu==2.10.0`. For CANN setup and installation with `uv` or `pip`, follow the
[x86 guide](../get_started/installation/install_ascend_x86.md) or the
[ARM guide](../get_started/installation/install_ascend_arm.md).

Choose the extra matching your host CPU architecture. The `npu`,
`npu_aarch64` and `gpu` extras are mutually exclusive. To enable the optional
HyperParallel backend on Ascend SuperPoD, use the command for your host:

```bash
uv sync --locked --extra npu --extra hyper          # x86_64
uv sync --locked --extra npu_aarch64 --extra hyper  # ARM / aarch64
```

### Optional ARM `torchcodec` Source Build

For video or audio decoding on ARM, follow the
[TorchCodec source build instructions](../get_started/installation/install_ascend_arm.md#videoaudio-processing-dependencies-optional).

### Docker Images & Container Runtime

The A2, A3 and A5 examples use CANN 9.2.1 and `torch-npu==2.10.0.post7`.
See the [Ascend Docker overview](ascend_npu/AscendDockerUsage/overview.md) for published images and build guides.

Standalone Dockerfiles live under `docker/ascend/` (named by CANN version, `torch-npu` version, SoC `910b`/`a3`/`a5`, and arch `.x86`/`.arm`). Build from repo root:

```bash
docker build -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.x86 -t veomni:ascend-a2 .
```

The following command starts the A2 image with one NPU. For A5, see
[Ascend 950PR/950DT device mappings](ascend_npu/AscendDockerUsage/build_a5_docker.md#basic-container-start).

```bash
docker run --runtime=runc -it --shm-size=64G \
  --device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/tools:/usr/local/Ascend/driver/tools:ro \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
  veomni:ascend-a2 /bin/bash
```

Kimi K3 workloads require the Ascend runtime and privileged mode (`--runtime=ascend --privileged` instead of `--runtime=runc`); see the [Kimi K3 training guide](../examples/kimi_k3.md).

See [Ascend Docker tags](ascend_npu/AscendDockerUsage/supported_tags.md) for image names and release examples.

## Recommended Environment Variables

```bash
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
```

See [Ascend environment variables](ascend_npu/npu_variables.md) for parameter values and launcher defaults.

## Supported Models

See the [Ascend model support table](ascend_npu/get_started_npu.md#supported-models)
for model sizes and supported parallelism strategies.

## Model & Op Defaults on NPU

HF-derived models share a single `modeling_<m>.py` across GPU and NPU via `VeomniOp` dispatch (`veomni/ops/registry.py`):

- **Attention**: `flash_attention_2` (default via `torch_npu.npu_fusion_attention`), or `sdpa` / `eager` (`torch_npu` for MiniMax sparse attention / QSA)
- **RMSNorm & RoPE**: `torch_npu` (unweighted RMSNorm uses `eager`)
- **Cross-entropy**: `chunk_loss`
- **MoE experts**: `fused_npu`
- **HyperParallel (optional)**: set `model.accelerator.fsdp_config.fsdp_mode: hyper_fsdp2` and/or `model.optimizer.type: hyper_muon`.
- **GLM-5.3-Flash (`glm5_next`)**: prototype eager KDA/DSA + mHC via VeomniOp (`eager`/`cann`, where `cann` requires `cann_ops_transformer`); DSA fused NPU rows are wired (`dsa_indexer_implementation: cann` runs `pool_key_indexer`, `dsa_attention_implementation: cann` runs sparse FlashMLA, both opt-in outside Ulysses SP; out-of-contract calls such as padded or cached sequences raise and require `eager`); Ulysses SP requires both DSA rows to stay `eager` (the fused rows refuse the query-window / non-eager geometry); EP via routed experts; Ulysses SP (KDA head-shard + DSA hybrid); CP refused (`cp_size=1`); packing/`dyn_bsz` multi-sample unsupported; Switch-style LB refused; KDA fused NPU rows are not wired yet. Configs: `configs/text/glm5_next.yaml`, `configs/multimodal/glm5_next/glm5_next.yaml`.

### Gemma 4 (26B-A4B)

#### Text-only training

Use [the text recipe](../../configs/text/gemma4.yaml) for the language tower. It sets the following three options.

- **`rms_norm_implementation: eager`** — kept pinned in this recipe. The fused
  `rms_norm/deepseek_v4` row resolves to `torch_npu` and now casts the affine weight to fp32,
  supporting the FSDP2 mixed-precision pair (`fp32` activation × `bf16` weight) that previously
  failed with `161002`. To opt into the fused RMSNorm row on Gemma 4, leave `rms_norm_implementation` unset
  (`null`) rather than setting `torch_npu`: weighted norms (`deepseek_v4`) resolve to
  `torch_npu` on Ascend while weightless `gemma4` norms (`v_norm`, router norm, embedding
  pre-projection norm) resolve to `eager`; explicit `torch_npu` raises `KeyError` because
  `rms_norm/gemma4` only registers `eager`. The eager row remains the default here until a
  separate rollout/parity decision.
- **`cross_entropy_loss_implementation: eager`** — `final_logit_softcapping=30` is nonlinear in
  the logits, so the loss has to consume materialized logits. `chunk_loss` and `liger_kernel` only
  accept the fused-linear path (hidden states plus the LM-head weight); the modeling raises at
  construction when the softcap and such a backend are combined.
- **`attn_implementation: eager`** — the released checkpoint mixes `head_dim` 256
  (25 sliding layers) with `global_head_dim` 512 (5 full layers, 2 KV heads). FlashAttention-2
  CUDA kernels support head_dim up to 256 for fp16/bf16, so this is the only attention row that
  runs unchanged on both backends. On Ascend `veomni_flash_attention_2` has no such cap and is the
  faster choice; the two are not numerically interchangeable (measured loss/grad_norm drift
  1e-3 .. 2e-2), so switch between them only together with a fresh parity baseline.

Text-only parallelism:

| Feature | Status on Ascend |
|---|---|
| FSDP2 | supported |
| Expert parallel (`ep_size`) | Supported. EP2 and EP4 matched EP1 loss and gradient norm within tolerance on a layer-reduced FP32 fixture. BF16 results differ across EP sizes. |
| Ulysses SP (`ulysses_size`) | SP2 verified with flash attention on a layer-reduced fixture at sequence length 64. Larger groups can repeat KV heads when divisibility permits. SP4 is unverified. |
| Context parallel | not supported |
| Packed sequences | supported when `past_key_values` is not passed; a packed call with a cache raises |

Keep `ulysses_size: 1` with the default eager attention. Eager SP2 matched SP1 masks and
logits on a tiny packed FP32 fixture. Long-context SP remains unverified.

The routed experts use the fused NPU row when `moe_implementation` is unset (it resolves to
`fused_npu`): Gemma 4's `gelu_pytorch_tanh` activation now runs grouped GEMM +
`npu_gelu(approximate="tanh")` in both non-EP and EP expert paths. Unsupported GELU combinations
(for example with `swiglu_limit`) and non-SiLU behavior keep their existing fallbacks/paths.
The multimodal recipe below pins `moe_implementation: eager`, so enabling fused MoE/RMSNorm rows
for multimodal training is an explicit opt-in; fixed-weight multimodal gradient parity for the
fused rows is not yet established and requires a separate parity decision.

#### Image and video SFT

Use [the multimodal recipe](../../configs/multimodal/gemma4.yaml) with a local Gemma 4
26B-A4B model and its processor. The vision path requires `ulysses_size: 1`. Use eager
attention for bidirectional visual blocks on sliding layers. The text-only FlashAttention
and SP2 results above do not apply here. This recipe pins eager MoE, RMSNorm, attention, and
cross entropy; the fused rows are opt-in for multimodal experiments, where fixed-weight
gradient parity is not yet established. This recipe does not support audio or per-layer
embeddings.

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/gemma4.yaml \
    --model.model_path /path/to/gemma-4-26B-A4B \
    --data.train_path /path/to/gemma4_sft.jsonl
```

Provide one conversation per JSONL record. Place images and videos in their respective
arrays in placeholder order. For example, a record with one image and one video looks like this:

```json
{"messages":[{"role":"user","content":[{"type":"image"},{"type":"video"},{"type":"text","text":"What changed?"}]},{"role":"assistant","content":[{"type":"text","text":"The light turned green."}]}],"images":["frame.jpg"],"videos":["clip.mp4"]}
```

The Gemma 4 transform expands visual placeholders through the processor. Only assistant
turns contribute to loss. Set `loss_mask` to 0 to exclude an assistant turn. A sample
exceeding `max_seq_len` is skipped to avoid splitting a visual block. Set
`train.freeze_vit` to freeze the vision encoder while training the projection.

The image and video paths have been checked against HF using a tiny model. The
two-rank EP1 and EP2 training checks used synthetic images and text. These checks
do not establish full-checkpoint accuracy or BF16 equivalence across EP sizes.

## Typical Launch & Profiling

See the [Qwen3-VL training example](../examples/qwen3_vl.md) for dataset
preparation and the 8B launch command. For
[Qwen3-VL-30B on Ascend NPU](../examples/qwen3_vl.md#qwen3-vl-30b-on-ascend-npu),
override the MoE backend with `--model.ops_implementation.moe_implementation fused_npu`.

For performance analysis, see [profiling with MindStudio Insight](ascend_npu/profiling_analysis.md).
For numerical differences, start with the [precision troubleshooting guide](ascend_npu/precision_analysis.md).

Enable Ascend profiling via `train.profile.enable: true` (automatically invokes `torch_npu.profiler` and writes traces for Ascend Insight). For precision checks, start with `eager` op implementations in FP32 and compare against GPU eager reference before enabling fused NPU kernels.

### Ascend trace analysis

`train.profile.npu_analysis_mode` defaults to `offline`. It finalizes raw trace files during training and can run parsing, compression and upload in a detached sidecar. `async` uses the torch_npu background analysis pool and requires a pod-local trace directory. With `profile_memory: true`, NPU memory events are part of the torch_npu trace.

Add these flags to the training launch command to select the online analysis mode:

```bash
--train.profile.enable true \
--train.profile.start_step 5 \
--train.profile.end_step 6 \
--train.profile.trace_dir /tmp/veomni_npu_profile \
--train.profile.rank0_only true \
--train.profile.record_shapes false \
--train.profile.profile_memory false \
--train.profile.with_stack false \
--train.profile.with_modules false \
--train.profile.npu_analysis_mode async
```

Use pod-local storage for large Ascend captures, then copy / parse / upload outside the training barrier.

In `offline` mode, VeOmni can spawn a detached postprocess sidecar after raw finalization:

The sidecar bounds each custom or Merlin upload subprocess to 3,600 seconds by default. For manual postprocessing, pass `--upload-timeout SECONDS` to `python -m veomni.utils.npu_offline_postprocess`; increase it for large captures. The value must be finite and positive. An upload timeout reports an error and preserves the raw capture and packed trace for retry.

| Config / integration | Effect |
|-----|--------|
| `npu_postprocess: true` (default) | Analyse the finalized raw capture in a detached sidecar; copy it when `trace_dir` is `hdfs://` |
| `npu_upload: true` (default) | Upload through an explicit or platform file uploader without requiring a JobRun; `merlin-cli` fallback requires Merlin/Arnold upload context; association prefers `ARNOLD_TRIAL_ID` (`trial_id`), otherwise `RH2_JOB_RUN_ID` or `MERLIN_JOB_ID` (`job_id`) |
| `VEOMNI_UPLOAD_CMD=...` | Optional explicit user uploader; both the non-NPU profiler handler and the NPU offline sidecar parse it as argv via `shlex.split` without a shell (`{trace}` placeholder supported; wrap shell syntax such as env assignments, pipes, redirects, or `&&` in `sh -c '...'` or a script) |

VeOmni waits for an automatically spawned sidecar for up to `npu_sidecar_wait_timeout` seconds (300 by default) when training ends. A timeout is non-fatal and leaves the raw local capture in place; for very large captures, use the manual postprocess command below while the pod remains alive.

Manual / external postprocess (recommended when the train pod may exit soon after capture; `--merlin-upload` requires `merlin-cli` on `PATH`):

```bash
python -m veomni.utils.npu_offline_postprocess \
  --raw-dir /tmp/veomni_npu_profile \
  --copy-to hdfs://haruna/.../profile/ \
  --analyse \
  --merlin-upload
```

If only a platform file uploader is available, pass it explicitly with `--upload-cmd '<command>'` instead.

Sidecar logs are written to `<raw_dir>/veomni_npu_offline_postprocess.log` when `<raw_dir>` exists (or beside `<raw_dir>` otherwise). Sidecar startup, analysis, or upload failures never fall back to synchronous work in the distributed barrier; the raw capture remains available for recovery.
NPU profiler initialization, raw finalization, and cleanup failures are also non-fatal: the failing rank disables further profiling, every rank still leaves the paired barrier, and training continues.

For distributed Ascend training, use the following options together:

```yaml
train:
  profile:
    enable: true
    rank0_only: true
    npu_analysis_mode: offline
    trace_dir: /tmp/veomni_npu_profile
```

VeOmni synchronizes all ranks immediately before and after the final profiler step on Ascend. This prevents non-profiled ranks from entering the next collective while rank 0 finalizes its capture. In both modes the barrier covers raw finalization; in `async` it also covers the short process-pool submission, never the full analysis. All ranks must execute the profile callback at the same global step. `start_step` and `end_step` are absolute global steps; VeOmni rebases the remaining schedule after checkpoint resume or a hot update and skips a window that has already elapsed.

Use `/tmp` or another pod-local SSD for `async`: automatic HDFS copy/upload is intentionally rejected or skipped because the background parser may still be writing its outputs. Wait for training to exit, then copy or upload the completed trace.

An `hdfs://` trace directory is supported in `offline` mode. VeOmni captures locally and automatically starts a sidecar to copy the raw directory; it never falls back to copying a large directory inside the distributed finalization barrier. If sidecar startup fails or is disabled, the raw local path is logged for recovery.

Async analysis can compete with training for host CPU and disk bandwidth, and torch_npu waits for its process pool during interpreter exit. Use `offline` for the lowest training interference or very large traces. If the training process is a multiprocessing daemon, VeOmni logs a warning and safely falls back from `async` to `offline` because torch_npu refuses daemon-process analysis.

The current trainer callback supports both modes. SeedOmni V1 and the deprecated standalone training entrypoints were removed; NPU profiling is only supported through the trainer callback path, which honors the distributed synchronization contract.
