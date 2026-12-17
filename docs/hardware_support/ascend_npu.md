# Ascend NPU Support

VeOmni supports training and inference on **Atlas A2**, **Atlas A3**, and **Ascend 950PR/950DT** NPUs using PyTorch 2.10.0, `torch-npu==2.10.0`, and CANN 9.x.

## Installation

Choose the extra matching your host CPU architecture (`npu` and `npu_aarch64` are mutually exclusive with `gpu`):

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni

# Ascend NPU (x86_64)
uv sync --locked --extra npu
source .venv/bin/activate

# Ascend NPU (ARM / aarch64; omits torchcodec — see source build below if video/audio decoding is needed)
uv sync --locked --extra npu_aarch64
source .venv/bin/activate

# Optional HyperParallel acceleration backend (Ascend SuperPoD)
uv sync --locked --extra npu --extra hyper          # x86_64
uv sync --locked --extra npu_aarch64 --extra hyper  # ARM / aarch64
```

### Optional ARM `torchcodec` Source Build

`npu_aarch64` excludes `torchcodec`; if you need video/audio decoding on ARM, build `torchcodec` `v0.10.0` against CANN (`export CANN_path=/usr/local/Ascend` and `source $CANN_path/ascend-toolkit/set_env.sh`):

```bash
cd .. && git clone https://github.com/meta-pytorch/torchcodec.git && cd torchcodec
git checkout v0.10.0
cp ../VeOmni/docs/get_started/installation/install_torchcodec_Ascend.sh .
bash install_torchcodec_Ascend.sh $CANN_path/ascend-toolkit/set_env.sh
cd ../VeOmni
```

### Docker Images & Container Runtime

Standalone Dockerfiles live under `docker/ascend/` (named by CANN version, `torch-npu` version, SoC `910b`/`a3`/`a5`, and arch `.x86`/`.arm`). Build from repo root:

```bash
docker build -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.x86 -t veomni:ascend-a2 .
```

When launching NPU containers, mount the Ascend driver libraries and the three management devices (`/dev/davinci_manager`, `/dev/devmm_svm`, `/dev/hisi_hdc`) alongside `/dev/davinci*`:

```bash
docker run --runtime=runc -it --shm-size=64G \
  --device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/tools:/usr/local/Ascend/driver/tools:ro \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
  veomni:ascend-a2 /bin/bash
```

Kimi K3 workloads require the Ascend runtime and privileged mode (`--runtime=ascend --privileged` instead of `--runtime=runc`); see the [Kimi K3 training guide](../examples/kimi_k3.md).

See `docker/README.md` and `docker/ascend/README.md` for `APT_SOURCE` / `PIP_INDEX` build args and CI-built image tags (`quay.io/ascend/veomni`).

## Recommended Environment Variables

```bash
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
```

## Model & Op Defaults on NPU

HF-derived models share a single `modeling_<m>.py` across GPU and NPU via `VeomniOp` dispatch (`veomni/ops/registry.py`):

- **Attention**: `flash_attention_2` (default via `torch_npu.npu_fusion_attention`), or `sdpa` / `eager` (`torch_npu` for MiniMax sparse attention / QSA)
- **RMSNorm & RoPE**: `torch_npu` (unweighted RMSNorm uses `eager`)
- **Cross-entropy**: `chunk_loss`
- **MoE experts**: `fused_npu`
- **HyperParallel (optional)**: set `model.accelerator.fsdp_config.fsdp_mode: hyper_fsdp2` and/or `model.optimizer.type: hyper_muon`.
- **GLM-5.3-Flash (`glm5_next`)**: prototype eager KDA/DSA + mHC via VeomniOp (`eager`/`cann`, where `cann` requires `cann_ops_transformer`); EP via routed experts; Ulysses SP (KDA head-shard + DSA hybrid); CP refused (`cp_size=1`); packing/`dyn_bsz` multi-sample unsupported; Switch-style LB refused; DSA/KDA NPU fused ops not wired yet. Configs: `configs/text/glm5_next.yaml`, `configs/multimodal/glm5_next/glm5_next.yaml`.

## Typical Launch & Profiling

Prepare the dataset and model weights following the [Qwen3-VL training guide](../examples/qwen3_vl.md), then pass `--model.model_path` and `--data.train_path`:

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_dense.yaml \
    --model.model_path ./Qwen3-VL-8B-Instruct \
    --data.train_path ./sharegpt4v_instruct_gpt4-vision_cap100k_coco.json \
    --data.source_name sharegpt4v_sft \
    --data.dataloader.type native \
    --model.ops_implementation.attn_implementation=flash_attention_2 \
    --model.ops_implementation.rms_norm_implementation=torch_npu \
    --model.ops_implementation.rotary_pos_emb_implementation=torch_npu \
    --model.ops_implementation.cross_entropy_loss_implementation=chunk_loss
```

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
| `VEOMNI_UPLOAD_CMD=...` | Optional explicit user uploader; the command is parsed as argv and runs on `trace_view.json.gz` (`{trace}` placeholder supported) |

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

Sidecar logs are written next to the raw directory as `veomni_npu_offline_postprocess.log`. Sidecar startup, analysis, or upload failures never fall back to synchronous work in the distributed barrier; the raw capture remains available for recovery.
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
