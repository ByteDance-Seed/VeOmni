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

## Typical Launch & Profiling

See the [Qwen3-VL training example](../examples/qwen3_vl.md) for dataset
preparation and the 8B launch command. For
[Qwen3-VL-30B on Ascend NPU](../examples/qwen3_vl.md#qwen3-vl-30b-on-ascend-npu),
override the MoE backend with `--model.ops_implementation.moe_implementation fused_npu`.

For performance analysis, see [profiling with MindStudio Insight](ascend_npu/profiling_analysis.md).
For numerical differences, start with the [precision troubleshooting guide](ascend_npu/precision_analysis.md).
