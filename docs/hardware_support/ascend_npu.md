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
- **GLM-5.3-Flash (`glm5_next`)**: prototype eager KDA/DSA + mHC via VeomniOp (`eager`/`cann`, where `cann` requires `cann_ops_transformer`); DSA fused NPU rows are wired (`dsa_indexer_implementation: cann` runs `pool_key_indexer`, `dsa_attention_implementation: cann` runs sparse FlashMLA, both opt-in outside Ulysses SP; out-of-contract calls such as padded or cached sequences raise and require `eager`); Ulysses SP requires both DSA rows to stay `eager` (the fused rows refuse the query-window / non-eager geometry); EP via routed experts; Ulysses SP (KDA head-shard + DSA hybrid); CP refused (`cp_size=1`); packing/`dyn_bsz` multi-sample unsupported; Switch-style LB refused; KDA fused NPU rows are not wired yet. Configs: `configs/text/glm5_next.yaml`, `configs/multimodal/glm5_next/glm5_next.yaml`.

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
