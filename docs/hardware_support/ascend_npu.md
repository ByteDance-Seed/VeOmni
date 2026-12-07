# Ascend NPU Support

VeOmni supports training and inference on **Atlas A2**, **Atlas A3**, and **Ascend 950PR/950DT** NPUs using PyTorch 2.10.0, `torch-npu==2.10.0`, and CANN 9.x.

## Installation

Choose the extra matching your host CPU architecture (`npu` and `npu_aarch64` are mutually exclusive with `gpu`):

```bash
# Ascend NPU (x86_64)
uv sync --locked --extra npu
source .venv/bin/activate

# Ascend NPU (ARM / aarch64; omits torchcodec — build via docs/get_started/installation/install_torchcodec_Ascend.sh if needed)
uv sync --locked --extra npu_aarch64
source .venv/bin/activate

# Optional HyperParallel acceleration backend (Ascend SuperPoD)
uv sync --locked --extra npu --extra hyper
```

### Docker Images

Standalone Dockerfiles live under `docker/ascend/` (named by CANN version, `torch-npu` version, SoC `910b`/`a3`/`a5`, and arch `.x86`/`.arm`). Build from repo root:

```bash
docker build -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.x86 -t veomni:ascend-a2 .
```

See `docker/README.md` for `APT_SOURCE` / `PIP_INDEX` build args and CI-built image tags.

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

- **Attention**: `sdpa` or `eager` (or `torch_npu` for MiniMax sparse attention / QSA)
- **RMSNorm & RoPE**: `torch_npu` (unweighted RMSNorm uses `eager`)
- **Cross-entropy**: `chunk_loss`
- **MoE experts**: `fused_npu`
- **HyperParallel (optional)**: set `model.accelerator.fsdp_config.fsdp_mode: hyper_fsdp2` and/or `model.optimizer.type: hyper_muon`.

## Typical Launch & Profiling

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_dense.yaml \
    --model.ops_implementation.attn_implementation=sdpa \
    --model.ops_implementation.rms_norm_implementation=torch_npu \
    --model.ops_implementation.rotary_pos_emb_implementation=torch_npu \
    --model.ops_implementation.cross_entropy_loss_implementation=chunk_loss
```

Enable Ascend profiling via `train.profile.enable: true` (automatically invokes `torch_npu.profiler` and writes traces for Ascend Insight). For precision checks, start with `eager` op implementations in FP32 and compare against GPU eager reference before enabling fused NPU kernels.
