# Ascend NPU Support

VeOmni supports training and inference on **Atlas A2**, **Atlas A3**, and **Ascend 950PR/950DT** NPUs using PyTorch 2.10.0, `torch-npu==2.10.0`, and CANN 9.x.

## Installation

Use a CANN installation compatible with the selected hardware and
`torch-npu==2.10.0`. Use Python 3.11 or 3.12. For prebuilt VeOmni images, see
[Docker Images & Container Runtime](#docker-images--container-runtime).

### Prepare CANN

Choose one of the following methods to use CANN.

1. Install CANN according to the [official documentation](https://www.hiascend.com/en/cann/download).
2. Download and use [the CANN base image](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884).

Set `CANN_path` to your CANN installation directory, then load the environment
in the shell you will use for training.

```bash
export CANN_path=/usr/local/Ascend
source "$CANN_path/ascend-toolkit/set_env.sh"
```

### Install with uv or pip

VeOmni supports both [uv](https://docs.astral.sh/uv/) (recommended) and pip.
Choose the extra matching your host CPU architecture (`uname -m`).
The `npu`, `npu_aarch64` and `gpu` extras are mutually exclusive.

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni
```

#### uv on x86_64

```bash
uv sync --locked --extra npu
source .venv/bin/activate
```

The x86 `npu` extra already installs the supported `torchcodec==0.10.0`
wheel.

#### uv on ARM (aarch64)

```bash
uv sync --locked --extra npu_aarch64
source .venv/bin/activate
```

`npu_aarch64` installs the Ascend and multimodal dependency superset except
`torchcodec`, which has no compatible aarch64 wheel.

For the optional [HyperParallel backend](../key_features/hyper_parallel.md),
append `--extra hyper` to the `uv sync` command for your architecture.

#### pip

In an activated Python environment, run the command for your architecture
from the VeOmni checkout. The [dependency pins](../../pyproject.toml) for
Transformers and Hugging Face Hub are managed separately for pip users.

```bash
# x86_64
pip install -e ".[npu]" "transformers==5.24.1" "huggingface-hub>=1.31.0,<2.0" \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

```bash
# ARM (aarch64)
pip install -e ".[npu_aarch64]" "transformers==5.24.1" "huggingface-hub>=1.31.0,<2.0"
```

### Video/Audio Processing Dependencies (Optional)

For video/audio processing, install FFmpeg at the OS level.

```bash
sudo apt-get install ffmpeg
# or
sudo yum install ffmpeg
```

### Optional ARM `torchcodec` Source Build

On ARM, install TorchCodec separately for audio or video decoding.
The helper checks for a shared `libpython` and uses `pkg-config` to locate
the FFmpeg development packages. Install these system dependencies first if
you lack administrator access. The helper calls `pip` directly, so run
`uv pip install pip` in an activated uv environment before building.

```bash
# Clone the torchcodec repository
cd ..
git clone https://github.com/meta-pytorch/torchcodec.git
cd torchcodec

# TorchCodec 0.10 is the release compatible with the PyTorch 2.10 stack above
git checkout v0.10.0

# Copy the installation script to the torchcodec source directory
cp ../VeOmni/docs/get_started/installation/install_torchcodec_Ascend.sh .

# Run the installation script
bash install_torchcodec_Ascend.sh "$CANN_path/ascend-toolkit/set_env.sh"

# Verify installation
pip show torchcodec

# Test torchcodec import
python -c "from torchcodec.decoders import VideoDecoder; print('Success')"
cd ../VeOmni
```

The helper script performs a source build adapted for Ascend hosts. Validate the import and
video decode path on the target NPU image after any PyTorch, TorchCodec, CANN, or FFmpeg update.

### Docker Images & Container Runtime

Use the [Ascend image table and launch commands](../../docker/ascend/README.md)
to select a published tag or build from this checkout. The table covers A2
(x86_64 and ARM), A3 (ARM) and A5 (ARM). Compare available tags on
[Quay](https://quay.io/repository/ascend/veomni?tab=tags).

For example, on an Atlas A2 host, start an interactive shell with device 0
and the host driver mounted read-only. Docker pulls the image if needed.

```bash
docker run --rm -it --runtime=runc --shm-size=64G \
  --device=/dev/davinci0 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  quay.io/ascend/veomni:veomni-9.2.1-910b-ubuntu22.04-py3.12-v0.1.15 /bin/bash
```

Inside the container, run `source /usr/local/Ascend/ascend-toolkit/set_env.sh`
before starting Python.

Choose the device mounts for your host. A2/A3 examples use `/dev/devmm_svm`.
A5 hosts with `/dev/ummu` and `/dev/uburma` also need the matching URMA libraries.
Mount model and dataset paths inside the container, and use a writable host
directory for checkpoints. For Kimi K3, follow the runtime requirements in
the [Kimi K3 training guide](../examples/kimi_k3.md).

## Recommended Environment Variables

[train.sh](../../train.sh) sets `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
and `MULTI_STREAM_MEMORY_REUSE=2` by default to reduce fragmentation. Set
`ASCEND_RT_VISIBLE_DEVICES` before launch to select the devices allocated to
the job. Unless you set `NPROC_PER_NODE`, the launcher starts one worker per
listed device.

```bash
# Match the single device exposed in the A2 container example.
export ASCEND_RT_VISIBLE_DEVICES=0
```

For larger jobs, expose each allocated device to Docker and update the list
before launch. For example, add `--device=/dev/davinci1` to the A2 command
to use `ASCEND_RT_VISIBLE_DEVICES=0,1`.

For CPU scheduling and collective communication, tune these settings for
your host and cluster. `CPU_AFFINITY_CONF=1` enables coarse CPU binding.
Check connectivity and rank placement before raising HCCL timeouts.

```bash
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

When reusing a GPU config, remove explicit GPU-only overrides such as
`liger_kernel` and `fused_triton` so the [NPU defaults](../usage/ops.md)
can take effect. For model-specific kernels, check the
[Qwen3.5 NPU setup](../examples/qwen3_5.md#start-training-on-npu).

## Typical Launch & Profiling

### Qwen3-VL 8B Training on Ascend NPU

Follow the [Qwen3-VL guide](../examples/qwen3_vl.md) to download the 8B model
and convert the ShareGPT4V annotations. The conversion preserves paths such
as `coco/train2017/000000000009.jpg`. From the launch directory, extract
`train2017.zip` with `unzip train2017.zip -d coco` or update the image paths
in the JSON to match your dataset mount.

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_dense.yaml \
    --model.model_path ./Qwen3-VL-8B-Instruct \
    --data.train_path ./sharegpt4v_instruct_gpt4-vision_cap100k_coco.json \
    --data.dataloader.type native \
    --data.datasets_type iterable \
    --data.source_name sharegpt4v_sft
```

The example YAML caps training at 500 steps per epoch. For a full epoch,
remove `train.max_steps` from the YAML. Set `train.checkpoint.output_dir`
to persistent storage and choose
`train.checkpoint.save_steps` for the save interval. See
[checkpoint layout and resume](../usage/checkpoint.md) for recovery and HF export.

### Launch on multiple nodes

Use identical model, data and output paths on all nodes. For two nodes with
eight allocated NPUs each, set these variables in each shell before running
the same training command. Substitute the reachable address of node 0 and
set `NODE_RANK=1` on the second node.

```bash
export NNODES=2 NODE_RANK=0
export MASTER_ADDR=192.0.2.10 MASTER_PORT=12345
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPROC_PER_NODE=8
```

### Collect a trace

Update the `profile` block under the existing `train` key in your YAML.
The following example records step 5. Run through at least step 6.

```yaml
train:
    profile:
        enable: true
        start_step: 5
        end_step: 6
        record_shapes: true
        trace_dir: ./profiling
```

Find the output path in the `Profiling result saved at` log entry. Open
`ASCEND_PROFILER_OUTPUT/trace_view.json` under that directory in MindStudio
Insight. Look for gaps before kernels, long operators and time spent waiting
for collectives. To investigate rank imbalance, set `rank0_only: false` for a
short window and compare the same steps across ranks.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No visible NPUs | Check `npu-smi info` on the host, source CANN in the active shell and compare the mapped devices with `ASCEND_RT_VISIBLE_DEVICES`. Check the device count with `torch.npu.device_count()`. |
| Workers hang during startup | Verify each node has a distinct rank and the same reachable rendezvous address and port. Match the worker count to the visible devices on each node. |
| Invalid batch size | Use a global batch size divisible by `micro_batch_size × data-parallel size`. Account for model parallelism when calculating the data-parallel size. |
| Out of memory | Reduce `train.micro_batch_size`, sequence length or the visual token budget. Check for allocator overrides before tuning memory reuse. |
| Import errors after switching branches | Check the active Python environment and rerun the locked sync for the selected architecture. Rebuild optional ARM TorchCodec if the sync removed it. |

### Investigate a precision difference

1. Use the same checkpoint, input batch, token order, seed and parallel layout
   for both runs. Follow the [reproducibility settings](../usage/arguments.md#reproducibility)
   and disable data shuffling for the comparison.
2. On a small batch, compare logits and loss against a supported FP32 eager
   reference. Re-enable mixed precision and fused operators one at a time.
3. If the difference persists, capture corresponding layer outputs with
   forward hooks. Find the first diverging layer and replay that operation
   with the same inputs, mask and dtype. Compare absolute and relative error
   against the tolerances for that model and dtype.
