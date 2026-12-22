# Atlas A2 training products Docker Image Build and Usage Guide

## Overview
This guide provides step-by-step instructions for building and using the Atlas A2 training products Docker image for VeOmni framework. The image is based on Huawei's Ascend CANN platform and includes all necessary dependencies for running multi-modal models on Atlas A2 training products accelerators.

The CANN 9.2.1 images for x86 and ARM64 both install VeOmni into the container's system Python.

## Prerequisites
- Docker installed on your system
- Access to Atlas A2 training products hardware accelerators
- [Network access for local builds](overview.md#network-access-for-local-builds), including the Huawei package hosts even when using custom mirrors
- Proxy configuration (if required in your environment)

## Step 1: Pull the Base Image
First, pull the Huawei Ascend CANN base image. This image supports both x86 and ARM64 architectures.

You can find the latest official Ascend CANN images at: [Ascend Hub](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

```bash
# for arm
docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-910b-ubuntu22.04-py3.12

# for x86
docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-910b-ubuntu22.04-py3.12
```

## Step 2: Build the Custom Image

Run the build commands from the VeOmni repository root.

Choose the `.x86` or `.arm` Dockerfile for your host. Both build the A2 image
with `torch-npu==2.10.0.post7`, `triton-ascend==3.2.2` and `fla_npu`.

**Note:** The optional `--build-arg http_proxy` and `--build-arg https_proxy` flags use the values exported in your shell.

Both Dockerfiles accept `APT_SOURCE` and `PIP_INDEX` build arguments. For ARM64, use an Ubuntu Ports mirror for `APT_SOURCE`.

### For x86 Architecture

```bash
# Optional proxy settings (remove if not needed)
docker build \
  --build-arg http_proxy \
  --build-arg https_proxy \
  --build-arg no_proxy=localhost,127.0.0.1 \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.x86 \
  .
```

### For ARM64 Architecture

```bash
# Optional proxy settings (remove if not needed)
docker build \
  --build-arg http_proxy \
  --build-arg https_proxy \
  --build-arg no_proxy=localhost,127.0.0.1 \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.arm \
  .
```

### Without proxy (simplified)

For x86:
```bash
docker build \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.x86 \
  .
```

For ARM64:
```bash
docker build \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_910b.arm \
  .
```

### Image Components
The built image includes:
- Ubuntu 22.04 with Python 3.12
- Ascend CANN 9.2.1 runtime
- VeOmni framework with NPU support
- PyTorch 2.10.0 and torch-npu 2.10.0.post7
- Triton Ascend 3.2.2 and `fla_npu` built for `ascend910b`
- TorchCodec for efficient video processing
- All necessary development tools and dependencies

## Step 3: Run the Container

### Basic Container Start
Use this temporary single-NPU container to check device access. Exit the shell
before starting the [eight-NPU training container](#example-complete-advanced-command).

```bash
docker run --runtime=runc -it \
  --ulimit nproc=65535 \
  --ulimit nofile=65535 \
  --device=/dev/davinci0 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/tools:/usr/local/Ascend/driver/tools:ro \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
  --rm \
  ascend-a2-env:v1 \
  /bin/bash
```

### Advanced Configuration Options
You can enhance the basic command with the following optional configurations:

1. **Add more Ascend devices** by listing them individually. For example, add `--device=/dev/davinci1` for a second card.

2. **Increase shared memory** (recommended for larger models):
   ```bash
   --shm-size=64G \
   ```

3. **Add proxy environment variables** (if needed):
   ```bash
   -e http_proxy="http://<user>:<pass>@<host>:<port>" \
   -e https_proxy="http://<user>:<pass>@<host>:<port>" \
   -e no_proxy="localhost,127.0.0.1,.huawei.com" \
   ```

4. **Mount checkpoints** (example):
   ```bash
   -v /path/to/your/checkpoints:/app/ckpt/:ro \
   ```

5. **Mount datasets** (example):
   ```bash
   -v /path/to/your/dataset.json:/app/dataset/dataset.json:ro \
   -v /path/to/your/images:/app/dataset/images:ro \
   ```

### Example: Complete Advanced Command

This example assumes your job has NPUs 0–7. If your allocation differs, adjust
the device mappings and the [batch size in Step 4](#step-4-run-training-inside-the-container).
By default, `train.sh` starts one process per visible NPU so
FSDP can shard the model, gradients and optimizer state across the devices.

```bash
docker run --runtime=runc -it \
  --ulimit nproc=65535 \
  --ulimit nofile=65535 \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
  --device=/dev/davinci2 \
  --device=/dev/davinci3 \
  --device=/dev/davinci4 \
  --device=/dev/davinci5 \
  --device=/dev/davinci6 \
  --device=/dev/davinci7 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  --shm-size=64G \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/tools:/usr/local/Ascend/driver/tools:ro \
  -v /usr/local/Ascend/add-ons:/usr/local/Ascend/add-ons:ro \
  -v /path/to/your/checkpoints:/app/ckpt/:ro \
  -v /path/to/your/dataset:/app/dataset/:ro \
  -v /path/to/your/outputs:/app/outputs \
  --name ascend-a2-container \
  ascend-a2-env:v1 \
  /bin/bash
```

## Step 4: Run Training Inside the Container

The examples use the mounts in the advanced command. Keep the input checkpoints
and data read-only and mount a writable host directory at `/app/outputs`.
Use paths inside the container for the images referenced in the dataset.

If you change the number of NPUs, set `--train.global_batch_size` to a multiple
of `micro_batch_size × dp_size`, where `dp_size` is the data-parallel size.
Both examples use a micro-batch size of 1. For three data-parallel ranks,
replace `--train.global_batch_size 8` with `--train.global_batch_size 6` for
Qwen3-VL and add `--train.global_batch_size 6` to the Qwen3.5 command to
override its YAML default of 16.

### General Qwen3-VL Smoke Test

Run the following command from `/app` with the container's default Python on both x86 and ARM64.

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_vl/qwen3_vl_dense.yaml \
    --model.model_path /app/ckpt/your-model-checkpoint \
    --data.train_path /app/dataset/your-dataset.json \
    --data.dataloader.type native \
    --data.datasets_type iterable \
    --data.source_name sharegpt4v_sft \
    --data.max_seq_len 1024 \
    --train.checkpoint.output_dir /app/outputs/qwen3-vl \
    --train.global_batch_size 8
```

**Note:** Replace `/app/ckpt/your-model-checkpoint` and `/app/dataset/your-dataset.json` with the actual paths you used in your mount configuration.

### Qwen3.5 GDN Training Example

The CANN 9.2.1 image includes the AscendC GDN kernels. Use `fla_npu` for
`chunk_gated_delta_rule` and `triton` for `causal_conv1d`.

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_5/qwen3_5_vl.yaml \
    --model.model_path /app/ckpt/Qwen3.5-9B \
    --data.train_path /app/dataset/your-dataset.json \
    --data.dataloader.type native \
    --data.datasets_type iterable \
    --data.source_name sharegpt4v_sft \
    --model.ops_implementation.rms_norm_gated_implementation torch_npu \
    --model.ops_implementation.causal_conv1d_implementation triton \
    --model.ops_implementation.chunk_gated_delta_rule_implementation fla_npu \
    --train.checkpoint.output_dir /app/outputs/qwen3-5 \
    --train.max_steps 20
```

See the [Qwen3.5 training guide](../../../examples/qwen3_5.md#start-training-on-npu)
for backend details and the Qwen3.5 MoE example.

## Step 5: Stop and Remove the Container
Before removing the container, verify that the checkpoints you need are on the host. Run these commands on the host:

```bash
docker stop ascend-a2-container && docker rm ascend-a2-container
```

## Important Notes

### Architecture Differences

| Feature | x86 Architecture | ARM64 Architecture |
|---------|-----------------|--------------------|
| VeOmni extra | `npu` | `npu_aarch64` |
| Base Triton version | 3.2.0 | 3.5.0 |
| TorchCodec 0.10.0 | Prebuilt wheel | Built from source |

### Device Access
Expose only the NPUs allocated to your job, along with the management devices shown in the launch command.

### Mounts
- **Driver directories**: Required for Ascend runtime functionality
- **Checkpoints**: Mount pre-trained models to `/app/ckpt/`
- **Datasets**: Mount training data to appropriate locations
- **Shared memory**: Increase `--shm-size` for larger models or datasets

### Proxy Settings
Update the proxy settings in both the build and run commands to match your environment. Remove the proxy arguments if not needed.

### Dockerfile Details

Both Dockerfiles use a temporary `uv` environment to populate the dependency
cache during the build. They install the runtime packages into system Python
and record the resolved versions in `/app/a2-image-requirements.txt`.

## Troubleshooting

### Device Access Issues
- Ensure you have the correct permissions to access Ascend devices
- Verify the device paths exist on your host system
- Check that the Ascend driver is properly installed on the host

### Proxy Problems
- Verify proxy credentials and addresses are correct
- Ensure the proxy allows access to required domains
- Try removing proxy settings if running in an internal network

### Build Failures
- Check network connectivity for pulling dependencies
- Ensure sufficient disk space is available
- Review the full build log for specific error messages
