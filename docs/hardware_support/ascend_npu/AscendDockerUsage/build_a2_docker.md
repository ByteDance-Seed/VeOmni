# Atlas A2 training products Docker Image Build and Usage Guide

## Overview
This guide provides step-by-step instructions for building and using the Atlas A2 training products Docker image for VeOmni framework. The image is based on Huawei's Ascend CANN platform and includes all necessary dependencies for running multi-modal models on Atlas A2 training products accelerators.

**Note**: Atlas A2 training products supports both x86 and ARM64 architectures, with different environment management approaches for each:
- **x86 Architecture**: Uses `uv` for dependency management, requires virtual environment activation
- **ARM64 Architecture**: Uses `pip` for dependency management, no virtual environment required

## Prerequisites
- Docker installed on your system
- Access to Atlas A2 training products hardware accelerators
- Network access to pull the base image and install dependencies
- Proxy configuration (if required in your environment)

## Step 1: Pull the Base Image
First, pull the Huawei Ascend CANN base image. This image supports both x86 and ARM64 architectures.

You can find the latest official Ascend CANN images at: [Ascend Hub](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

```bash
# for arm
docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12

# for x86
docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12
```

## Step 2: Build the Custom Image

Run the build commands from the VeOmni repository root.

Build the VeOmni Atlas A2 training products image using
`Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.x86` for x86 or
`Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.arm` for ARM64. These Dockerfiles include
`torch-npu==2.10.0.post2`, `triton-ascend`, and `fla_npu`.

The existing `Dockerfile.ascend_9.0.0_a2.x86` and `Dockerfile.ascend_9.0.0_a2.arm` remain available for
general-purpose images.

**Note:** The optional `--build-arg http_proxy` and `--build-arg https_proxy` flags use the values exported in your shell.

The x86 Dockerfile also accepts `APT_SOURCE` and `PIP_INDEX` build arguments. The ARM64 Dockerfile accepts `PIP_INDEX`.

### For x86 Architecture

```bash
# Optional proxy settings (remove if not needed)
docker build \
  --build-arg http_proxy \
  --build-arg https_proxy \
  --build-arg no_proxy=localhost,127.0.0.1 \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.x86 \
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
  -f docker/ascend/Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.arm \
  .
```

### Without proxy (simplified)

For x86:
```bash
docker build \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.x86 \
  .
```

For ARM64:
```bash
docker build \
  -t ascend-a2-env:v1 \
  -f docker/ascend/Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.arm \
  .
```

### Image Components
The built image includes:
- Ubuntu 22.04 with Python 3.12
- Ascend CANN 9.1.0 runtime
- VeOmni framework with NPU support
- torch-npu 2.10.0.post2, triton-ascend, and the legacy fla_npu build
- TorchCodec for efficient video processing
- All necessary development tools and dependencies

## Step 3: Run the Container

### Basic Container Start
This example exposes one NPU. Add a separate `--device` argument for each additional card.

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
  --name ascend-a2-container \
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
Here's an example combining all these options:

```bash
docker run --runtime=runc -it \
  --ulimit nproc=65535 \
  --ulimit nofile=65535 \
  --device=/dev/davinci0 \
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

### Environment Activation (x86 Architecture Only)

For x86 architecture, you need to activate the virtual environment created by `uv` before running training commands:

```bash
# Activate the virtual environment (x86 only)
source /app/.venv/bin/activate
```

### General Qwen3-VL Smoke Test

After starting the container with appropriate mounts (and activating the environment for x86), you can run training commands. Here's an example for Qwen3-VL training using generic paths:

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

The CANN 9.1.0 image above bundles an older `fla_npu` build. Use the
`triton` backend for `causal_conv1d` and `chunk_gated_delta_rule` in this example.

```bash
bash train.sh tasks/train_vlm.py configs/multimodal/qwen3_5/qwen3_5_vl.yaml \
    --model.model_path /app/ckpt/Qwen3.5-9B \
    --data.train_path /app/dataset/your-dataset.json \
    --data.dataloader.type native \
    --data.datasets_type iterable \
    --data.source_name sharegpt4v_sft \
    --model.ops_implementation.rms_norm_gated_implementation torch_npu \
    --model.ops_implementation.causal_conv1d_implementation triton \
    --model.ops_implementation.chunk_gated_delta_rule_implementation triton \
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
| Dependency Manager | uv | pip |
| Virtual Environment | Required | Not Required |
| Activation Command | `source /app/.venv/bin/activate` | N/A |
| Installation Command | `uv sync --system-certs --python 3.12 --locked --extra npu` | `pip install -e .[npu_aarch64]` |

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

#### x86 Dockerfile (Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.x86)
1. Sets up the Ubuntu 22.04 base with Ascend CANN
2. Configures system dependencies and development tools
3. Installs and configures `uv` for dependency management
4. Uses `uv` to install VeOmni framework with NPU support
5. Sets up the virtual environment

#### ARM64 Dockerfile (Dockerfile.ascend_9.1.0_torch_npu2.10.0.post2_910b.arm)
1. Sets up the Ubuntu 22.04 base with Ascend CANN
2. Configures system dependencies and development tools
3. Uses `pip` to install VeOmni framework with NPU support
4. Clones and builds TorchCodec for video processing
5. Sets up the working environment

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

### Environment Activation Issues (x86 Only)
- If you encounter "command not found" errors, ensure you've activated the virtual environment with `source /app/.venv/bin/activate`
- Verify the virtual environment directory exists at `/app/.venv/`

## Support
See the [Ascend FAQ](../FAQ.md) for device visibility, multi-node training and operator configuration.
