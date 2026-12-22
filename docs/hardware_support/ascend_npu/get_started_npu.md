# Get Started with Ascend NPU

## Overview

This guide provides comprehensive information for using VeOmni framework with Ascend NPUs. Ascend NPUs are high-performance AI accelerators designed for efficient model training and inference. VeOmni's support for Ascend NPUs enables users to leverage these powerful accelerators for distributed training of multi-modal models.

### What This Guide Covers

- **Supported Hardware**: List of Ascend NPU products compatible with VeOmni
- **Installation**: Step-by-step instructions for setting up VeOmni on Ascend NPU platforms
- **Supported Models**: List of multi-modal models that can be trained on Ascend NPUs
- **Environment Configuration**: Important environment variables and settings for optimal performance
- **Precision and profiling**: Troubleshoot numerical differences and analyze NPU performance

## Supported Hardware

| Product | Docker guide |
| --- | --- |
| Atlas A2 | [Build and run on A2](AscendDockerUsage/build_a2_docker.md) |
| Atlas A3 | [Build and run on A3](AscendDockerUsage/build_a3_docker.md) |
| Ascend 950PR/950DT (A5) | [Build and run on A5](AscendDockerUsage/build_a5_docker.md) |

Check the [Compatibility Query Assistant](https://www.hiascend.com/hardware/compatibility)
for operating systems supported by your hardware.

## Installation

VeOmni supports two installation methods for Ascend NPUs: `uv` (recommended for faster installation) and `pip`.

- [Installation with Ascend NPU (x86)](../../get_started/installation/install_ascend_x86.md) uses the `npu` extra.
- [Installation with Ascend NPU (ARM)](../../get_started/installation/install_ascend_arm.md) uses the `npu_aarch64` extra.

### Docker Support

See the [Ascend Docker overview](AscendDockerUsage/overview.md) to pull an image
and start a container. The [supported tags](AscendDockerUsage/supported_tags.md)
list the available CANN and `torch-npu` combinations for each product.

## Version Compatibility

For host installations, the [project dependencies](../../../pyproject.toml)
pin PyTorch 2.10.0 and `torch-npu==2.10.0`. Choose a compatible CANN release
and follow the [Qwen3.5 NPU guide](../../examples/qwen3_5.md#start-training-on-npu)
if your model needs additional kernels.

The [CANN 9.2.1 Docker images](AscendDockerUsage/supported_tags.md#cann-921)
use `torch-npu==2.10.0.post7` with `triton-ascend==3.2.2` on A2 and A3
and `triton-ascend==3.6.0` on A5.

## Supported Models

| Model | Model Size | Support | FSDP2 | EP | SP | Note |
|---|---|---|---|---|---|---|
| [Qwen3](../../examples/qwen3.md) | 8B | ✅ | ✅ | | ✅ | |
| | 30B | ✅ | ✅ | ✅ | ✅ | [Use the device default or replace `fused_triton` with `fused_npu`](../../examples/qwen3.md#qwen3-30b-training) |
| [Qwen3.5](../../examples/qwen3_5.md) | 9B | ✅ | ✅ | | ✅ | Requires explicit [GatedDeltaNet NPU kernels](../../examples/qwen3_5.md#start-training-on-npu) |
| | 35B-A3B | ✅ | ✅ | ✅ | ✅ | Requires explicit [GatedDeltaNet NPU kernels](../../examples/qwen3_5.md#start-training-on-npu) |
| [Qwen3-VL](../../examples/qwen3_vl.md) | 8B | ✅ | ✅ | | ✅ | |
| | 30B | ✅ | ✅ | ✅ | ✅ | [Select the `fused_npu` MoE backend](../../examples/qwen3_vl.md#qwen3-vl-30b-on-ascend-npu) |
| [MiniMax M3 VL](../../examples/minimax_m3_vl.md) | Checkpoint-dependent | ✅ | ✅ | ✅ | ✅ | Dense language layers use varlen FlashAttention; sparse layers use the eager indexer and default to the `torch_npu` attention implementation |
| [Wan2.1](../../examples/wan2.1.md) | 1.3B | ✅ | ✅ | | ✅ | Prototype |
| [Qwen3-Omni](../../examples/qwen3_omni_moe.md) | 30B | ✅ | ✅ | | ✅ | Prototype. [Override the MoE backend with `fused_npu`](../../examples/qwen3_omni_moe.md#qwen3-omni-on-ascend-npu) |

**Legend:**
- **FSDP2**: PyTorch composable Fully Sharded Data Parallel
- **EP**: Expert Parallel - for MoE models
- **SP**: Sequence Parallel - enables longer sequence training

For detailed configuration files and training examples, please refer to the [configs](https://github.com/ByteDance-Seed/VeOmni/tree/main/configs) directory in the repository.

## Environment Configuration

[Ascend Environment Variables Configuration Guide](npu_variables.md)

## Common Precision Issues and Solutions

For detailed guidance on how to identify and resolve precision issues on Ascend NPUs, including version compatibility checks, debugging tools, and common issue patterns, please refer to our dedicated documentation:

[Precision Analysis and Troubleshooting Guide](precision_analysis.md)

## Ascend Profiling Collection and Analysis

For detailed guidance on how to collect and analyze profiling data on Ascend NPUs, including configuration settings, key metrics, and performance optimization strategies, please refer to our dedicated documentation:

[Profiling Collection, Analysis and Optimization Guide](profiling_analysis.md)

## Declarations

The Ascend support code, Dockerfile and image provided in the documentation are for reference only. If you intend to use them in a production environment, please contact the official channels. Thank you.
