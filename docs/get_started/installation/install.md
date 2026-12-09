# Installation by Hardware

For **Ascend NPU**, choose [installation on x86_64 or ARM](../../hardware_support/ascend_npu.md#installation)
or [a prebuilt Docker image](../../hardware_support/ascend_npu.md#docker-images--container-runtime).
For [AMD ROCm](../../hardware_support/rocm.md), [Cambricon MLU](../../hardware_support/mlu.md)
or [Intel GPU](../../hardware_support/xpu.md), follow the corresponding hardware guide.

## NVIDIA GPU

VeOmni targets Python `>=3.11, <3.13`, CUDA 13.0, PyTorch 2.11 (`+cu130`), and `transformers==5.24.1`.

### Install with `uv` (Recommended)

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni

uv sync --locked --extra gpu
source .venv/bin/activate
```

`gpu` is a complete NVIDIA superset (torch 2.11+cu130, FA2/FA3/FA4, FlashQLA, DeepGEMM, Liger-Kernel, FLA, QuACK, diffusers, audio/video, PEFT, and `megatron-energon`). Note that `gpu`, `npu`, and `npu_aarch64` are mutually exclusive extras.

- **DeepGEMM FP8 MoE**: opt-in via `moe_implementation: deepgemm` on Hopper SM90 / Blackwell SM100 (requires glibc >= 2.38, NVCC, and C++20 compiler for runtime JIT; see [Op Selection](../../usage/ops.md)).
- **Optional MagiAttention (`--extra magi`, SM100+ only)**:
  ```bash
  uv sync --locked --extra gpu --extra magi
  ```
- **Optional `torchao` Float8 / FP4 QAT (`--extra float8`)**:
  ```bash
  uv sync --locked --extra gpu --extra float8
  ```
  See [Low-Precision Training](../../usage/low_precision_training.md).
- **OS dependency**: video/audio decoding requires `ffmpeg` (`sudo apt-get install ffmpeg`).

### Install with `pip`

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni

pip3 install -e ".[gpu]" "transformers==5.24.1" "huggingface-hub>=1.31.0,<2.0" \
  --find-links https://verl-project.github.io/verl-wheelhouse/cu130/torch2.11/simple/deep-gemm/
```
