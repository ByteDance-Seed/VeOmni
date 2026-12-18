# Installation with Ascend NPU (x86)

## Required Environment

Use a CANN installation compatible with the selected hardware and
`torch-npu==2.10.0`. For prebuilt images, see the
[Ascend Docker overview](../../hardware_support/ascend_npu/AscendDockerUsage/overview.md).

## Prepare CANN

Choose one of the following methods to use CANN:

1. Install CANN according to the [official documentation](https://www.hiascend.com/document/detail/zh/canncommercial/900/softwareinst/instg/instg_quick.html?Mode=PmIns&InstallType=local&OS=openEuler&Software=cannToolKit)

2. Download and use [the CANN image](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

## Install with uv or pip

### UV

> Recommend to use [uv](https://docs.astral.sh/uv/) for faster and easier installation.

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni

# use the locked uv env
uv sync --locked --extra npu
source .venv/bin/activate
```

`npu` is a single full superset for x86 Ascend: torch 2.10.0+cpu / torch-npu 2.10.0,
diffusion / audio / video / LoRA deps, and `megatron-energon`. CUDA-only
kernels (FA3 / FA4 / FlashQLA) are intentionally absent. See
[pyproject.toml](https://github.com/ByteDance-Seed/VeOmni/blob/main/pyproject.toml)
for the full list.

> **Note**: video/audio processing also needs ffmpeg installed at the OS level:
> ```bash
> # Ubuntu/Debian/openEuler
> sudo apt-get install ffmpeg
> # or
> sudo yum install ffmpeg
> ```

### Pip

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni

pip install -e ".[npu]" "transformers==5.24.1" "huggingface-hub>=1.31.0,<2.0" --extra-index-url https://download.pytorch.org/whl/cpu
```

### Set up the CANN environment
Set `CANN_path` to your CANN installation directory.

```bash
export CANN_path=/usr/local/Ascend
source "$CANN_path/ascend-toolkit/set_env.sh"
```

The x86 `npu` extra already installs the supported `torchcodec==0.10.0`
wheel. No separate source build is required; install FFmpeg as shown above
when video or audio decoding is needed.
