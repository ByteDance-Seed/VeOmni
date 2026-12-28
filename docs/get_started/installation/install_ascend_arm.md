# Installation with Ascend NPU (ARM)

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
uv sync --locked --extra npu_aarch64
source .venv/bin/activate
```

`npu_aarch64` installs the Ascend and multimodal dependency superset except
`torchcodec`, which has no compatible aarch64 wheel.

### Pip

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni

pip install -e ".[npu_aarch64]" "transformers==5.24.1" "huggingface-hub>=1.31.0,<2.0"
```

### Set up CANN environment before installing torchcodec
Set `CANN_path` to your CANN installation directory.

```bash
export CANN_path=/usr/local/Ascend
source "$CANN_path/ascend-toolkit/set_env.sh"
```

### Video/Audio Processing Dependencies (Optional)

Before building TorchCodec, install FFmpeg, its development headers and
`pkg-config` with administrator privileges. Choose the command for your OS.

**Ubuntu or Debian**

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg pkg-config libavcodec-dev libavformat-dev \
    libavutil-dev libswscale-dev libavdevice-dev libavfilter-dev
```

**openEuler or RHEL** (with a repository that provides FFmpeg)

```bash
sudo yum install -y ffmpeg ffmpeg-devel pkgconfig
```

The helper script runs the package manager without `sudo` if it cannot find
the development libraries. As your regular user, verify that
`pkg-config --exists libavdevice libavfilter` succeeds before continuing.

The build script uses `pip`. If you created the environment with `uv`, run
`uv pip install pip` in the active VeOmni environment before building TorchCodec.

```bash
# Clone the torchcodec repository
cd ..
git clone https://github.com/meta-pytorch/torchcodec.git
cd torchcodec

# TorchCodec 0.10 is the release compatible with the PyTorch 2.10 stack above
git checkout v0.10.0

# Copy the installation script to the torchcodec source directory
cp ../VeOmni/docs/get_started/installation/install_torchcodec_Ascend.sh .

# Note: Ensure Python is installed as a shared library (required for compiling C++ extensions)
# The installation script will automatically verify this requirement

# Run the installation script (replace with your actual CANN path)
bash install_torchcodec_Ascend.sh $CANN_path/ascend-toolkit/set_env.sh

# Verify installation
pip show torchcodec

# Test torchcodec import
python -c "from torchcodec.decoders import VideoDecoder; print('Success')"
# If the terminal outputs'Success', it indicates that the torchcodec installation was successful. If an error message is output, it indicates that the installation was not successful
```

The helper script performs a source build adapted for Ascend hosts. Validate the import and
video decode path on the target NPU image after any PyTorch, TorchCodec, CANN, or FFmpeg update.
