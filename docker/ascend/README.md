# Ascend images

## Choose an image

On the host, run `npu-smi info` to identify the device and check driver health.
Run `uname -m` for the **host CPU** architecture. Check that the host driver
supports the CANN release in the image. The container supplies the toolkit.

These are published examples for CANN 9.2.1 and Python 3.12. For other releases
or rebuilds, copy the complete tag from [Quay](https://quay.io/repository/ascend/veomni?tab=tags).
The A2 image has a multi-architecture manifest. Docker selects the host variant.

| Device | Host CPU | Example tag under `quay.io/ascend/veomni` | Local build variant |
| --- | --- | --- | --- |
| Atlas A2 (910B) | x86_64 or aarch64 | `veomni-9.2.1-910b-ubuntu22.04-py3.12-v0.1.15` | `910b.x86` or `910b.arm` |
| Atlas A3 | aarch64 | `veomni-9.2.1-a3-ubuntu22.04-py3.12-v0.1.14` | `a3` |
| Ascend 950PR / 950DT (A5) | aarch64 | `v0.1.12-cann9.2.1-torch_npu2.10.0.post7-a5-ubuntu22.04-py3.12-veomni` | `a5` |

Two tag schemes coexist on Quay.

- `<veomni_version>-cann<CANN>-torch_npu<torch_npu>-<chip_series>-<os>-py<python>-veomni`
- `veomni-<cann>-<chip_series>-<os>-py<python>[-torch<torch>][-<suffix>]`

See the [archived image table](https://github.com/ByteDance-Seed/VeOmni/blob/v0.1.14/docs/hardware_support/AscendDockerUsage/supported_tags.md)
for older CANN releases and Dockerfile mappings. Check the installed packages
when a tag omits the `torch_npu` version. Use a digest to pin an exact build.

Set `IMAGE` to the registry and tag for your row. For example, on A2 run

```bash
IMAGE=quay.io/ascend/veomni:veomni-9.2.1-910b-ubuntu22.04-py3.12-v0.1.15
docker pull "$IMAGE"
```

## Build from a checkout

To run the code in your checkout, build from the repository root. Set `VARIANT`
from the table. The Dockerfile pins CANN and `torch-npu` and copies the checkout
into `/app`. The released images above can contain older code and dependencies.

```bash
VARIANT=910b.x86
IMAGE=veomni:local-$VARIANT
docker build -f "docker/ascend/Dockerfile.ascend_9.2.1_torch_npu2.10.0.post7_$VARIANT" \
  -t "$IMAGE" .
```

For a custom mirror, pass `--build-arg PIP_INDEX=...` and `--build-arg APT_SOURCE=...`
as described in the [Docker build guide](../README.md#building). On aarch64,
use an Ubuntu Ports mirror. If Docker reports a platform mismatch, check
`uname -m` against the selected variant and inspect the image with
`docker buildx imagetools inspect "$IMAGE"` for a registry tag.

## Start a container

Set `IMAGE` above and run the command for your host in the same shell. These
examples expose device 0. Add one `--device=/dev/davinciN` per additional
allocated device. Check every bind source on the host first. Keep driver and
system files read-only. Mount your dataset, model and output directories
separately so that checkpoints survive `--rm`.

### Atlas A2 and A3

For hosts with `/dev/devmm_svm`, run

```bash
docker run --rm -it --runtime=runc --shm-size=64G \
  --device=/dev/davinci0 --device=/dev/davinci_manager \
  --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  "$IMAGE" /bin/bash
```

### Ascend 950PR and 950DT

On A5 hosts with `/dev/ummu` and `/dev/uburma`, expose those devices and
the matching URMA provider and shared libraries. This example uses the
`/usr/lib64` layout. Adjust host paths for your driver installation and check
that each library symlink resolves to a regular file.

```bash
docker run --rm -it --runtime=runc --shm-size=64G \
  --device=/dev/davinci0 --device=/dev/davinci_manager \
  --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/lib64/urma:/usr/lib64/urma:ro \
  -v /usr/lib64/liburma.so.0:/usr/lib64/liburma.so.0:ro \
  -v /usr/lib64/liburma_common.so.0:/usr/lib64/liburma_common.so.0:ro \
  -v /usr/lib64/libummu.so.1:/usr/lib64/libummu.so.1:ro \
  -v /usr/lib64/libnl-3.so.200:/usr/lib64/libnl-3.so.200:ro \
  -v /usr/lib64/libnl-genl-3.so.200:/usr/lib64/libnl-genl-3.so.200:ro \
  "$IMAGE" /bin/bash
```

## Verify the environment

Inside the container, load CANN in the shell that will launch training.
If your image uses a virtual environment, activate it before checking Python.

```bash
cd /app
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -c 'import torch, torch_npu, veomni; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())'
```

The count should match the devices assigned to the container. If it is zero,
check the device nodes, driver mounts and `ASCEND_RT_VISIBLE_DEVICES`. For a
missing shared library, compare the mount sources with the host installation
and check that the CANN script ran in this shell. Continue with the
[Ascend training example](../../docs/hardware_support/ascend_npu.md#typical-launch--profiling).
