# uv Dependency Management

VeOmni uses [uv](https://docs.astral.sh/uv/) for dependency management. This document describes the architecture.

## uv Version

`pyproject.toml` declares a **range** (`>=0.9.8,<0.13`); the Dockerfiles and
CI install a concrete pin and use `--locked` / `--frozen` for reproducibility.
**Every concrete uv pin must stay inside the pyproject range.**

| Location | Format |
|----------|--------|
| `pyproject.toml` -> `[tool.uv]` -> `required-version` | range |
| `docker/**/Dockerfile.*` | concrete pin, per file: `COPY --from=ghcr.io/astral-sh/uv:X.Y.Z` |

Every Dockerfile is standalone and hand-maintained — the Jinja template
generator and its matrix were dropped in #1133, so nothing fans a pin out for
you. Only the uv-based images carry a pin at all; the pip-based ascend variants
(`*.arm`, `*_a3`) install with `pip` and have none. Never assume one file's pin
covers the rest; enumerate:

```bash
grep -rn "astral-sh/uv" docker/     # every uv pin
grep -rnE "torch(-npu)?==" docker/  # same for torch; -npu is the ascend form
```

## Dependency Layout

```
pyproject.toml
├── [project.dependencies]              Core deps (always installed, transformers NOT included here)
├── [project.optional-dependencies]     Hardware extras + optional Magi / float8 / Hyper extras + legacy `dev`
│   ├── gpu          NVIDIA x86_64 / aarch64 — full superset (kernel-specific libc requirements):
│   │                  torch 2.11.0+cu130 + cu130 nvidia stack + cuda-python
│   │                  + FA2 on x86_64 (cp311/cp312 wheels)
│   │                  + FA3 / FlashMLA / DeepGEMM wheels on both architectures
│   │                  + FA4 / FlashQLA (pure-Python PyPI wheels)
│   │                  + liger-kernel + FLA + quack + TileLang/TileKernels + DLPack ext
│   │                  + diffusers / av / librosa / soundfile / ftfy / peft
│   │                  + megatron-energon (optional dataset format)
│   ├── magi         Optional NVIDIA SM100+ MagiAttention FFA (combine with gpu):
│   │                  magi-attention + create-block-mask-cuda + flash-attn-cute
│   │                  + magi-to-hstu-cuda + debugpy; source-built CUDA extensions
│   ├── rocm         AMD ROCm Linux x86_64 (gfx942 / gfx950) — superset minus
│   │                  CUDA-only kernels and minus flash-attn / aiter (no ROCm
│   │                  wheels; docker/rocm/Dockerfile.ROCm7.14 source-builds them):
│   │                  torch 2.12.0+rocm7.14.0 + ROCm runtime wheels (rocm-sdk-*,
│   │                  amd-torch(vision)-device-gfx942/950) + same data/model deps
│   ├── float8       Optional torchao==0.18.0 for float8 training and the torchao FP4 QAT rows (combine with gpu);
│   │                  kept out of gpu so jobs that use neither skip the wheel (and keep PEFT interop)
│   ├── npu          Ascend NPU x86_64 — full superset, minus CUDA-only kernels:
│   │                  torch 2.10.0+cpu + torch-npu 2.10.0
│   │                  + diffusers / av / audio / video / peft / megatron-energon
│   ├── npu_aarch64  Ascend NPU aarch64 — full superset except torchcodec:
│   │                  torch 2.10.0 + torch-npu 2.10.0 + the same data/model deps
│   ├── hyper        Optional HyperParallel (combine with npu or npu_aarch64; pinned Git source)
│   └── dev          pre-commit, ruff, pytest (legacy pip-style; modern uv path is the dev group)
├── [dependency-groups]                 Dev-only (uv-native)
│   ├── dev                  includes lint + test
│   ├── lint                 pre-commit, ruff
│   ├── test                 pytest, expecttest, rich
│   └── transformers-stable  transformers==5.16.1 (default, in default-groups)
├── [tool.uv]
│   ├── required-version     Allowed uv version range
│   ├── override-dependencies  Per-extra torch/CUDA/ROCm pins (markers scoped to gpu/rocm/npu/npu_aarch64)
│   ├── conflicts            gpu/rocm/npu/npu_aarch64 mutual exclusion;
│   │                        magi also conflicts with rocm / npu / npu_aarch64
│   └── sources              Custom indexes, direct wheel URLs (av, torch,
│                            FA2 cp311/cp312, FA3 sm90 abi3, FlashMLA, ROCm
│                            torch/torchvision/torchaudio, DeepGEMM, CPU torchcodec);
│                            git sources (MagiAttention and its three companions)
└── uv.lock                  Lockfile (committed, used by Docker --locked)
```

## Hardware Extras

`gpu` / `rocm` / `npu` / `npu_aarch64` are declared as conflicts. MagiAttention
is an extra that requires `gpu` (`veomni[gpu]` in the magi extra) and
conflicts with the ROCm and NPU extras.

```bash
uv sync --extra gpu --dev                      # NVIDIA GPU
uv sync --extra gpu --extra magi --dev         # NVIDIA GPU + MagiAttention (SM100+)
uv sync --extra gpu --extra float8 --dev       # NVIDIA GPU + torchao (float8 training SM89+, FP4 QAT rows)
uv sync --extra rocm --dev                     # AMD ROCm (gfx942 / gfx950)
uv sync --extra npu --dev                      # Ascend NPU x86
uv sync --extra npu_aarch64 --dev              # Ascend NPU ARM
```

A fresh `--extra gpu` installs architecture-specific torch, torchcodec, AV,
FA3, FlashMLA, and DeepGEMM wheels. FA2 is installed from prebuilt wheels on x86_64 and
omitted on aarch64. FA4 and FlashQLA are pure-Python PyPI wheels.
The aarch64 FA3 wheel requires glibc 2.34 or newer. DeepGEMM has stricter
host requirements listed below. uv caches built wheels
under `~/.cache/uv`. MagiAttention is not part of that default GPU set:
`--extra magi` also pulls `gpu` and source-builds SM100 CUDA extensions.
Omit it on older GPUs and CPU environments.

The `npu` and `npu_aarch64` extras both install the complete Ascend software
stack and multimodal dependencies. Only `npu_aarch64` omits `torchcodec`
because no compatible aarch64 wheel is available; build it from source when
video decoding is required.

The `rocm` extra installs torch and the ROCm runtime (including `rocm-sdk-devel`,
which aiter needs for its runtime JIT) as wheels, so no system ROCm is needed.
flash-attn and aiter have no ROCm wheels: the ROCm Dockerfile
builds them from source after `uv sync`, so an exact `uv sync` inside that image
removes them. Re-sync there with `uv sync --active --inexact --frozen --extra rocm --dev`
(`--active` targets the image's `/app/.venv` from a mounted checkout; without
`--frozen`, verifying the lock downloads every extra's direct-URL wheels).

HyperParallel is optional: add `--extra hyper` alongside `npu` or `npu_aarch64`.
Its Git revision is pinned in `tool.uv.sources` and `uv.lock`.
See `docs/key_features/hyper_parallel.md` for installation instructions.

## Transformers Version

`transformers==5.16.1` is pinned by the `transformers-stable` group (in
`default-groups`). Kept out of `[project.dependencies]` so pip users are not
forced into a specific 5.x patch.

## torch Source Pinning

- **GPU**: direct cp311/cp312 wheel URLs for x86_64 and aarch64 (not the
  pytorch index) — avoids uv resolving cu128_full wheels that drop nvidia-* deps.
- **NPU**: pytorch index (`https://download.pytorch.org/whl/`).
- **ROCm**: AMD's release index `amd-rocm` (`https://repo.amd.com/rocm/whl-multi-arch/`).
  Never lock the nightly index (`rocm.nightlies.amd.com`): it is pruned.
  - torch / torchvision / torchaudio (and the CPU torchcodec) use direct wheel
    URLs. Those packages carry per-extra `override-dependencies`, and an
    index source on an overridden package conflicts with npu's pytorch index.
    The overrides themselves are required: an override set with no `rocm`
    entry drops the package from the rocm fork entirely.
  - The runtime wheels torch depends on (`triton`, `rocm`, `rocm-sdk-*`,
    `amd-torch(vision)-device-gfx942/950`, `rocm-bootstrap`) are listed in the
    `rocm` extra, because uv routes only direct dependencies to an index.
  - The `rocm` meta-package is sdist-only and computes its dependencies by
    probing the build machine's GPU, so `[[tool.uv.dependency-metadata]]`
    declares them statically. Bump its `version` with the ROCm release.
  - `uv sync --locked` re-resolves every extra and downloads each direct-URL
    wheel in full, so the CUDA and Ascend `--locked` builds also fetch the ROCm
    torch wheels (about 0.4 GB), and a ROCm build would fetch about 4 GB of CUDA
    wheels; the ROCm Dockerfile uses `--frozen` for that reason.

## DeepGEMM FP8 MoE

The `gpu` extra pins `deep-gemm==2.8.2+5081f85` to four verl-wheelhouse
release URLs in `[tool.uv.sources]`: Python 3.11/3.12 × x86_64/aarch64, built
for torch 2.11.0 and CUDA 13.0.2. Update all four URLs and regenerate `uv.lock`
when changing the source revision or torch/CUDA ABI. CPU-only and NPU extras
must not acquire this dependency.

These native Ubuntu 24.04 wheels require glibc >=2.38 and libstdc++ symbols
through GLIBCXX_3.4.31 (x86_64) or GLIBCXX_3.4.29 (aarch64). They package the
host extension and DeepJIT/CUTLASS headers; runtime kernel JIT still needs
NVCC and a C++20 compiler (validated with GCC 13). The backend is lazy-imported
and selected explicitly with `moe_implementation: deepgemm`; installing
the GPU extra does not enable FP8 or import DeepGEMM on unsupported GPUs.
See `docs/design/deepgemm_moe.md` for supported shapes and precision.

## Attention Kernels

| Package | Source | Notes |
|---|---|---|
| `flash-attn` (FA2) | cp311 wheel (v0.0.3) + cp312 wheel (v0.0.5), Luosuu cu130/torch2.11/sm80-100 | x86_64 only; omitted on aarch64 |
| `flash-attn-3` (Hopper) | cp310-abi3 Luosuu wheel on x86_64; cp39-abi3 PyTorch cu130 wheel on aarch64 | abi3 covers supported Python versions; aarch64 requires glibc 2.34+ |
| `kernels` | PyPI `0.16.0` | Optional `flash_attention_{2,3}_hub` runtimes load pinned version 1 of `kernels-community/flash-attn{2,3}`; local FA2/FA3 remain the defaults. Its Sigstore verification stack adds crypto/TUF dependencies and resolves Pydantic 2.13.x in the Linux GPU environment. |
| `flash-mla` | cp311/cp312 Luosuu cu130/torch2.11/sm90a+sm100f wheels | architecture-specific x86_64/aarch64 wheels |
| `flash-attn-4` (cute) | PyPI `4.0.0b16` | pure-Python wheel |
| `flash-qla` | PyPI `0.1.2` | pure-Python wheel with usable metadata; requires TileLang 0.1.9; full forward/backward support on SM90 and SM100 |
| `tile-kernels` | PyPI `1.0.0` | DeepSeek V4 mHC forward/backward; requires TileLang 0.1.9 and SM90+ |
| `magi-attention` + `create-block-mask-cuda`, `flash-attn-cute`, `magi-to-hstu-cuda` | git revs | optional `--extra magi`; SM100 source builds, omitted by the default GPU CI install |
| `torchao` | PyPI `0.18.0` | optional `--extra float8`, backend of the `torchao` low-precision op rows (`fp8`, `nvfp4`, `mxfp4`); exact pin checked at runtime by `veomni/ops/torchao.py`, omitted by the default GPU CI install, so the float8 GPU tests and the torchao QAT tests skip there. Incompatible with the `gpu` extra's `peft==0.18.1` torchao integration (`LinearActivationQuantizedTensor` removed), so PEFT interop fails with the extra installed |

FlashQLA 0.1.2 supports full forward/backward execution on NVIDIA SM90 and
SM100. Its SM120 path is forward-only, so VeOmni's full op registration is
limited to the SM90-SM100 range. The GPU extra also installs
`tile-kernels==1.0.0`, which requires `tilelang>=0.1.9`.

`flash-qla` and `tile-kernels` must agree on one TileLang version, so
`[tool.uv].override-dependencies` pins the shared GPU environment to
`tilelang==0.1.9`. DeepSeek V4 TileLang and TileKernels tests cover that
resolved combination — bump the two packages and the override as a set.

Two pyproject knobs make the remaining git source builds succeed:

1. **`[[tool.uv.dependency-metadata]]`** — these projects ship no usable
   metadata, so without a static `requires-dist` uv runs their `setup.py` on a
   fresh venv and crashes with `ModuleNotFoundError: No module named
   'setuptools'`. All four blocks declare `requires-dist = []`: the three
   companion extensions have no upstream runtime requirements, while
   MagiAttention's are omitted from its metadata and kept in a separate CUDA 12
   NVSHMEM requirements file. The CUDA 13 closure is supplied through the `gpu`
   extra (torch, CUTLASS DSL, Quack) plus the `magi` extra (the three companion
   packages and `debugpy`).
2. **`[tool.uv.extra-build-dependencies]`** seeds `setuptools / wheel /
   packaging / ninja` (+ `torch`, with `match-runtime = true` where the
   extension links against it) — uv venvs are not seeded.
   `[tool.uv.extra-build-variables]` carries `MAX_JOBS` / compute-capability
   flags for the three that need them (not `flash-attn-cute`).

`FLASH_ATTENTION_FORCE_BUILD=TRUE` and `[tool.uv.no-build-isolation-package]`
are gone. FA2/3/MLA are wheels and FA4 and flash-qla are pure-Python PyPI
releases, so nothing forces a build of mainline flash-attention. One FA-shaped
source build remains: `flash-attn-cute` is the `flash_attn` subdirectory of the
pinned `demonatic/flash-attention` fork, and it takes its toolchain from
`[tool.uv.extra-build-dependencies]` rather than from `--no-build-isolation`.

## Common Commands

```bash
uv sync --extra gpu --dev                          # local dev (cp311 or cp312)
uv sync --extra gpu --extra magi --dev             # + MagiAttention (SM100+)
uv sync --extra rocm --dev                          # AMD ROCm (gfx942 / gfx950)
uv lock                                             # after pyproject edits
uv sync --locked --all-packages --extra gpu --dev  # docker / CI (no magi)
```

## Key Rules

1. **Always commit `uv.lock` with `pyproject.toml`** — Docker uses `--locked`.
2. **torch bumps touch 4+ places** (extras, overrides, sources wheel URL).
3. **FA2/FA3/FlashMLA wheels are pinned to torch 2.11 cu130 cp311/cp312/abi3.**
   Bumping torch / Python / cuda requires matching PyTorch/Luosuu releases.
4. **uv bumps require Docker rebuilds**; concrete pins must stay in range.
5. **`override-dependencies` `extra == '...'` markers are load-bearing.**
6. **`transformers==5.16.1` is the only supported version.** New code targets
   v5 + FSDP2 + standalone `modeling_<m>.py` modules.
