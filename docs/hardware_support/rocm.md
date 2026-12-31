# VeOmni on AMD ROCm

This document describes how to run VeOmni on **AMD Instinct GPUs (MI300 / MI355X series, gfx942/gfx950)** with ROCm.

VeOmni itself contains no ROCm/HIP code. On ROCm it runs through PyTorch's HIP backend: torch exposes ROCm devices through the CUDA API and RCCL reuses the `NCCL_*` environment variables, so most of the CUDA code path applies as-is. It has been validated end-to-end on **8×MI308X** (dense text / MoE+EP / VLM / Omni / DiT all pass and align numerically).

## Pre-built image

We recommend using the published image directly instead of building your own:

```
amdagi/veomni:rocm7.14_torch2.12_py3.12
```

The image takes its OS layer from `rocm/primus:v26.4` and installs VeOmni's dependencies from `uv.lock` with the `rocm` extra, the same way the CUDA image uses the `gpu` extra. torch and the ROCm runtime are wheels from AMD's release index, built for gfx942 and gfx950:

| Component | Version |
|---|---|
| torch | `2.12.0+rocm7.14.0` |
| torchvision | `0.27.0+rocm7.14.0` |
| triton | `3.7.1+git0263a6a6.rocm7.14.0` |
| flash-attn | `2.8.3` |
| aiter | `0.1.12.post2.dev214+gb5e03ed19` |
| transformers | `5.27.0` |
| diffusers | `0.43.0` |
| python | `3.12` |

flash-attn and aiter have no ROCm wheels, so `docker/rocm/Dockerfile.ROCm7.14` builds them from source at the commits `rocm/primus:v26.4` ships.

Pull the image:

```bash
docker pull amdagi/veomni:rocm7.14_torch2.12_py3.12
```

## Run the container

Clone VeOmni and mount it into the container:

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git
```

```bash
docker run -it --rm \
  --device /dev/kfd --device /dev/dri --group-add video \
  --ipc host --shm-size 32g --cap-add SYS_PTRACE \
  --security-opt seccomp=unconfined --security-opt label=disable \
  -v /path/to/VeOmni:/workspace/VeOmni -w /workspace/VeOmni \
  amdagi/veomni:rocm7.14_torch2.12_py3.12 bash
```

Once inside, register your checkout as an editable package in the image's venv (`/app/.venv`, already on `PATH`). The venv already has VeOmni installed from the copy the image was built from, so without this step `import veomni` resolves to that copy instead of your checkout. `--no-deps` leaves the installed dependencies untouched:

```bash
uv pip install -e . --no-deps
```

flash-attn and aiter are installed outside `uv.lock`. To re-sync the venv after a dependency change, run `uv sync --active --inexact --frozen --extra rocm --dev` from your checkout: `--active` targets `/app/.venv` instead of creating a new `.venv` in the checkout, `--inexact` keeps the source-built packages, and `--frozen` installs the lock as-is instead of re-verifying it (which downloads every extra's direct-URL wheels).

## Build the image yourself (optional)

The Dockerfile lives at `docker/rocm/Dockerfile.ROCm7.14`. Like `docker/cuda`, it copies the checkout and syncs from `uv.lock`, so build from the repository root:

```bash
docker build \
  -f docker/rocm/Dockerfile.ROCm7.14 \
  -t amdagi/veomni:rocm7.14_torch2.12_py3.12 \
  .
```

Compiling flash-attn for gfx942 and gfx950 dominates the build time; pass `--build-arg MAX_JOBS=<n>` to use more cores.

## Install with uv (without Docker)

On a Linux x86_64 host with the ROCm GPU driver installed, read-write access to `/dev/kfd` and `/dev/dri` (usually membership in the `render` and `video` groups), and a C compiler, which Triton uses to build its kernel launchers:

```bash
uv sync --extra rocm --dev
source .venv/bin/activate
```

The `rocm` extra installs torch and the ROCm runtime as wheels, so no system ROCm install is needed. It does not include flash-attn or aiter; build them from source as the Dockerfile does, or use `attn_implementation: sdpa`.

## Launch training

`train.sh` auto-detects the accelerator in order: `nvidia-smi` → `rocm-smi` → NPU. On ROCm it takes the ROCm branch:

- device count is detected via `rocm-smi`;
- device visibility is controlled by `HIP_VISIBLE_DEVICES` (falling back to `CUDA_VISIBLE_DEVICES`, which ROCm torch also honors).

Example (8-GPU real-model SFT, from `docs/examples/qwen3.md`):

```bash
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
  --model.model_path /path/to/Qwen3-0.6B-Base \
  --data.train_path  /path/to/train.parquet
```

Or specify visible devices and process count explicitly:

```bash
HIP_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash train.sh tasks/train_text.py configs/text/qwen3.yaml ...
```

## ROCm environment variables

The image bakes in the following ROCm-specific environment variables (you can override them on the host as needed):

| Variable | Value | Purpose |
|---|---|---|
| `MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK` | `1` | Skip MIOpen conv3d exhaustive tuning (otherwise the Wan VAE conv3d autotunes for minutes on the first call) |
| `TOKENIZERS_PARALLELISM` | `false` | Suppress tokenizer fork warnings |

## Use AMD AITER for better performance

[AITER](https://github.com/ROCm/aiter) is AMD's kernel library for ROCm.
VeOmni can route attention to its FMHA-v3 kernels instead of the default
flash-attn 2.8.3 composable-kernel build:

```yaml
model:
  ops_implementation:
    attn_implementation: aiter
```

The Dockerfile builds `aiter` from source at its pinned commit after syncing
the locked environment. The distribution is named `amd_aiter`, not `aiter`:

```bash
python -c "from importlib.metadata import version; print(version('amd_aiter'))"
```

### Numerical parity

Measured against a `flash_attention_2` baseline with the same seed and data,
on 8×MI308X. These numbers were collected under `transformers==5.16.1` and have
not been re-measured on 5.27.0:

| model | run | result |
|---|---|---|
| Wan2.1-1.3B DiT | 30 steps, LoRA | \|Δ\| = 0 on every step — no observable difference |
| Qwen3-Omni-30B | 25 steps, full SFT | max \|Δ\| = 0.02 (mean 0.006) |

### Expected speedup

Measured in end-to-end training with the default configs, on 8×MI308X. As
above, collected under `transformers==5.16.1` and not re-measured on 5.27.0:

| model | attention share of kernel time | s/step FA2 → aiter | speedup |
|---|---|---|---|
| Wan2.1-1.3B DiT | 57% | 5.00 → 4.00 | **1.25×** |
| Qwen3-Omni-30B MoE | 7% (MoE group-gemm is 53%) | 27.0 → 26.0 | 1.04× |

> Note: VeOmni packs short samples up to `max_seq_len`, so attention in the
> default Qwen run is block-diagonal and already cheap. That is why its speedup
> is lower than the sweep below, which feeds one unpacked sequence per step.

The gain grows with sequence length because attention is O(s²) while the rest
of the step is linear. The sequence-length sweeps below are unchanged from the
`transformers==5.12.1` run.

| Wan2.1-1.3B DiT (LoRA, ulysses 2) | 8,064 | 16,422 (default) | 32,256 (real 480P) |
|---|---|---|---|
| s/step FA2 → aiter | 2.56 → 2.33 | 5.42 → 4.25 | 16.00 → 11.78 |
| speedup | 1.10× | 1.28× | **1.36×** |

| Qwen3-Omni-30B MoE (full SFT) | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|
| s/step FA2 → aiter | 34 → 30 | 69 → 56 | 188 → 135 | 631 → 428 |
| speedup | 1.13× | 1.23× | 1.39× | **1.47×** |

Exclude the first step when benchmarking: AITER pays a one-time CK/FMHA-v3
kernel-load and JIT cost (~550 s on a cold cache).

## Known limitations

Validated on 8×MI308X / ROCm 7.14. End-to-end training (FSDP2 sharding, Ulysses SP, expert parallel EP, VLM/Omni, DiT) works and aligns numerically. Known limitations:

- **CUDA-only kernels** (FA3/FA4/Quack/FlashMLA/DSA, e.g. `gpt_oss`) fall back to triton/eager on ROCm, or are skipped. For attention specifically, `attn_implementation: aiter` is the ROCm-native alternative.
- **Attention sinks are not supported by `aiter`** — models that pass `s_aux` / `learnable_sink` (such as DeepSeek-V4; `gpt_oss` only declares FA3 Hub and FA4 as compatible flash implementations) raise rather than silently dropping the sinks. Use `eager` if they are required.
- **`aiter` cannot train with an attention logits softcap.** Its varlen forward applies the cap, but its backward ignores it. VeOmni raises under autograd and permits the correct inference-only forward; use `eager` for training.
- **`aiter` rejects a `window_size` tuple that is neither 2 nor 3 elements wide.** `None` is accepted and selects full attention.
- **GatedDeltaNet (qwen3_5 / qwen3_5_moe)** runs on FLA's Triton kernels. TileLang is not part of the `rocm` extra; its ROCm backend has a HIP wrapper/codegen defect, so if you install it, set `FLA_TILELANG=0` to keep FLA on Triton.
- **DCP → HF weight consolidation**: torch `2.12` is supported by the allow-listed patch in `veomni/checkpoint/dcp_consolidation.py`. Newer torch releases still need their `_process_output_file` hash added before `save_hf_weights` consolidation will succeed.
