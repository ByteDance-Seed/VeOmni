# VeOmni on Intel GPU (XPU)

This document describes how to run VeOmni on Intel GPUs, such as Arc Pro B-Series.

Intel GPU support ships in stock PyTorch: `torch.xpu` exposes the device and `xccl` provides the distributed communication backend. VeOmni selects both automatically when an Intel GPU is present and no CUDA, NPU or MLU device is, so the device-agnostic training path (FSDP2 sharding, Ulysses sequence parallel, checkpointing and profiling) applies as-is. Expert parallelism works for the standard MoE experts (`eager` and `fused_triton` rows); see the `CCL_BUFFER_CACHE=0` note under Known Limitations.

## Install

Install the XPU build of PyTorch, then VeOmni without the `gpu` extra (that extra pins the CUDA build of PyTorch):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
git clone https://github.com/ByteDance-Seed/VeOmni.git
cd VeOmni
pip install -e . transformers==5.27.0 "huggingface-hub>=2.4.0,<3.0"
```

Container images that already ship the XPU PyTorch stack, such as `vllm/vllm-openai-xpu`, work too; install VeOmni into them the same way.

## Configuration

Intel GPU runs most ops on their `eager` backend: per-op fields such as `rms_norm_implementation` resolve to `eager` when left unset. For the standard routed-SwiGLU MoE experts, `moe_implementation` resolves to `fused_triton` when Triton is available, the same Triton grouped-GEMM kernels as on GPU, except that the weight gradient uses a tensor-descriptor kernel when the hidden and FFN sizes are multiples of 8 (bf16). Other sizes use a slower kernel. It was tested on Intel Arc Pro B60 with the Triton that the torch 2.14, 2.15 and 2.16 XPU wheels install (3.8 and 3.9). The `gpt_oss`, `swiglu_oai` and LoRA variants have no XPU `fused_triton` row and resolve to `eager`. Set the attention backend explicitly, since the default `flash_attention_2` is not registered for Intel GPU in VeOmni yet:

```bash
--model.ops_implementation.attn_implementation sdpa
```

## Launch Training

`train.sh` auto-detects the accelerator in order: `nvidia-smi` → `rocm-smi` → `cnmon` → NPU (`npu-smi` or `/dev/davinci_manager` present) → Intel GPU → NPU fallback. NPU hosts skip the Intel GPU probe, matching the NPU-before-XPU order of `get_device_type()`. On other hosts `train.sh` takes the Intel GPU branch when `torch.xpu.device_count()` is above zero and falls back to the NPU branch if not. On Intel GPU:

- device count comes from `torch.xpu.device_count()`;
- device visibility is controlled by `ZE_AFFINITY_MASK`, which plays the same role as `CUDA_VISIBLE_DEVICES` on GPU.

```bash
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
  --model.model_path ${model_path} \
  --data.train_path  ${dataset_path} \
  --model.ops_implementation.attn_implementation sdpa
```

## Known Limitations

- **Most kernel rows are not registered for Intel GPU yet.** VeOmni registers its Liger and most Triton rows for CUDA, MLU or NPU only, so on Intel GPU most unset ops resolve to `eager` and an explicit `liger_kernel` is rejected as not registered for `xpu`. The kernels themselves are mostly Triton, but they have not been validated on Intel GPU in VeOmni. Rows registered for any device, such as `sdpa` and the `chunk_loss` cross-entropy, can be selected. The exception is the `fused_triton` MoE experts row, which is registered for Intel GPU; its LoRA and `swiglu_oai` variants are not.
- **Attention: use `sdpa` or `veomni_flash_attention_2_hub`.** The default `flash_attention_2` needs the `flash_attn` package, which has no Intel GPU build. `veomni_flash_attention_2_hub` loads FlashAttention 2 from the Hugging Face Hub and needs the `kernels` package.
- **No linear-attention models yet.** Models with gated delta net layers, such as Qwen3.5, need the `fla` kernels for packed sequences, and those are not registered for Intel GPU.
- **Expert parallelism: set `CCL_BUFFER_CACHE=0`.** `ep_size > 1` runs with the `eager` and `fused_triton` rows of the standard MoE experts; the `gpt_oss`, `swiglu_oai` and LoRA variants are not covered. With oneCCL's default environment, training runs with expert parallelism on Intel Arc Pro B60 failed in their first collectives with `OUT_OF_RESOURCES`; setting `CCL_BUFFER_CACHE=0` in the launch environment avoided it in runs on 2 and 4 cards. Use torch 2.15 or later: on torch 2.14 the 2-card expert-parallel tests crash with `SIGFPE`, with the `eager` row too and with or without that setting.
- **Low-precision ReduceScatter transport is CUDA-only.**
- **No `torch.compile` or async activation offload.** `model.accelerator.torch_compile.enable` is CUDA-only and raises on Intel GPU; async activation offload runs only on CUDA and NPU and leaves activations on the Intel GPU.
