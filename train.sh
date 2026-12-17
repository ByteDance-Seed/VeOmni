#!/bin/bash

set -x
set -o pipefail

export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

NNODES=${NNODES:=1}
if command -v nvidia-smi &> /dev/null && nvidia-smi --list-gpus &> /dev/null; then
  # GPU
  if [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)}
  else
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(nvidia-smi --list-gpus | wc -l)}
  fi
  export NCCL_DEBUG=WARN
elif command -v rocm-smi &> /dev/null && rocm-smi --showid &> /dev/null; then
  # AMD GPU (ROCm/HIP). Torch exposes ROCm devices through the CUDA API, and
  # RCCL reuses the NCCL_* environment variables, so most of the CUDA path
  # applies. Visibility is controlled by HIP_VISIBLE_DEVICES (falling back to
  # CUDA_VISIBLE_DEVICES, which ROCm torch also honors).
  visible_devices="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES}}"
  if [[ -n "${visible_devices}" ]]; then
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(echo "${visible_devices}" | tr ',' '\n' | wc -l)}
  else
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(rocm-smi --showid --csv | grep -c '^card')}
  fi
  export NCCL_DEBUG=WARN
elif command -v cnmon &> /dev/null; then
  # MLU
  if [[ -n "${MLU_VISIBLE_DEVICES}" ]]; then
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(echo "${MLU_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)}
  else
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(cnmon -l 2>/dev/null | grep -c "MLU")}
  fi
elif ! command -v npu-smi &> /dev/null && [[ ! -e /dev/davinci_manager ]] \
  && XPU_COUNT=$(python3 -c 'import torch; print(torch.xpu.device_count() if hasattr(torch, "xpu") and not hasattr(torch, "npu") else 0)' 2>/dev/null) \
  && [[ "${XPU_COUNT:-0}" -gt 0 ]]; then
  # Intel GPU (XPU). Checked after NPU, like get_device_type(), so Ascend hosts
  # never start Python here. device_count() already honors ZE_AFFINITY_MASK.
  NPROC_PER_NODE=${NPROC_PER_NODE:=${XPU_COUNT}}
elif command -v mthreads-gmi &> /dev/null && ! command -v npu-smi &> /dev/null && [[ ! -e /dev/davinci_manager ]] \
  && MUSA_COUNT=$(python3 -c 'import torch; print(torch.musa.device_count() if hasattr(torch, "musa") else 0)' 2>/dev/null) \
  && [[ "${MUSA_COUNT:-0}" -gt 0 ]]; then
  # Moore Threads GPU. The runtime respects MUSA_VISIBLE_DEVICES and container visibility.
  NPROC_PER_NODE=${NPROC_PER_NODE:=${MUSA_COUNT}}
else
  # NPU
  if [[ -n "${ASCEND_RT_VISIBLE_DEVICES}" ]]; then
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(echo "${ASCEND_RT_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)}
  else
    NPROC_PER_NODE=${NPROC_PER_NODE:=$(ls -l /dev/davinci* | grep -v "davinci_manager" | wc -l)}
  fi
  # NPU env that may optimize performance
  export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:='expandable_segments:True'}
  export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:=2}
fi
NODE_RANK=${NODE_RANK:=0}
MASTER_ADDR=${MASTER_ADDR:=0.0.0.0}
MASTER_PORT=${MASTER_PORT:=12345}

if [[ "$NNODES" == "1" ]]; then
  additional_args="$additional_args --standalone"
else
  additional_args="--rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}"
fi

torchrun \
  --nnodes=$NNODES \
  --nproc-per-node=$NPROC_PER_NODE \
  --node-rank=$NODE_RANK \
  $additional_args "$@" 2>&1 | tee log.txt
