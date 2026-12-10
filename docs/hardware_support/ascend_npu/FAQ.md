# FAQ: Common Issues and Solutions for Ascend NPU

This document addresses frequently asked questions and common issues encountered when using VeOmni with Ascend NPUs.

## Q: How to resolve memory fragmentation issues on NPU?

### A: Check the allocator and multi-stream settings

Check the [Ascend environment variables](npu_variables.md) before overriding
`PYTORCH_NPU_ALLOC_CONF` or `MULTI_STREAM_MEMORY_REUSE`. The NPU launch
script already sets both when they are unset.

## Q: How to configure multi-node training?

### A: Export the launch parameters before running `train.sh`

Below is a **2-node example**. Set `NODE_RANK=1` on the second node and
use the same reachable address and port on both nodes.

```bash
export NNODES=2
export NODE_RANK=0
export MASTER_ADDR=192.168.1.100
export MASTER_PORT=12345
export NPROC_PER_NODE=8
```

**Parameter Explanations**:
- `NNODES`: Total number of nodes in your cluster
- `NODE_RANK`: Unique identifier for each node (0 to NNODES-1)
- `MASTER_ADDR`: IP address of the master node (same for all machines)
- `MASTER_PORT`: Communication port (default: 12345)
- `NPROC_PER_NODE`: Number of processes per node, one per allocated NPU

**Important Notes**:
- All nodes must communicate via `MASTER_ADDR:MASTER_PORT`
- All nodes need the same configuration files and data paths
- Ensure network connectivity between all nodes

## Q: How to resolve "'liger_kernel' is not supported on Ascend NPU" error?

### A: Set model.ops_implementation parameters in YAML

Configure the operators in your YAML configuration file:

```yaml
model:
  ops_implementation:
    # Use these only when replacing explicit GPU-only overrides.
    rms_norm_implementation: "torch_npu"
    rotary_pos_emb_implementation: "torch_npu"
    gated_mlp_implementation: "eager"
    moe_implementation: "fused_npu"
```

> **Configuration Location**: See the [operator implementation arguments](../../usage/ops.md).

**NPU Optimized Operators**:
General operator settings left unset resolve to NPU-compatible implementations on NPU:

- `npu_group_gemm`: [MoE GroupGEMM kernel](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/ops/kernels/moe_experts/standard/npu.py)
- `npu_rms_norm`: [RMS normalization kernel](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/ops/kernels/rms_norm/standard/torch_npu.py)
- `npu_rotary_mul`: [RoPE positional encoding kernel](https://github.com/ByteDance-Seed/VeOmni/blob/main/veomni/ops/kernels/rope/full/torch_npu.py)

**Note**: Only unset fields take the NPU default. Explicit values are preserved and rejected
if unsupported, so remove or replace GPU-only values such as `liger_kernel` and `fused_triton`
when reusing a GPU YAML. Attention continues to use
the configured HuggingFace attention backend. For Qwen3.5, follow the
[GatedDeltaNet NPU instructions](../../examples/qwen3_5.md#start-training-on-npu).

## Q: How to resolve "'global batch size' should be a multiple of 8/16/32" error?

### A: Ensure proper batch size configuration

Make sure the global batch size meets the multiple requirement:

```
global_batch_size = micro_batch_size × data_parallel_size × gradient_accumulation_steps
```

**Important Notes**:
- If `global_batch_size` is not set, the system automatically calculates it as `micro_batch_size × dp_size`
- Ensure `global_batch_size` is divisible by `micro_batch_size × data_parallel_size`.

## Q: How to set NPU device visibility?

### A: Use ASCEND_RT_VISIBLE_DEVICES environment variable

```bash
# Make only NPUs 0,1,2,3 visible
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
```

Unless you set `NPROC_PER_NODE`, `train.sh` counts the IDs in
`ASCEND_RT_VISIBLE_DEVICES` or detects the available devices if it is unset.

## Q: How to resolve Transformers version incompatibility issues?

### A: Use compatible Transformers versions

Ensure you're using a compatible Transformers version:

```bash
# Check current Transformers version
python -c "import transformers; print(transformers.__version__)"
```

Follow the [x86](../../get_started/installation/install_ascend_x86.md) or
[ARM](../../get_started/installation/install_ascend_arm.md) instructions
to reinstall the dependencies for your checkout.
