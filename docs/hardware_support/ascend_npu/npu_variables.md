# Ascend Environment Variables

This document describes the key environment variables that can be configured to optimize VeOmni performance on Ascend NPUs.

On NPU, [train.sh](../../../train.sh) sets `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
and `MULTI_STREAM_MEMORY_REUSE=2` unless you supply nonempty values.
`CPU_AFFINITY_CONF` is optional.

## CPU_AFFINITY_CONF

```shell
export CPU_AFFINITY_CONF=1
```

Enable coarse-grained or fine-grained CPU core binding. This configuration helps prevent thread contention, improves cache hit rates, avoids memory access across different NUMA (Non-Uniform Memory Access) nodes, and reduces task scheduling overhead—collectively optimizing task execution efficiency.

### Parameter Settings

* `0`: Disable the binding function. Default is `0`.
* `1`: Enable coarse-grained CPU core binding.
* `2`: Enable fine-grained CPU core binding.

## PYTORCH_NPU_ALLOC_CONF

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

`expandable_segments:<value>`: Enable the memory pool extension segment feature.

* `True`: This configuration instructs the cache allocator to create specific memory blocks with the capability to be extended later. This allows for more efficient handling of scenarios where the required memory size frequently changes during runtime.
* `False`: The memory pool extension segment feature is disabled, and the original memory allocation method is used.

## MULTI_STREAM_MEMORY_REUSE

This environment variable enables memory reuse across multiple streams, which can help reduce memory fragmentation and improve memory utilization.

For the supported values and trade-offs, see the TorchNPU references for
[CPU_AFFINITY_CONF](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/ENV/docs/en/environment_variable_reference/CPU_AFFINITY_CONF.md),
[PYTORCH_NPU_ALLOC_CONF](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/ENV/docs/en/environment_variable_reference/PYTORCH_NPU_ALLOC_CONF.md)
and [MULTI_STREAM_MEMORY_REUSE](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/ENV/docs/en/environment_variable_reference/MULTI_STREAM_MEMORY_REUSE.md).
