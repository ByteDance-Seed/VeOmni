# Ascend NPU Kernel Reference

## Registration & Lazy Imports

- Attach `NpuKernelRequirement()` (from `veomni/ops/platform/`) to every Ascend NPU row (`torch_npu`, `fused_npu`, `cann`, `ascendc`, `fla_npu`, Triton-Ascend).
- Never import `torch_npu` or Ascend-only packages at module top level — import lazily inside the kernel function so GPU/CPU hosts can import `veomni.ops` cleanly.
- Do not use `not IS_CUDA_AVAILABLE` anywhere; use `IS_NPU_AVAILABLE` or `get_device_type() == "npu"`.
- Register explicit rows; never silently fall back to `eager` when an explicit NPU backend is requested on a host lacking `torch_npu`.

```python
from veomni.ops import register_op
from veomni.ops.platform import NpuKernelRequirement


def npu_example(x, weight):
    import torch_npu  # lazy import

    return torch_npu.npu_example(x, weight)


register_op(
    "example",
    "standard",
    "torch_npu",
    description="Ascend torch_npu example kernel",
    wrapper=npu_example,
    requirement=NpuKernelRequirement(),
)
```

## NPU-Specific Invariants & Testing

- **Collectives**: HCCL does not support `ReduceOp.AVG` — use `SUM` then divide. Keep `veomni/distributed/hccl_premul_sum.py` intact for ExtraParallel `PREMUL_SUM`.
- **Unweighted RMSNorm**: on NPU, unweighted RMSNorm supports `eager` only; explicit `torch_npu` must raise rather than silently remap.
- **Test placement**: `scripts/ci/accelerator/suites/npu.json` (`npu_unit_tests.yml`) collects `tests/ops/` (excluding benchmark tests and `test_op_documentation.py`). Guard NPU-only tests with `@pytest.mark.skipif(not IS_NPU_AVAILABLE, ...)` and verify forward/backward parity against eager, non-NPU explicit rejection, and `make quality` on CPU.
