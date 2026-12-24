---
name: veomni-new-op
description: "Add or optimize a GPU (Triton/QuACK/CUDA) or Ascend NPU op under veomni/ops/kernels/, register OpEntry metadata, wire VeomniOp handles, and add numerical + registry tests."
---

# New Op / Kernel Workflow (GPU & Ascend NPU)

Read `veomni/ops/CONTRACT.md` and inspect the closest peer family under `veomni/ops/kernels/` before writing code.

## Reference Routing

| Kernel Pattern | Reference |
|---|---|
| Raw `(forward, backward)` autograd pair & Triton/QuACK kernels | `references/pure_autograd.md` |
| Opaque wrappers, MoE, QAT / quantizing rows | `references/moe_wrapper.md` |
| Ascend NPU kernels (`NpuKernelRequirement`, `torch_npu`, Triton-Ascend) | `references/npu_kernel.md` |

## Workflow

1. **Design the tensor contract**:
   - Define `(op, variant, implementation)`: **variant** owns the tensor contract/geometry; **implementation** owns the backend (`eager`, `triton`, `liger_kernel`, `torch_npu`, `fused_quack`, `qat`, `deepgemm`). Never make `eager` a variant.
   - Keep model-specific reshaping, HF signatures, and loss policy in `veomni/models/`, not `veomni/ops/`.
   - Choose **either** raw `(forward, backward)` **or** opaque `wrapper` — never both.
2. **Implement & register (`veomni/ops/kernels/<family>/`)**:
   - Register every row via `register_op(..., description="...", requirement=...)` in `veomni/ops/kernels/<family>/__init__.py` (`GpuKernelRequirement`, `NpuKernelRequirement`, `MluKernelRequirement`, or `None` for device-agnostic eager; pass optional package dependencies via `requires=(...)` on `register_op`).
   - Import the family from `veomni/ops/kernels/__init__.py`.
   - Write English docstrings for all public modules, classes, functions, and `forward`/`backward`/`wrapper`/`__call__` methods (`tests/ops/base/test_op_documentation.py`).
3. **Wire consumers**:
   - Bind instance-local `VeomniOp(op, variant, config.ops_config.<field>)` in model `__init__`. Never import implementation modules directly in `modeling_<m>.py`.
   - If adding a new `OpsImplementationConfig` field in `veomni/arguments/arguments_types.py`, validate it in `__post_init__` and document it in `docs/usage/ops.md`.
4. **Verify**:
   ```bash
   make quality && make check-agent-docs
   python3 tests/special_sanity/check_device_api_usage.py -d tasks && python3 tests/special_sanity/check_device_api_usage.py -d veomni && python3 tests/special_sanity/check_device_api_usage.py -d tests
   pytest tests/ops/<family>/ tests/ops/base/ tests/arguments/
   ```
   - Follow `tests/AGENTS.md`: keep tests concise and parametrized (`@pytest.mark.parametrize`) rather than cloning separate functions per dtype/shape/error case; declare `LaunchSpec(device="cpu")` on pure-CPU tests.
   - Test forward & backward numerical parity against eager, key dtype/shape boundaries, `OpEntry` registration, single-tensor `torch.compile` inference if applicable, and explicit failure when requirements are unmet (no silent eager fallback).
   - GPU and NPU unit CI manifests collect `tests/ops/` (excluding benchmark tests and `test_op_documentation.py`, which runs in lint CI); verify cases skip cleanly on non-matching hardware via requirement markers.
