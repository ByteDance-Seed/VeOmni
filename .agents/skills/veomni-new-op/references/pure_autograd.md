# Pure Autograd Pair & GPU Triton/QuACK Reference

## Raw `(forward, backward)` Contract

Use raw `(forward, backward)` when writing a custom Triton, CUDA, or QuACK kernel whose backward is explicit:

```python
from veomni.ops import register_op
from veomni.ops.platform import GpuKernelRequirement, NvidiaGpuPlatform


def triton_forward(x, weight, *, eps: float = 1e-6):
    # Return (output, SavedState)
    ...
    return out, SavedState(x=x, weight=weight, rstd=rstd, eps=eps)


def triton_backward(grad_out, saved):
    # Return one gradient per positional tensor input (None if non-differentiable)
    ...
    return grad_x, grad_weight


register_op(
    "example",
    "standard",
    "triton",
    forward=triton_forward,
    backward=triton_backward,
    description="Triton example kernel on SM80+",
    requirement=GpuKernelRequirement(platforms=(NvidiaGpuPlatform(min_cc=80),)),
    requires=("triton",),
)
```

- Pass tensor operands **positionally** and non-tensor attributes **by keyword** so `veomni/ops/registry.py`'s generated `torch.autograd.Function` binds cleanly.
- For compound raw kernels calling a nested registered row, invoke the nested row's raw `forward`/`backward` and combine saved tensors with `veomni/ops/compound.py` — never invoke the nested autograd wrapper inside `forward`/`backward`.
- Lazy-import optional third-party libraries (`quack`, `tilelang`, `flash_attn`, `deep_gemm`, `torchao`) inside the entry point and declare them in `requires=(...)` on `register_op(...)`.
- Guard `torch.compile` inference for single-tensor rows (covered by `tests/ops/base/test_op_entry.py`).
- Keep `eager` as an opaque `wrapper` (pure PyTorch autograd) so activation offload (`saved_tensors_hooks`) and `torch.compile(fullgraph=True)` work without custom backward bugs.
