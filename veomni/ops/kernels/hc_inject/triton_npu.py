"""Triton-Ascend HC injection with a shared autograd interface.

A3 uses tiled kernels for low-precision inputs with up to 16 streams.
The row-wise kernels handle other devices and FP32. Both paths round
each product before accumulation and reuse the upstream residual gradient.
"""

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ._triton_a3 import _a3_backward, _a3_forward


@triton.jit(do_not_specialize=["rows"])
def _forward_kernel(
    res_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    GROUPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    for row_idx in range(tl.program_id(0), rows, tl.num_programs(0)):
        row = row_idx.to(tl.int64)
        x = tl.load(x_ptr + row * HIDDEN + cols, mask=mask, other=0).to(tl.float32)
        for group in range(GROUPS):
            weight = tl.load(w_ptr + row * GROUPS + group).to(tl.float32)
            offsets = (row * GROUPS + group) * HIDDEN + cols
            residual = tl.load(res_ptr + offsets, mask=mask, other=0).to(tl.float32)
            product = (x * weight).to(out_ptr.dtype.element_ty).to(tl.float32)
            tl.store(out_ptr + offsets, residual + product, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _backward_kernel(
    grad_ptr,
    x_ptr,
    w_ptr,
    grad_x_ptr,
    grad_w_ptr,
    rows,
    GROUPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP_BLOCK: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_W: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    groups = tl.arange(0, GROUP_BLOCK)
    for row_idx in range(tl.program_id(0), rows, tl.num_programs(0)):
        row = row_idx.to(tl.int64)
        if NEED_W:
            x = tl.load(x_ptr + row * HIDDEN + cols, mask=mask, other=0).to(tl.float32)
            grad_weights = tl.full((GROUP_BLOCK,), 0, tl.float32)
        if NEED_X:
            grad_hidden = tl.full((BLOCK,), 0, tl.float32)
        for group in range(GROUPS):
            offsets = (row * GROUPS + group) * HIDDEN + cols
            grad = tl.load(grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
            if NEED_X:
                weight = tl.load(w_ptr + row * GROUPS + group).to(tl.float32)
                product = (grad * weight).to(grad_ptr.dtype.element_ty).to(tl.float32)
                grad_hidden += product
            if NEED_W:
                product_w = (grad * x).to(grad_ptr.dtype.element_ty).to(tl.float32)
                weight_grad = tl.sum(product_w, axis=0)
                grad_weights = tl.where(groups == group, weight_grad, grad_weights)
        if NEED_X:
            tl.store(grad_x_ptr + row * HIDDEN + cols, grad_hidden, mask=mask)
        if NEED_W:
            tl.store(grad_w_ptr + row * GROUPS + groups, grad_weights, mask=groups < GROUPS)


@functools.lru_cache(maxsize=32)
def _num_programs(device):
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device)
        for key in ("num_vectorcore", "num_aivectorcore", "num_aicore"):
            value = props.get(key) if isinstance(props, dict) else getattr(props, key, None)
            if value:
                return max(1, int(value))
    except (AttributeError, RuntimeError, TypeError):
        pass
    return 40


class _HCInjectFunction(torch.autograd.Function):
    """First-order residual injection; the residual gradient is an identity."""

    @staticmethod
    def forward(ctx, hyper_input, hidden_states, injection_weights, use_a3):
        """Fuse broadcast multiplication and residual addition."""
        hidden, groups = hidden_states.shape[-1], injection_weights.shape[-1]
        rows = hidden_states.numel() // hidden
        ctx.hidden, ctx.groups, ctx.rows = hidden, groups, rows
        ctx.use_a3 = use_a3
        ctx.lead_shape = hidden_states.shape[:-1]
        ctx.set_materialize_grads(False)
        x = hidden_states.reshape(rows, hidden).contiguous()
        w = injection_weights.reshape(rows, groups).contiguous()
        ctx.save_for_backward(x, w)
        output = torch.empty(hyper_input.shape, dtype=hyper_input.dtype, device=hyper_input.device)
        if rows and use_a3:
            _a3_forward(hyper_input.contiguous(), x, w, output, _num_programs(x.device))
        elif rows:
            programs = min(rows, _num_programs(hyper_input.device))
            _forward_kernel[(programs,)](
                hyper_input.contiguous(),
                x,
                w,
                output,
                rows,
                GROUPS=groups,
                HIDDEN=hidden,
                BLOCK=triton.next_power_of_2(hidden),
                enable_fp_fusion=False,
            )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        """Compute hidden/gate gradients together and reuse the residual gradient."""
        if grad_output is None:
            return None, None, None, None
        x, w = ctx.saved_tensors
        need_res, need_x, need_w, _ = ctx.needs_input_grad
        grad_res = grad_output if need_res else None
        if not (need_x or need_w):
            return grad_res, None, None, None
        grad_x = torch.empty_like(x) if need_x else x
        grad_w = torch.empty_like(w) if need_w else w
        if ctx.rows and ctx.use_a3:
            _a3_backward(grad_output.contiguous(), x, w, grad_x, grad_w, _num_programs(x.device), need_x, need_w)
        elif ctx.rows:
            programs = min(ctx.rows, _num_programs(x.device))
            _backward_kernel[(programs,)](
                grad_output.contiguous(),
                x,
                w,
                grad_x,
                grad_w,
                ctx.rows,
                GROUPS=ctx.groups,
                HIDDEN=ctx.hidden,
                BLOCK=triton.next_power_of_2(ctx.hidden),
                GROUP_BLOCK=triton.next_power_of_2(ctx.groups),
                NEED_X=need_x,
                NEED_W=need_w,
                enable_fp_fusion=False,
            )
        return (
            grad_res,
            grad_x.reshape(*ctx.lead_shape, ctx.hidden) if need_x else None,
            grad_w.reshape(*ctx.lead_shape, ctx.groups) if need_w else None,
            None,
        )


def hc_inject(hyper_input, hidden_states, injection_weights, *, use_a3=False):
    """Apply first-order fused injection to validated same-dtype NPU tensors."""
    return _HCInjectFunction.apply(hyper_input, hidden_states, injection_weights, use_a3)
