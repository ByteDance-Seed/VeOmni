"""Hyper-connection residual injection with independent eager and NPU rows."""

from functools import lru_cache

import torch

from veomni.utils.device import get_torch_device

from ...platform import NpuKernelRequirement
from ...registry import register_op


def _validate(hyper_input, hidden_states, injection_weights):
    if min(hyper_input.ndim, hidden_states.ndim, injection_weights.ndim) < 2:
        raise ValueError("HC injection inputs must have rank >= 2")
    groups, hidden = injection_weights.shape[-1], hidden_states.shape[-1]
    if groups <= 0 or hidden <= 0:
        raise ValueError("HC injection dimensions must be positive")
    if not (hyper_input.shape[:-1] == hidden_states.shape[:-1] == injection_weights.shape[:-1]):
        raise ValueError("HC injection inputs must have matching leading dimensions")
    if hyper_input.shape[-1] != groups * hidden:
        raise ValueError("HC residual width must equal groups * hidden_size")
    if not (hyper_input.dtype == hidden_states.dtype == injection_weights.dtype):
        raise ValueError("HC injection inputs must have the same dtype")
    if not (hyper_input.device == hidden_states.device == injection_weights.device):
        raise ValueError("HC injection inputs must have the same device")
    if not hyper_input.is_floating_point():
        raise ValueError("HC injection requires floating-point inputs")


def eager(hyper_input, hidden_states, injection_weights):
    """Evaluate the original broadcast multiply followed by residual addition."""
    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


@lru_cache(maxsize=32)
def _is_a3(device):
    name = get_torch_device().get_device_name(device.index)
    return name.startswith(("Ascend910_93", "Ascend910C"))


def _use_a3_tiles(device, dtype, hidden, groups):
    if dtype in (torch.bfloat16, torch.float16) and groups <= 16 and _is_a3(device):
        return True
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Triton HC injection supports BF16 and FP32, plus FP16 on A3 with at most 16 groups")
    if hidden > 4096:
        raise ValueError("Triton HC injection requires hidden_size <= 4096 outside the tiled A3 path")
    return False


def triton_forward(hyper_input, hidden_states, injection_weights):
    """Run fused first-order HC injection on Ascend, without silent fallback."""
    _validate(hyper_input, hidden_states, injection_weights)
    if hyper_input.device.type not in ("npu", "privateuseone"):
        raise ValueError("Triton HC injection requires Ascend NPU inputs")
    use_a3 = _use_a3_tiles(hyper_input.device, hyper_input.dtype, hidden_states.shape[-1], injection_weights.shape[-1])
    from .triton_npu import forward

    return forward(hyper_input, hidden_states, injection_weights, use_a3=use_a3)


def triton_backward(grad_output, saved):
    """Reuse the incoming residual gradient and compute only requested input gradients."""
    from .triton_npu import backward

    return backward(grad_output, saved)


register_op("qhc_inject", "standard", "eager", wrapper=eager, description="Broadcast HC residual injection")
register_op(
    "qhc_inject",
    "standard",
    "triton",
    triton_forward,
    triton_backward,
    requirement=NpuKernelRequirement(),
    requires=("triton",),
    description="Ascend fused HC residual injection and gradients",
)
