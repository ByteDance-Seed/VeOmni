"""Grouped offset-RMSNorm, low-rank mixing and optional injection gates.

Ported from MindSpeed-MM PR 3372, head ae0baa568494c24281ae3204efe06c54d4f079ed.
The eager implementation is portable. The fused implementation requires AscendC.
"""

import torch
import torch.nn.functional as F

from ...platform import NpuKernelRequirement
from ...registry import register_op
from .ascendc import ASCENDC_MODULE, qhc_ascendc


def _validate(x, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, *, allow_fp32_norm=False):
    if groups <= 0 or hidden_size <= 0 or x.ndim < 2 or x.shape[-1] != groups * hidden_size:
        raise ValueError("QHC requires rank >= 2 and last dimension groups * hidden_size")
    width = groups * hidden_size
    if norm_weight.shape != (width,) or down_weight.ndim != 2 or down_weight.shape[1] != width:
        raise ValueError("Invalid QHC normalization/down-projection shape")
    if up_weight.shape != (width, down_weight.shape[0]):
        raise ValueError("Invalid QHC up-projection shape")
    if injection_weight is not None and injection_weight.shape != (groups, width):
        raise ValueError("Invalid QHC injection-projection shape")
    if norm_weight.device != x.device or (
        norm_weight.dtype != x.dtype and not (allow_fp32_norm and norm_weight.dtype == torch.float32)
    ):
        raise ValueError("QHC norm weight must match the input device and dtype, except for FP32 gamma on AscendC")
    for weight in (down_weight, up_weight, injection_weight):
        if weight is not None and (weight.device != x.device or weight.dtype != x.dtype):
            raise ValueError("QHC inputs and weights must have the same device and dtype")


def eager(x, norm_weight, down_weight, up_weight, injection_weight=None, *, groups, hidden_size, eps):
    """Evaluate QHC using PyTorch, with offset-1 grouped normalization."""
    _validate(x, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size)
    grouped = x.unflatten(-1, (groups, hidden_size)).float()
    normed = (grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)).flatten(-2)
    normed = (normed * (1 + norm_weight.float())).to(x.dtype)
    activated = F.silu(F.linear(normed, down_weight) / groups)
    gates = torch.sigmoid(F.linear(activated, up_weight))
    mixed = (gates * normed).unflatten(-1, (groups, hidden_size)).mean(-2)
    if injection_weight is None:
        return mixed
    return mixed, 2 * torch.sigmoid(F.linear(normed, injection_weight) / groups)


def ascendc_wrapper(x, norm_weight, down_weight, up_weight, injection_weight=None, *, groups, hidden_size, eps):
    """Use the CANN fused QHC forward and first-order backward kernels."""
    _validate(x, norm_weight, down_weight, up_weight, injection_weight, groups, hidden_size, allow_fp32_norm=True)
    if torch.is_autocast_enabled(x.device.type) and x.dtype != torch.get_autocast_dtype(x.device.type):
        raise ValueError("Fused QHC requires inputs/weights already in the autocast target dtype; use eager otherwise")

    return qhc_ascendc(x, down_weight, up_weight, w_gate=injection_weight, gamma=norm_weight, channels=groups, eps=eps)


register_op("qhc", "standard", "eager", wrapper=eager, description="PyTorch grouped gated residual")
register_op(
    "qhc",
    "standard",
    "ascendc",
    wrapper=ascendc_wrapper,
    requirement=NpuKernelRequirement(),
    requires=(ASCENDC_MODULE,),
    description="CANN fused QHC forward and backward",
)
