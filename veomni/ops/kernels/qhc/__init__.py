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


def eager(module: torch.nn.Module, x: torch.Tensor):
    """Run the configured grouped RMSNorm and projections, including adapters."""
    groups = module.hc_count
    normed = module.hc_norm(x)
    activated = F.silu(module.input_mix_weight_down(normed) / groups)
    gates = torch.sigmoid(module.input_mix_weight_up(activated))
    shape = (groups, module.hidden_size)
    mixed = (gates.unflatten(-1, shape) * normed.unflatten(-1, shape)).mean(dim=-2)
    if module.block_inject_weight is None:
        return mixed
    return mixed, 2 * torch.sigmoid(module.block_inject_weight(normed) / groups)


def _ascendc_from_module(module: torch.nn.Module, x: torch.Tensor):
    """Extract plain projection weights for the fused CANN operator."""
    down, up, inject = module.input_mix_weight_down, module.input_mix_weight_up, module.block_inject_weight
    projections = (down, up) if inject is None else (down, up, inject)
    if any(type(layer) is not torch.nn.Linear or layer.bias is not None for layer in projections):
        raise ValueError("Fused QHC requires plain bias-free nn.Linear projections; use eager for adapters")
    return ascendc_wrapper(
        x,
        module.hc_norm.weight,
        down.weight,
        up.weight,
        None if inject is None else inject.weight,
        groups=module.hc_count,
        hidden_size=module.hidden_size,
        eps=module.hc_norm.eps,
    )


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
    wrapper=_ascendc_from_module,
    requirement=NpuKernelRequirement(),
    requires=(ASCENDC_MODULE,),
    description="CANN fused QHC forward and backward",
)
