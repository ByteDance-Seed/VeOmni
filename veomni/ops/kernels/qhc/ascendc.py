# Adapted from Ascend/MindSpeed-MM !3488 (Apache-2.0), commit 6edd472e5d35b4d196f3ff8f44a731e26f03a462.
"""AscendC QHC using the CANN TextGatedResidual and TextGatedResidualGrad operators."""

from functools import cache
from importlib import import_module

import torch

from veomni.utils.import_utils import is_package_available


_BUILTIN = "cann_ops_transformer.ops.mhc.text_gated_residual"
_CUSTOM = "cann_ops_transformer_custom.ops.mhc.text_gated_residual"


def _select_module():
    # The registry checks the selected leaf without importing CANN. Older
    # toolkits can ship the top-level package without either QHC operator.
    if not is_package_available(_BUILTIN) and is_package_available(_CUSTOM):
        return _CUSTOM
    return _BUILTIN


ASCENDC_MODULE = _select_module()


@cache
def _load_operator():
    if ASCENDC_MODULE == _CUSTOM and is_package_available("cann_ops_transformer.op_builder.builder"):
        # Let built-in ops (e.g. QSA) own the torch.library namespace first.
        # The standalone CANN package can then register its fragment.
        import_module("cann_ops_transformer.op_builder.builder")
    return import_module(ASCENDC_MODULE).text_gated_residual


def qhc_ascendc(x, w_down, w_up, w_gate=None, gamma=None, channels=4, eps=1e-6):
    """Delegate first-order autograd and private training caches to the CANN extension."""
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("AscendC QHC requires float16 or bfloat16 inputs")
    # CANN expects [B, S, C*H]. Preserve arbitrary leading dimensions for
    # packed tokens while leaving the model's usual three-dimensional input intact.
    lead = x.shape[:-1]
    x_3d = x if x.ndim == 3 else x.reshape(1, -1, x.shape[-1])
    result = _load_operator()(
        x_3d.contiguous(),
        w_down.contiguous(),
        w_up.contiguous(),
        w_gate=None if w_gate is None else w_gate.contiguous(),
        # CANN applies 1 + gamma internally. The cast stays in the autograd graph.
        gamma=None if gamma is None else gamma.float().contiguous(),
        channels=channels,
        eps=eps,
    )
    if x.ndim == 3:
        return result
    hidden = x.shape[-1] // channels
    if w_gate is None:
        return result.reshape(*lead, hidden)
    mixed, inject = result
    return mixed.reshape(*lead, hidden), inject.reshape(*lead, channels)
