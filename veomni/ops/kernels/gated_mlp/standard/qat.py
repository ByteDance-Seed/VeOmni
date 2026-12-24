# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""standard gated-MLP blockwise-FP8 QAT implementation.

Mirrors ``standard/eager.py`` except that every projection consumes fake-quantized
operands. By default (``clamp_dtype='input'``), the clamp and
``act_fn(gate) * up`` run in the model dtype on the dequantized projection
outputs, not in the FP32 space ``eager`` uses: a deployment fused kernel consumes
BF16 projection outputs and clamps them there, so widening to FP32 would train a
slightly different function than the one that will run. Pass
``clamp_dtype='fp32'`` explicitly to widen an active clamp to FP32.

The activation is a call argument, not part of the row. Quantization touches only
the GEMM operands -- ``act_fn`` is an elementwise step between them -- so
``down(act_fn(gate(x)) * up(x))`` fake-quantizes identically whatever the
activation is. Making it a call argument is what lets a model with ``gelu`` use
this row instead of falling back to its projection modules unquantized.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ....activation import apply_activation
from ....qat import fp8_fake_quant_act, fp8_fake_quant_weight
from . import eager as _eager


def wrapper(
    mlp: nn.Module,
    x: Tensor,
    *,
    swiglu_limit: float | None = None,
    dtype: str = "fp8",
    block_size: int = 128,
    activation: str = "silu",
    clamp_dtype: _eager.ClampDtype = "input",
) -> Tensor:
    """Run a gated MLP with blockwise FP8 fake-quantized projections.

    ``mlp`` is the model's MLP block. This row always reads its weights, so
    :func:`.._module.render` refuses a wrapped projection or an ``nn.Linear``
    subclass instead of quantizing something other than what the projection
    computes, and refuses an activation no quantizing row evaluates rather than
    falling back to full precision.

    An active clamp defaults to the model dtype (``clamp_dtype='input'``),
    matching deployment fused kernels; pass ``clamp_dtype='fp32'`` to widen
    the clamp to FP32 before casting back to ``x.dtype``.
    """
    from .._module import render

    if dtype != "fp8":
        raise ValueError(f"gated_mlp/standard/qat only supports dtype='fp8', got {dtype!r}.")
    if clamp_dtype not in _eager.CLAMP_DTYPES:
        raise ValueError(f"clamp_dtype must be one of {_eager.CLAMP_DTYPES}, got {clamp_dtype!r}.")
    gate_w, gate_b, up_w, up_b, down_w, down_b = render(mlp, impl="qat", activation=activation).weights
    x_gate_q = fp8_fake_quant_act(x, block_size=block_size) if x.numel() > 0 else x
    gate = F.linear(x_gate_q, fp8_fake_quant_weight(gate_w, block_size=block_size), _eager.optional_bias(gate_b))
    up = F.linear(x_gate_q, fp8_fake_quant_weight(up_w, block_size=block_size), _eager.optional_bias(up_b))

    gate_c, up_c = _eager.apply_gate_up_clamp(gate, up, swiglu_limit, clamp_dtype)
    hidden = apply_activation(gate_c, activation) * up_c
    if hidden.dtype != x.dtype:
        hidden = hidden.to(dtype=x.dtype)

    hidden_q = fp8_fake_quant_act(hidden, block_size=block_size) if hidden.numel() > 0 else hidden
    return F.linear(hidden_q, fp8_fake_quant_weight(down_w, block_size=block_size), _eager.optional_bias(down_b))


def all_gather_spec(owner: nn.Module, path: str, attr: str, op):
    """Declare FSDP2 FP32 pass-through all-gather for ``gated_mlp/standard/qat``."""
    dtype = op.kwargs.get("dtype", "fp8")
    if dtype != "fp8":
        return None

    from .....distributed.fsdp2.low_precision_all_gather import build_qat_fp32_hook
    from ....registry import AllGatherSpec

    def collect_targets():
        targets = []
        for name in ("gate_proj", "up_proj", "down_proj"):
            child_path = f"{path}.{name}" if path else name
            layer = getattr(owner, name, None)
            if layer is None:
                raise ValueError(f"QAT all-gather could not find child projection module at '{child_path}'.")
            if not isinstance(layer, nn.Linear):
                raise ValueError(
                    f"QAT all-gather requires an nn.Linear projection at '{child_path}.weight', "
                    f"got {type(layer).__name__}."
                )
            targets.append((f"{child_path}.weight", layer.weight))
        return tuple(targets)

    return AllGatherSpec(
        dtype="qat_fp32",
        collect_targets=collect_targets,
        build_hook=build_qat_fp32_hook,
        key=("qat_linear", "qat_fp32"),
        reject_unselected_aliases=False,
    )
