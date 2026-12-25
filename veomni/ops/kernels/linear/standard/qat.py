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

"""Standard dense linear blockwise QAT implementation.

Both GEMM operands are fake-quantized with the DeepSeek-V4 quantizers and the
multiply itself runs in the model dtype, which is what an emulated low-precision
deployment GEMM computes: the rounded values are read back and accumulated in
high precision.

``dtype`` is FP8-only (``"fp8"``), using ``1 x block_size`` activation blocks
and square ``block_size x block_size`` weight tiles with optional power-of-two
scales.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ....qat import fp8_fake_quant_act, fp8_fake_quant_weight
from .._module import resolve_projection


#: Formats this row can round to, as its ``dtype`` argument.
SUPPORTED_DTYPES = ("fp8",)


def wrapper(linear: nn.Module, x: Tensor, *, dtype: str = "fp8", block_size: int | None = None) -> Tensor:
    """Run ``linear`` with blockwise fake-quantized activation and weight.

    ``dtype`` must be ``"fp8"``. ``block_size`` (default 128) sets both operands'
    granularity: ``1 x block_size`` activation blocks and square
    ``block_size x block_size`` weight tiles. The deployment GEMM ties them together
    -- it indexes a weight's scale by the same block counter as the activation's --
    so one number describes its recipe, not two.
    """
    # A quantizing row always gets a weight: ``resolve_projection`` raises for a
    # wrapped projection instead of handing back a shortcut.
    weight, shortcut = resolve_projection("qat", linear, x)
    assert shortcut is None
    bias = getattr(linear, "bias", None)
    if x.numel() == 0:
        from .....distributed.fsdp2.low_precision_weight import unwrap_fp32_qat_weight_to_dtype

        return F.linear(x, unwrap_fp32_qat_weight_to_dtype(weight, x.dtype), bias)
    if dtype == "fp4":
        # FP4 rounds the weight only: the checkpoint's scales are per weight group,
        # and the activation layout of the FP4 expert kernels is not one a dense
        # projection consumes. A dense FP4 GEMM is not what this row is for.
        raise ValueError(
            "linear qat with dtype='fp4' is not implemented: the FP4 recipe in this tree is the routed-expert"
            " one (32-wide input groups, weight-only scales). Use dtype='fp8' for dense projections."
        )
    if dtype != "fp8":
        raise ValueError(f"linear qat does not support dtype={dtype!r}; it supports {SUPPORTED_DTYPES}")
    width = 128 if block_size is None else block_size
    x_q = fp8_fake_quant_act(x, block_size=width)
    w_q = fp8_fake_quant_weight(weight, block_size=width)
    return F.linear(x_q, w_q, bias)


def all_gather_spec(owner: nn.Module, path: str, attr: str, op, *, allow_linear_subclass: bool = False):
    """Declare FSDP2 FP32 pass-through all-gather for ``linear/standard/qat``."""
    dtype = op.kwargs.get("dtype", "fp8")
    if dtype != "fp8":
        return None
    if not attr.startswith("veomni_"):
        owner_attr = f"{path}.{attr}" if path else attr
        raise ValueError(
            f"QAT all-gather expects linear VeomniOp attribute '{owner_attr}' to be named 'veomni_<child_attr>'."
        )
    child_name = attr.removeprefix("veomni_")

    from torch.distributed.fsdp import FSDPModule

    from .....distributed.fsdp2.low_precision_all_gather import build_qat_fp32_hook
    from ....registry import AllGatherSpec

    def collect_targets():
        child_path = f"{path}.{child_name}" if path else child_name
        layer = getattr(owner, child_name, None)
        if layer is None:
            raise ValueError(f"QAT all-gather could not find child projection module at '{child_path}'.")
        valid = (
            isinstance(layer, nn.Linear) and not isinstance(layer, FSDPModule)
            if allow_linear_subclass
            else type(layer) is nn.Linear
        )
        if not valid:
            expected = "a non-FSDP nn.Linear subclass" if allow_linear_subclass else "a plain nn.Linear"
            raise ValueError(
                f"QAT all-gather requires {expected} at '{child_path}.weight', got {type(layer).__name__}."
            )
        return ((f"{child_path}.weight", layer.weight),)

    return AllGatherSpec(
        dtype="qat_fp32",
        collect_targets=collect_targets,
        build_hook=build_qat_fp32_hook,
        key=("qat_linear", "qat_fp32"),
        reject_unselected_aliases=True,
    )
