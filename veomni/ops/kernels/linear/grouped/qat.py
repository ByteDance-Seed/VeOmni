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

"""Grouped block-diagonal linear blockwise-FP8 QAT implementation."""

from __future__ import annotations

from torch import Tensor, nn

from ....qat import DEFAULT_SCALE_FMT, fp8_fake_quant_act, fp8_fake_quant_weight
from .._module import resolve_projection
from . import eager as grouped_eager


def wrapper(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    *,
    n_groups: int,
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
) -> Tensor:
    """Run block-diagonal grouped linear with blockwise FP8 fake-quantized operands.

    ``x`` has shape ``[..., n_groups, in_per_group]`` and ``weight`` has shape
    ``[n_groups * out_per_group, in_per_group]``. An empty ``bias`` tensor
    denotes an unused bias. ``block_size`` sets the activation blocks and the
    weight tiles together, as :mod:`linear.standard.qat` documents.
    """
    if x.numel() == 0:
        from .....distributed.fsdp2.low_precision_weight import unwrap_gathered_weight

        return grouped_eager.wrapper(
            x, unwrap_gathered_weight(weight).to(x.dtype), bias, n_groups=n_groups, block_size=block_size
        )
    x_q = fp8_fake_quant_act(x, block_size=block_size, scale_fmt=scale_fmt)
    w_q = fp8_fake_quant_weight(weight, block_size=block_size, scale_fmt=scale_fmt)
    return grouped_eager.wrapper(x_q, w_q, bias, n_groups=n_groups, block_size=block_size)


def module_wrapper(
    linear: nn.Module,
    x: Tensor,
    *,
    dtype: str = "fp8",
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
) -> Tensor:
    """Row entry point: take the projection module and dispatch to :func:`wrapper`."""
    if dtype != "fp8":
        raise ValueError(f"linear/grouped/qat only supports dtype='fp8', got {dtype!r}.")
    # A quantizing row always gets a weight: ``resolve_projection`` raises for a
    # wrapped projection instead of handing back a shortcut. Grouped projections
    # use ``DeepseekV4GroupedLinear`` (an ``nn.Linear`` subclass holding the flat weight).
    weight, shortcut = resolve_projection("qat", linear, x, allow_linear_subclass=True)
    assert shortcut is None
    bias = getattr(linear, "bias", None)
    return wrapper(
        x,
        weight,
        bias if bias is not None else weight.new_empty(0, dtype=x.dtype),
        n_groups=linear.n_groups,
        block_size=block_size,
        scale_fmt=scale_fmt,
    )
