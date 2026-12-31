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

"""Standard MoE experts blockwise-FP8/FP4 QAT implementation.

Fake-quantizes the expert weights and the token activation, then runs the same
fused grouped GEMM as ``fused_triton`` on GPU or ``fused_npu`` on Ascend NPU.
``expert_dtype`` follows the checkpoint rather than a global default: a V4-Flash
checkpoint stores routed experts in FP4 and its dense projections in FP8, so one
recipe name cannot describe both.
"""

from __future__ import annotations

from torch import Tensor

from .....distributed.fsdp2.low_precision_weight import GatheredWeight, unwrap_gathered_weight
from ....activation import supported_activations, supports
from ....qat import (
    DEFAULT_SCALE_FMT,
    FP4_BLOCK_SIZE,
    fp4_fake_quant_weight,
    fp8_fake_quant_act,
    fp8_fake_quant_stacked_weight,
)
from . import npu as standard_npu
from . import triton as standard_triton


def quantize_expert_operands(
    hidden_states: Tensor,
    fc1_1_weight: Tensor,
    fc1_2_weight: Tensor,
    fc2_weight: Tensor,
    fc1_1_2_weight: Tensor,
    *,
    dtype: str = "fp8",
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
    act_dtype: str | None = "fp8",
    act_block_size: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Apply this row's rounding to the activations and expert weights.

    Kept as a named function rather than inlined so the rounding is readable on its
    own and can be exercised without a fused GEMM. Only this row calls it.

    Empty weight tensors denote unused layouts and are returned unchanged.
    Routing weights are not an input: they decide which experts run, so rounding
    them would change the selection rather than the arithmetic.

    Args:
        hidden_states: Token activations entering the experts.
        fc1_1_weight: First gate/up slab, or an empty tensor when unused.
        fc1_2_weight: Second gate/up slab, or an empty tensor when unused.
        fc2_weight: Down-projection weights.
        fc1_1_2_weight: Fused gate/up slab, or an empty tensor when unused.
        dtype: ``"fp8"`` for stacked FP8 tiles, ``"fp4"`` for 32-wide groups.
        block_size: Side length of the FP8 weight tile; ignored for FP4, whose
            group width is fixed by the checkpoint's scale layout.

    Returns:
        The rounded activation followed by the four rounded weights.

    Raises:
        ValueError: if ``dtype`` is neither ``"fp8"`` nor ``"fp4"``. The
            value comes from a free-form checkpoint key, so a typo would
            otherwise train FP8 while the config claims something else.
    """
    if dtype not in ("fp8", "fp4"):
        raise ValueError(f"dtype must be 'fp8' or 'fp4', got {dtype!r}")
    if act_dtype not in ("fp8", None):
        raise ValueError(f"act_dtype must be 'fp8' or None, got {act_dtype!r}")

    def _quant_weight(weight: Tensor) -> Tensor:
        if weight.numel() == 0:
            return weight
        if isinstance(weight, GatheredWeight) and weight.fmt != "fp32":
            return unwrap_gathered_weight(weight)
        if dtype == "fp4":
            # FP4 group width is fixed by the checkpoint's scale layout, which is
            # one scale per 32 input channels; ``block_size`` is the FP8 tile.
            return fp4_fake_quant_weight(weight, block_size=FP4_BLOCK_SIZE)
        return fp8_fake_quant_stacked_weight(weight, block_size=block_size, scale_fmt=scale_fmt)

    act_width = block_size if act_block_size is None else act_block_size
    hidden_q = (
        fp8_fake_quant_act(hidden_states, block_size=act_width, scale_fmt=scale_fmt)
        if act_dtype == "fp8" and hidden_states.numel() > 0
        else hidden_states
    )
    return (
        hidden_q,
        _quant_weight(fc1_1_weight),
        _quant_weight(fc1_2_weight),
        _quant_weight(fc2_weight),
        _quant_weight(fc1_1_2_weight),
    )


def wrapper(
    hidden_states: Tensor,
    routing_weights: Tensor,
    selected_experts: Tensor,
    fc1_1_weight: Tensor,
    fc1_2_weight: Tensor,
    fc2_weight: Tensor,
    fc1_1_2_weight: Tensor,
    *,
    num_experts: int,
    swiglu_limit: float | None = None,
    assume_distinct_experts: bool = False,
    block_size: int = 128,
    scale_fmt: str | None = DEFAULT_SCALE_FMT,
    dtype: str = "fp8",
    act_dtype: str | None = "fp8",
    act_block_size: int | None = None,
    activation: str = "silu",
) -> Tensor:
    """Run fused MoE experts with fake-quantized activations and expert weights.

    Empty weight tensors denote unused layouts and are passed through. Routing
    weights are not quantized: they decide which experts run, so rounding them
    would change the selection, not just the arithmetic.

    Refuses an activation this row cannot evaluate, before quantizing anything. The
    reference rows fall back to the model's own ``act_fn`` for a name outside
    ``veomni.ops.activation``, but a quantizing row cannot: it would round nothing
    while the config still claimed QAT. ``gated_mlp``'s quantizing rows refuse on the
    same grounds, so both families fail at the same place with the same advice.
    """
    if not supports(activation):
        raise ValueError(
            f"moe_implementation='qat' cannot run on hidden_act={activation!r}: it "
            f"fake-quantizes the expert GEMMs, and falling back to the model's own "
            f"``act_fn`` would train them at full precision. Use an activation "
            f"{sorted(supported_activations())}, or moe_implementation='eager' to keep "
            f"the reference path."
        )

    hidden_q, fc1_1_q, fc1_2_q, fc2_q, fc1_1_2_q = quantize_expert_operands(
        hidden_states,
        fc1_1_weight,
        fc1_2_weight,
        fc2_weight,
        fc1_1_2_weight,
        dtype=dtype,
        block_size=block_size,
        scale_fmt=scale_fmt,
        act_dtype=act_dtype,
        act_block_size=act_block_size,
    )
    backend = standard_npu if hidden_states.device.type == "npu" else standard_triton
    return backend.wrapper(
        hidden_q,
        routing_weights,
        selected_experts,
        fc1_1_q,
        fc1_2_q,
        fc2_q,
        fc1_1_2_q,
        num_experts=num_experts,
        swiglu_limit=swiglu_limit,
        assume_distinct_experts=assume_distinct_experts,
        activation=activation,
    )


def all_gather_spec(owner, path: str, attr: str, op):
    """Declare FSDP2 parameter all-gather for QAT routed experts.

    * ``dtype="fp4"`` (resolved from ``op.kwargs`` or ``owner.expert_dtype``):
      uses ``dtype="mxfp4"`` (Order A: local FP32 -> packed MXFP4 + UE8M0 scale
      -> FSDP2 all-gather -> lossless BF16 dequantization).
    * ``dtype="fp8"``: uses ``dtype="fp32"`` (Order B: FP32 pass-through
      all-gather -> direct FP32 fake-quantization in forward).
    """
    expert_dtype = op.kwargs.get("dtype") or getattr(owner, "expert_dtype", None) or "fp8"
    if expert_dtype not in ("fp4", "fp8"):
        return None

    from .....distributed.fsdp2.low_precision_all_gather import (
        build_fp32_all_gather_hook,
        build_mxfp4_qat_expert_hook,
    )
    from ....registry import AllGatherSpec

    def collect_targets():
        prefix = f"{path}." if path else ""
        params = [
            (f"{prefix}{name}", param)
            for name, param in owner.named_parameters(recurse=False)
            if param.ndim == 3 and param.is_floating_point()
        ]
        if not params:
            raise ValueError(f"QAT expert all-gather found no 3D floating expert weights at {path}.")
        return tuple(params)

    from .....utils.device import IS_NPU_AVAILABLE

    if expert_dtype == "fp4" and not IS_NPU_AVAILABLE:
        return AllGatherSpec(
            dtype="mxfp4",
            collect_targets=collect_targets,
            build_hook=build_mxfp4_qat_expert_hook,
            key=("qat_moe", "mxfp4"),
        )
    return AllGatherSpec(
        dtype="fp32",
        collect_targets=collect_targets,
        build_hook=build_fp32_all_gather_hook,
        key=("qat_moe", "fp32"),
    )
