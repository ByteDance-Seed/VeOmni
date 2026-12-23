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

"""Native Ascend 950 training projections shared by Linear and Gated MLP."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.tensor import DTensor


# The first recipe for each format is the default when the field is omitted.
SUPPORTED_RECIPES = {
    "mxfp8": ("default", "hybrid"),
    "hifp8": ("default",),
    "fp8": ("tensorwise", "rowwise", "rowwise_with_gw_hp", "blockwise"),
}
_MX_BLOCK = 32
_FP8_BLOCK = 128
_RCEIL = 1  # Round MX scales up to the next power of two.


def _get_torch_npu():
    import torch_npu

    return torch_npu


def _mx_cast(x: Tensor, axis: int = -1, *, dst_type: torch.dtype = torch.float8_e4m3fn):
    torch_npu = _get_torch_npu()

    return torch_npu.npu_dynamic_mx_quant(
        x.contiguous(), axis=axis, dst_type=dst_type, block_size=_MX_BLOCK, scale_alg=_RCEIL
    )


def _tensor_cast(x: Tensor, hifp8: bool, *, gradient: bool = False):
    torch_npu = _get_torch_npu()

    if hifp8:
        return torch_npu.npu_dynamic_quant(
            x.contiguous(),
            dst_type=torch_npu.hifloat8,
            quant_mode="pertensor",
            dst_type_max=224.0 if gradient else 15.0,
        )
    return torch_npu.npu_dynamic_quant(
        x.contiguous(), dst_type=torch.float8_e5m2 if gradient else torch.float8_e4m3fn, quant_mode="pertensor"
    )


def _row_cast(x: Tensor, dim: int | None):
    """Match TorchAO rowwise scaling, including the scalar weight scale used for high-precision dW."""
    torch_npu = _get_torch_npu()

    # Floor the quantization multiplier. The GEMM takes its reciprocal as the dequantization scale.
    amax = x.abs().amax(dim=dim, keepdim=True).float()
    scale = (torch.finfo(torch.float8_e4m3fn).max / amax.clamp_min(1e-12)).log2().floor().exp2()
    if dim is None:
        scale = scale.reshape(1)
    axis = -2 if dim == -1 else -1
    q = torch_npu.npu_quantize(x.contiguous().float(), scale, None, torch.float8_e4m3fn, axis, False)
    return q, scale.flatten().reciprocal()


def _block_cast(x: Tensor, rows: int):
    torch_npu = _get_torch_npu()

    return torch_npu.npu_dynamic_block_quant(
        x.contiguous(), dst_type=torch.float8_e4m3fn, row_block_size=rows, col_block_size=_FP8_BLOCK
    )


def _forward_cast(ctx, t, *, weight=False):
    """Quantize a BF16 input or weight for the forward GEMM."""
    if ctx.dtype == "mxfp8":
        return _mx_cast(t)
    if ctx.tensorwise:
        return _tensor_cast(t, ctx.dtype == "hifp8")
    if ctx.recipe == "blockwise":
        return _block_cast(t, _FP8_BLOCK if weight else 1)
    return _row_cast(t, dim=-1)


def _backward_rhs(ctx, t):
    """Quantize W for dX or the shared X for dW along the backward reduction axis."""
    t = t.bfloat16()
    if ctx.dtype == "mxfp8":
        return _mx_cast(t, axis=-2)
    if ctx.tensorwise:
        return _tensor_cast(t, ctx.dtype == "hifp8")
    if ctx.recipe == "blockwise":
        return _block_cast(t, _FP8_BLOCK)
    return _row_cast(t, dim=None if ctx.recipe == "rowwise_with_gw_hp" else 0)


def _mm(ctx, lhs, rhs, *, transpose_weight=False):
    torch_npu = _get_torch_npu()

    a, sa = lhs
    b, sb = rhs
    kwargs = {}
    if ctx.dtype == "mxfp8":
        kwargs = dict(
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, _MX_BLOCK],
        )
    elif ctx.dtype == "hifp8":
        kwargs = dict(x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    elif ctx.recipe == "blockwise":
        kwargs = dict(group_sizes=[1, _FP8_BLOCK, _FP8_BLOCK])
    if transpose_weight:
        b = b.t()
        if ctx.dtype == "mxfp8" or ctx.recipe == "blockwise":
            # Packed E8M0 scales keep their trailing pair dimension.
            sb = sb.transpose(0, 1)
    return torch_npu.npu_quant_matmul(a, b, sb, pertoken_scale=sa, output_dtype=torch.bfloat16, **kwargs)


def _projection_grads(ctx, grad, x, w, need_dw):
    """Compute the two gradients of one projection without retaining its temporary layouts."""
    need_dx = w is not None
    if not need_dx and not need_dw:
        return None, None
    dx = dw = None
    if ctx.dtype == "mxfp8":
        grad = grad.contiguous()
        if need_dx:
            dx = _mm(ctx, _mx_cast(grad, dst_type=ctx.dy_dtype), _backward_rhs(ctx, w))
        if need_dw:
            dy, sy = _mx_cast(grad, axis=-2, dst_type=ctx.dy_dtype)
            dw = _mm(ctx, (dy.t(), sy.transpose(0, 1)), x)
    elif ctx.tensorwise:
        dy, sy = _tensor_cast(grad, ctx.dtype == "hifp8", gradient=True)
        if need_dx:
            dx = _mm(ctx, (dy, sy), _backward_rhs(ctx, w))
        if need_dw:
            dw = _mm(ctx, (dy.t(), sy), x)
    else:

        def left(t):
            return _block_cast(t, 1) if ctx.recipe == "blockwise" else _row_cast(t, dim=-1)

        if need_dx:
            dx = _mm(ctx, left(grad), _backward_rhs(ctx, w))
        if need_dw:
            dw = grad.t() @ x if ctx.recipe == "rowwise_with_gw_hp" else _mm(ctx, left(grad.t()), x)
    return dx, dw


class _QuantLinear(torch.autograd.Function):
    """One Linear or two Gated MLP projections sharing X and its backward layout."""

    @staticmethod
    def forward(ctx, x, dtype, recipe, *weights):
        """Quantize X once. Keep each weight and each GEMM independent."""
        ctx.dtype, ctx.recipe = dtype, recipe
        ctx.tensorwise = dtype == "hifp8" or recipe == "tensorwise"
        ctx.dy_dtype = torch.float8_e5m2 if recipe == "hybrid" else torch.float8_e4m3fn
        ctx.input_dtype = x.dtype
        need_dx = ctx.needs_input_grad[0]
        ctx.weight_grads = ctx.needs_input_grad[-len(weights) :]
        x = x.bfloat16()
        qx, sx = _forward_cast(ctx, x)
        saved = [None, None]
        if any(ctx.weight_grads):
            saved = [qx, sx] if ctx.tensorwise else [x, None]
        outputs = []
        for weight in weights:
            # Save only the original parameter so FSDP2 can release and restore its storage.
            saved.append(weight if need_dx else None)
            rhs = _forward_cast(ctx, weight.bfloat16(), weight=True)
            outputs.append(_mm(ctx, (qx, sx), rhs, transpose_weight=True))
            del rhs
        ctx.save_for_backward(*saved)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Reuse X for all requested weight gradients and sum dX in the original input dtype."""
        x, sx, *weights = ctx.saved_tensors
        if x is not None:
            if ctx.tensorwise:
                x = (x, sx)
            elif ctx.recipe != "rowwise_with_gw_hp":
                x = _backward_rhs(ctx, x)
        dx = None
        grads = []
        for grad, weight, need_dw in zip(grad_outputs, weights, ctx.weight_grads, strict=True):
            part, dw = _projection_grads(ctx, grad, x, weight, need_dw)
            if part is not None:
                part = part.to(ctx.input_dtype)
                dx = part if dx is None else dx + part
            grads.append(dw)
        return dx, None, None, *grads


def _check_device(device: torch.device) -> None:
    if device.type != "npu":
        raise ValueError(f"torch_npu projections require an Ascend 950 NPU, got {device}.")


def resolve_recipe(dtype: str, recipe: str | None, block_size: int | None) -> str:
    """Validate native Ascend projection options and return the selected recipe."""
    if not isinstance(dtype, str) or dtype not in SUPPORTED_RECIPES:
        raise ValueError(f"torch_npu projections support dtype in {tuple(SUPPORTED_RECIPES)}, got {dtype!r}.")
    choices = SUPPORTED_RECIPES[dtype]
    if recipe is None:
        recipe = choices[0]
    elif not isinstance(recipe, str) or recipe not in choices:
        raise ValueError(f"torch_npu dtype={dtype!r} supports recipe in {choices}, got {recipe!r}.")
    if block_size is not None:
        if dtype == "mxfp8":
            expected = _MX_BLOCK
        elif recipe == "blockwise":
            expected = _FP8_BLOCK
        else:
            raise ValueError(f"torch_npu dtype={dtype!r}, recipe={recipe!r} does not accept block_size.")
        if type(block_size) is not int or block_size != expected:
            raise ValueError(f"torch_npu dtype={dtype!r}, recipe={recipe!r} requires block_size={expected}.")
    return recipe


def linear_projection(
    *,
    dtype: str = "mxfp8",
    recipe: str | None = None,
    block_size: int | None = None,
) -> Callable[..., Tensor | tuple[Tensor, Tensor]]:
    """Resolve one native recipe for a Linear or all three projections of a gated MLP."""
    recipe = resolve_recipe(dtype, recipe, block_size)
    return partial(_project, dtype=dtype, recipe=recipe)


def quant_linear(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    dtype: str = "mxfp8",
    recipe: str | None = None,
    block_size: int | None = None,
) -> Tensor:
    """Project local BF16 tensors or FP32 tensors under BF16 autocast on Ascend 950."""
    project = linear_projection(dtype=dtype, recipe=recipe, block_size=block_size)
    return project(x, weight, bias)


def _project(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    *,
    up: tuple[Tensor, Tensor | None] | None = None,
    dtype: str,
    recipe: str,
) -> Tensor | tuple[Tensor, Tensor]:
    projections = ((weight, bias),) if up is None else ((weight, bias), up)
    for weight, bias in projections:
        if any(isinstance(t, DTensor) for t in (x, weight, bias)):
            raise ValueError("torch_npu projections require local tensors after FSDP unsharding.")
        if weight.ndim != 2 or min(weight.shape) <= 0 or x.ndim == 0 or x.shape[-1] != weight.shape[1]:
            raise ValueError(f"Expected [..., K] input and [N, K] weight, got {x.shape} and {weight.shape}.")
        if dtype == "mxfp8" and any(d % _MX_BLOCK for d in weight.shape):
            raise ValueError("MXFP8 input and output widths must be multiples of 32.")
        if bias is not None and bias.shape != (weight.shape[0],):
            raise ValueError("Bias must match the output width.")
    _check_device(x.device)
    autocast = torch.is_autocast_enabled(x.device.type)
    if autocast and torch.get_autocast_dtype(x.device.type) != torch.bfloat16:
        raise ValueError("torch_npu projections require BF16 autocast.")
    weights, biases = zip(*projections, strict=True)
    for t in (x, *weights, *biases):
        if t is not None and (
            t.device != x.device or (t.dtype != torch.bfloat16 and not (autocast and t.dtype == torch.float32))
        ):
            raise ValueError("Expected BF16 tensors on one NPU or FP32 under BF16 autocast.")
    rows = x.reshape(-1, x.shape[-1])
    tokens = rows.shape[0]
    pad = (-tokens) % _MX_BLOCK if dtype == "mxfp8" else 0
    if tokens == 0:
        # Preserve zero gradients for all operands without launching a quantizer.
        outputs = tuple(F.linear(rows.bfloat16(), w.bfloat16()) for w in weights)
    else:
        # Slicing the output also pads dY for the dW reduction in backward.
        if pad:
            rows = F.pad(rows, (0, 0, 0, pad))
        outputs = _QuantLinear.apply(rows, dtype, recipe, *weights)
    results = []
    for output, bias in zip(outputs, biases, strict=True):
        if pad:
            output = output[:tokens]
        if bias is not None:
            output = output + bias.bfloat16()
        results.append(output.reshape(*x.shape[:-1], output.shape[-1]))
    return results[0] if up is None else (results[0], results[1])
