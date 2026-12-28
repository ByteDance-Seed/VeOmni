# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compute views of low-precision weights gathered by native FSDP2."""

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing


def is_tensorwise_fp8_weight(tensor: torch.Tensor) -> bool:
    """Recognize torchao weight views without loading torchao for ordinary tensors."""
    role = getattr(tensor, "_gemm_input_role", None)
    if role is None:
        return False

    from torchao.float8.float8_training_tensor import Float8TrainingTensor, GemmInputRole

    return isinstance(tensor, Float8TrainingTensor) and role is GemmInputRole.WEIGHT


_LOW_PRECISION_UNWRAP_BACKWARDS = frozenset(
    {
        "_UnwrapPreQuantizedQatWeightBackward",
        "_UnwrapFP32WeightBackward",
    }
)


def is_low_precision_gathered_weight(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` aliases an FSDP2-managed low-precision gathered weight.

    Covers wrapper subclasses as well as straight-through unwrapped weight views
    saved in ``ctx.save_for_backward`` (whose underlying storage is freed and
    reallocated by FSDP2 across reshard/unshard).
    """
    from ...ops.kernels.moe_experts.shared.fp8_weight import FP8ExpertWeight

    if isinstance(
        tensor,
        (FP8ExpertWeight, MXFP8GatheredWeight, PreQuantizedQatWeight, FP32QatWeight),
    ) or is_tensorwise_fp8_weight(tensor):
        return True
    grad_fn = getattr(tensor, "grad_fn", None)
    return grad_fn is not None and type(grad_fn).__name__ in _LOW_PRECISION_UNWRAP_BACKWARDS


class PreQuantizedQatWeight(torch.Tensor):
    """BF16 view of a QAT weight already quantized from FP32 prior to FSDP all-gather.

    ``data_tensor`` holds the lossless BF16 dequantization of the gathered
    MXFP4/MXFP8 payload. QAT op rows recognize this wrapper and skip a
    redundant second weight quantization while preserving exact STE gradients
    back to the FP32 FSDP2 master weight.
    """

    @staticmethod
    def __new__(cls, data_tensor: torch.Tensor, fmt: str = "mxfp4"):
        if data_tensor.dtype != torch.bfloat16:
            raise TypeError(f"PreQuantizedQatWeight expects bfloat16 data, got {data_tensor.dtype}")
        result = torch.Tensor._make_wrapper_subclass(
            cls,
            data_tensor.shape,
            strides=data_tensor.stride(),
            device=data_tensor.device,
            dtype=torch.bfloat16,
        )
        result.data_tensor = data_tensor
        result.fmt = fmt
        return result

    def __repr__(self) -> str:
        return f"PreQuantizedQatWeight(shape={tuple(self.shape)}, dtype=torch.bfloat16, fmt={self.fmt!r})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        weight = args[0]
        kwargs = kwargs or {}
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return return_and_correct_aliasing(func, args, kwargs, cls(weight.data_tensor, weight.fmt))
        if func == torch.ops.aten.as_strided.default:
            size, stride = args[1:3]
            offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
            if tuple(size) == tuple(weight.shape) and tuple(stride) == weight.stride() and offset == 0:
                return return_and_correct_aliasing(func, args, kwargs, cls(weight.data_tensor, weight.fmt))
        if func == torch.ops.aten.new_empty.default:
            return torch.empty(
                args[1], device=kwargs.get("device", weight.device), dtype=kwargs.get("dtype", weight.dtype)
            )
        raise NotImplementedError(
            f"Unsupported operation {func} on PreQuantizedQatWeight ({weight.fmt}); "
            "consume through unwrap_prequantized_qat_weight inside the QAT op row."
        )

    __torch_function__ = torch._C._disabled_torch_function_impl


class _UnwrapPreQuantizedQatWeight(torch.autograd.Function):
    """Straight-through unwrap from ``PreQuantizedQatWeight`` to a plain BF16 tensor."""

    @staticmethod
    def forward(ctx, weight: PreQuantizedQatWeight) -> torch.Tensor:
        return weight.data_tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def is_prequantized_qat_weight(tensor: torch.Tensor, *, fmt: str | None = None) -> bool:
    """Return whether ``tensor`` is a :class:`PreQuantizedQatWeight` (optionally matching ``fmt``)."""
    if not isinstance(tensor, PreQuantizedQatWeight):
        return False
    return fmt is None or tensor.fmt == fmt


def unwrap_prequantized_qat_weight(weight: torch.Tensor) -> torch.Tensor:
    """Return a plain differentiable BF16 tensor for a :class:`PreQuantizedQatWeight`."""
    if not isinstance(weight, PreQuantizedQatWeight):
        return weight
    return _UnwrapPreQuantizedQatWeight.apply(weight)


class FP32QatWeight(torch.Tensor):
    """BF16-facing FSDP2 parameter wrapper carrying an untruncated FP32 master weight.

    PyTorch FSDP2 ``foreach_reduce`` requires every parameter inside a shared
    FSDP unit (such as a decoder block mixing QAT linears with BF16 norms and
    routers) to report uniform gradient dtype (``param_dtype == bfloat16``)
    before casting to ``reduce_dtype == float32``. Exposing ``dtype=bfloat16``
    while keeping the raw ``fp32_data`` tensor lets QAT quantizers read full
    FP32 weights with zero BF16 truncation and zero FSDP2 reduce conflicts.
    """

    @staticmethod
    def __new__(cls, fp32_data: torch.Tensor):
        if fp32_data.dtype != torch.float32:
            raise TypeError(f"FP32QatWeight expects float32 data, got {fp32_data.dtype}")
        result = torch.Tensor._make_wrapper_subclass(
            cls,
            fp32_data.shape,
            strides=fp32_data.stride(),
            device=fp32_data.device,
            dtype=torch.bfloat16,
        )
        result.fp32_data = fp32_data
        return result

    def __repr__(self) -> str:
        return f"FP32QatWeight(shape={tuple(self.shape)}, backing_dtype=torch.float32)"

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        weight = args[0]
        kwargs = kwargs or {}
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return return_and_correct_aliasing(func, args, kwargs, cls(weight.fp32_data))
        if func == torch.ops.aten.as_strided.default:
            size, stride = args[1:3]
            offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
            if tuple(size) == tuple(weight.shape) and tuple(stride) == weight.stride() and offset == 0:
                return return_and_correct_aliasing(func, args, kwargs, cls(weight.fp32_data))
        if func == torch.ops.aten.new_empty.default:
            return torch.empty(
                args[1], device=kwargs.get("device", weight.device), dtype=kwargs.get("dtype", weight.dtype)
            )
        raise NotImplementedError(
            f"Unsupported operation {func} on FP32QatWeight; consume through the QAT weight quantizer."
        )

    __torch_function__ = torch._C._disabled_torch_function_impl


class _UnwrapFP32Weight(torch.autograd.Function):
    """Straight-through unwrap from :class:`FP32QatWeight` to a differentiable FP32 tensor."""

    @staticmethod
    def forward(ctx, weight: FP32QatWeight) -> torch.Tensor:
        ctx.weight_dtype = weight.dtype
        return weight.fp32_data

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output if grad_output.dtype == ctx.weight_dtype else grad_output.to(ctx.weight_dtype)


def unwrap_fp32_qat_weight(weight: torch.Tensor) -> torch.Tensor:
    """Return a plain differentiable FP32 tensor for an :class:`FP32QatWeight`."""
    if isinstance(weight, FP32QatWeight):
        return _UnwrapFP32Weight.apply(weight)
    return weight


class _UnwrapFP32QatWeightToDtype(torch.autograd.Function):
    """Straight-through cast of :class:`FP32QatWeight` for empty-token forward branches."""

    @staticmethod
    def forward(ctx, weight: FP32QatWeight, target_dtype: torch.dtype) -> torch.Tensor:
        ctx.weight_dtype = weight.dtype
        return weight.fp32_data.to(target_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad_output if grad_output.dtype == ctx.weight_dtype else grad_output.to(ctx.weight_dtype)
        return grad, None


def unwrap_fp32_qat_weight_to_dtype(weight: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Convert ``weight`` (including :class:`FP32QatWeight`) to ``target_dtype`` preserving autograd."""
    if isinstance(weight, FP32QatWeight):
        return _UnwrapFP32QatWeightToDtype.apply(weight, target_dtype)
    return weight if weight.dtype == target_dtype else weight.to(target_dtype)


class MXFP8GatheredWeight(torch.Tensor):
    """BF16-facing weight backed by rowwise and independently columnwise MXFP8 blocks.

    This is a **compute-only view** owned by FSDP's ``_unsharded_param``. Only the
    ops FSDP and the MXFP8 GEMMs need are dispatched: ``detach``, ``alias``,
    ``as_strided`` and the empty-bias ``new_empty`` sentinel. Everything else
    raises rather than silently handing back dequantized values that would differ
    from the FP32 master shard the optimizer, DCP and HF export work on -- a
    lossy ``clone()`` or ``float()`` reaching a checkpoint would be worse than an
    error. Inspect the master parameter (``model.get_parameter(fqn)`` on the
    unwrapped module, or the sharded DTensor) for anything but debugging.
    """

    @staticmethod
    def __new__(cls, row_data, row_scale, col_data, col_scale):
        result = torch.Tensor._make_wrapper_subclass(cls, row_data.shape, device=row_data.device, dtype=torch.bfloat16)
        result.payload = (row_data, row_scale, col_data, col_scale)
        return result

    def __repr__(self) -> str:
        """Describe the payload without materializing it.

        A wrapper subclass would otherwise print through ``aten.view``, which is
        not dispatched here, so ``repr(param)`` and ``str(param)`` raised.
        """
        row_data, row_scale, col_data, col_scale = self.payload
        return (
            f"MXFP8GatheredWeight(shape={tuple(self.shape)}, dtype=torch.bfloat16, "
            f"row={tuple(row_data.shape)}/scale{tuple(row_scale.shape)}, "
            f"col={tuple(col_data.shape)}/scale{tuple(col_scale.shape)})"
        )

    def mx(self, *, transposed, emulated):
        from torchao.prototype.mx_formats.mx_tensor import MXTensor
        from torchao.quantization.quantize_.common import KernelPreference

        from ...ops.torchao import MXFP8_BLOCK_SIZE

        row_data, row_scale, col_data, col_scale = self.payload
        data, scale = (col_data.t().contiguous(), col_scale.t().contiguous()) if transposed else (row_data, row_scale)
        return MXTensor.from_qdata_and_scales(
            data.view(torch.float8_e4m3fn),
            scale.view(torch.float8_e8m0fnu),
            torch.bfloat16,
            block_size=MXFP8_BLOCK_SIZE,
            kernel_preference=KernelPreference.EMULATED if emulated else KernelPreference.AUTO,
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        weight = args[0]
        kwargs = kwargs or {}
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return return_and_correct_aliasing(func, args, kwargs, cls(*weight.payload))
        if func == torch.ops.aten.as_strided.default:
            size, stride = args[1:3]
            offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
            if tuple(size) == tuple(weight.shape) and tuple(stride) == weight.stride() and offset == 0:
                return return_and_correct_aliasing(func, args, kwargs, cls(*weight.payload))
        if func == torch.ops.aten.new_empty.default:
            # Empty bias sentinel used by gated MLP.
            return torch.empty(
                args[1], device=kwargs.get("device", weight.device), dtype=kwargs.get("dtype", weight.dtype)
            )
        raise NotImplementedError(
            f"Unsupported operation {func} on a gathered MXFP8 weight. This wrapper only serves "
            "FSDP's unshard plumbing and the MXFP8 GEMMs; read the FP32 master parameter instead "
            "(the sharded DTensor on the wrapped module, or `model.get_parameter(fqn)` before wrapping)."
        )

    __torch_function__ = torch._C._disabled_torch_function_impl


class MXFP8AllGather:
    def __init__(self, emulated):
        self.emulated = emulated

    def _payload(self, local):
        from ...ops.torchao import _quantize_mxfp8

        row = _quantize_mxfp8(local, self.emulated)
        col = _quantize_mxfp8(local.t(), self.emulated)
        return (
            row.qdata.view(torch.uint8),
            row.scale.view(torch.uint8),
            col.qdata.view(torch.uint8).t().contiguous(),
            col.scale.view(torch.uint8).t().contiguous(),
        )

    def pre(self, local, mesh, outer_size, outer_stride, module, mp_policy):
        # PyTorch 2.11's singleton shortcut only forwards the first input.
        if mesh.size() == 1:
            return (local,), True
        return self._payload(local), False

    def post(self, local, outputs, metadata, param_dtype, *, out=None):
        payload = self._payload(outputs[0]) if metadata else outputs
        if out is not None:
            for target, source in zip(out.payload, payload, strict=True):
                if target.data_ptr() != source.data_ptr():
                    target.copy_(source)
            return None
        # Multi-rank payloads alias FSDP's native all-gather buffers. Singleton
        # payloads are allocated here and must follow the same reshard lifecycle.
        return MXFP8GatheredWeight(*payload), tuple(payload) if metadata else ()
