# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Unified compute view for low-precision / FP32 weights gathered by native FSDP2."""

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing


def is_tensorwise_fp8_weight(tensor: torch.Tensor) -> bool:
    """Recognize torchao weight views without loading torchao for ordinary tensors."""
    role = getattr(tensor, "_gemm_input_role", None)
    if role is None:
        return False

    from torchao.float8.float8_training_tensor import Float8TrainingTensor, GemmInputRole

    return isinstance(tensor, Float8TrainingTensor) and role is GemmInputRole.WEIGHT


_UNWRAP_VIEW_BACKWARDS = frozenset({"UnsqueezeBackward0", "ViewBackward0", "UnsafeViewBackward0", "AliasBackward0"})


def is_low_precision_gathered_weight(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` aliases an FSDP2-managed low-precision gathered weight."""
    if isinstance(tensor, GatheredWeight) or is_tensorwise_fp8_weight(tensor):
        return True
    grad_fn = getattr(tensor, "grad_fn", None)
    while grad_fn is not None:
        name = type(grad_fn).__name__
        if name == "_UnwrapGatheredWeightBackward":
            return True
        if name not in _UNWRAP_VIEW_BACKWARDS or not grad_fn.next_functions:
            return False
        grad_fn = grad_fn.next_functions[0][0]
    return False


class GatheredWeight(torch.Tensor):
    """Unified BF16-facing FSDP2 gathered weight container.

    Exposes ``dtype=bfloat16`` so FSDP2 ``foreach_reduce`` keeps uniform gradient
    dtypes across mixed blocks while carrying the transport-specific payload:

    * ``fmt="fp32"`` (``payload=None``): raw untruncated FP32 master weight in ``data_tensor``.
    * ``fmt="mxfp4"`` (``payload=None``): pre-quantized lossless BF16 weight in ``data_tensor``.
    * ``fmt="fp8"`` (``payload=(qdata, scale)``): DeepGEMM FP8 data + block scale.
    * ``fmt="mxfp8"`` (``payload=(row_d, row_s, col_d, col_s)``): TorchAO MXFP8 row/col blocks.
    """

    @staticmethod
    def __new__(
        cls,
        data_tensor: torch.Tensor,
        *,
        fmt: str,
        payload: tuple[torch.Tensor, ...] | None = None,
    ):
        result = torch.Tensor._make_wrapper_subclass(
            cls,
            data_tensor.shape,
            strides=data_tensor.stride(),
            device=data_tensor.device,
            dtype=torch.bfloat16,
        )
        result.data_tensor = data_tensor
        result.fmt = fmt
        result.payload = payload
        return result

    def __repr__(self) -> str:
        if self.payload is not None and len(self.payload) == 4:
            row_data, row_scale, col_data, col_scale = self.payload
            return (
                f"GatheredWeight(shape={tuple(self.shape)}, fmt={self.fmt!r}, "
                f"row={tuple(row_data.shape)}/scale{tuple(row_scale.shape)}, "
                f"col={tuple(col_data.shape)}/scale{tuple(col_scale.shape)})"
            )
        return f"GatheredWeight(shape={tuple(self.shape)}, fmt={self.fmt!r})"

    def mx(self, *, transposed: bool, emulated: bool):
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
    def _wrap_clone(cls, weight: "GatheredWeight") -> "GatheredWeight":
        return cls(weight.data_tensor, fmt=weight.fmt, payload=weight.payload)

    def __tensor_flatten__(self):
        if self.payload is None:
            return ["data_tensor"], (self.fmt, False)
        names = [f"_p{i}" for i in range(len(self.payload))]
        for name, tensor in zip(names, self.payload, strict=True):
            setattr(self, name, tensor)
        return names, (self.fmt, True)

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, meta, outer_size, outer_stride):
        fmt, has_payload = meta
        if not has_payload:
            return cls(inner_tensors["data_tensor"], fmt=fmt)
        tensors = tuple(inner_tensors[f"_p{i}"] for i in range(len(inner_tensors)))
        return cls(tensors[0], fmt=fmt, payload=tensors)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        weight = args[0]
        kwargs = kwargs or {}
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return return_and_correct_aliasing(func, args, kwargs, cls._wrap_clone(weight))
        if func == torch.ops.aten.as_strided.default:
            size, stride = args[1:3]
            offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
            if tuple(size) == tuple(weight.shape) and tuple(stride) == weight.stride() and offset == 0:
                return return_and_correct_aliasing(func, args, kwargs, cls._wrap_clone(weight))
        if func == torch.ops.aten.new_empty.default:
            return torch.empty(
                args[1], device=kwargs.get("device", weight.device), dtype=kwargs.get("dtype", weight.dtype)
            )
        if func == torch.ops.aten.is_same_size.default:
            return args[0].shape == args[1].shape
        raise NotImplementedError(
            f"Unsupported operation {func} on GatheredWeight ({weight.fmt}); read the FP32 master parameter instead."
        )

    __torch_function__ = torch._C._disabled_torch_function_impl


class _UnwrapGatheredWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: GatheredWeight) -> torch.Tensor:
        ctx.weight_dtype = weight.dtype
        return weight.data_tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.to(ctx.weight_dtype)


def unwrap_gathered_weight(weight: torch.Tensor) -> torch.Tensor:
    """Return a plain differentiable tensor for a single-tensor :class:`GatheredWeight`."""
    if isinstance(weight, GatheredWeight) and weight.payload is None:
        return _UnwrapGatheredWeight.apply(weight)
    return weight


class MXFP8AllGather:
    """Quantize each local weight shard into rowwise and columnwise MXFP8 payloads."""

    def __init__(self, emulated):
        self.emulated = emulated

    def _payload(self, local):
        if not self.emulated:
            from ...ops.kernels.linear.standard.mxfp8_all_gather import pack_mxfp8

            return pack_mxfp8(local)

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
            if metadata:
                for dst, src in zip(out.payload, payload, strict=True):
                    dst.copy_(src)
            return None
        return (
            GatheredWeight(payload[0], fmt="mxfp8", payload=tuple(payload)),
            tuple(payload) if metadata else (),
        )
