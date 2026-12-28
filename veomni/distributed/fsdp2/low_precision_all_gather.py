# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Native FSDP2 low-precision parameter all-gather driven by ``OpEntry.all_gather``."""

import weakref
from collections.abc import Mapping, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from ...arguments.arguments_types import normalize_low_precision_all_gather
from ...ops.kernels.moe_experts.shared.fp8_weight import FP8ExpertWeight
from ...ops.registry import AllGatherSpec, VeomniOp
from ...ops.torchao import MXFP8_BLOCK_SIZE, _require_mxfp8_runtime
from ...utils import logging
from ...utils.device import IS_CUDA_AVAILABLE, get_device_type, get_torch_device
from .low_precision_weight import FP32QatWeight, MXFP8AllGather, PreQuantizedQatWeight


logger = logging.get_logger(__name__)


def _param_compute_device(param) -> torch.device:
    """Return the accelerator device where FSDP2 runs all-gather for ``param``."""
    return param.device if param.offload_to_cpu else param._sharded_local_tensor.device


class _CPUOffloadAllGatherShard(torch.Tensor):
    """Thin ``torch.Tensor`` subclass preserving FSDP2 all-gather hooks across H2D ``.to(device)``.

    Under PyTorch FSDP2 ``CPUOffloadPolicy``, ``FSDPParam.all_gather_inputs`` copies
    ``_sharded_local_tensor`` onto ``param.device`` via ``.to(self.device, non_blocking=True)``
    before calling ``fsdp_pre_all_gather``. Plain tensor ``__dict__`` attributes are dropped by
    ``.to()``, whereas a C++ ``_make_subclass`` tensor preserves hooks across ``.to()`` /
    ``.pin_memory()`` / ``.narrow()`` while delegating all other ops (optimizer updates,
    ``full_tensor()``, checkpoints) to plain ``torch.Tensor`` storage.
    """

    @staticmethod
    def __new__(cls, data: torch.Tensor, hook):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)
        obj._veomni_hook = hook
        return obj

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        return self._veomni_hook.pre(self.as_subclass(torch.Tensor), mesh, outer_size, outer_stride, module, mp_policy)

    def fsdp_post_all_gather(self, outputs, metadata, param_dtype, *, out=None):
        return self._veomni_hook.post(self.as_subclass(torch.Tensor), outputs, metadata, param_dtype, out=out)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        hook = None

        def _unwrap(x):
            nonlocal hook
            if isinstance(x, cls):
                if hook is None:
                    hook = getattr(x, "_veomni_hook", None)
                return x.as_subclass(torch.Tensor)
            if isinstance(x, (list, tuple)):
                return type(x)(_unwrap(item) for item in x)
            return x

        unwrapped_args = tuple(_unwrap(a) for a in args)
        unwrapped_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        res = func(*unwrapped_args, **unwrapped_kwargs)
        if hook is not None and func in (torch.Tensor.to, torch.Tensor.pin_memory, torch.Tensor.narrow):
            if isinstance(res, torch.Tensor):
                return cls(res, hook)
        return res


class _MXFP4ExpertAllGather:
    """FSDP2 all-gather hook that quantizes FP32 expert shards directly to MXFP4 (1x32).

    Runs Order A (local FP32 -> MXFP4 + UE8M0 scale -> FSDP2 all-gather ->
    lossless BF16 dequantization wrapped in :class:`PreQuantizedQatWeight`),
    eliminating BF16 intermediate rounding before quantization:

    * ``Shard(0)``: transports packed 4-bit nibbles (``[..., in // 2]``, 4x less
      traffic than BF16, 8x less than FP32) with zero-copy scale views.
    * ``Shard(1)`` (default EP+FSDP layout): transports unpacked 1-byte E2M1 codes
      (``[..., in]``, 2x less traffic than BF16, 4x less than FP32) so native
      PyTorch FSDP2 ``Shard(1)`` copy-out works without patching PyTorch.
    """

    def __init__(self, shape: tuple[int, ...], shard_dim: int, scale_divisor: float):
        self.shape = tuple(shape)
        self.shard_dim = shard_dim
        self.unpacked = shard_dim != 0
        self.scale_divisor = float(scale_divisor)

    def pre(self, local, mesh, outer_size, outer_stride, module, mp_policy):
        from ...ops.qat import FP4_BLOCK_SIZE, fp4_act_quant, fp4_unpack_nibbles

        qdata, scale = fp4_act_quant(
            local,
            block_size=FP4_BLOCK_SIZE,
            dequant=False,
            scale_divisor=self.scale_divisor,
        )
        payload_u8 = fp4_unpack_nibbles(qdata) if self.unpacked else qdata.view(torch.uint8)
        scale_u8 = scale.view(torch.uint8)
        if mesh.size() > 1:
            gathered = scale_u8.new_empty((mesh.size(), *scale_u8.shape))
            work = dist.all_gather_into_tensor(
                gathered.flatten(),
                scale_u8.flatten(),
                group=mesh.get_group(),
                async_op=True,
            )
            return (payload_u8,), (gathered, scale_u8, work)
        return (payload_u8,), (None, scale_u8, None)

    def post(self, local, outputs, metadata, param_dtype, *, out=None):
        from ...ops.qat import FP4_BLOCK_SIZE, fp4_dequant_weight

        gathered, local_scale, work = metadata
        scale_shape = (*self.shape[:-1], self.shape[-1] // FP4_BLOCK_SIZE)
        if work is not None:
            work.wait()
            stream = get_torch_device().current_stream(gathered.device)
            gathered.record_stream(stream)
            local_scale.record_stream(stream)
            scale = (
                gathered.view(scale_shape)
                if self.shard_dim == 0
                else torch.cat(gathered.unbind(0), dim=self.shard_dim).view(scale_shape)
            )
        else:
            scale = local_scale.view(scale_shape)

        data_shape = self.shape if self.unpacked else (*self.shape[:-1], self.shape[-1] // 2)
        qdata = outputs[0].view(torch.uint8).view(data_shape)

        if out is not None:
            target = out.to_local() if isinstance(out, DTensor) else out
            fp4_dequant_weight(qdata, scale, block_size=FP4_BLOCK_SIZE, out=target.data_tensor, unpacked=self.unpacked)
            return None

        w_bf16 = fp4_dequant_weight(qdata, scale, block_size=FP4_BLOCK_SIZE, unpacked=self.unpacked)
        return PreQuantizedQatWeight(w_bf16, fmt="mxfp4"), (w_bf16,)


def build_mxfp4_qat_expert_hook(param, fqn: str) -> _MXFP4ExpertAllGather:
    """Validate one FSDP2-managed 3D QAT MXFP4 expert weight and build its hook."""
    from ...ops.qat import FP4_BLOCK_SIZE
    from ...ops.qat._hardware import require_tilelang_sm90
    from ...ops.qat.scale import resolve_fp4_scale_divisor

    if param.is_dtensor:
        raise ValueError(
            f"MXFP4 expert all-gather does not support tensor parallel; {fqn} is sharded by TP as well as FSDP2."
        )
    local = param._sharded_local_tensor
    compute_device = _param_compute_device(param)
    expected_local_device = "cpu" if param.offload_to_cpu else get_device_type()
    shape, dim, world = tuple(param._orig_size), param.fsdp_placement.dim, param.shard_mesh_from_root.size()
    if dim not in (0, 1):
        raise ValueError(
            f"MXFP4 expert all-gather supports Shard(0) or Shard(1) expert sharding, got Shard({dim}) on {fqn}."
        )
    if (
        not IS_CUDA_AVAILABLE
        or compute_device.type != get_device_type()
        or local.device.type != expected_local_device
        or torch.version.hip is not None
        or local.dtype not in (torch.float32, torch.bfloat16)
        or not local.is_contiguous()
        or min(local.shape) == 0
        or len(shape) != 3
        or shape[dim] % world
        or local.shape[-1] % FP4_BLOCK_SIZE
    ):
        raise ValueError(
            f"MXFP4 expert all-gather needs contiguous CUDA FP32/BF16 3D weights with even Shard({dim}) shards "
            f"and input width divisible by {FP4_BLOCK_SIZE}: {fqn}, {tuple(local.shape)}."
        )
    require_tilelang_sm90()
    return _MXFP4ExpertAllGather(shape, dim, scale_divisor=resolve_fp4_scale_divisor(local.dtype))


class _QatFP32AllGather:
    """FSDP2 all-gather hook that transports QAT weights in FP32 without BF16 casting.

    Used for dense QAT projections (128x128 MXFP8 tiles that can span FSDP
    shards) and FP8 QAT experts so the QAT quantizer in forward sees raw FP32
    master weights while non-QAT modules stay on BF16 mixed precision.
    """

    def __init__(self, shape: tuple[int, ...], padded_size: tuple[int, ...], shard_dim: int):
        self.shape = tuple(shape)
        self.padded_size = tuple(padded_size)
        self.shard_dim = shard_dim

    def pre(self, local, mesh, outer_size, outer_stride, module, mp_policy):
        if tuple(local.shape) != self.padded_size:
            padded = local.new_zeros(self.padded_size)
            if local.numel() > 0:
                padded.narrow(self.shard_dim, 0, local.size(self.shard_dim)).copy_(local)
            return (padded,), None
        return (local,), None

    def post(self, local, outputs, metadata, param_dtype, *, out=None):
        src = outputs[0]
        if self.shard_dim == 0 and src.shape[0] != self.shape[0]:
            src = src.narrow(0, 0, self.shape[0])
        src = src.view(self.shape)
        if out is not None:
            target = out.to_local() if isinstance(out, DTensor) else out
            if target.fp32_data.data_ptr() != src.data_ptr():
                target.fp32_data.copy_(src)
            return None
        return FP32QatWeight(src), ()


def build_qat_fp32_hook(param, fqn: str) -> _QatFP32AllGather:
    """Validate one FSDP2-managed QAT parameter and build its FP32 pass-through hook."""
    if param.is_dtensor:
        raise ValueError(
            f"QAT FP32 all-gather does not support tensor parallel; {fqn} is sharded by TP as well as FSDP2."
        )
    local = param._sharded_local_tensor
    shape = tuple(param._orig_size)
    padded_size = tuple(param.padded_sharded_param_size)
    dim = param.fsdp_placement.dim
    if local.is_meta or local.dtype != torch.float32 or not local.is_contiguous():
        raise ValueError(
            f"QAT FP32 all-gather requires materialized contiguous FP32 master shards: "
            f"{fqn}, dtype={local.dtype}, shape={tuple(local.shape)}."
        )
    if dim != 0 and tuple(local.shape) != padded_size:
        raise ValueError(f"QAT FP32 all-gather with Shard({dim}) requires even shards: {fqn}.")
    return _QatFP32AllGather(shape, padded_size, dim)


class _ExpertAllGather:
    def __init__(self, shape, shard_dim):
        self.shape = tuple(shape)
        self.shard_dim = shard_dim

    def pre(self, local, mesh, outer_size, outer_stride, module, mp_policy):
        from ...ops.kernels.moe_experts.shared.deepgemm import quantize_weights

        qdata, scale, _, _ = quantize_weights(local, store_transpose=False, round_bf16=False)
        gathered = scale.new_empty((mesh.size(), *scale.shape))
        work = dist.all_gather_into_tensor(gathered.flatten(), scale.flatten(), group=mesh.get_group(), async_op=True)
        # Keep both buffers alive until completion. Compact scales cannot be a
        # second native extension output: Torch 2.11's Shard(1) copy-out reshapes
        # every output using the original parameter's (much larger) shard shape.
        # Byte views preserve the FP8 bits and avoid ATen's scalar float8-copy
        # conversion kernels in native FSDP packing and nonzero-dim copy-out.
        return (qdata.view(torch.uint8),), (gathered, scale, work)

    def post(self, local, outputs, metadata, param_dtype, *, out=None):
        gathered, local_scale, work = metadata
        work.wait()
        # Scale AG was launched on FSDP's copy-in stream. Its consumer runs on
        # the copy-out stream; prevent the allocator recycling that input early.
        stream = get_torch_device().current_stream(gathered.device)
        gathered.record_stream(stream)
        local_scale.record_stream(stream)
        scale = torch.cat(gathered.unbind(0), dim=self.shard_dim)
        qdata = outputs[0].view(torch.float8_e4m3fn).view(self.shape)
        if out is not None:
            target = out.to_local() if isinstance(out, DTensor) else out
            target.qdata.view(torch.uint8).copy_(qdata.view(torch.uint8))
            target.scale.copy_(scale)
            return None
        weight = FP8ExpertWeight(qdata, scale)
        # Native FSDP owns the qdata all-gather buffer; ask it to allocate/free
        # scales on the same unshard/reshard lifecycle too.
        return weight, (scale,)


def build_deepgemm_fp8_expert_hook(param, fqn: str) -> _ExpertAllGather:
    """Validate one FSDP2-managed DeepGEMM 3D expert weight and build its FP8 hook."""
    local = param._sharded_local_tensor
    compute_device = _param_compute_device(param)
    expected_local_device = "cpu" if param.offload_to_cpu else get_device_type()
    shape, dim, world = param._orig_size, param.fsdp_placement.dim, param.shard_mesh_from_root.size()
    if (
        not IS_CUDA_AVAILABLE
        or compute_device.type != get_device_type()
        or local.device.type != expected_local_device
        or torch.version.hip is not None
        or get_torch_device().get_device_capability(compute_device) not in ((9, 0), (10, 0))
        or local.dtype not in (torch.float32, torch.bfloat16)
        or not local.is_contiguous()
        or min(local.shape) == 0
        or local.shape[1] % 128
        or local.shape[2] % 128
        or shape[dim] % world
    ):
        raise ValueError(
            f"FP8 all-gather needs contiguous CUDA BF16/FP32, even shards and full 128x128 blocks: {fqn}, {tuple(local.shape)}."
        )
    return _ExpertAllGather(shape, dim)


def _validate_dense_param(param, fqn: str, *, tensorwise: bool) -> None:
    label = "Tensorwise FP8" if tensorwise else "MXFP8"
    if param.is_dtensor:
        # A DTensor parameter means the wrap also carries a TP spec; FSDP would
        # re-wrap the gathered payload with that spec, which the compute-only
        # dense view cannot express. Say so rather than letting it fall through
        # to the shard-shape message below.
        raise ValueError(
            f"{label} all-gather does not support tensor parallel; {fqn} is sharded by TP as well as FSDP2."
        )
    shape = param._orig_size
    local = param._sharded_local_tensor
    world = param.shard_mesh_from_root.size()
    if (
        param.fsdp_placement.dim != 0
        or len(shape) != 2
        or shape[0] % world
        or tuple(local.shape) != (shape[0] // world, shape[1])
        or min(local.shape) == 0
        or (any(n % 16 for n in shape) if tensorwise else any(n % MXFP8_BLOCK_SIZE for n in local.shape))
        or not local.is_contiguous()
        or local.is_meta
        or local.dtype not in (torch.float32, torch.bfloat16)
    ):
        if tensorwise:
            raise ValueError(
                f"Tensorwise FP8 all-gather needs even dim-0 shards and global dimensions divisible by 16: {fqn}."
            )
        raise ValueError(f"MXFP8 all-gather needs an even dim-0 shard of complete 32-element blocks: {fqn}.")


def build_mxfp8_dense_hook(param, fqn: str, *, emulated: bool) -> MXFP8AllGather:
    """Validate one FSDP2-managed dense projection weight and build its MXFP8 hook."""
    _validate_dense_param(param, fqn, tensorwise=False)
    _require_mxfp8_runtime(None if emulated else _param_compute_device(param))
    return MXFP8AllGather(emulated)


class TensorwiseFP8AllGather:
    """Gather one E4M3 byte per weight and retain the shard group's common scale."""

    def __init__(self, mm_config):
        self.mm_config = mm_config

    def pre(self, local, mesh, outer_size, outer_stride, module, mp_policy):
        from torchao.float8.float8_scaling_utils import hp_tensor_to_float8_dynamic
        from torchao.float8.float8_training_tensor import GemmInputRole

        weight = hp_tensor_to_float8_dynamic(
            local,
            torch.float8_e4m3fn,
            self.mm_config,
            reduce_amax=mesh.size() > 1,
            device_mesh=mesh,
            gemm_input_role=GemmInputRole.WEIGHT,
        )
        return (weight._data.view(torch.uint8),), weight._scale

    def post(self, local, outputs, metadata, param_dtype, *, out=None):
        from torchao.float8.float8_training_tensor import Float8TrainingTensor, GemmInputRole

        data = outputs[0].view(torch.float8_e4m3fn)
        if metadata.device.type != "cpu":
            metadata.record_stream(get_torch_device().current_stream(metadata.device))
        if out is not None:
            # The data aliases FSDP's gather buffer. Refresh the existing scalar so
            # saved transposed views also see it after reshard and re-unshard.
            out._scale.copy_(metadata)
            return None
        return Float8TrainingTensor(data, metadata, param_dtype, self.mm_config, GemmInputRole.WEIGHT), (metadata,)


def build_tensorwise_fp8_dense_hook(param, fqn: str, *, emulated: bool) -> TensorwiseFP8AllGather:
    """Validate a dense tensorwise FP8 projection before entering collectives."""
    from ...ops.torchao import _float8_linear_configs, _require_fp8_device

    _validate_dense_param(param, fqn, tensorwise=True)
    if not emulated:
        _require_fp8_device(_param_compute_device(param))
    _, mm_config = _float8_linear_configs("tensorwise", emulated)
    return TensorwiseFP8AllGather(mm_config)


def _iter_model_all_gather_specs(
    model: nn.Module,
    modes: Sequence[str] | None = None,
):
    """Yield every :class:`AllGatherSpec` declared by ``VeomniOp`` handles on ``model``.

    Each op row owns its own ``all_gather(owner, path, attr, op)`` provider and
    resolves its own ``dtype`` / kwargs. Multiple ops may declare the same
    ``dtype`` with distinct hook/payload formats, and a single op row may serve
    multiple dtypes independently.
    """
    allowed = None if modes is None or tuple(modes) == ("auto",) else frozenset(modes)
    for path, owner in model.named_modules(remove_duplicate=False):
        for attr, op in vars(owner).items():
            if not isinstance(op, VeomniOp):
                continue
            provider = op.entry.all_gather
            if provider is None:
                continue
            spec = provider(owner, path, attr, op)
            if spec is None:
                continue
            if allowed is not None and spec.dtype not in allowed:
                continue
            yield spec


def _collect_selected_params(
    model: nn.Module,
    modes: Sequence[str] | None = None,
    *,
    allow_fallback: bool = False,
) -> tuple[dict[int, tuple[str, AllGatherSpec]], dict[str, str]]:
    """Collect unique selected parameters and shared-weight aliases across active op specs."""
    selected: dict[int, tuple[str, AllGatherSpec]] = {}
    shared_aliases: dict[str, str] = {}
    selected_names: set[str] = set()
    for spec in _iter_model_all_gather_specs(model, modes):
        try:
            targets = spec.collect_targets()
        except ValueError as exc:
            if allow_fallback:
                logger.warning_rank0(f"Skipping automatic low_precision_all_gather ({spec.dtype}): {exc}")
                continue
            raise
        for fqn, param in targets:
            param_id = id(param)
            first_name, first_spec = selected.setdefault(param_id, (fqn, spec))
            first_key = first_spec.key if first_spec.key is not None else first_spec.build_hook
            spec_key = spec.key if spec.key is not None else spec.build_hook
            if first_spec.dtype != spec.dtype or first_key != spec_key:
                if allow_fallback:
                    logger.warning_rank0(
                        f"Skipping automatic low_precision_all_gather on shared weight {first_name}, {fqn} "
                        "with conflicting configs."
                    )
                    selected.pop(param_id, None)
                    continue
                raise ValueError(
                    f"Shared low-precision weight has conflicting all-gather configs: {first_name}, {fqn}."
                )
            if first_name != fqn:
                shared_aliases[fqn] = first_name
            selected_names.add(fqn)

    # FSDP exposes the same gathered weight object at every alias. An unselected
    # consumer (for example a tied embedding or an eager projection) cannot read
    # an op-specific quantized payload.
    guarded_ids = {pid for pid, (_, spec) in selected.items() if spec.reject_unselected_aliases}
    if guarded_ids:
        for fqn, weight in model.named_parameters(remove_duplicate=False):
            pid = id(weight)
            if pid in guarded_ids and fqn not in selected_names and pid in selected:
                first_name, spec = selected[pid]
                if allow_fallback:
                    logger.warning_rank0(
                        f"Skipping automatic {spec.dtype} all-gather on {first_name}: weight is also used by {fqn}."
                    )
                    selected.pop(pid, None)
                    shared_aliases = {k: v for k, v in shared_aliases.items() if v != first_name}
                    continue
                raise ValueError(f"Selected {spec.dtype} weight {first_name} is also used by {fqn}.")
    return selected, shared_aliases


def resolve_low_precision_all_gather(
    model: nn.Module,
    modes,
    mixed_precision,
    *,
    fsdp_mode: str = "fsdp2",
    offload: bool = False,
    extra_parallel_only: bool = False,
    compile_enabled: bool = False,
    sharded: bool = True,
    tp_enabled: bool = False,
    fsdp_enabled: bool = True,
) -> tuple[str, ...]:
    """Validate and resolve active low-precision all-gather dtypes for ``model``.

    Queries every bound ``VeomniOp`` whose ``OpEntry.all_gather`` provider is
    registered, returning the sorted concrete ``dtype`` names matched by
    ``modes`` (or ``()`` when disabled or no bound op matches). Under default
    ``["auto"]``, replica-only FSDP2 with BF16 mixed precision (``fsdp_enabled=True,
    sharded=False``) still activates hooks so ``wait_for_unshard`` does not cast
    FP32 master weights to BF16, while unsupported runtimes (TP, ``torch.compile``,
    non-FSDP2) degrade cleanly with a warning.
    """
    requested = normalize_low_precision_all_gather(modes)
    if not requested:
        return ()

    active = tuple(sorted({spec.dtype for spec in _iter_model_all_gather_specs(model, requested)}))
    if not active:
        return ()

    del offload  # FSDP2 CPUOffloadPolicy is supported via _CPUOffloadAllGatherShard.
    is_auto = requested == ("auto",)
    if fsdp_mode == "fsdp2" and not sharded:
        if not (
            is_auto
            and fsdp_enabled
            and not extra_parallel_only
            and not compile_enabled
            and not tp_enabled
            and mixed_precision is not None
            and mixed_precision.enable
            and mixed_precision.param_dtype == "bfloat16"
        ):
            return ()

    if tp_enabled:
        if is_auto:
            logger.warning_rank0(
                f"Skipping automatic low_precision_all_gather ({', '.join(active)}) because tensor parallel is enabled."
            )
            return ()
        raise ValueError(f"low_precision_all_gather ({', '.join(active)}) does not support tensor parallel.")

    incompatible_policy = (
        fsdp_mode != "fsdp2"
        or extra_parallel_only
        or mixed_precision is None
        or not mixed_precision.enable
        or mixed_precision.param_dtype != "bfloat16"
    )
    if incompatible_policy:
        if is_auto:
            return ()
        raise ValueError(
            f"low_precision_all_gather ({', '.join(active)}) requires native FSDP2 with BF16 mixed precision."
        )
    if compile_enabled:
        if is_auto:
            logger.warning_rank0(
                f"Skipping automatic low_precision_all_gather ({', '.join(active)}) because torch.compile is enabled."
            )
            return ()
        raise ValueError(f"low_precision_all_gather ({', '.join(active)}) does not support torch.compile.")
    return active


def prepare_low_precision_all_gather(
    model: nn.Module,
    modes: Sequence[str],
    *,
    allow_fallback: bool = False,
) -> dict[str, str]:
    """Validate shared-weight consumers and record selected aliases before FSDP sharding."""
    _, shared_aliases = _collect_selected_params(model, modes, allow_fallback=allow_fallback)
    return shared_aliases


def validate_low_precision_all_gather_after_shard(model: nn.Module, shared_aliases: Mapping[str, str]) -> None:
    """Verify every shared selected parameter landed in the same FSDP unit."""
    for alias, first_name in shared_aliases.items():
        if model.get_parameter(alias) is not model.get_parameter(first_name):
            raise ValueError(f"Shared low-precision weights must belong to the same FSDP unit: {first_name}, {alias}.")


def _bind_local_all_gather_hooks(local: torch.Tensor, hook) -> None:
    """Attach FSDP2 all-gather hooks on ``local`` without a strong reference cycle.

    Using ``MethodType(hook.pre, local)`` creates a ``local -> __dict__ -> bound_method -> local``
    reference cycle, keeping old GPU sharded weights alive across ``model.cpu()`` until a cyclic
    GC pass runs. Storing a ``weakref.ref(local)`` lets CPython drop GPU storage immediately.
    """
    local_ref = weakref.ref(local)

    def _pre(mesh, outer_size, outer_stride, module, mp_policy):
        return hook.pre(local_ref(), mesh, outer_size, outer_stride, module, mp_policy)

    def _post(outputs, metadata, param_dtype, *, out=None):
        return hook.post(local_ref(), outputs, metadata, param_dtype, out=out)

    local.fsdp_pre_all_gather = _pre
    local.fsdp_post_all_gather = _post


def _bind_param_all_gather_hooks(param, hook) -> None:
    """Attach FSDP2 all-gather hooks on ``param._sharded_local_tensor`` (GPU or CPU-offloaded)."""
    local = param._sharded_local_tensor
    if param.offload_to_cpu:
        param.sharded_param._local_tensor = _CPUOffloadAllGatherShard(local, hook)
    else:
        _bind_local_all_gather_hooks(local, hook)


def register_low_precision_all_gather(
    model: nn.Module,
    modes: Sequence[str] | None = None,
    *,
    allow_fallback: bool = False,
) -> dict[str, int]:
    """Install native FSDP2 all-gather hooks after materialization and before first unshard."""
    selected, _ = _collect_selected_params(model, modes, allow_fallback=allow_fallback)
    if not selected:
        return {}

    pending = []
    skipped = 0
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        group = module._get_fsdp_state()._fsdp_param_group
        if group is None:
            continue
        for param in group.fsdp_params:
            if id(param.sharded_param) not in selected:
                continue
            fqn, spec = selected[id(param.sharded_param)]
            if group._reset_sharded_params or hasattr(param, "_unsharded_param"):
                raise ValueError(f"Install {spec.dtype} all-gather before the first FSDP unshard of {fqn}.")
            if param.post_forward_mesh_info is not None and param.post_forward_mesh_info is not param.mesh_info:
                if allow_fallback:
                    logger.warning_rank0(
                        f"Skipping automatic {spec.dtype} all-gather on {fqn}: requires full or no resharding."
                    )
                    skipped += 1
                    continue
                raise ValueError(f"{spec.dtype} all-gather requires full or no resharding: {fqn}.")
            if param.mp_policy.param_dtype != torch.bfloat16:
                if allow_fallback:
                    logger.warning_rank0(
                        f"Skipping automatic {spec.dtype} all-gather on {fqn}: "
                        f"FSDP unit uses param_dtype={param.mp_policy.param_dtype}."
                    )
                    skipped += 1
                    continue
                raise ValueError(f"{spec.dtype} all-gather requires BF16 mixed precision: {fqn}.")
            if not param._sharded_local_tensor.is_meta:
                param.reset_sharded_param()
            local = param._sharded_local_tensor
            if hasattr(local, "fsdp_pre_all_gather") or hasattr(local, "fsdp_post_all_gather"):
                raise ValueError(f"An FSDP all-gather hook is already installed on {fqn}.")
            resolved_dtype = spec.dtype
            try:
                hook = spec.build_hook(param, fqn)
            except ValueError as exc:
                if not allow_fallback:
                    raise
                # Per-parameter Order-A -> Order-B (FP32 pass-through) fallback preserves
                # zero-BF16 quantization when local shard alignment precludes pre-AG quantization.
                if spec.dtype != "qat_fp32":
                    try:
                        hook = build_qat_fp32_hook(param, fqn)
                        resolved_dtype = "qat_fp32"
                        logger.info_rank0(f"Falling back from {spec.dtype} to qat_fp32 all-gather on {fqn}: {exc}")
                    except ValueError as fallback_exc:
                        logger.warning_rank0(f"Skipping automatic low_precision_all_gather on {fqn}: {fallback_exc}")
                        skipped += 1
                        continue
                else:
                    logger.warning_rank0(f"Skipping automatic low_precision_all_gather on {fqn}: {exc}")
                    skipped += 1
                    continue
            pending.append((param, hook, resolved_dtype))

    if len(pending) + skipped != len(selected):
        if allow_fallback:
            logger.warning_rank0(
                f"Skipped {len(selected) - len(pending) - skipped} parameter(s) not managed by native FSDP2 "
                "during automatic low_precision_all_gather registration."
            )
        else:
            raise ValueError("Every selected low-precision parameter must be managed by native FSDP2.")
    counts: dict[str, int] = {}
    # Validate all parameters before installing any hooks.
    for param, hook, dtype in pending:
        param._veomni_lp_ag_hook = hook
        _bind_param_all_gather_hooks(param, hook)
        counts[dtype] = counts.get(dtype, 0) + 1
    return counts


def reattach_low_precision_all_gather(model: nn.Module) -> int:
    """Re-bind saved FSDP2 all-gather hooks onto replacement ``_sharded_local_tensor`` objects.

    Operations such as ``model.cpu()`` / ``model.to(device)`` (used during RL
    offload/reload) replace each sharded DTensor's ``_local_tensor`` with a new
    ``torch.Tensor`` instance while keeping the owning ``FSDPParam`` intact.
    Calling this helper after moving a model back to its accelerator restores
    all registered hooks idempotently.
    """
    accel_device_type = get_device_type()
    reattached = 0
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        group = module._get_fsdp_state()._fsdp_param_group
        if group is None:
            continue
        for param in group.fsdp_params:
            hook = getattr(param, "_veomni_lp_ag_hook", None)
            if hook is None:
                continue
            local = param._sharded_local_tensor
            expected_device_type = "cpu" if param.offload_to_cpu else accel_device_type
            if local.device.type != expected_device_type:
                raise ValueError(
                    f"reattach_low_precision_all_gather expects "
                    f"{'CPU-offloaded' if param.offload_to_cpu else 'accelerator-resident'} parameters "
                    f"({expected_device_type}), got {local.device}."
                )
            if not hasattr(local, "fsdp_pre_all_gather") or not hasattr(local, "fsdp_post_all_gather"):
                if not local.is_meta:
                    param.reset_sharded_param()
                _bind_param_all_gather_hooks(param, hook)
                reattached += 1
    return reattached


def has_mxfp8_all_gather_targets(model: nn.Module) -> bool:
    """Whether this model bound an op declaring MXFP8 parameter all-gather."""
    return next(_iter_model_all_gather_specs(model, ("mxfp8",)), None) is not None


def register_mxfp8_all_gather(model: nn.Module) -> int:
    """Register MXFP8 all-gather hooks on ``model``; convenience wrapper for unit tests."""
    return register_low_precision_all_gather(model, ("mxfp8",)).get("mxfp8", 0)


def register_deepgemm_fp8_all_gather(model: nn.Module) -> int:
    """Register FP8 all-gather hooks on ``model``; convenience wrapper for unit tests."""
    return register_low_precision_all_gather(model, ("fp8",)).get("fp8", 0)
