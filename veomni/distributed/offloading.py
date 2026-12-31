# Copyright 2025 Bytedance Ltd. and/or its affiliates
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


import enum
from contextlib import nullcontext
from typing import Iterable, Optional, Tuple, Union

import torch
from torch.autograd.graph import saved_tensors_hooks

from ..utils.device import empty_cache, get_device_id, get_device_type


class OffloadPolicy(enum.Enum):
    OFFLOAD = 0
    KEEP_ON_GPU = 1
    IGNORE = 2


class custom_save_on_cpu(saved_tensors_hooks):
    def __init__(self, gpu_limit_in_gb: float = 0, pin_memory: bool = False, min_offload_size: int = 1024) -> None:
        from .fsdp2.low_precision_weight import is_low_precision_gathered_weight

        self.cur_gpu_ram_in_mb = 0.0

        def pack_to_cpu(tensor: torch.Tensor) -> Tuple[OffloadPolicy, torch.device, torch.Tensor]:
            # FSDP frees and repopulates these payload/scale buffers on reshard
            # and unshard. Keep their identity instead of offloading a second copy.
            if is_low_precision_gathered_weight(tensor):
                return (OffloadPolicy.IGNORE, tensor.device, tensor)
            tensor_num_bytes = tensor.element_size() * tensor.nelement()
            # heuristic to skip nn.Linear.weight
            if type(tensor.grad_fn).__name__ == "TBackward0" or tensor_num_bytes <= min_offload_size:
                return (OffloadPolicy.IGNORE, tensor.device, tensor)

            if self.cur_gpu_ram_in_mb < gpu_limit_in_gb * 1024:
                self.cur_gpu_ram_in_mb += tensor_num_bytes / 1024 / 1024
                return (OffloadPolicy.KEEP_ON_GPU, tensor.device, tensor)

            if not pin_memory:
                return (OffloadPolicy.OFFLOAD, tensor.device, tensor.cpu())

            packed = torch.empty(
                tensor.size(),
                dtype=tensor.dtype,
                layout=tensor.layout,
                pin_memory=(not tensor.is_sparse),
            )
            packed.copy_(tensor)
            return (OffloadPolicy.OFFLOAD, tensor.device, packed)

        def unpack_from_cpu(packed: Tuple[OffloadPolicy, torch.device, torch.Tensor]) -> torch.Tensor:
            offload_policy, device, tensor = packed

            if offload_policy == OffloadPolicy.IGNORE:
                return tensor
            elif offload_policy == OffloadPolicy.KEEP_ON_GPU:
                tensor_num_bytes = tensor.element_size() * tensor.nelement()
                self.cur_gpu_ram_in_mb -= tensor_num_bytes / 1024 / 1024
                return tensor
            else:
                return tensor.to(device, non_blocking=pin_memory)

        super().__init__(pack_to_cpu, unpack_from_cpu)


def build_activation_offloading_context(
    enable_activation: bool = False,
    enable_gradient_checkpointing: bool = False,
    activation_gpu_limit: float = 0.0,
) -> Tuple[Union["saved_tensors_hooks", "nullcontext"], Union["saved_tensors_hooks", "nullcontext"]]:
    model_fwd_context, model_bwd_context = nullcontext(), nullcontext()
    if enable_activation:
        # pin_memory=False since CachingHostAllocator caches pinned memory aggressively.
        # torch._C._host_emptyCache() can be used after version 2.5.
        if enable_gradient_checkpointing:
            # inter-layer activations are always offloaded when enabling gradient checkpointing to avoid potential thrashing
            model_fwd_context = custom_save_on_cpu(gpu_limit_in_gb=0.0, pin_memory=False)
            model_bwd_context = custom_save_on_cpu(gpu_limit_in_gb=activation_gpu_limit, pin_memory=False)
        else:
            model_fwd_context = custom_save_on_cpu(gpu_limit_in_gb=activation_gpu_limit, pin_memory=False)

    return model_fwd_context, model_bwd_context


def _reset_training_state(model: "torch.nn.Module") -> None:
    """Force every FSDP2 param-group on ``model`` back to the IDLE training state.

    FSDP2's per-param-group ``_training_state`` is normally advanced by the
    forward / pre-backward hooks. In RL training loops where the same actor
    module is repeatedly placed on / off GPU between rollouts and optimizer
    steps, the training state can be stranded in ``FORWARD`` / ``PRE_BACKWARD``
    if an outer code path errors out or the engine swaps to vLLM mid-call.
    The next ``reshard()`` then trips an internal assert.

    This helper is intentionally defensive: the FSDP2 module / training-state
    APIs are private, so we tolerate ``ImportError`` / ``AttributeError`` to
    avoid breaking offloading on PyTorch versions where the layout shifts.
    """
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
        from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state
    except ImportError:
        return

    for module in model.modules():
        state = _get_module_fsdp_state(module)
        param_group = getattr(state, "_fsdp_param_group", None) if state is not None else None
        if param_group is None:
            continue
        try:
            param_group._training_state = TrainingState.IDLE
        except AttributeError:
            continue


def _is_fsdp_cpu_offload_enabled(model: "torch.nn.Module") -> bool:
    return bool(getattr(model, "_fsdp_cpu_offload_enabled", False))


def _resolve_target_device(device: Optional[Union[str, "torch.device", int]]) -> Union[str, "torch.device"]:
    dev_type = get_device_type()
    if device is None:
        return torch.device(dev_type, get_device_id()) if dev_type != "cpu" else torch.device("cpu")
    if isinstance(device, int):
        return torch.device(dev_type, device) if dev_type != "cpu" else torch.device("cpu")
    return device


@torch.no_grad()
def offload_model_to_cpu(model: "torch.nn.Module", empty_device_cache: bool = True) -> None:
    """Move a model wrapped by FSDP2 ``fully_shard`` to CPU.

    No-op for manual parameter moves when FSDP2 ``CPUOffloadPolicy`` is enabled
    on ``model`` (``_fsdp_cpu_offload_enabled=True``), since PyTorch owns
    CPU<->accelerator placement and calling ``model.cpu()`` breaks DTensor
    storage assumptions.

    Args:
        model: Root module returned by :func:`parallelize_model_fsdp2`.
        empty_device_cache: If ``True``, calls
            :func:`veomni.utils.device.empty_cache` after the move so the
            released device memory becomes available to peers (e.g. a
            co-located vLLM rollout).
    """
    _reset_training_state(model)
    reshard = getattr(model, "reshard", None)
    if callable(reshard):
        reshard()
    if not _is_fsdp_cpu_offload_enabled(model):
        model.cpu()
    if empty_device_cache and get_device_type() != "cpu":
        empty_cache()


@torch.no_grad()
def load_model_to_gpu(model: "torch.nn.Module", device: Optional[Union[str, "torch.device", int]] = None) -> None:
    """Move a model wrapped by FSDP2 ``fully_shard`` back to a device.

    No-op when FSDP2 ``CPUOffloadPolicy`` owns parameter placement.

    Args:
        model: Root module returned by :func:`parallelize_model_fsdp2`.
        device: Target device. Defaults to the current CUDA device.
    """
    if _is_fsdp_cpu_offload_enabled(model):
        return
    model.to(_resolve_target_device(device))
    from .fsdp2.low_precision_all_gather import reattach_low_precision_all_gather

    reattach_low_precision_all_gather(model)


@torch.no_grad()
def offload_gradients(model: "torch.nn.Module") -> None:
    """Offload materialized parameter gradients to CPU (no-op under CPUOffloadPolicy).

    PyTorch requires ``param.grad`` to reside on the same device as ``param``,
    so gradients are stashed on the model by parameter FQN (surviving
    ``Module.to()`` parameter replacement) and detached from ``param.grad``
    until :func:`load_gradients` restores them.
    """
    if _is_fsdp_cpu_offload_enabled(model):
        return
    stashed: dict[str, torch.Tensor] = getattr(model, "_veomni_offloaded_grads", None) or {}
    for name, param in model.named_parameters():
        if param.grad is not None and param.grad.device.type != "cpu":
            stashed[name] = param.grad.to("cpu", non_blocking=True)
            param.grad = None
    if stashed:
        model._veomni_offloaded_grads = stashed


@torch.no_grad()
def load_gradients(model: "torch.nn.Module", device: Optional[Union[str, "torch.device", int]] = None) -> None:
    """Restore offloaded parameter gradients onto each parameter's device."""
    del device
    if _is_fsdp_cpu_offload_enabled(model):
        return
    stashed: dict[str, torch.Tensor] | None = getattr(model, "_veomni_offloaded_grads", None)
    if not stashed:
        return
    for name, param in model.named_parameters():
        offloaded = stashed.pop(name, None)
        if offloaded is not None:
            param.grad = offloaded.to(param.device, non_blocking=True)
    if not stashed and hasattr(model, "_veomni_offloaded_grads"):
        del model._veomni_offloaded_grads


def _is_host_state_optimizer(optimizer: "torch.optim.Optimizer") -> bool:
    from ..optim.host_state import HostStateMixin

    return isinstance(optimizer, HostStateMixin) and bool(getattr(optimizer, "state_offload", True))


def _iter_inner_optimizers(optimizer: "torch.optim.Optimizer") -> "Iterable[torch.optim.Optimizer]":
    if optimizer is None:
        return ()
    if getattr(optimizer, "_is_multi_optimizer", False):
        inner = []
        for sub in optimizer.optimizers_dict.values():
            inner.extend(_iter_inner_optimizers(sub))
        return inner
    if isinstance(getattr(optimizer, "optimizers", None), dict):
        inner = []
        for sub in optimizer.optimizers.values():
            inner.extend(_iter_inner_optimizers(sub))
        return inner
    return (optimizer,)


@torch.no_grad()
def offload_optimizer(optimizer: "torch.optim.Optimizer") -> None:
    """Move all optimizer state tensors to CPU in place.

    Compatible with VeOmni's ``MultiOptimizer`` wrapper as well as a plain
    :class:`torch.optim.Optimizer`. Skips ``HostStateMixin`` optimizers whose
    state residency is already managed on host memory.
    """
    for opt in _iter_inner_optimizers(optimizer):
        if _is_host_state_optimizer(opt) or not opt.state:
            continue
        for param_group in opt.param_groups:
            for param in param_group["params"]:
                state = opt.state[param]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to("cpu", non_blocking=True)


@torch.no_grad()
def load_optimizer(
    optimizer: "torch.optim.Optimizer",
    device: Optional[Union[str, "torch.device", int]] = None,
    *,
    cpu_offload: bool = False,
) -> None:
    """Move all optimizer state tensors back to ``device`` in place.

    Args:
        optimizer: Optimizer or ``MultiOptimizer`` to restore.
        device: Target device. Defaults to the current accelerator device.
        cpu_offload: When ``True`` (FSDP2 ``CPUOffloadPolicy``), keeps
            optimizer states on CPU so they match CPU-resident sharded params.
    """
    if cpu_offload:
        return
    target = _resolve_target_device(device)
    for opt in _iter_inner_optimizers(optimizer):
        if _is_host_state_optimizer(opt) or not opt.state:
            continue
        for param_group in opt.param_groups:
            keep_cpu_step = not (param_group.get("fused") or param_group.get("capturable"))
            for param in param_group["params"]:
                state = opt.state[param]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        if key == "step" and value.ndim == 0 and value.device.type == "cpu" and keep_cpu_step:
                            continue
                        state[key] = value.to(target, non_blocking=True)
