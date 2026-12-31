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

# Following codes are inspired from https://github.com/volcengine/verl/blob/main/verl/utils/device.py

import os
from functools import cache
from typing import Any

import torch

from . import logging
from .import_utils import is_torch_mlu_available, is_torch_npu_available


logger = logging.get_logger(__name__)


IS_CUDA_AVAILABLE = torch.cuda.is_available()
# ``is_torch_npu_available`` is a package-install check. Tests that disable
# ``TORCH_DEVICE_BACKEND_AUTOLOAD`` still have the package, but ``torch.npu`` is
# not registered, so treat that as NPU-unavailable rather than crashing on import.
IS_NPU_AVAILABLE = is_torch_npu_available() and hasattr(torch, "npu")
IS_MLU_AVAILABLE = is_torch_mlu_available()
# Intel GPU support ships in stock PyTorch, so no package check is needed.
IS_XPU_AVAILABLE = hasattr(torch, "xpu") and torch.xpu.is_available()

if IS_NPU_AVAILABLE:
    torch.npu.config.allow_internal_format = False

MOE_TRITON_DEVICE_TYPES = ("cuda", "mlu")
# Backends whose torch build registers a ``torch._fused_adamw_`` kernel.
FUSED_ADAMW_DEVICE_TYPES = ("cuda", "npu", "xpu")
# Backends the swap optimizer's async copy streams are validated on; other
# accelerators (e.g. MLU) copy synchronously.
STREAM_DEVICE_TYPES = ("cuda", "npu", "xpu")


def get_device_type() -> str:
    """Get device type based on current machine, currently only support CPU, CUDA, NPU, MLU, XPU."""
    if IS_CUDA_AVAILABLE:
        device = "cuda"
    elif IS_NPU_AVAILABLE:
        device = "npu"
    elif IS_MLU_AVAILABLE:
        device = "mlu"
    elif IS_XPU_AVAILABLE:
        device = "xpu"
    else:
        device = "cpu"

    return device


def is_nvidia_cuda_device(device: torch.types.Device | int | None) -> bool:
    """Return whether an explicit device uses NVIDIA CUDA rather than ROCm."""
    return device is not None and torch.device(device).type == "cuda" and torch.version.hip is None


def get_device_name() -> str:
    """Get real device name, e.g. A100, H100"""
    return get_torch_device().get_device_name()


def get_torch_device() -> Any:
    """Get torch attribute based on device type, e.g. torch.cuda or torch.npu"""
    device_name = get_device_type()

    try:
        return getattr(torch, device_name)
    except AttributeError:
        logger.warning(f"Device namespace '{device_name}' not found in torch, try to load 'torch.cuda'.")
        return torch.cuda


def get_device_id() -> int:
    """Get current device id based on device type."""
    return get_torch_device().current_device()


def is_caching_allocator_active() -> bool:
    """Whether ``record_stream`` can defer the free of an accelerator allocation.

    Only the native CUDA caching allocator keeps a block alive until the recording
    stream reaches it. Every other backend returns False so the caller keeps its
    host synchronize: NPU / MLU allocators, the async backend (its
    ``record_stream`` keeps no per-block stream-use list), and
    ``PYTORCH_NO_CUDA_MEMORY_CACHING`` (which makes ``record_stream`` a no-op).
    """
    if get_device_type() != "cuda":
        return False
    if os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", "0") not in ("0", ""):
        return False
    try:
        return get_torch_device().memory.get_allocator_backend() == "native"
    except Exception:
        return False


def get_allocator_config_info() -> dict[str, Any]:
    """Report the first nonempty allocator configuration in backend precedence order."""
    dev_type = get_device_type()
    if dev_type in ("cuda", "npu", "xpu", "mlu"):
        candidates = (f"PYTORCH_{dev_type.upper()}_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    else:
        candidates = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_NPU_ALLOC_CONF")

    source = next((key for key in candidates if os.environ.get(key, "").strip()), None)
    raw = os.environ[source].strip() if source else ""
    return {
        "env_var": source,
        "raw": raw or None,
        "expandable_segments": "expandable_segments:true" in raw.lower().replace(" ", "").split(","),
        "caching_active": is_caching_allocator_active() if dev_type == "cuda" else True,
    }


def normalize_cuda_device(device: torch.types.Device | int | None = None) -> torch.device | None:
    """Resolve a PyTorch CUDA/ROCm device, or return ``None`` off that device namespace."""
    if not IS_CUDA_AVAILABLE:
        return None
    device_type = get_device_type()
    if device is None:
        resolved = torch.device(device_type, get_device_id())
    elif isinstance(device, int):
        resolved = torch.device(device_type, device)
    else:
        resolved = torch.device(device)
    return resolved if resolved.type == device_type else None


def is_moe_kernel_supported(device: torch.device | str) -> bool:
    """Return True if ``device`` is one of the supported accelerator types (CUDA/MLU)."""
    device_type = getattr(device, "type", device)
    return str(device_type) in MOE_TRITON_DEVICE_TYPES


def get_dist_comm_backend() -> str:
    """Return distributed communication backend type based on device type."""
    if IS_CUDA_AVAILABLE:
        return "nccl"
    elif IS_NPU_AVAILABLE:
        return "hccl"
    elif IS_MLU_AVAILABLE:
        return "cncl"
    elif IS_XPU_AVAILABLE:
        return "xccl"
    else:
        raise RuntimeError(f"No available distributed communication backend found on device type {get_device_type()}.")


def synchronize() -> None:
    """Execute torch synchronize operation."""
    get_torch_device().synchronize()


def stream_synchronize() -> None:
    """Execute device stream synchronize operation."""
    if IS_CUDA_AVAILABLE:
        torch.cuda.current_stream().synchronize()
    elif IS_NPU_AVAILABLE:
        torch.npu.current_stream().synchronize()
    elif IS_MLU_AVAILABLE:
        torch.mlu.current_stream().synchronize()
    elif IS_XPU_AVAILABLE:
        torch.xpu.current_stream().synchronize()
    else:
        synchronize()


def empty_cache() -> None:
    """Release unused accelerator cache when the active device supports it."""
    device = get_torch_device()
    if hasattr(device, "empty_cache"):
        device.empty_cache()


def reset_peak_memory_stats(device_mod: Any = None) -> None:
    """Reset peak accelerator memory statistics when supported by the active device."""
    dev = get_torch_device() if device_mod is None else device_mod
    reset_fn = getattr(dev, "reset_peak_memory_stats", None)
    if callable(reset_fn):
        try:
            reset_fn()
        except Exception:
            pass


def get_device_mem_info(device_mod: Any = None) -> tuple[int, int] | None:
    """Return driver-reported (free, total) bytes, or None when unavailable."""
    if device_mod is None and get_device_type() == "cpu":
        return None
    dev = get_torch_device() if device_mod is None else device_mod
    mem_get_info = getattr(dev, "mem_get_info", None)
    if not callable(mem_get_info):
        return None
    try:
        free, total = mem_get_info()
        return (int(free), int(total)) if int(total) > 0 else None
    except Exception:
        return None


def get_device_total_memory_bytes(device_mod: Any = None) -> int:
    """Return total physical memory in bytes for the active accelerator, or 0 if unavailable."""
    dev = get_torch_device() if device_mod is None else device_mod
    get_props = getattr(dev, "get_device_properties", None)
    if not callable(get_props):
        return 0
    try:
        current_dev_fn = getattr(dev, "current_device", None)
        idx = current_dev_fn() if callable(current_dev_fn) else 0
        props = get_props(idx)
        total_memory = getattr(props, "total_memory", 0)
        return int(total_memory) if total_memory and total_memory > 0 else 0
    except Exception:
        return 0


def set_device(device: torch.types.Device) -> None:
    """Execute set device operation."""
    get_torch_device().set_device(device)


def get_device_rng_state() -> Any:
    """Snapshot the accelerator's default RNG state, or ``None`` if unsupported.

    ``torch.get_rng_state()`` only covers the CPU generator, while diffusion
    condition models draw noise and timesteps from the device default RNG. A
    checkpoint that restores only the CPU state therefore resumes a different
    device random stream than an uninterrupted run.

    The accelerator namespaces differ (``torch.cuda`` / ``torch.npu`` /
    ``torch.mlu``), and a namespace may not expose the accessor at all, so this
    returns ``None`` rather than failing the checkpoint.
    """
    if get_device_type() == "cpu":
        return torch.get_rng_state()

    getter = getattr(get_torch_device(), "get_rng_state", None)
    if getter is None:
        logger.warning(f"Device RNG state is not available on {get_device_type()}; checkpoint will not restore it.")
        return None
    return getter()


def set_device_rng_state(state: Any) -> None:
    """Restore a snapshot produced by :func:`get_device_rng_state`."""
    if state is None:
        return

    if get_device_type() == "cpu":
        torch.set_rng_state(state)
        return

    setter = getattr(get_torch_device(), "set_rng_state", None)
    if setter is None:
        logger.warning(f"Device RNG state cannot be restored on {get_device_type()}; ignoring the snapshot.")
        return
    setter(state)


def is_nccl_backend(backend: str | None = None) -> bool:
    """Check if the distributed communication backend is NCCL."""
    return (backend or get_dist_comm_backend()) == "nccl"


def is_hccl_backend() -> bool:
    """Check if the distributed communication backend is HCCL."""
    return get_dist_comm_backend() == "hccl"


def is_cncl_backend() -> bool:
    """Check if the distributed communication backend is CNCL."""
    return get_dist_comm_backend() == "cncl"


def get_gpu_compute_capability(device: torch.types.Device | int | None = None) -> int:
    """Return the compute capability as an integer (e.g. 70, 80, 90), or 0 if no GPU."""
    if not IS_CUDA_AVAILABLE:
        return 0
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def is_sm90_or_above() -> bool:
    """Check if the current CUDA device has SM90+ capability."""
    return get_gpu_compute_capability() >= 90


@cache
def _get_rocm_gcn_arch(device_index: int) -> str:
    return torch.cuda.get_device_properties(device_index).gcnArchName.split(":")[0]


def get_rocm_gcn_arch(device: torch.types.Device | int | None = None) -> str | None:
    """Return the cached AMD GPU architecture (e.g. ``"gfx950"``), or ``None`` off ROCm."""
    if torch.version.hip is None:
        return None
    resolved = normalize_cuda_device(device)
    if resolved is None:
        return None
    return _get_rocm_gcn_arch(resolved.index if resolved.index is not None else get_device_id())


def create_stream(device=None, priority: int = 0) -> Any:
    """Create a device stream (CUDA/NPU-agnostic)."""
    device_type = get_device_type()
    device_api = get_torch_device()
    if device_type == "cpu":
        return device_api.Stream()
    kwargs = {}
    if device is not None:
        kwargs["device"] = device
    if priority:
        kwargs["priority"] = priority
    return device_api.Stream(**kwargs)


def create_event(enable_timing: bool = False, blocking: bool = False) -> Any:
    """Create a device event (CUDA/NPU-agnostic)."""
    device_api = get_torch_device()
    if get_device_type() == "cpu":
        return device_api.Event()
    return device_api.Event(enable_timing=enable_timing, blocking=blocking)


def get_current_stream(device=None) -> Any:
    """Get the current device stream."""
    if device is None:
        return get_torch_device().current_stream()
    return get_torch_device().current_stream(device=device)


def switch_to_stream(stream: Any) -> Any:
    """Set the given stream as the current compute stream; returns the previous stream."""
    return get_torch_device().set_stream(stream)


def switch_to_specified_stream(stream: Any) -> Any:
    """Context manager to switch to a specified device stream."""
    return get_torch_device().stream(stream)


def get_compute_units():
    """
    Returns the number of streaming multiprocessors (SMs) or equivalent compute units
    for the available accelerator. Assigns the value to NUM_SMS.
    """
    NUM_SMS = None
    device_type = getattr(torch.accelerator.current_accelerator(), "type", "cpu")

    # Use match/case for device-specific logic (Python 3.10+)
    match device_type:
        case "cuda" | "npu":
            # An NPU publishes the same counter as CUDA: one entry per AI core.
            device_properties = getattr(torch, device_type).get_device_properties(0)
            NUM_SMS = device_properties.multi_processor_count
        case "xpu":
            device_properties = torch.xpu.get_device_properties(0)
            NUM_SMS = device_properties.max_compute_units
        case "mlu":
            device_properties = torch.mlu.get_device_properties(0)
            NUM_SMS = device_properties.multi_processor_count
        case _:
            print("No CUDA, NPU, XPU, or MLU device available. Using CPU.")
            # For CPU, you might want to use the number of CPU cores
            NUM_SMS = torch.get_num_threads()

    return NUM_SMS
