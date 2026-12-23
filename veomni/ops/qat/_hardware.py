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

"""Hardware checks shared by the low-precision rows and quantizer facades.

FP8 quantizers run the TileLang kernels on SM90+ NVIDIA GPUs and the Triton
kernels on AMD gfx942/gfx950 and Ascend 950. All use the same reference. The
FP4 quantizer exists only in TileLang and stays NVIDIA-only.
"""

from __future__ import annotations

from enum import IntEnum

import torch
from torch import nn

from ...utils.device import IS_NPU_AVAILABLE, get_gpu_compute_capability, get_rocm_gcn_arch, normalize_cuda_device
from ...utils.import_utils import is_package_available
from ..platform import (
    NVIDIA_SM90_PLUS,
    NVIDIA_SM100_PLUS,
    ROCM_GFX942_GFX950,
    Ascend950Requirement,
    GpuKernelRequirement,
)


TRITON_FP8_ARCHS = ROCM_GFX942_GFX950.architectures
FP8_QUANTIZER_GPUS = "an SM90 or later NVIDIA CUDA GPU, an AMD ROCm gfx942/gfx950 GPU or an Ascend 950 NPU"


_TORCHAO_ROW = "torchao"
_TORCHAO_FIELDS = (
    ("linear", "linear_implementation"),
    ("gated_mlp", "gated_mlp_implementation"),
)


def _torchao_pair(dtype: str, emulated: bool | None) -> tuple[str, bool]:
    from ..torchao import default_emulated

    return dtype, default_emulated(dtype) if emulated is None else bool(emulated)


def _torchao_configs_for_selection(value) -> list[tuple[str, bool]]:
    """Collect ``(dtype, emulated)`` pairs reachable for ``torchao`` under one selection.

    Each override's ``site`` is a regex; for a concrete site, only the matching
    rules apply in order. Without concrete site names, track every reachable
    ``(is_torchao, dtype, emulated)`` state across ordered subsets of overrides
    so chained overrides (e.g. one rule setting ``name='torchao'`` and a later
    rule setting ``kwargs={'dtype': 'fp8'}``) are accounted for.
    """
    base_name = getattr(value, "name", value)
    base_kwargs = dict(getattr(value, "kwargs", {}) or {})
    states: set[tuple[str | None, str, bool | None]] = {
        (base_name, base_kwargs.get("dtype", "nvfp4"), base_kwargs.get("emulated"))
    }
    for rule in getattr(value, "overrides", ()) or ():
        rule_kwargs = rule.kwargs or {}
        next_states = set(states)
        for name, dtype, emulated in states:
            if rule.name is not None and name is not None and rule.name != name:
                next_states.add((rule.name, rule_kwargs.get("dtype", "nvfp4"), rule_kwargs.get("emulated")))
            else:
                next_states.add(
                    (
                        rule.name if rule.name is not None else name,
                        rule_kwargs.get("dtype", dtype),
                        rule_kwargs.get("emulated", emulated),
                    )
                )
        states = next_states
    return [_torchao_pair(dtype, emulated) for name, dtype, emulated in states if name == _TORCHAO_ROW]


def _bound_torchao_configs(model) -> tuple[bool, list[tuple[str, bool]]]:
    """Inspect concrete ``VeomniOp`` handles bound on ``model`` for ``linear`` / ``gated_mlp``."""
    if not isinstance(model, nn.Module):
        return False, []
    from ..registry import VeomniOp

    tracked_ops = {op for op, _ in _TORCHAO_FIELDS}
    has_bound_ops = False
    found: list[tuple[str, bool]] = []
    for module in model.modules():
        for attr in vars(module).values():
            if isinstance(attr, VeomniOp):
                has_bound_ops = True
                if attr.op in tracked_ops and attr.impl == _TORCHAO_ROW:
                    found.append(_torchao_pair(attr.kwargs.get("dtype", "nvfp4"), attr.kwargs.get("emulated")))
    return has_bound_ops, found


def _iter_torchao_configs(config) -> list[tuple[str, bool]]:
    """Collect ``(dtype, emulated)`` pairs reachable for ``torchao`` across ``config`` and sub-configs."""
    found: list[tuple[str, bool]] = []
    if config is None:
        return found

    ops = getattr(config, "ops_config", None)
    if ops is not None:
        for _op, field in _TORCHAO_FIELDS:
            found.extend(_torchao_configs_for_selection(getattr(ops, field, None)))

    for name in getattr(config, "sub_configs", {}) or {}:
        child = getattr(config, name, None)
        if child is not None:
            found.extend(_iter_torchao_configs(child))
    return found


def _model_torchao_configs(model: nn.Module) -> list[tuple[str, bool]]:
    """Collect ``torchao`` ``(dtype, emulated)`` pairs for ``model``.

    On a concrete model that binds ``VeomniOp`` handles, inspect only those
    resolved handles so unmatched overrides or op families the model never
    binds (such as ``linear_implementation`` on Gemma3) do not falsely fail
    hardware checks. Fall back to reachable-state config inspection when no
    handles are bound on ``model``.
    """
    has_bound_ops, found = _bound_torchao_configs(model)
    if has_bound_ops:
        return found
    return _iter_torchao_configs(getattr(model, "config", None))


def _native_bf16_qat_selections(model: nn.Module) -> set[str]:
    """Selected torchao rows on ``model``'s bound handles or config tree, child configs included."""
    return {_TORCHAO_ROW} if _model_torchao_configs(model) else set()


def reject_qat_without_native_bf16(model: nn.Module) -> None:
    """Refuse unsupported hardware for selected torchao low-precision rows.

    * Native FP8 (``dtype="fp8"``, ``emulated=False``) requires NVIDIA CUDA SM89+
      (Ada, Hopper, Blackwell; ROCm is unsupported).
    * Native MXFP8 requires NVIDIA CUDA SM100+ for block-scaled GEMMs.
    * Emulated FP4/FP8 rows require a CUDA device with native BF16 support
      (SM80 or newer) during distributed training.

    A training-path precondition rather than a row ``requirement``: emulated rows
    also run on CPU for op-level tests.
    """
    configs = _model_torchao_configs(model)
    if not configs:
        return
    from ...utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability

    cc = get_gpu_compute_capability()
    if ("mxfp8", False) in configs and (torch.version.hip is not None or cc < NVIDIA_SM100_PLUS.min_cc):
        raise RuntimeError("Native MXFP8 (dtype='mxfp8', emulated=False) requires an NVIDIA CUDA SM100+ device.")
    if ("fp8", False) in configs and (torch.version.hip is not None or cc < 89):
        raise RuntimeError(
            "torchao native float8 (dtype='fp8', emulated=False) requires an NVIDIA CUDA SM89 or newer "
            "device; this host cannot run native float8 GEMMs."
        )
    if IS_CUDA_AVAILABLE and cc < 80:
        raise RuntimeError(
            "torchao low-precision rows require a CUDA device with native BF16 support (SM80 or newer); "
            "this host reports an older compute capability."
        )


class FP8CastMode(IntEnum):
    """How the Triton quantizers produce E4M3FN values on a given device."""

    NATIVE = 0
    FNUZ = 1
    BITCAST = 2


def get_fp8_cast_mode(device: torch.device) -> FP8CastMode:
    """Select the E4M3FN conversion for a validated Triton FP8 device."""
    if device.type == "npu":
        # Triton-Ascend can fold consecutive FP32 -> FP8 -> FP32 casts away.
        return FP8CastMode.BITCAST
    if get_rocm_gcn_arch(device) == "gfx942":
        return FP8CastMode.FNUZ
    return FP8CastMode.NATIVE


def quantizer_backend(device: torch.types.Device | int | None = None) -> str | None:
    """Return the FP8 backend for ``device``, or ``None`` when that device is unsupported."""
    if IS_NPU_AVAILABLE and (device is None or isinstance(device, int) or torch.device(device).type == "npu"):
        return "triton" if Ascend950Requirement().matches() else None
    device = normalize_cuda_device(device)
    if device is None:
        return None
    if torch.version.hip is not None:
        return "triton" if get_rocm_gcn_arch(device) in TRITON_FP8_ARCHS else None
    if get_gpu_compute_capability(device) >= 90:
        return "tilelang"
    return None


def require_tilelang_sm90(device: torch.types.Device | int | None = None) -> None:
    """Reject unsupported hardware before importing the TileLang quantizers."""
    if quantizer_backend(device) != "tilelang":
        raise RuntimeError("QAT TileLang quantizers require an SM90 or later NVIDIA CUDA GPU")


def fp8_quantizer_backend(device: torch.types.Device | int | None = None) -> str:
    """Return the FP8 quantizer backend for this device, rejecting unsupported hardware first."""
    backend = quantizer_backend(device)
    if backend is None:
        raise RuntimeError(f"QAT FP8 quantizers require {FP8_QUANTIZER_GPUS}")
    return backend


class Fp8QuantizerRequirement(GpuKernelRequirement):
    """GPU and package requirement for the device-selected FP8 quantizer."""

    def matches(self) -> bool:
        """Return whether both the GPU and its selected quantizer package are available."""
        if not super().matches():
            return False
        backend = quantizer_backend()
        return backend is not None and is_package_available("tilelang" if backend == "tilelang" else "triton")

    def check(self) -> None:
        """Raise when the GPU or its selected quantizer package is unavailable."""
        if not GpuKernelRequirement.matches(self):
            supported = ", ".join(platform.describe() for platform in self.platforms)
            raise RuntimeError(f"GpuKernelRequirement is not satisfied (requires one of: {supported})")
        backend = fp8_quantizer_backend()
        package = "tilelang" if backend == "tilelang" else "triton"
        if not is_package_available(package):
            raise RuntimeError(f"QAT FP8 quantization on backend {backend!r} requires package {package!r}")


FP8_QUANTIZER_REQUIREMENT = Fp8QuantizerRequirement(platforms=(NVIDIA_SM90_PLUS, ROCM_GFX942_GFX950))
