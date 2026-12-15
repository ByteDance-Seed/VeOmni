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

"""Native structured JSON telemetry sink and zero-collective crash snapshot writer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections import deque
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Dict, Iterable, List, Optional, Tuple, Union

import psutil
import torch
import torch.distributed as dist
import torch.nn as nn

from veomni.ops.registry import VeomniOp
from veomni.utils import count_flops, logging
from veomni.utils.device import (
    get_device_name,
    get_device_type,
    get_torch_device,
    synchronize,
)

from .base import Callback, TrainerState


try:
    from veomni.utils.device import get_device_mem_info
except ImportError:
    get_device_mem_info = None  # type: ignore[assignment]

try:
    from veomni.utils.device import get_allocator_config_info
except ImportError:
    get_allocator_config_info = None  # type: ignore[assignment]

try:
    from veomni.utils.triton_metrics import maybe_install_triton_hooks
except ImportError:
    maybe_install_triton_hooks = None  # type: ignore[assignment]

try:
    from torch.distributed.tensor import DTensor as _DTensor
except ImportError:
    try:
        from torch.distributed._tensor import DTensor as _DTensor  # type: ignore[no-redef]
    except ImportError:
        _DTensor = None  # type: ignore[assignment]


logger = logging.get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DIAG_CHUNK_SIZE = 16_777_216
_MODALITIES: Tuple[str, ...] = ("vision", "audio", "connector", "language")
_MODALITY_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(_MODALITIES)}
_MAX_UNTRACKED_HASH_BYTES = 1024 * 1024
_MAX_DIRTY_FILES = 50
_MAX_SPIKE_STEPS_SUMMARY = 50

_ENV_EXACT_ALLOWLIST = frozenset(
    {
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "CUBLAS_WORKSPACE_CONFIG",
        "OMP_NUM_THREADS",
        "PYTHONHASHSEED",
        "TOKENIZERS_PARALLELISM",
        "CUDA_LAUNCH_BLOCKING",
    }
)
_ENV_PREFIX_ALLOWLIST: Tuple[str, ...] = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_NPU_ALLOC_CONF",
    "PYTORCH_NO_",
    "NCCL_",
    "TORCH_NCCL_",
    "HCCL_",
    "CNCL_",
    "TRITON_",
    "TORCHINDUCTOR_",
    "TORCH_COMPILE_",
    "VEOMNI_",
    "FLASH_ATTENTION_",
)
_ENV_SECRET_DENYLIST: Tuple[str, ...] = (
    "TOKEN",
    "KEY",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "AUTH",
    "CREDENTIAL",
    "COOKIE",
    "BEARER",
    "WEBHOOK",
)

_CORE_TRAINING_SCALARS = frozenset(
    {
        "total_loss",
        "grad_norm",
        "lr",
        "mfu",
        "mfu(%)",
        "flops_achieved(T)",
        "tflops_per_gpu",
        "step_time(s)",
        "avg_effective_len",
        "avg_sample_seq_len",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(val: Any) -> Optional[float]:
    """Convert numeric/scalar tensor to finite Python float, or None if missing/non-finite."""
    if val is None or isinstance(val, bool):
        return None
    try:
        if isinstance(val, torch.Tensor):
            if val.device.type != "cpu":
                val = val.detach().float().item()
            else:
                val = float(val.detach().item())
        else:
            val = float(val)
    except Exception:
        return None
    return val if math.isfinite(val) else None


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    """Convert numeric scalar to int, returning `default` if missing or non-finite."""
    fval = _safe_float(val)
    if fval is None:
        return default
    return int(round(fval))


def _raw_float(val: Any) -> float:
    """Convert numeric/scalar to float preserving NaN/Inf for finiteness checks."""
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        if isinstance(val, torch.Tensor):
            return float(val.detach().item())
        return float(val)
    except Exception:
        return float("nan")


def _lookup_metric(mapping: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _read_dynamo_frames_ok() -> int:
    dynamo_mod = sys.modules.get("torch._dynamo")
    if dynamo_mod is None:
        return 0
    try:
        utils_mod = getattr(dynamo_mod, "utils", None)
        counters = getattr(utils_mod, "counters", None)
        if counters is not None:
            return int(counters["frames"]["ok"])
    except Exception:
        pass
    return 0


def _git_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _detect_git_commit(repo_root: Optional[Path] = None) -> Optional[str]:
    root = repo_root if repo_root is not None else _REPO_ROOT
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            env=_git_env(),
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            return commit or None
    except Exception:
        pass
    return None


def _detect_git_provenance(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect repository-rooted git HEAD, dirty status, untracked files, and diff SHA-1."""
    root = repo_root if repo_root is not None else _REPO_ROOT
    commit = _detect_git_commit(root)
    result: Dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": False,
        "git_dirty_count": 0,
        "git_dirty_files": [],
        "git_diff_sha1": None,
    }
    try:
        status_proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "core.quotePath=false",
                "status",
                "--porcelain=v1",
                "--untracked-files=normal",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            env=_git_env(),
        )
        if status_proc.returncode != 0:
            return result

        dirty_files: List[str] = []
        untracked_files: List[str] = []
        for line in status_proc.stdout.splitlines():
            if len(line) < 4:
                continue
            status_xy = line[:2]
            rel_path = line[3:]
            if " -> " in rel_path and ("R" in status_xy or "C" in status_xy):
                rel_path = rel_path.split(" -> ", 1)[1]
            if len(rel_path) >= 2 and rel_path[0] == '"' and rel_path[-1] == '"':
                rel_path = rel_path[1:-1]
            dirty_files.append(rel_path)
            if status_xy == "??":
                untracked_files.append(rel_path)

        result["git_dirty"] = bool(dirty_files)
        result["git_dirty_count"] = len(dirty_files)
        result["git_dirty_files"] = dirty_files[:_MAX_DIRTY_FILES]

        if not dirty_files:
            return result

        hasher = hashlib.sha1()
        diff_proc = subprocess.run(
            ["git", "-C", str(root), "diff", "HEAD", "--binary"],
            capture_output=True,
            timeout=2.0,
            check=False,
            env=_git_env(),
        )
        if diff_proc.returncode == 0:
            hasher.update(diff_proc.stdout)
        else:
            for extra_args in (["diff", "--cached", "--binary"], ["diff", "--binary"]):
                fallback_proc = subprocess.run(
                    ["git", "-C", str(root), *extra_args],
                    capture_output=True,
                    timeout=2.0,
                    check=False,
                    env=_git_env(),
                )
                if fallback_proc.returncode == 0:
                    hasher.update(fallback_proc.stdout)

        for rel_path in sorted(untracked_files)[:_MAX_DIRTY_FILES]:
            fpath = root / rel_path
            try:
                if fpath.is_file() and fpath.stat().st_size <= _MAX_UNTRACKED_HASH_BYTES:
                    hasher.update(f"\0untracked:{rel_path}\0".encode("utf-8"))
                    hasher.update(fpath.read_bytes())
            except OSError:
                continue

        result["git_diff_sha1"] = hasher.hexdigest()[:12]
    except Exception:
        pass
    return result


def _collect_env_snapshot(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Capture allowlisted runtime/allocator/comm env vars while stripping any secret-like names."""
    source = os.environ if environ is None else environ
    snapshot: Dict[str, str] = {}
    for key in sorted(source.keys()):
        upper = key.upper()
        is_exact = key in _ENV_EXACT_ALLOWLIST
        is_prefixed = any(key.startswith(prefix) for prefix in _ENV_PREFIX_ALLOWLIST)
        if not (is_exact or is_prefixed):
            continue
        if key != "TOKENIZERS_PARALLELISM" and any(deny in upper for deny in _ENV_SECRET_DENYLIST):
            continue
        val = str(source[key])
        snapshot[key] = val[:512]
    return snapshot


def _get_device_mem_info_safe(device_mod: Any = None) -> Optional[Tuple[int, int]]:
    """Query `(free_bytes, total_bytes)` from driver memory info without stream synchronization."""
    if get_device_mem_info is not None:
        try:
            return get_device_mem_info(device_mod)
        except Exception:
            pass
    if device_mod is None and get_device_type() == "cpu":
        return None
    dev = get_torch_device() if device_mod is None else device_mod
    mem_info_fn = getattr(dev, "mem_get_info", None)
    if not callable(mem_info_fn):
        return None
    try:
        free_b, total_b = mem_info_fn()
        if total_b and int(total_b) > 0:
            return int(free_b), int(total_b)
    except Exception:
        pass
    return None


def _get_allocator_config_info_safe() -> Dict[str, Any]:
    """Return active caching-allocator env configuration across device backends."""
    if get_allocator_config_info is not None:
        try:
            info = get_allocator_config_info()
            if isinstance(info, dict):
                return info
        except Exception:
            pass

    dev_type = get_device_type()
    if dev_type == "cpu":
        candidates: Tuple[str, ...] = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_NPU_ALLOC_CONF")
    else:
        candidates = (f"PYTORCH_{dev_type.upper()}_ALLOC_CONF", "PYTORCH_ALLOC_CONF")

    source_var: Optional[str] = None
    raw_conf = ""
    for var in candidates:
        val = os.environ.get(var, "").strip()
        if val:
            source_var = var
            raw_conf = val
            break

    tokens = [tok.strip().lower().replace(" ", "") for tok in raw_conf.split(",") if tok.strip()]
    expandable = any(tok == "expandable_segments:true" for tok in tokens)
    caching_disabled = os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", "0") not in ("0", "")
    return {
        "env_var": source_var,
        "raw": raw_conf or None,
        "expandable_segments": expandable,
        "caching_active": not caching_disabled,
    }


def _detect_accelerator_runtime_version() -> Optional[str]:
    torch_ver_mod = getattr(torch, "version", None)
    dev_type = get_device_type()
    accel_version = getattr(torch_ver_mod, "hip", None) or getattr(torch_ver_mod, "cann", None)
    if accel_version is None and torch_ver_mod is not None and dev_type != "cpu":
        accel_version = getattr(torch_ver_mod, dev_type, None)
    if accel_version is None and dev_type == "npu":
        dev_mod = get_torch_device()
        if hasattr(dev_mod, "cann_version"):
            try:
                accel_version = dev_mod.cann_version()
            except Exception:
                accel_version = None
    return str(accel_version) if accel_version is not None else None


def _detect_hardware_device_name() -> str:
    dev_type = get_device_type()
    hw_name = get_device_name()
    if dev_type != "cpu":
        dev_mod = get_torch_device()
        if hasattr(dev_mod, "get_device_name"):
            try:
                if not hasattr(dev_mod, "is_available") or dev_mod.is_available():
                    hw_name = str(dev_mod.get_device_name())
            except Exception:
                pass
    return str(hw_name)


def _detect_vram_total_gb() -> Optional[float]:
    if get_device_type() == "cpu":
        return None
    dev_mod = get_torch_device()
    try:
        if hasattr(dev_mod, "is_available") and not dev_mod.is_available():
            return None
        current_idx = dev_mod.current_device() if hasattr(dev_mod, "current_device") else 0
        if hasattr(dev_mod, "get_device_properties"):
            props = dev_mod.get_device_properties(current_idx)
            total_mem = getattr(props, "total_memory", None)
            if total_mem is not None and total_mem > 0:
                return float(total_mem) / (1024**3)
    except Exception:
        pass
    return None


class AdaptiveRobustSpikeDetector:
    """Zero-GPU-overhead adaptive median/MAD spike detector for micro (10-30 step) and long runs."""

    _MAD_TO_STD = 1.4826

    def __init__(
        self,
        *,
        mode: str = "log",
        window_size: int = 128,
        min_window_size: int = 4,
        gap_steps: int = 3,
        max_step_gap: int = 5,
        z_threshold: float = 4.0,
        min_ratio: float = 2.0,
        min_rel_jump: float = 0.20,
        scale_floor: float = 0.05,
    ) -> None:
        if mode not in ("log", "linear_rel"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'log' or 'linear_rel'.")
        self.mode = mode
        self.window_size = window_size
        self.min_window_size = min_window_size
        self.gap_steps = gap_steps
        self.max_step_gap = max_step_gap
        self.z_threshold = z_threshold
        self.min_ratio = min_ratio
        self.min_rel_jump = min_rel_jump
        self.scale_floor = scale_floor
        self._history: deque[float] = deque(maxlen=window_size + gap_steps)
        self._last_valid_step: Optional[int] = None
        self._consecutive_spikes: int = 0

    def reset(self) -> None:
        self._history.clear()
        self._last_valid_step = None
        self._consecutive_spikes = 0

    def update(self, step: int, value: Optional[float]) -> Tuple[bool, Optional[float]]:
        if value is None or isinstance(value, bool) or not math.isfinite(value):
            return False, None
        if self.mode == "log" and value <= 0.0:
            return False, None

        if self._last_valid_step is not None:
            delta_step = step - self._last_valid_step
            if delta_step <= 0 or delta_step > self.max_step_gap:
                self._history.clear()
                self._consecutive_spikes = 0
        self._last_valid_step = step

        x = math.log(value) if self.mode == "log" else float(value)
        h_len = len(self._history)
        eff_gap = 0 if h_len < 12 else (1 if h_len < 32 else self.gap_steps)
        ref_end = h_len - eff_gap

        is_spike = False
        z_score: Optional[float] = None
        append_val = x

        if ref_end >= self.min_window_size:
            ref = list(self._history)[:ref_end]
            center = statistics.median(ref)
            mad = statistics.median(abs(v - center) for v in ref)
            floor = self.scale_floor if self.mode == "log" else max(1e-4, 0.02 * abs(center))
            scale = max(self._MAD_TO_STD * mad, floor)
            diff = x - center
            z_score = diff / scale

            if self.mode == "log":
                ratio = math.exp(min(diff, 50.0))
                is_spike = (z_score >= self.z_threshold and ratio >= self.min_ratio) or (
                    len(ref) < 8 and z_score >= 2.5 and ratio >= 4.0
                )
            else:
                rel_jump = diff / max(abs(center), 1e-4)
                is_spike = diff > 0.0 and z_score >= self.z_threshold and rel_jump >= self.min_rel_jump

            if is_spike:
                self._consecutive_spikes += 1
                if self._consecutive_spikes < 3:
                    append_val = center + self.z_threshold * scale
            else:
                self._consecutive_spikes = 0

        self._history.append(append_val)
        return is_spike, z_score


def _unwrap_trainer_core(trainer: Any) -> Any:
    if trainer is None:
        return None
    base = trainer.__dict__.get("base") if hasattr(trainer, "__dict__") else None
    return base if base is not None else trainer


def _resolve_model_obj(trainer: Any) -> Any:
    core = _unwrap_trainer_core(trainer)
    for owner in (trainer, core):
        if owner is None:
            continue
        try:
            model_obj = getattr(owner, "model", None)
        except Exception:
            model_obj = None
        if model_obj is not None:
            return model_obj
    return None


def _iter_trainer_nn_modules(trainer: Any) -> List[Tuple[str, nn.Module]]:
    """Collect root nn.Modules owned by a trainer or runtime without materializing weights."""
    roots: List[Tuple[str, nn.Module]] = []
    seen_ids: set[int] = set()

    def _add(prefix: str, obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, nn.Module):
            if id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                roots.append((prefix, obj))
            return
        module_runtimes = getattr(obj, "module_runtimes", None)
        if isinstance(module_runtimes, dict):
            for mod_name, rt in module_runtimes.items():
                inner = getattr(rt, "model", None)
                if isinstance(inner, nn.Module) and id(inner) not in seen_ids:
                    seen_ids.add(id(inner))
                    roots.append((str(mod_name), inner))
        inner_model = getattr(obj, "model", None)
        if isinstance(inner_model, nn.Module) and id(inner_model) not in seen_ids:
            seen_ids.add(id(inner_model))
            roots.append((prefix, inner_model))

    core = _unwrap_trainer_core(trainer)
    if hasattr(trainer, "__dict__") and "policy_model" in trainer.__dict__:
        _add("policy", trainer.__dict__["policy_model"])
    try:
        model_obj = getattr(trainer, "model", None)
    except Exception:
        model_obj = None
    if model_obj is None and core is not trainer:
        try:
            model_obj = getattr(core, "model", None)
        except Exception:
            model_obj = None
    _add("", model_obj)
    return roots


def _resolve_model_config(trainer: Any) -> Any:
    core = _unwrap_trainer_core(trainer)
    for owner in (trainer, core):
        if owner is None:
            continue
        try:
            model_obj = getattr(owner, "model", None)
        except Exception:
            model_obj = None
        if model_obj is None:
            continue
        for attr in ("model_config", "config"):
            cfg = getattr(model_obj, attr, None)
            if cfg is not None:
                return cfg
    return None


def _count_parameters_safe(roots: Iterable[Tuple[str, nn.Module]]) -> Tuple[int, int]:
    """Count global total and trainable parameters safely (including DTensor without materializing)."""
    total_params = 0
    trainable_params = 0
    seen_params: set[int] = set()
    for _, root in roots:
        try:
            params_iter = root.parameters()
        except Exception:
            continue
        for param in params_iter:
            if id(param) in seen_params:
                continue
            seen_params.add(id(param))
            try:
                count = int(param.numel())
            except Exception:
                continue
            total_params += count
            if getattr(param, "requires_grad", False):
                trainable_params += count
    return total_params, trainable_params


def _classify_param_modality(fqn: str) -> str:
    """Classify a parameter FQN into one of ('vision', 'audio', 'connector', 'language')."""
    lower = fqn.lower()
    padded = f".{lower}."
    if (
        ".merger." in padded
        or ".deepstack_merger_list." in padded
        or ".multi_modal_projector." in padded
        or ".audio_tower.proj" in padded
        or ".aligner." in padded
        or lower.startswith(("connector.", "projector.", "merger."))
    ):
        return "connector"
    if ".visual." in padded or ".vision_tower." in padded or lower.startswith(("vision.", "visual.")):
        return "vision"
    if (
        ".audio_tower." in padded
        or ".talker." in padded
        or ".token2wav." in padded
        or lower.startswith(("audio.", "talker.", "token2wav."))
    ):
        return "audio"
    return "language"


def _is_dtensor(tensor: Any) -> bool:
    if _DTensor is not None and isinstance(tensor, _DTensor):
        return True
    placements = getattr(tensor, "placements", None)
    return (
        isinstance(placements, (tuple, list))
        and callable(getattr(tensor, "to_local", None))
        and getattr(tensor, "device_mesh", None) is not None
    )


def _to_local_tensor(tensor: Any) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    if _is_dtensor(tensor):
        try:
            local = tensor.to_local()
            return local if isinstance(local, torch.Tensor) else None
        except Exception:
            return None
    return tensor if isinstance(tensor, torch.Tensor) else None


def _rank_owns_unique_shard(param: Any, model: Optional[nn.Module], ps: Any) -> bool:
    """Return True on exactly one owner rank per unique parameter shard across HSDP/EP/DDP."""
    ep_rep_ids = getattr(model, "_ep_replicated_lora_param_ids", None) if model is not None else None
    if ep_rep_ids and id(param) in ep_rep_ids:
        if ps is not None and getattr(ps, "ep_enabled", False) and int(getattr(ps, "ep_rank", 0)) != 0:
            return False

    if _is_dtensor(param):
        mesh = param.device_mesh
        for dim_idx, placement in enumerate(param.placements):
            is_rep_fn = getattr(placement, "is_replicate", None)
            if callable(is_rep_fn) and is_rep_fn():
                if int(mesh.get_local_rank(dim_idx)) != 0:
                    return False
        return True

    spec = getattr(param, "spec_info", None)
    spec_placement = getattr(spec, "placement", None) if spec is not None else None
    is_shard_fn = getattr(spec_placement, "is_shard", None) if spec_placement is not None else None
    if callable(is_shard_fn) and is_shard_fn():
        if ps is not None and getattr(ps, "dp_enabled", False):
            return int(getattr(ps, "dp_rank", 0)) == 0
        return True

    return dist.get_rank() == 0 if dist.is_initialized() else True


def _iter_leaf_optimizers(optimizer: Any, _seen: Optional[set[int]] = None) -> Iterable[Any]:
    """Recursively yield leaf Optimizer instances across nested MultiOptimizer containers."""
    if optimizer is None:
        return
    if _seen is None:
        _seen = set()
    oid = id(optimizer)
    if oid in _seen:
        return
    _seen.add(oid)

    optimizers_dict = getattr(optimizer, "optimizers_dict", None)
    if isinstance(optimizers_dict, dict):
        for child in optimizers_dict.values():
            yield from _iter_leaf_optimizers(child, _seen)
        return

    optimizers = getattr(optimizer, "optimizers", None)
    if isinstance(optimizers, dict):
        for child in optimizers.values():
            yield from _iter_leaf_optimizers(child, _seen)
        return
    if isinstance(optimizers, (list, tuple)):
        for child in optimizers:
            yield from _iter_leaf_optimizers(child, _seen)
        return

    yield optimizer


def _resolve_param_optimizer_state(opt: Any, param: Any) -> Optional[Mapping[str, Any]]:
    """Resolve live optimizer moment dict, handling SwapAdamW zero-storage host offloading."""
    host_states = getattr(opt, "_host_states", None)
    is_offloaded = bool(getattr(opt, "state_offload", False))
    if is_offloaded and isinstance(host_states, Mapping) and param in host_states:
        return host_states[param]

    opt_state = getattr(opt, "state", None)
    p_state = opt_state.get(param) if isinstance(opt_state, Mapping) else None
    if isinstance(p_state, Mapping) and "exp_avg" in p_state and "exp_avg_sq" in p_state:
        exp_avg_local = _to_local_tensor(p_state.get("exp_avg"))
        try:
            storage_size = exp_avg_local.untyped_storage().size() if exp_avg_local is not None else 0
        except Exception:
            storage_size = 1
        if storage_size == 0 and isinstance(host_states, Mapping) and param in host_states:
            return host_states[param]
        return p_state

    if isinstance(host_states, Mapping) and param in host_states:
        return host_states[param]
    return p_state if isinstance(p_state, Mapping) else None


def _extract_veomni_op_info(op_handle: VeomniOp) -> Tuple[Optional[str], Dict[str, str]]:
    impl = getattr(op_handle, "impl_name", None) or getattr(op_handle, "impl", None) or "unknown"
    backend = getattr(op_handle, "backend", None)
    if backend is None:
        entry = getattr(op_handle, "_entry", None)
        if entry is not None:
            requires = getattr(entry, "requires", None)
            req = getattr(entry, "requirement", None)
            if requires:
                backend = ",".join(str(r) for r in requires)
            elif req is not None and getattr(req, "device", None):
                backend = str(req.device)
            else:
                backend = "torch"
        else:
            backend = str(impl)
    op_name = getattr(op_handle, "op", None)
    variant = getattr(op_handle, "variant", None)
    if op_name and variant:
        canonical_key: Optional[str] = f"{op_name}.{variant}" if variant != "default" else str(op_name)
    elif op_name:
        canonical_key = str(op_name)
    else:
        canonical_key = getattr(op_handle, "op_name", None)
    return canonical_key, {"impl": str(impl), "backend": str(backend)}


def _collect_ops_bound(roots: Iterable[Tuple[str, nn.Module]]) -> Dict[str, Dict[str, str]]:
    """Walk all modules and collect bound VeomniOp implementations, deduplicated cleanly."""
    ops_bound: Dict[str, Dict[str, str]] = {}
    for root_prefix, root in roots:
        try:
            named_mods = list(root.named_modules())
        except Exception:
            continue
        for mod_path, mod in named_mods:
            mod_dict = getattr(mod, "__dict__", {})
            for attr_name, attr_val in mod_dict.items():
                if not isinstance(attr_val, VeomniOp):
                    continue
                canonical_key, info = _extract_veomni_op_info(attr_val)
                key = canonical_key or attr_name
                if root_prefix and canonical_key is None:
                    key = f"{root_prefix}.{key}"
                existing = ops_bound.get(key)
                if existing is None:
                    ops_bound[key] = info
                elif existing != info:
                    scope = f"{root_prefix}.{mod_path}" if (root_prefix and mod_path) else (mod_path or root_prefix)
                    scoped_key = f"{scope}.{attr_name}" if scope else f"{key}@{attr_name}"
                    ops_bound[scoped_key] = info
    return ops_bound


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_distribution(values: List[float]) -> Optional[Dict[str, Optional[float]]]:
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    mean_val = statistics.fmean(clean)
    pstdev_val = statistics.pstdev(clean) if len(clean) > 1 else 0.0
    cv_val = (pstdev_val / abs(mean_val)) if mean_val != 0.0 else 0.0
    return {
        "p50": _safe_float(_percentile(clean, 50.0)),
        "p90": _safe_float(_percentile(clean, 90.0)),
        "p95": _safe_float(_percentile(clean, 95.0)),
        "mean": _safe_float(mean_val),
        "min": _safe_float(clean[0]),
        "max": _safe_float(clean[-1]),
        "cv": _safe_float(cv_val),
    }


def _clean_steady_pairs(
    all_records: List[Dict[str, Any]],
    steady_records: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Return consecutive steady-state record pairs that do not straddle any profiler_active step."""
    profiler_steps = {int(r["step"]) for r in all_records if r.get("profiler_active")}
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for rec_a, rec_b in zip(steady_records, steady_records[1:]):
        sa = int(rec_a["step"])
        sb = int(rec_b["step"])
        if sb <= sa:
            continue
        if any(sa < pstep < sb for pstep in profiler_steps):
            continue
        pairs.append((rec_a, rec_b))
    return pairs


def _compute_clean_steady_slope_mb_per_step(
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    extractor: Any,
) -> Optional[float]:
    delta_mib = 0.0
    delta_steps = 0
    for rec_a, rec_b in pairs:
        va = _safe_float(extractor(rec_a))
        vb = _safe_float(extractor(rec_b))
        if va is None or vb is None:
            continue
        delta_mib += (vb - va) * 1024.0
        delta_steps += int(rec_b["step"]) - int(rec_a["step"])
    if delta_steps <= 0:
        return None
    return _safe_float(round(delta_mib / delta_steps, 4))


def _compute_clean_steady_growth_gb(
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    steady_records: List[Dict[str, Any]],
    extractor: Any,
    *,
    steady_fallback_used: bool,
) -> Optional[float]:
    growth_gb = 0.0
    delta_steps = 0
    for rec_a, rec_b in pairs:
        va = _safe_float(extractor(rec_a))
        vb = _safe_float(extractor(rec_b))
        if va is None or vb is None:
            continue
        growth_gb += vb - va
        delta_steps += int(rec_b["step"]) - int(rec_a["step"])
    if delta_steps > 0:
        return _safe_float(growth_gb)
    if steady_fallback_used:
        vals = [v for r in steady_records if (v := _safe_float(extractor(r))) is not None]
        if len(vals) >= 2:
            return _safe_float(vals[-1] - vals[0])
    return None


def _extract_startup_timing_base(raw_st: Any) -> Tuple[Optional[Dict[str, Optional[float]]], Optional[float]]:
    """Normalize `state.startup_timing` (StartupTimer or dict) into manifest phase durations."""
    if raw_st is None:
        return None, None
    setup_start_perf: Optional[float] = None
    data: Optional[Mapping[str, Any]] = None
    if isinstance(raw_st, Mapping):
        data = raw_st
        setup_start_perf = _safe_float(raw_st.get("setup_start_perf"))
    else:
        setup_start_perf = _safe_float(getattr(raw_st, "setup_start_perf", None))
        to_dict_fn = getattr(raw_st, "to_dict", None)
        if callable(to_dict_fn):
            try:
                data = to_dict_fn(include_first_step=False)
            except TypeError:
                data = to_dict_fn()
        else:
            data = {
                k: getattr(raw_st, k, None)
                for k in ("dist_setup_s", "model_build_s", "dataloader_init_s", "ckpt_load_s")
            }

    if not isinstance(data, Mapping):
        return None, setup_start_perf

    base = {
        "dist_setup_s": _safe_float(data.get("dist_setup_s")),
        "model_build_s": _safe_float(data.get("model_build_s")),
        "dataloader_init_s": _safe_float(data.get("dataloader_init_s")),
        "ckpt_load_s": _safe_float(data.get("ckpt_load_s")),
    }
    return base, setup_start_perf


def summarize_micro_batch_metadata(micro_batch: Any) -> Optional[Dict[str, Any]]:
    """Extract pure host-side shape/dtype/sequence metadata from a micro-batch.

    Strictly avoids `.item()` / `.cpu()` / `.tolist()` on non-CPU tensors so an
    asynchronous accelerator OOM or kernel fault cannot trigger a secondary
    device synchronization failure during crash reporting.
    """
    if micro_batch is None:
        return None
    try:
        if isinstance(micro_batch, list):
            sample_summaries = []
            max_seq_len = 0
            for sample in micro_batch[:8]:
                if isinstance(sample, dict):
                    shapes = {}
                    for k, v in sample.items():
                        if isinstance(v, torch.Tensor):
                            shapes[str(k)] = {"shape": list(v.shape), "dtype": str(v.dtype)}
                            if k == "input_ids" and v.ndim >= 1 and v.shape[-1] > max_seq_len:
                                max_seq_len = int(v.shape[-1])
                    sample_summaries.append(shapes)
            return {
                "container": "list",
                "num_samples": len(micro_batch),
                "max_seq_len": max_seq_len if max_seq_len > 0 else None,
                "samples_preview": sample_summaries,
            }

        if not isinstance(micro_batch, dict):
            return {"container": type(micro_batch).__name__}

        tensors_info: Dict[str, Dict[str, Any]] = {}
        max_seq_len_val: Optional[int] = None
        cu_summary: Optional[Dict[str, Any]] = None

        for key, val in micro_batch.items():
            try:
                if isinstance(val, torch.Tensor):
                    shape_list = [int(dim) for dim in val.shape]
                    tensors_info[str(key)] = {
                        "shape": shape_list,
                        "dtype": str(val.dtype),
                        "device": str(val.device),
                    }
                    if key == "input_ids" and shape_list:
                        max_seq_len_val = max(max_seq_len_val or 0, int(shape_list[-1]))
                    if key in ("cu_seq_lens_q", "linear_attn_cu_seq_lens_q") and cu_summary is None:
                        num_seqs = max(0, int(shape_list[0]) - 1) if shape_list else 0
                        cu_info: Dict[str, Any] = {
                            "key": str(key),
                            "num_sequences": num_seqs,
                            "shape": shape_list,
                        }
                        if val.device.type == "cpu" and val.ndim == 1 and val.numel() >= 2:
                            seqlens = val[1:] - val[:-1]
                            seq_list = [int(x) for x in seqlens.tolist()]
                            cu_info["total_tokens"] = int(val[-1].item())
                            cu_info["max_seq_len"] = max(seq_list) if seq_list else 0
                            cu_info["min_seq_len"] = min(seq_list) if seq_list else 0
                            max_seq_len_val = cu_info["max_seq_len"]
                        cu_summary = cu_info
                elif isinstance(val, (int, float, str, bool)):
                    tensors_info[str(key)] = {"value": val}
                elif isinstance(val, list) and val and isinstance(val[0], torch.Tensor):
                    tensors_info[str(key)] = {
                        "list_len": len(val),
                        "first_shape": [int(d) for d in val[0].shape],
                        "dtype": str(val[0].dtype),
                    }
            except Exception:
                tensors_info[str(key)] = {"error": "unavailable"}

        return {
            "container": "dict",
            "tensors": tensors_info,
            "max_seq_len": max_seq_len_val,
            "cu_seq_lens_summary": cu_summary,
        }
    except Exception:
        return {"error": "failed_to_inspect_micro_batch"}


def _collect_local_device_memory_snapshot() -> Dict[str, Any]:
    """Read local-rank allocator & driver stats via veomni device abstraction with zero collectives."""
    snapshot: Dict[str, Any] = {
        "device_type": get_device_type(),
        "allocated_gb": None,
        "reserved_gb": None,
        "max_allocated_gb": None,
        "num_alloc_retries": None,
        "inactive_split_bytes": None,
        "device_used_gb": None,
        "non_pytorch_gb": None,
        "driver_free_gb": None,
        "inactive_split_peak_gb": None,
        "large_pool_reserved_gb": None,
        "small_pool_reserved_gb": None,
        "num_ooms": None,
        "allocator_conf": _get_allocator_config_info_safe(),
    }
    if get_device_type() == "cpu":
        return snapshot

    dev_mod = get_torch_device()
    try:
        if hasattr(dev_mod, "is_available") and not dev_mod.is_available():
            return snapshot
        cur_reserved_b: Optional[float] = None
        if hasattr(dev_mod, "memory_allocated"):
            snapshot["allocated_gb"] = _safe_float(dev_mod.memory_allocated() / (1024**3))
        if hasattr(dev_mod, "memory_reserved"):
            cur_reserved_b = float(dev_mod.memory_reserved())
            snapshot["reserved_gb"] = _safe_float(cur_reserved_b / (1024**3))
        if hasattr(dev_mod, "max_memory_allocated"):
            snapshot["max_allocated_gb"] = _safe_float(dev_mod.max_memory_allocated() / (1024**3))

        mem_info = _get_device_mem_info_safe(dev_mod)
        if mem_info is not None:
            free_b, total_b = mem_info
            used_b = max(0, total_b - free_b)
            snapshot["driver_free_gb"] = _safe_float(free_b / (1024**3))
            snapshot["device_used_gb"] = _safe_float(used_b / (1024**3))
            if cur_reserved_b is not None:
                snapshot["non_pytorch_gb"] = _safe_float(max(0.0, used_b - cur_reserved_b) / (1024**3))

        if hasattr(dev_mod, "memory_stats"):
            stats = dev_mod.memory_stats() or {}
            retries = stats.get("num_alloc_retries")
            if retries is not None:
                snapshot["num_alloc_retries"] = int(retries)
            inactive = stats.get("inactive_split_bytes.all.current", stats.get("inactive_split_bytes"))
            if inactive is not None:
                snapshot["inactive_split_bytes"] = int(inactive)
            inactive_peak = stats.get("inactive_split_bytes.all.peak")
            if inactive_peak is not None:
                snapshot["inactive_split_peak_gb"] = _safe_float(float(inactive_peak) / (1024**3))
            large_pool = stats.get("reserved_bytes.large_pool.current")
            if large_pool is not None:
                snapshot["large_pool_reserved_gb"] = _safe_float(float(large_pool) / (1024**3))
            small_pool = stats.get("reserved_bytes.small_pool.current")
            if small_pool is not None:
                snapshot["small_pool_reserved_gb"] = _safe_float(float(small_pool) / (1024**3))
            num_ooms = stats.get("num_ooms")
            if num_ooms is not None:
                snapshot["num_ooms"] = int(num_ooms)
    except Exception:
        pass
    return snapshot


def write_crash_snapshot(trainer: Any, exc: BaseException) -> Optional[str]:
    """Write `<output_dir>/crash_rank_<rank>.json` using strictly zero collectives.

    Never invokes `all_reduce`, `barrier`, or `synchronize`, so a single-rank
    OOM or Python exception never deadlocks peer ranks. Caller must re-raise `exc`.
    """
    if isinstance(exc, SystemExit) and exc.code in (None, 0):
        return None
    if getattr(exc, "_veomni_crash_recorded", False):
        return None

    try:
        core = _unwrap_trainer_core(trainer)
        args = getattr(trainer, "args", None) or getattr(core, "args", None)
        train_args = getattr(args, "train", None) if args is not None else None

        metrics_cfg = getattr(train_args, "metrics", None) if train_args is not None else None
        if metrics_cfg is not None and not getattr(metrics_cfg, "enable", True):
            return None

        ckpt_cfg = getattr(train_args, "checkpoint", None) if train_args is not None else None
        output_dir = getattr(ckpt_cfg, "output_dir", None) if ckpt_cfg is not None else None
        if not output_dir:
            return None

        rank = getattr(train_args, "global_rank", None)
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))
        rank = int(rank)

        local_rank = getattr(train_args, "local_rank", None)
        if local_rank is None:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
        local_rank = int(local_rank)

        world_size = getattr(train_args, "world_size", None)
        if world_size is None:
            world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", 1))
        world_size = int(world_size)

        state = getattr(trainer, "state", None) or getattr(core, "state", None)
        global_step = int(getattr(state, "global_step", 0)) if state is not None else 0
        epoch = int(getattr(state, "epoch", 0)) if state is not None else 0
        phase = str(getattr(state, "phase", "unknown")) if state is not None else "unknown"

        active_mb = None
        mb_summary = None
        for owner in (trainer, core):
            if owner is None or not hasattr(owner, "__dict__"):
                continue
            if active_mb is None and owner.__dict__.get("_active_micro_batch") is not None:
                active_mb = owner.__dict__.get("_active_micro_batch")
            if mb_summary is None and owner.__dict__.get("_active_micro_batch_summary") is not None:
                mb_summary = owner.__dict__.get("_active_micro_batch_summary")

        if active_mb is not None:
            mb_summary = summarize_micro_batch_metadata(active_mb)

        # Clear held micro-batch reference after metadata extraction
        for owner in (trainer, core):
            if owner is not None and hasattr(owner, "__dict__"):
                owner.__dict__.pop("_active_micro_batch", None)
                owner.__dict__.pop("_active_micro_batch_summary", None)

        exc_msg = str(exc)
        oom_cls = getattr(torch, "OutOfMemoryError", ())
        is_oom = bool((oom_cls and isinstance(exc, oom_cls)) or "out of memory" in exc_msg.lower())

        tb_frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ is not None else []
        compact_tb = [line.rstrip("\n") for line in traceback.format_list(tb_frames[-15:])]

        vm = psutil.virtual_memory()
        host_mem = {
            "total_gb": _safe_float(vm.total / (1024**3)),
            "available_gb": _safe_float(vm.available / (1024**3)),
            "used_gb": _safe_float(vm.used / (1024**3)),
            "percent": _safe_float(vm.percent),
        }

        payload = {
            "schema_version": 1,
            "timestamp_utc": _utc_now_iso(),
            "rank": rank,
            "local_rank": local_rank,
            "world_size": world_size,
            "global_step": global_step,
            "epoch": epoch,
            "phase": phase,
            "exception_type": type(exc).__qualname__,
            "exception_message": exc_msg,
            "is_oom": is_oom,
            "traceback": compact_tb,
            "micro_batch": mb_summary,
            "device_memory": _collect_local_device_memory_snapshot(),
            "host_memory": host_mem,
        }

        os.makedirs(output_dir, exist_ok=True)
        crash_path = os.path.join(output_dir, f"crash_rank_{rank}.json")
        with open(crash_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.write("\n")

        try:
            exc._veomni_crash_recorded = True  # type: ignore[attr-defined]
        except Exception:
            pass
        return crash_path
    except Exception as log_exc:
        logger.warning(f"Failed to write crash snapshot: {log_exc}")
        return None


class MetricsLogCallback(Callback):
    """Structured JSON telemetry sink writing `run_manifest.json`, `metrics.jsonl`, and `run_summary.json`."""

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer
        self._jsonl_file: Optional[IO[str]] = None
        self._step_records: List[Dict[str, Any]] = []
        self._train_start_perf: float = 0.0
        self._last_step_end_perf: float = 0.0
        self._last_frames_ok: int = 0
        self._prev_consume_tokens_m: float = 0.0
        self._prev_alloc_retries: int = 0
        self._vram_total_gb: Optional[float] = None
        self._steady_window_sync_start: Optional[float] = None
        self._steady_window_start_step: Optional[int] = None
        self._steady_sync_wall_time_s: Optional[float] = None

        self._grad_norm_detector = AdaptiveRobustSpikeDetector(mode="log")
        self._loss_detector = AdaptiveRobustSpikeDetector(mode="linear_rel")
        self._startup_timing_base: Optional[Dict[str, Optional[float]]] = None
        self._setup_start_perf: Optional[float] = None
        self._startup_timing_completed: Optional[Dict[str, Optional[float]]] = None
        self._raw_startup_timing: Any = None
        self._adam_underflow_ratio_last: Optional[float] = None
        self._adam_extreme_ratio_count_max: Optional[int] = None
        self._adam_max_update_ratio_max: Optional[float] = None
        self._adam_update_rms_last: Optional[float] = None
        self._clip_eligible_steps: set[int] = set()

        if maybe_install_triton_hooks is not None:
            try:
                maybe_install_triton_hooks()
            except Exception:
                pass

    def _get_args(self) -> Any:
        core = _unwrap_trainer_core(self.trainer)
        return getattr(self.trainer, "args", None) or getattr(core, "args", None)

    def _is_rank0(self) -> bool:
        args = self._get_args()
        train_args = getattr(args, "train", None) if args is not None else None
        rank = getattr(train_args, "global_rank", None)
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0
        return int(rank) == 0

    def _get_output_dir(self) -> Optional[str]:
        args = self._get_args()
        train_args = getattr(args, "train", None) if args is not None else None
        ckpt_cfg = getattr(train_args, "checkpoint", None) if train_args is not None else None
        out = getattr(ckpt_cfg, "output_dir", None) if ckpt_cfg is not None else None
        return str(out) if out else None

    def _get_metrics_config(self) -> Tuple[bool, int, bool, int]:
        args = self._get_args()
        train_args = getattr(args, "train", None) if args is not None else None
        cfg = getattr(train_args, "metrics", None) if train_args is not None else None
        if cfg is None:
            return True, 3, False, 0
        return (
            bool(getattr(cfg, "enable", True)),
            int(getattr(cfg, "steady_warmup_steps", 3)),
            bool(getattr(cfg, "sync_steady_window", False)),
            int(getattr(cfg, "diagnostic_interval", 0)),
        )

    def _resolve_max_grad_norm(self) -> Tuple[Optional[float], Any]:
        """Return `(scalar_threshold, configured_repr)` for clipping evaluation and summary."""
        args = self._get_args()
        model_obj = _resolve_model_obj(self.trainer)

        module_runtimes = getattr(model_obj, "module_runtimes", None) if model_obj is not None else None
        if isinstance(module_runtimes, dict) and module_runtimes:
            model_args = getattr(args, "model", None) if args is not None else None
            optim_cfg = getattr(model_args, "optimizer", None) if model_args is not None else None
            scope = getattr(optim_cfg, "grad_clip_scope", "per_module")
            if scope == "per_module":
                per_mod: Dict[str, Optional[float]] = {}
                for name, rt in module_runtimes.items():
                    rt_opt = getattr(getattr(rt, "args", None), "optimizer", None)
                    per_mod[str(name)] = _safe_float(getattr(rt_opt, "max_grad_norm", None))
                top_mgn = _safe_float(getattr(optim_cfg, "max_grad_norm", None))
                return top_mgn, per_mod
            top_mgn = _safe_float(getattr(optim_cfg, "max_grad_norm", None))
            return top_mgn, top_mgn

        for src in (
            getattr(getattr(args, "model", None), "optimizer", None) if args is not None else None,
            getattr(getattr(model_obj, "args", None), "optimizer", None) if model_obj is not None else None,
        ):
            if src is not None:
                mgn = _safe_float(getattr(src, "max_grad_norm", None))
                if mgn is not None:
                    return mgn, mgn
        return None, None

    def _resolve_parallel_and_memory_saving(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        args = self._get_args()
        model_args = getattr(args, "model", None) if args is not None else None
        accel = getattr(model_args, "accelerator", None) if model_args is not None else None
        model_obj = _resolve_model_obj(self.trainer)

        ps = getattr(model_obj, "parallel_state", None) if model_obj is not None else None
        if accel is None and model_obj is not None:
            module_runtimes = getattr(model_obj, "module_runtimes", None)
            if isinstance(module_runtimes, dict) and module_runtimes:
                first_rt = next(iter(module_runtimes.values()))
                accel = getattr(getattr(first_rt, "args", None), "accelerator", None)
                if ps is None:
                    ps = getattr(first_rt, "parallel_state", None)

        def _dim(name: str, default: int = 1) -> int:
            for src in (ps, accel):
                if src is not None:
                    val = getattr(src, name, None)
                    if val is not None and val > 0:
                        return int(val)
            return default

        fsdp_cfg = getattr(accel, "fsdp_config", None) if accel is not None else None
        fsdp_mode = getattr(fsdp_cfg, "fsdp_mode", None) or getattr(ps, "dp_mode", None) or "ddp"

        parallel_info = {
            "dp_size": _dim("dp_size", 1),
            "dp_replicate_size": _dim("dp_replicate_size", 1),
            "dp_shard_size": _dim("dp_shard_size", 1),
            "fsdp_mode": str(fsdp_mode),
            "tp_size": _dim("tp_size", 1),
            "ep_size": _dim("ep_size", 1),
            "pp_size": _dim("pp_size", 1),
            "cp_size": _dim("cp_size", 1),
            "ulysses_size": _dim("ulysses_size", 1),
        }

        gc_cfg = getattr(accel, "gradient_checkpointing", None) if accel is not None else None
        offload_cfg = getattr(accel, "offload_config", None) if accel is not None else None
        compile_cfg = (
            (getattr(accel, "torch_compile", None) or getattr(accel, "compile_config", None))
            if accel is not None
            else None
        )
        optim_cfg = getattr(model_args, "optimizer", None) if model_args is not None else None

        grad_ckpt = bool(getattr(gc_cfg, "enable", False)) if gc_cfg is not None else False
        act_offload = bool(
            getattr(offload_cfg, "enable_activation", False) or getattr(offload_cfg, "enable_async_activation", False)
        )
        optim_state_offload = getattr(optim_cfg, "state_offload", "none") if optim_cfg is not None else "none"
        optim_offload = bool(
            getattr(fsdp_cfg, "offload", False) or (optim_state_offload and str(optim_state_offload) != "none")
        )
        torch_compile_enabled = bool(getattr(compile_cfg, "enable", False))

        memory_saving = {
            "gradient_checkpointing": grad_ckpt,
            "activation_offload": act_offload,
            "optimizer_state_offload": optim_offload,
            "torch_compile": torch_compile_enabled,
        }
        return parallel_info, memory_saving

    def _build_manifest(self, state: Optional[TrainerState] = None) -> Dict[str, Any]:
        args = self._get_args()
        train_args = getattr(args, "train", None) if args is not None else None
        data_args = getattr(args, "data", None) if args is not None else None
        core = _unwrap_trainer_core(self.trainer)

        trainer_cls = (
            getattr(self.trainer, "_owner_trainer_class", None)
            or getattr(core, "_owner_trainer_class", None)
            or type(self.trainer).__name__
        )

        world_size = getattr(train_args, "world_size", None)
        if world_size is None:
            world_size = dist.get_world_size() if dist.is_initialized() else 1
        local_world_size = getattr(train_args, "num_gpus_per_node", None)
        if local_world_size is None:
            local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))

        model_config = _resolve_model_config(self.trainer)
        model_type = getattr(model_config, "model_type", None) if model_config is not None else None

        is_known_fn = getattr(count_flops, "is_device_flops_known", None)
        if callable(is_known_fn):
            try:
                flops_known = bool(is_known_fn())
            except Exception:
                flops_known = False
        else:
            try:
                raw_peak = float(count_flops.get_device_flops("T"))
                flops_known = math.isfinite(raw_peak) and raw_peak > 0
            except Exception:
                flops_known = False

        peak_tflops: Optional[float] = None
        if flops_known:
            try:
                peak_tflops = _safe_float(count_flops.get_device_flops("T"))
            except Exception:
                peak_tflops = None
            if peak_tflops is None:
                flops_known = False

        has_est_fn = getattr(count_flops, "has_flops_estimator", None)
        if callable(has_est_fn):
            try:
                flops_estimator_supported = bool(has_est_fn(model_config))
            except TypeError:
                flops_estimator_supported = bool(has_est_fn(model_type))
            except Exception:
                flops_estimator_supported = False
        elif model_config is not None:
            try:
                counter = count_flops.VeomniFlopsCounter(model_config)
                flops_estimator_supported = model_type in getattr(counter, "estimate_func", {})
            except Exception:
                flops_estimator_supported = False
        else:
            flops_estimator_supported = False

        roots = _iter_trainer_nn_modules(self.trainer)
        total_params, trainable_params = _count_parameters_safe(roots)
        ops_bound = _collect_ops_bound(roots)
        parallel_info, memory_saving = self._resolve_parallel_and_memory_saving()
        git_prov = _detect_git_provenance()

        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "timestamp_utc": _utc_now_iso(),
            **git_prov,
            "trainer_class": str(trainer_cls),
            "hardware": {
                "device_type": get_device_type(),
                "device_name": _detect_hardware_device_name(),
                "world_size": int(world_size),
                "local_world_size": int(local_world_size),
                "torch_version": torch.__version__,
                "cuda_or_hip_or_cann_version": _detect_accelerator_runtime_version(),
                "peak_tflops_per_gpu": peak_tflops,
                "flops_known": bool(flops_known),
                "flops_estimator_supported": bool(flops_estimator_supported),
            },
            "parallel": parallel_info,
            "model": {
                "model_type": model_type,
                "total_params": int(total_params),
                "trainable_params": int(trainable_params),
                "ops_bound": ops_bound,
            },
            "memory_saving": memory_saving,
            "batching": {
                "global_batch_size": getattr(train_args, "global_batch_size", None),
                "micro_batch_size": getattr(train_args, "micro_batch_size", None),
                "gradient_accumulation_steps": getattr(train_args, "gradient_accumulation_steps", None),
                "dyn_bsz": bool(getattr(train_args, "dyn_bsz", False)),
                "dyn_bsz_count_mode": getattr(train_args, "dyn_bsz_count_mode", None),
                "max_seq_len": getattr(data_args, "max_seq_len", None),
                "seed": getattr(train_args, "seed", None),
            },
            "allocator": _get_allocator_config_info_safe(),
            "env": _collect_env_snapshot(),
            "startup_timing": self._startup_timing_base,
        }
        return manifest

    @torch.no_grad()
    def _collect_optimizer_and_modality_diagnostics(self) -> Dict[str, Any]:
        """Run placement-deduplicated, chunked Adam moment and modality weight/grad diagnostics."""
        model_obj = _resolve_model_obj(self.trainer)
        core = _unwrap_trainer_core(self.trainer)
        ps = getattr(model_obj, "parallel_state", None) if model_obj is not None else None
        if ps is None:
            ps = getattr(self, "parallel_state", None)

        roots = _iter_trainer_nn_modules(self.trainer)
        param_to_root: Dict[int, nn.Module] = {}
        param_to_modality: Dict[int, str] = {}

        # Per-device accumulators avoid per-parameter host syncs during chunked reductions.
        adam_sum_by_dev: Dict[torch.device, torch.Tensor] = {}
        adam_max_by_dev: Dict[torch.device, torch.Tensor] = {}
        mod_w_sq_by_dev: Dict[torch.device, torch.Tensor] = {}
        mod_w_numel_by_dev: Dict[torch.device, torch.Tensor] = {}

        seen_model_params: set[int] = set()
        for root_prefix, root in roots:
            try:
                named_params = list(root.named_parameters())
            except Exception:
                continue
            for fqn, param in named_params:
                pid = id(param)
                if pid in seen_model_params:
                    continue
                seen_model_params.add(pid)
                full_fqn = f"{root_prefix}.{fqn}" if root_prefix else fqn
                modality = _classify_param_modality(full_fqn)
                param_to_root[pid] = root
                param_to_modality[pid] = modality

                if getattr(param, "is_meta", False):
                    continue
                if not _rank_owns_unique_shard(param, root, ps):
                    continue
                w_local = _to_local_tensor(param.detach())
                if w_local is None or w_local.numel() == 0:
                    continue

                dev = w_local.device
                if dev not in mod_w_sq_by_dev:
                    mod_w_sq_by_dev[dev] = torch.zeros(len(_MODALITIES), dtype=torch.float64, device=dev)
                    mod_w_numel_by_dev[dev] = torch.zeros(len(_MODALITIES), dtype=torch.float64, device=dev)

                mod_idx = _MODALITY_TO_IDX[modality]
                w_flat = w_local.reshape(-1)
                n_el = w_flat.numel()
                for start in range(0, n_el, _DIAG_CHUNK_SIZE):
                    chunk = w_flat[start : min(start + _DIAG_CHUNK_SIZE, n_el)].float()
                    mod_w_sq_by_dev[dev][mod_idx] += chunk.square().sum(dtype=torch.float64)
                mod_w_numel_by_dev[dev][mod_idx] += float(n_el)

        optimizer = getattr(model_obj, "optimizer", None) if model_obj is not None else None
        if optimizer is None:
            optimizer = getattr(self.trainer, "optimizer", None) or getattr(core, "optimizer", None)

        seen_opt_params: set[int] = set()
        for opt in _iter_leaf_optimizers(optimizer):
            param_groups = getattr(opt, "param_groups", ())
            for group in param_groups:
                eps = float(group.get("eps", 1e-8))
                for param in group.get("params", ()):
                    pid = id(param)
                    if pid in seen_opt_params:
                        continue
                    seen_opt_params.add(pid)
                    root_mod = param_to_root.get(pid)
                    if not _rank_owns_unique_shard(param, root_mod, ps):
                        continue
                    p_state = _resolve_param_optimizer_state(opt, param)
                    if not p_state:
                        continue
                    m_local = _to_local_tensor(p_state.get("exp_avg"))
                    v_local = _to_local_tensor(p_state.get("exp_avg_sq"))
                    if m_local is None or v_local is None:
                        continue
                    n_el = m_local.numel()
                    if n_el == 0 or v_local.numel() != n_el:
                        continue

                    dev = m_local.device
                    if dev not in adam_sum_by_dev:
                        adam_sum_by_dev[dev] = torch.zeros(4, dtype=torch.float64, device=dev)
                        adam_max_by_dev[dev] = torch.zeros(1, dtype=torch.float64, device=dev)

                    m_flat = m_local.reshape(-1)
                    v_flat = v_local.reshape(-1)
                    acc_sum = adam_sum_by_dev[dev]
                    acc_max = adam_max_by_dev[dev]
                    for start in range(0, n_el, _DIAG_CHUNK_SIZE):
                        end = min(start + _DIAG_CHUNK_SIZE, n_el)
                        m_chunk = m_flat[start:end].float()
                        v_chunk = v_flat[start:end].float().clamp_min(0.0)
                        sqrt_v = v_chunk.sqrt()
                        acc_sum[1] += (sqrt_v < eps).sum(dtype=torch.float64)
                        abs_ratio = m_chunk.abs().div_(sqrt_v.add_(eps))
                        acc_sum[2] += (abs_ratio > 10.0).sum(dtype=torch.float64)
                        acc_sum[3] += abs_ratio.square().sum(dtype=torch.float64)
                        chunk_max = abs_ratio.max().to(torch.float64)
                        acc_max[0] = torch.maximum(acc_max[0], chunk_max)
                    acc_sum[0] += float(n_el)

        # Collapse per-device local accumulators onto host float64 lists before the single collective.
        total_adam_sum = [0.0, 0.0, 0.0, 0.0]
        total_adam_max = 0.0
        for dev, t in adam_sum_by_dev.items():
            vals = t.cpu().tolist()
            for i in range(4):
                total_adam_sum[i] += float(vals[i])
            total_adam_max = max(total_adam_max, float(adam_max_by_dev[dev].cpu().item()))

        total_w_sq = [0.0] * len(_MODALITIES)
        total_w_numel = [0.0] * len(_MODALITIES)
        for dev, t_sq in mod_w_sq_by_dev.items():
            sq_vals = t_sq.cpu().tolist()
            n_vals = mod_w_numel_by_dev[dev].cpu().tolist()
            for i in range(len(_MODALITIES)):
                total_w_sq[i] += float(sq_vals[i])
                total_w_numel[i] += float(n_vals[i])

        # Consume pre-clip modality grad norms (either OmniModelRuntime or VeOmniModelRuntime hook).
        pending_grad_sq = [0.0] * len(_MODALITIES)
        has_pending_grad_sq = False
        if model_obj is not None:
            raw_pending = getattr(model_obj, "_pending_modality_grad_sq", None)
            if raw_pending is None:
                raw_pending = getattr(model_obj, "last_modality_grad_sq", None)
            if isinstance(raw_pending, torch.Tensor) and raw_pending.numel() == len(_MODALITIES):
                pending_grad_sq = [float(x) for x in raw_pending.detach().to(dtype=torch.float64).cpu().tolist()]
                has_pending_grad_sq = True
            elif isinstance(raw_pending, Mapping):
                mod_keys: List[str] = []
                tensor_vals: List[torch.Tensor] = []
                for mod_name, val in raw_pending.items():
                    if mod_name not in _MODALITY_TO_IDX:
                        continue
                    if isinstance(val, torch.Tensor):
                        mod_keys.append(mod_name)
                        tensor_vals.append(val.detach().reshape(()).to(dtype=torch.float64))
                    else:
                        fval = _safe_float(val)
                        if fval is not None:
                            pending_grad_sq[_MODALITY_TO_IDX[mod_name]] += fval
                            has_pending_grad_sq = True
                if tensor_vals:
                    ref_dev = tensor_vals[0].device
                    stacked = torch.stack([t.to(device=ref_dev) for t in tensor_vals])
                    for mod_name, fval in zip(mod_keys, stacked.cpu().tolist()):
                        if math.isfinite(float(fval)):
                            pending_grad_sq[_MODALITY_TO_IDX[mod_name]] += float(fval)
                            has_pending_grad_sq = True
            try:
                model_obj._pending_modality_grad_sq = None
                if hasattr(model_obj, "last_modality_grad_sq"):
                    model_obj.last_modality_grad_sq = None
                if hasattr(model_obj, "_capture_modality_grads_next"):
                    model_obj._capture_modality_grads_next = False
            except Exception:
                pass

        # Perform 1 SUM + 1 MAX tiny collective across WORLD when distributed.
        packed_sum = [*total_adam_sum, *total_w_sq, *total_w_numel, *pending_grad_sq]
        packed_max = [total_adam_max]
        if dist.is_initialized() and dist.get_world_size() > 1:
            dev_type = get_device_type()
            backend = dist.get_backend()
            coll_dev: Union[str, int] = "cpu"
            if dev_type != "cpu" and backend != "gloo":
                dev_mod = get_torch_device()
                coll_dev = f"{dev_type}:{dev_mod.current_device()}" if hasattr(dev_mod, "current_device") else dev_type
            sum_tensor = torch.tensor(packed_sum, dtype=torch.float64, device=coll_dev)
            max_tensor = torch.tensor(packed_max, dtype=torch.float64, device=coll_dev)
            dist.all_reduce(sum_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)
            packed_sum = sum_tensor.cpu().tolist()
            packed_max = max_tensor.cpu().tolist()

        adam_numel = float(packed_sum[0])
        adam_underflow = float(packed_sum[1])
        adam_extreme = float(packed_sum[2])
        adam_sq_ratio = float(packed_sum[3])
        adam_max_ratio = float(packed_max[0])

        n_mod = len(_MODALITIES)
        red_w_sq = packed_sum[4 : 4 + n_mod]
        red_w_numel = packed_sum[4 + n_mod : 4 + 2 * n_mod]
        red_grad_sq = packed_sum[4 + 2 * n_mod : 4 + 3 * n_mod]

        modality_weight_rms: Dict[str, Optional[float]] = {}
        for idx, mod_name in enumerate(_MODALITIES):
            if red_w_numel[idx] > 0.0:
                modality_weight_rms[mod_name] = _safe_float(math.sqrt(max(0.0, red_w_sq[idx] / red_w_numel[idx])))

        modality_grad_norm: Dict[str, Optional[float]] = {}
        omni_mod_grads = getattr(model_obj, "last_module_grad_norms", None) if model_obj is not None else None
        if isinstance(omni_mod_grads, Mapping) and omni_mod_grads:
            for mod_name, g_val in omni_mod_grads.items():
                fval = _safe_float(g_val)
                if fval is not None:
                    modality_grad_norm[str(mod_name)] = fval
        elif has_pending_grad_sq or any(v > 0.0 for v in red_grad_sq):
            for idx, mod_name in enumerate(_MODALITIES):
                if red_grad_sq[idx] > 0.0:
                    modality_grad_norm[mod_name] = _safe_float(math.sqrt(max(0.0, red_grad_sq[idx])))

        underflow_ratio = _safe_float(adam_underflow / adam_numel) if adam_numel > 0.0 else None
        extreme_count = int(round(adam_extreme)) if adam_numel > 0.0 else None
        max_update_ratio = _safe_float(adam_max_ratio) if adam_numel > 0.0 else None
        update_rms = _safe_float(math.sqrt(max(0.0, adam_sq_ratio / adam_numel))) if adam_numel > 0.0 else None

        if underflow_ratio is not None:
            self._adam_underflow_ratio_last = underflow_ratio
        if extreme_count is not None:
            self._adam_extreme_ratio_count_max = (
                extreme_count
                if self._adam_extreme_ratio_count_max is None
                else max(self._adam_extreme_ratio_count_max, extreme_count)
            )
        if max_update_ratio is not None:
            self._adam_max_update_ratio_max = (
                max_update_ratio
                if self._adam_max_update_ratio_max is None
                else max(self._adam_max_update_ratio_max, max_update_ratio)
            )
        if update_rms is not None:
            self._adam_update_rms_last = update_rms

        return {
            "adam_underflow_ratio": underflow_ratio,
            "adam_extreme_ratio_count": extreme_count,
            "adam_max_update_ratio": max_update_ratio,
            "adam_update_rms": update_rms,
            "modality_weight_rms": modality_weight_rms,
            "modality_grad_norm": modality_grad_norm,
        }

    def _ensure_jsonl_open(self, output_dir: str) -> IO[str]:
        if self._jsonl_file is None or self._jsonl_file.closed:
            os.makedirs(output_dir, exist_ok=True)
            jsonl_path = os.path.join(output_dir, "metrics.jsonl")
            self._jsonl_file = open(jsonl_path, "a", encoding="utf-8")
        return self._jsonl_file

    def _close_jsonl(self) -> None:
        if self._jsonl_file is not None and not self._jsonl_file.closed:
            try:
                self._jsonl_file.flush()
            finally:
                self._jsonl_file.close()
        self._jsonl_file = None

    def on_train_begin(self, state: TrainerState, **kwargs) -> None:
        enabled, warmup_steps, sync_window, _diagnostic_interval = self._get_metrics_config()
        if not enabled:
            return

        now_perf = time.perf_counter()
        self._train_start_perf = now_perf
        self._last_step_end_perf = now_perf
        self._last_frames_ok = _read_dynamo_frames_ok()
        self._step_records = []
        self._steady_window_sync_start = None
        self._steady_window_start_step = None
        self._steady_sync_wall_time_s = None
        self._vram_total_gb = _detect_vram_total_gb()

        self._grad_norm_detector.reset()
        self._loss_detector.reset()
        self._adam_underflow_ratio_last = None
        self._adam_extreme_ratio_count_max = None
        self._adam_max_update_ratio_max = None
        self._adam_update_rms_last = None
        self._clip_eligible_steps = set()

        self._raw_startup_timing = getattr(state, "startup_timing", None)
        self._startup_timing_base, self._setup_start_perf = _extract_startup_timing_base(self._raw_startup_timing)
        self._startup_timing_completed = None

        core = _unwrap_trainer_core(self.trainer)
        meter = getattr(self.trainer, "environ_meter", None) or getattr(core, "environ_meter", None)
        consume_tokens = getattr(meter, "consume_tokens", 0) if meter is not None else 0
        self._prev_consume_tokens_m = float(consume_tokens) / 1e6 if isinstance(consume_tokens, (int, float)) else 0.0

        local_mem = _collect_local_device_memory_snapshot()
        self._prev_alloc_retries = int(local_mem.get("num_alloc_retries") or 0)

        if sync_window and warmup_steps == 0:
            synchronize()
            self._steady_window_sync_start = time.perf_counter()
            self._steady_window_start_step = int(getattr(state, "global_step", 0))

        output_dir = self._get_output_dir()
        if not output_dir or not self._is_rank0():
            return

        os.makedirs(output_dir, exist_ok=True)
        manifest = self._build_manifest(state=state)
        manifest_path = os.path.join(output_dir, "run_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
            f.write("\n")

        self._ensure_jsonl_open(output_dir)

    def on_step_begin(self, state: TrainerState, micro_batches: List[Dict[str, Any]] = None, **kwargs) -> None:
        enabled, _warmup_steps, _sync_window, diagnostic_interval = self._get_metrics_config()
        if not enabled or diagnostic_interval <= 0:
            return
        # Every VeOmni trainer increments ``state.global_step`` before ``on_step_begin``.
        step = int(getattr(state, "global_step", 0))
        if step > 0 and step % diagnostic_interval == 0:
            model_obj = _resolve_model_obj(self.trainer)
            if model_obj is not None:
                try:
                    model_obj._capture_modality_grads_next = True
                except Exception:
                    pass

    def on_step_end(
        self,
        state: TrainerState,
        loss: float = 0.0,
        loss_dict: Optional[Dict[str, float]] = None,
        grad_norm: Union[float, torch.Tensor] = 0.0,
        aux_metrics: Optional[Dict[str, float]] = None,
        **kwargs,
    ) -> None:
        enabled, warmup_steps, sync_window, diagnostic_interval = self._get_metrics_config()
        if not enabled:
            return

        now_perf = time.perf_counter()
        if self._train_start_perf == 0.0:
            self._train_start_perf = now_perf
            self._last_step_end_perf = now_perf

        step = int(getattr(state, "global_step", 0))
        epoch = int(getattr(state, "epoch", 0))

        if sync_window:
            if step == warmup_steps and self._steady_window_sync_start is None:
                synchronize()
                self._steady_window_sync_start = time.perf_counter()
                self._steady_window_start_step = step
            else:
                args = self._get_args()
                total_planned = None
                if args is not None:
                    try:
                        total_planned = int(args.train_steps) * int(getattr(args.train, "num_train_epochs", 1))
                    except Exception:
                        total_planned = None
                if (
                    total_planned is not None
                    and step >= total_planned
                    and self._steady_window_sync_start is not None
                    and step > (self._steady_window_start_step or 0)
                    and self._steady_sync_wall_time_s is None
                ):
                    synchronize()
                    self._steady_sync_wall_time_s = time.perf_counter() - self._steady_window_sync_start

        # Opt-in optimizer/modality diagnostic executes collectives across WORLD, so run on all ranks.
        diagnostics: Optional[Dict[str, Any]] = None
        if diagnostic_interval > 0 and step > 0 and step % diagnostic_interval == 0:
            diagnostics = self._collect_optimizer_and_modality_diagnostics()

        output_dir = self._get_output_dir()
        if not output_dir or not self._is_rank0():
            self._last_step_end_perf = now_perf
            return

        step_wall_s = max(0.0, now_perf - self._last_step_end_perf)
        wall_elapsed_s = max(0.0, now_perf - self._train_start_perf)
        self._last_step_end_perf = now_perf

        if self._startup_timing_completed is None and len(self._step_records) == 0:
            first_step_warmup_s = _safe_float(max(0.0, now_perf - self._train_start_perf))
            base = (
                dict(self._startup_timing_base)
                if self._startup_timing_base is not None
                else {
                    "dist_setup_s": None,
                    "model_build_s": None,
                    "dataloader_init_s": None,
                    "ckpt_load_s": None,
                }
            )
            if self._setup_start_perf is not None:
                total_ttfs = _safe_float(max(0.0, now_perf - self._setup_start_perf))
            else:
                phase_vals = [v for v in base.values() if v is not None]
                total_ttfs = _safe_float((sum(phase_vals) if phase_vals else 0.0) + (first_step_warmup_s or 0.0))
            base["first_step_warmup_s"] = first_step_warmup_s
            base["total_time_to_first_step_s"] = total_ttfs
            self._startup_timing_completed = base
            if self._raw_startup_timing is not None:
                if isinstance(self._raw_startup_timing, dict):
                    self._raw_startup_timing["first_step_warmup_s"] = first_step_warmup_s
                    self._raw_startup_timing["total_time_to_first_step_s"] = total_ttfs
                else:
                    try:
                        self._raw_startup_timing.first_step_warmup_s = first_step_warmup_s
                        self._raw_startup_timing.total_time_to_first_step_s = total_ttfs
                    except Exception:
                        pass

        core = _unwrap_trainer_core(self.trainer)
        train_metrics = getattr(self.trainer, "step_train_metrics", None)
        if train_metrics is None:
            train_metrics = getattr(core, "step_train_metrics", None) or {}
        env_metrics = getattr(self.trainer, "step_env_metrics", None)
        if env_metrics is None:
            env_metrics = getattr(core, "step_env_metrics", None) or {}

        step_timing = getattr(state, "step_timing", None) or {}

        args = self._get_args()
        train_args = getattr(args, "train", None) if args is not None else None
        training_task = getattr(train_args, "training_task", None) if train_args is not None else None
        is_offline_embedding = training_task == "offline_embedding"

        profile_cfg = getattr(train_args, "profile", None) if train_args is not None else None
        profile_cfg_active = bool(
            profile_cfg is not None
            and getattr(profile_cfg, "enable", False)
            and int(getattr(profile_cfg, "start_step", 0)) <= step <= int(getattr(profile_cfg, "end_step", -1))
        )
        profiler_active = bool(float(step_timing.get("profiler_active", 0.0)) > 0.0 or profile_cfg_active)

        raw_loss = _raw_float(train_metrics.get("training/total_loss", loss))
        raw_grad_norm = _raw_float(train_metrics.get("training/grad_norm", grad_norm))
        loss_is_finite = math.isfinite(raw_loss)
        grad_norm_is_finite = math.isfinite(raw_grad_norm)

        # Exact grad clipping & zero-GPU-overhead spike detection.
        model_obj = _resolve_model_obj(self.trainer)
        max_grad_norm_scalar, _ = self._resolve_max_grad_norm()
        explicit_clipped = getattr(model_obj, "last_grad_clipped", None) if model_obj is not None else None
        if is_offline_embedding or not grad_norm_is_finite:
            grad_clipped = False
        elif isinstance(explicit_clipped, bool):
            grad_clipped = explicit_clipped
            self._clip_eligible_steps.add(step)
        elif max_grad_norm_scalar is not None and max_grad_norm_scalar > 0.0:
            grad_clipped = bool(raw_grad_norm > max_grad_norm_scalar)
            self._clip_eligible_steps.add(step)
        else:
            grad_clipped = False

        if is_offline_embedding:
            grad_norm_spike = False
            loss_spike = False
        else:
            grad_norm_spike, _ = self._grad_norm_detector.update(step, raw_grad_norm if grad_norm_is_finite else None)
            loss_spike, _ = self._loss_detector.update(step, raw_loss if loss_is_finite else None)

        lr_val = _safe_float(train_metrics.get("training/lr"))
        if lr_val is None:
            lr_val = 0.0

        extra_losses: Dict[str, Optional[float]] = {}
        for k, v in train_metrics.items():
            if k.startswith("training/"):
                short = k.removeprefix("training/")
                if short not in _CORE_TRAINING_SCALARS:
                    extra_losses[short] = _safe_float(v)
        if loss_dict:
            for k, v in loss_dict.items():
                if k not in extra_losses and k not in _CORE_TRAINING_SCALARS:
                    extra_losses[str(k)] = _safe_float(v)
        if aux_metrics:
            for k, v in aux_metrics.items():
                if k not in extra_losses and k not in _CORE_TRAINING_SCALARS:
                    extra_losses[str(k)] = _safe_float(v)

        step_time_s = _safe_float(
            _lookup_metric(env_metrics, "training/step_time(s)", "step_time(s)")
            or step_timing.get("step_compute_s")
            or step_wall_s
        )
        timing_dict: Dict[str, Any] = {
            "step_time_s": step_time_s,
            "step_wall_s": _safe_float(step_wall_s),
            "data_wait_s": _safe_float(step_timing.get("data_wait_s", 0.0)),
            "fwd_bwd_s": _safe_float(step_timing.get("fwd_bwd_s", 0.0)),
            "optim_s": _safe_float(step_timing.get("optim_s", 0.0)),
            "ckpt_s": _safe_float(step_timing.get("ckpt_s", 0.0)),
            "profile_s": _safe_float(step_timing.get("profile_s", 0.0)),
        }
        rank_timing_aliases = (
            ("max_rank_step_s", ("timing/max_rank_step_time(s)", "max_rank_step_s", "timing/max_rank_step_s")),
            ("min_rank_step_s", ("timing/min_rank_step_time(s)", "min_rank_step_s", "timing/min_rank_step_s")),
            ("mean_rank_step_s", ("timing/mean_rank_step_time(s)", "mean_rank_step_s", "timing/mean_rank_step_s")),
            ("straggler_ratio", ("timing/straggler_ratio", "straggler_ratio", "environ/straggler_ratio")),
            (
                "straggler_imbalance_ratio",
                ("timing/straggler_imbalance_ratio", "straggler_imbalance_ratio", "environ/straggler_imbalance_ratio"),
            ),
            (
                "max_rank_data_wait_s",
                ("timing/max_rank_data_wait_time(s)", "max_rank_data_wait_s", "timing/max_rank_data_wait_s"),
            ),
        )
        for out_key, aliases in rank_timing_aliases:
            val = _lookup_metric(env_metrics, *aliases)
            if val is not None:
                timing_dict[out_key] = _safe_float(val)

        consume_tokens_m = _safe_float(_lookup_metric(env_metrics, "consume_tokens(M)", "training/consume_tokens(M)"))
        tokens_per_s = _safe_float(
            _lookup_metric(
                env_metrics, "tokens_per_s", "tokens_per_sec", "training/tokens_per_s", "environ/tokens_per_s"
            )
        )
        if tokens_per_s is None and consume_tokens_m is not None:
            delta_m = max(0.0, consume_tokens_m - self._prev_consume_tokens_m)
            self._prev_consume_tokens_m = consume_tokens_m
            if step_time_s is not None and step_time_s > 0:
                tokens_per_s = _safe_float((delta_m * 1e6) / step_time_s)
        elif consume_tokens_m is not None:
            self._prev_consume_tokens_m = consume_tokens_m

        throughput_dict: Dict[str, Any] = {
            "tokens_per_s": tokens_per_s,
            "tflops_per_gpu": _safe_float(_lookup_metric(env_metrics, "training/tflops_per_gpu", "tflops_per_gpu")),
            "flops_achieved_t": _safe_float(
                _lookup_metric(env_metrics, "training/flops_achieved(T)", "flops_achieved(T)")
            ),
            "mfu_pct": _safe_float(_lookup_metric(env_metrics, "training/mfu(%)", "mfu(%)")),
            "consume_tokens_m": consume_tokens_m,
            "avg_effective_len": _safe_float(
                _lookup_metric(env_metrics, "training/avg_effective_len", "avg_effective_len")
            ),
            "avg_sample_seq_len": _safe_float(
                _lookup_metric(env_metrics, "training/avg_sample_seq_len", "avg_sample_seq_len")
            ),
        }
        token_accounting = {
            k.removeprefix("token_accounting/"): _safe_float(v)
            for k, v in env_metrics.items()
            if k.startswith("token_accounting/")
        }
        if token_accounting:
            throughput_dict["token_accounting"] = token_accounting
        padding_mbs = _lookup_metric(env_metrics, "environ/padding_micro_batches", "padding_micro_batches")
        if padding_mbs is not None:
            throughput_dict["padding_micro_batches"] = int(padding_mbs)
        omni_dummy = _lookup_metric(env_metrics, "omni/dummy_items", "dummy_items")
        if omni_dummy is not None:
            throughput_dict["omni_dummy_items"] = int(omni_dummy)

        tokens_max_over_mean = _safe_float(_lookup_metric(env_metrics, "tokens/max_over_mean", "tokens_max_over_mean"))
        seqlen_sq_max_over_mean = _safe_float(
            _lookup_metric(env_metrics, "tokens/seqlen_sq_max_over_mean", "seqlen_sq_max_over_mean")
        )
        if tokens_max_over_mean is not None:
            throughput_dict["tokens_max_over_mean"] = tokens_max_over_mean
        if seqlen_sq_max_over_mean is not None:
            throughput_dict["seqlen_sq_max_over_mean"] = seqlen_sq_max_over_mean

        lifetime_max_alloc_gb = _safe_float(
            _lookup_metric(env_metrics, "max_memory_allocated(GB)", "lifetime_max_allocated_gb")
        )
        lifetime_max_res_gb = _safe_float(
            _lookup_metric(env_metrics, "max_memory_reserved(GB)", "lifetime_max_reserved_gb")
        )
        step_peak_alloc_gb = _safe_float(
            _lookup_metric(
                env_metrics,
                "memory/step_peak_allocated(GB)",
                "step_peak_allocated_gb",
                "step_peak_memory_allocated(GB)",
            )
        )
        rank_min_peak_alloc_gb = _safe_float(
            _lookup_metric(
                env_metrics,
                "memory/rank_min_peak_allocated(GB)",
                "rank_min_peak_allocated_gb",
                "min_memory_allocated(GB)",
            )
        )
        step_peak_res_gb = _safe_float(
            _lookup_metric(
                env_metrics,
                "memory/step_peak_reserved(GB)",
                "step_peak_reserved_gb",
                "step_peak_memory_reserved(GB)",
            )
        )
        active_alloc_gb = _safe_float(
            _lookup_metric(
                env_metrics,
                "memory/active_allocated(GB)",
                "active_allocated_gb",
                "memory_allocated(GB)",
            )
        )
        vram_total_gb = (
            _safe_float(_lookup_metric(env_metrics, "memory/vram_total(GB)", "vram_total_gb")) or self._vram_total_gb
        )
        device_used_gb = _safe_float(_lookup_metric(env_metrics, "memory/device_used(GB)", "device_used_gb"))
        peak_device_used_gb = _safe_float(
            _lookup_metric(env_metrics, "memory/peak_device_used(GB)", "peak_device_used_gb")
        )
        if peak_device_used_gb is None and device_used_gb is not None:
            peak_device_used_gb = device_used_gb
        non_pytorch_gb = _safe_float(
            _lookup_metric(
                env_metrics,
                "memory/non_pytorch(GB)",
                "memory/outside_allocator(GB)",
                "non_pytorch_gb",
                "outside_allocator_gb",
            )
        )

        ref_res = step_peak_res_gb if step_peak_res_gb is not None else lifetime_max_res_gb
        allocator_headroom_gb = _safe_float(
            _lookup_metric(env_metrics, "memory/allocator_headroom(GB)", "allocator_headroom_gb")
        )
        if allocator_headroom_gb is None and vram_total_gb is not None and ref_res is not None:
            allocator_headroom_gb = _safe_float(vram_total_gb - ref_res)

        headroom_gb = _safe_float(
            _lookup_metric(env_metrics, "memory/headroom(GB)", "memory/true_headroom(GB)", "headroom_gb")
        )
        if headroom_gb is None and vram_total_gb is not None:
            if peak_device_used_gb is not None:
                headroom_gb = _safe_float(vram_total_gb - peak_device_used_gb)
            elif ref_res is not None:
                headroom_gb = _safe_float(vram_total_gb - ref_res)

        frag_ratio = _safe_float(_lookup_metric(env_metrics, "memory/frag_ratio", "frag_ratio"))
        if (
            frag_ratio is None
            and step_peak_alloc_gb is not None
            and step_peak_res_gb is not None
            and step_peak_res_gb > 0.0
        ):
            frag_ratio = _safe_float(max(0.0, 1.0 - step_peak_alloc_gb / step_peak_res_gb))

        inactive_split_peak_gb = _safe_float(
            _lookup_metric(env_metrics, "memory/inactive_split_peak(GB)", "inactive_split_peak_gb")
        )
        step_device_allocs = _safe_int(
            _lookup_metric(env_metrics, "memory/step_device_allocs", "step_device_allocs"), default=0
        )
        step_device_frees = _safe_int(
            _lookup_metric(env_metrics, "memory/step_device_frees", "step_device_frees"), default=0
        )
        step_ooms = _safe_int(_lookup_metric(env_metrics, "memory/step_ooms", "step_ooms"), default=0)

        raw_total_retries = _lookup_metric(
            env_metrics, "max_num_alloc_retries", "num_alloc_retries", "total_alloc_retries"
        )
        total_alloc_retries = int(raw_total_retries) if raw_total_retries is not None else self._prev_alloc_retries
        raw_step_retries = _lookup_metric(env_metrics, "memory/step_alloc_retries", "step_alloc_retries")
        if raw_step_retries is not None:
            step_alloc_retries = int(raw_step_retries)
        else:
            step_alloc_retries = max(0, total_alloc_retries - self._prev_alloc_retries)
        self._prev_alloc_retries = total_alloc_retries

        proc_rss_gb = _safe_float(_lookup_metric(env_metrics, "memory/proc_rss(GB)", "proc_rss_gb"))
        if proc_rss_gb is None:
            try:
                proc_rss_gb = _safe_float(psutil.Process().memory_info().rss / (1024**3))
            except Exception:
                proc_rss_gb = None

        cpu_used_gb = _safe_float(
            _lookup_metric(env_metrics, "cpu_used_memory(GB)", "memory/cpu_used(GB)", "cpu_used_gb")
        )
        cpu_avail_gb = _safe_float(
            _lookup_metric(env_metrics, "cpu_available_memory(GB)", "memory/cpu_available(GB)", "cpu_avail_gb")
        )
        cpu_used_pct = _safe_float(
            _lookup_metric(env_metrics, "cpu_memory_usage(%)", "memory/cpu_used_pct", "cpu_used_pct")
        )

        memory_dict: Dict[str, Any] = {
            "step_peak_allocated_gb": step_peak_alloc_gb,
            "rank_min_peak_allocated_gb": rank_min_peak_alloc_gb,
            "step_peak_reserved_gb": step_peak_res_gb,
            "lifetime_max_allocated_gb": lifetime_max_alloc_gb,
            "lifetime_max_reserved_gb": lifetime_max_res_gb,
            "active_allocated_gb": active_alloc_gb,
            "vram_total_gb": vram_total_gb,
            "headroom_gb": headroom_gb,
            "allocator_headroom_gb": allocator_headroom_gb,
            "device_used_gb": device_used_gb,
            "peak_device_used_gb": peak_device_used_gb,
            "non_pytorch_gb": non_pytorch_gb,
            "frag_ratio": frag_ratio,
            "inactive_split_peak_gb": inactive_split_peak_gb,
            "step_alloc_retries": step_alloc_retries,
            "total_alloc_retries": total_alloc_retries,
            "step_device_allocs": step_device_allocs,
            "step_device_frees": step_device_frees,
            "step_ooms": step_ooms,
            "proc_rss_gb": proc_rss_gb,
            "cpu_used_gb": cpu_used_gb,
            "cpu_avail_gb": cpu_avail_gb,
            "cpu_used_pct": cpu_used_pct,
        }

        curr_frames_ok = _read_dynamo_frames_ok()
        dynamo_delta = max(0, curr_frames_ok - self._last_frames_ok)
        self._last_frames_ok = curr_frames_ok
        explicit_compile_delta = _lookup_metric(
            env_metrics, "frames_compiled_delta", "recompiles_delta", "compile/frames_compiled_delta"
        )
        frames_compiled_delta = int(explicit_compile_delta) if explicit_compile_delta is not None else dynamo_delta
        triton_compiles_delta = _safe_int(
            _lookup_metric(env_metrics, "compile/triton_compiles_delta", "triton_compiles_delta"), default=0
        )
        triton_cache_hits_delta = _safe_int(
            _lookup_metric(env_metrics, "compile/triton_cache_hits_delta", "triton_cache_hits_delta"), default=0
        )
        triton_loads_delta = _safe_int(
            _lookup_metric(env_metrics, "compile/triton_loads_delta", "triton_loads_delta"), default=0
        )
        triton_load_ms = _safe_float(_lookup_metric(env_metrics, "compile/triton_load_ms", "triton_load_ms")) or 0.0

        record: Dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "wall_elapsed_s": _safe_float(wall_elapsed_s),
            "profiler_active": profiler_active,
            "loss": _safe_float(raw_loss),
            "grad_norm": _safe_float(raw_grad_norm),
            "lr": lr_val,
            "loss_is_finite": loss_is_finite,
            "grad_norm_is_finite": grad_norm_is_finite,
            "grad_clipped": grad_clipped,
            "grad_norm_spike": grad_norm_spike,
            "loss_spike": loss_spike,
            "losses": extra_losses,
            "timing": timing_dict,
            "throughput": throughput_dict,
            "memory": memory_dict,
            "compile": {
                "frames_compiled_delta": frames_compiled_delta,
                "triton_compiles_delta": triton_compiles_delta,
                "triton_cache_hits_delta": triton_cache_hits_delta,
                "triton_loads_delta": triton_loads_delta,
                "triton_load_ms": triton_load_ms,
            },
        }

        multimodal_aliases = (
            ("vision_tokens_sum", ("multimodal/vision_tokens_sum", "vision_tokens_sum")),
            (
                "vision_tokens_max_over_mean",
                ("multimodal/vision_tokens_max_over_mean", "vision_tokens_max_over_mean"),
            ),
            ("video_tokens_sum", ("multimodal/video_tokens_sum", "video_tokens_sum")),
            ("video_tokens_max_over_mean", ("multimodal/video_tokens_max_over_mean", "video_tokens_max_over_mean")),
            ("audio_tokens_sum", ("multimodal/audio_tokens_sum", "audio_tokens_sum")),
            ("audio_tokens_max_over_mean", ("multimodal/audio_tokens_max_over_mean", "audio_tokens_max_over_mean")),
            (
                "flops_max_over_mean",
                ("multimodal/flops_max_over_mean", "omni/flops_max_over_mean", "flops_max_over_mean"),
            ),
        )
        multimodal_dict: Dict[str, Optional[float]] = {}
        for out_key, aliases in multimodal_aliases:
            val = _lookup_metric(env_metrics, *aliases)
            if val is not None:
                fval = _safe_float(val)
                if fval is not None:
                    multimodal_dict[out_key] = fval
        if tokens_max_over_mean is not None:
            multimodal_dict["tokens_max_over_mean"] = tokens_max_over_mean
        if seqlen_sq_max_over_mean is not None:
            multimodal_dict["seqlen_sq_max_over_mean"] = seqlen_sq_max_over_mean
        if multimodal_dict:
            record["multimodal"] = multimodal_dict

        router_metrics = {
            k.removeprefix("moe/"): _safe_float(v)
            for k, v in env_metrics.items()
            if k.startswith("moe/") and isinstance(v, (int, float))
        }
        if router_metrics:
            record["router"] = router_metrics

        comm_audit_metrics = {
            k.removeprefix("comm_audit/"): _safe_float(v)
            for k, v in env_metrics.items()
            if k.startswith("comm_audit/") and isinstance(v, (int, float))
        }
        if comm_audit_metrics:
            record["comm_audit"] = comm_audit_metrics

        lr_groups = {
            k.removeprefix("environ/"): _safe_float(v)
            for k, v in env_metrics.items()
            if k.startswith("environ/lr_group_") and isinstance(v, (int, float))
        }
        if lr_groups:
            record["lr_groups"] = lr_groups

        if diagnostics is not None:
            record["diagnostics"] = diagnostics

        self._step_records.append(record)
        fh = self._ensure_jsonl_open(output_dir)
        fh.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        fh.flush()

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        enabled, warmup_steps, sync_window, _diagnostic_interval = self._get_metrics_config()
        try:
            if not enabled:
                return

            step = int(getattr(state, "global_step", 0))
            if (
                sync_window
                and self._steady_window_sync_start is not None
                and self._steady_sync_wall_time_s is None
                and step > (self._steady_window_start_step or 0)
            ):
                synchronize()
                self._steady_sync_wall_time_s = time.perf_counter() - self._steady_window_sync_start

            output_dir = self._get_output_dir()
            if not output_dir or not self._is_rank0():
                return

            args = self._get_args()
            train_args = getattr(args, "train", None) if args is not None else None
            empty_cache_steps = int(getattr(train_args, "empty_cache_steps", 0) or 0)
            is_offline_embedding = getattr(train_args, "training_task", None) == "offline_embedding"

            records = self._step_records
            warmup_records = [r for r in records if r["step"] <= warmup_steps]
            profiler_records = [r for r in records if r["profiler_active"]]
            steady_records = [r for r in records if r["step"] > warmup_steps and not r["profiler_active"]]

            steady_fallback_used = False
            if not steady_records and records:
                steady_fallback_used = True
                non_profiled = [r for r in records if not r["profiler_active"]]
                steady_records = non_profiled if non_profiled else list(records)

            def _extract_steady(section: str, key: str) -> List[float]:
                vals: List[float] = []
                for rec in steady_records:
                    val = rec.get(section, {}).get(key)
                    if val is not None and math.isfinite(float(val)):
                        vals.append(float(val))
                return vals

            steady_grad_norms = (
                []
                if is_offline_embedding
                else [
                    float(r["grad_norm"])
                    for r in steady_records
                    if r.get("grad_norm") is not None and r.get("grad_norm_is_finite", False)
                ]
            )

            steady_state = {
                "step_time_s": _summarize_distribution(_extract_steady("timing", "step_time_s")),
                "tokens_per_s": _summarize_distribution(_extract_steady("throughput", "tokens_per_s")),
                "tflops_per_gpu": _summarize_distribution(_extract_steady("throughput", "tflops_per_gpu")),
                "mfu_pct": _summarize_distribution(_extract_steady("throughput", "mfu_pct")),
                "grad_norm": _summarize_distribution(steady_grad_norms),
            }

            finite_losses = [float(r["loss"]) for r in records if r["loss"] is not None and r["loss_is_finite"]]
            finite_grad_norms = [
                float(r["grad_norm"]) for r in records if r["grad_norm"] is not None and r["grad_norm_is_finite"]
            ]
            nan_or_inf_steps = sum(1 for r in records if not r["loss_is_finite"] or not r["grad_norm_is_finite"])
            steady_alloc_retries_total = int(
                sum(int(r["memory"].get("step_alloc_retries") or 0) for r in steady_records)
            )
            steady_recompiles_total = int(
                sum(int(r["compile"].get("frames_compiled_delta") or 0) for r in steady_records)
            )
            steady_triton_compiles_total = int(
                sum(int(r["compile"].get("triton_compiles_delta") or 0) for r in steady_records)
            )
            steady_triton_cache_hits_total = int(
                sum(int(r["compile"].get("triton_cache_hits_delta") or 0) for r in steady_records)
            )
            steady_triton_load_ms_total = _safe_float(
                sum(float(r["compile"].get("triton_load_ms") or 0.0) for r in steady_records)
            )

            def _is_empty_cache_step(rec: Dict[str, Any]) -> bool:
                return empty_cache_steps > 0 and int(rec["step"]) % empty_cache_steps == 0

            steady_device_allocs_total = int(
                sum(
                    int(r["memory"].get("step_device_allocs") or 0)
                    for r in steady_records
                    if not _is_empty_cache_step(r)
                )
            )
            steady_device_frees_total = int(
                sum(
                    int(r["memory"].get("step_device_frees") or 0)
                    for r in steady_records
                    if not _is_empty_cache_step(r)
                )
            )
            total_ooms = int(sum(int(r["memory"].get("step_ooms") or 0) for r in records))

            alloc_vals = [
                float(r["memory"]["lifetime_max_allocated_gb"])
                for r in records
                if r["memory"].get("lifetime_max_allocated_gb") is not None
            ]
            res_vals = [
                float(r["memory"]["lifetime_max_reserved_gb"])
                for r in records
                if r["memory"].get("lifetime_max_reserved_gb") is not None
            ]
            vram_total_vals = [
                float(r["memory"]["vram_total_gb"]) for r in records if r["memory"].get("vram_total_gb") is not None
            ]
            vram_total_gb = max(vram_total_vals) if vram_total_vals else self._vram_total_gb
            headroom_vals = [
                float(r["memory"]["headroom_gb"]) for r in records if r["memory"].get("headroom_gb") is not None
            ]
            alloc_headroom_vals = [
                float(r["memory"]["allocator_headroom_gb"])
                for r in records
                if r["memory"].get("allocator_headroom_gb") is not None
            ]
            device_used_vals = []
            for r in records:
                d_val = r["memory"].get("peak_device_used_gb")
                if d_val is None:
                    d_val = r["memory"].get("device_used_gb")
                if d_val is not None:
                    device_used_vals.append(float(d_val))
            outside_vals = [
                float(r["memory"]["non_pytorch_gb"]) for r in records if r["memory"].get("non_pytorch_gb") is not None
            ]
            frag_vals = [
                float(r["memory"]["frag_ratio"])
                for r in (steady_records or records)
                if r["memory"].get("frag_ratio") is not None
            ]
            inactive_split_vals = [
                float(r["memory"]["inactive_split_peak_gb"])
                for r in records
                if r["memory"].get("inactive_split_peak_gb") is not None
            ]

            clean_pairs = _clean_steady_pairs(records, steady_records)
            outside_leak_mb = _compute_clean_steady_slope_mb_per_step(
                clean_pairs, lambda r: r["memory"].get("non_pytorch_gb")
            )
            proc_rss_vals = [
                float(r["memory"]["proc_rss_gb"]) for r in records if r["memory"].get("proc_rss_gb") is not None
            ]
            host_rss_max_gb = max(proc_rss_vals) if proc_rss_vals else None
            host_rss_step1_gb = proc_rss_vals[0] if proc_rss_vals else None
            host_rss_growth_gb = _compute_clean_steady_growth_gb(
                clean_pairs,
                steady_records,
                lambda r: r["memory"].get("proc_rss_gb"),
                steady_fallback_used=steady_fallback_used,
            )
            proc_rss_steady_leak_mb = _compute_clean_steady_slope_mb_per_step(
                clean_pairs, lambda r: r["memory"].get("proc_rss_gb")
            )

            cpu_used_vals = [
                float(r["memory"]["cpu_used_gb"]) for r in records if r["memory"].get("cpu_used_gb") is not None
            ]
            cpu_avail_vals = [
                float(r["memory"]["cpu_avail_gb"]) for r in records if r["memory"].get("cpu_avail_gb") is not None
            ]
            cpu_pct_vals = [
                float(r["memory"]["cpu_used_pct"]) for r in records if r["memory"].get("cpu_used_pct") is not None
            ]

            lifetime_max_alloc_gb = max(alloc_vals) if alloc_vals else None
            lifetime_max_res_gb = max(res_vals) if res_vals else None
            device_used_max_gb = max(device_used_vals) if device_used_vals else None
            outside_allocator_max_gb = max(outside_vals) if outside_vals else None
            allocator_frag_pct: Optional[float] = None
            if lifetime_max_alloc_gb is not None and lifetime_max_res_gb is not None and lifetime_max_res_gb > 0.0:
                allocator_frag_pct = _safe_float(max(0.0, (1.0 - lifetime_max_alloc_gb / lifetime_max_res_gb) * 100.0))
            elif frag_vals:
                allocator_frag_pct = _safe_float(max(frag_vals) * 100.0)

            true_headroom_min_gb: Optional[float] = None
            if vram_total_gb is not None and device_used_max_gb is not None:
                true_headroom_min_gb = _safe_float(vram_total_gb - device_used_max_gb)

            straggler_vals = [
                float(r["timing"]["straggler_ratio"])
                for r in (steady_records or records)
                if r["timing"].get("straggler_ratio") is not None
            ]
            straggler_imb_vals = [
                float(r["timing"]["straggler_imbalance_ratio"])
                for r in (steady_records or records)
                if r["timing"].get("straggler_imbalance_ratio") is not None
            ]
            max_straggler_ratio = max(straggler_vals) if straggler_vals else None
            max_straggler_imbalance_ratio = max(straggler_imb_vals) if straggler_imb_vals else None

            _, max_grad_norm_configured = self._resolve_max_grad_norm()
            grad_clip_steps = sum(1 for r in records if r.get("grad_clipped"))
            eligible_all = len(self._clip_eligible_steps)
            grad_clip_rate = _safe_float(grad_clip_steps / eligible_all) if eligible_all > 0 else None

            steady_eligible = [r for r in steady_records if int(r["step"]) in self._clip_eligible_steps]
            steady_clip_steps = sum(1 for r in steady_eligible if r.get("grad_clipped"))
            steady_grad_clip_rate = _safe_float(steady_clip_steps / len(steady_eligible)) if steady_eligible else None

            gn_spike_steps = [int(r["step"]) for r in records if r.get("grad_norm_spike")]
            loss_spike_steps = [int(r["step"]) for r in records if r.get("loss_spike")]

            vram_block: Dict[str, Any] = {
                "vram_total_gb": vram_total_gb,
                "allocator_allocated_max_gb": lifetime_max_alloc_gb,
                "allocator_reserved_max_gb": lifetime_max_res_gb,
                "allocator_frag_pct": allocator_frag_pct,
                "device_used_max_gb": device_used_max_gb,
                "outside_allocator_max_gb": outside_allocator_max_gb,
                "outside_allocator_leak_mb_per_step": outside_leak_mb,
                "allocator_headroom_min_gb": min(alloc_headroom_vals) if alloc_headroom_vals else None,
                "true_headroom_min_gb": true_headroom_min_gb,
            }

            host_memory_block: Dict[str, Any] = {
                "proc_rss_step1_gb": host_rss_step1_gb,
                "proc_rss_max_gb": host_rss_max_gb,
                "proc_rss_growth_gb": host_rss_growth_gb,
                "proc_rss_steady_leak_mb_per_step": proc_rss_steady_leak_mb,
                "system_used_max_gb": max(cpu_used_vals) if cpu_used_vals else None,
                "system_available_min_gb": min(cpu_avail_vals) if cpu_avail_vals else None,
                "system_used_max_pct": max(cpu_pct_vals) if cpu_pct_vals else None,
            }

            stability_block: Dict[str, Any] = {
                "nan_or_inf_steps": int(nan_or_inf_steps),
                "max_grad_norm_configured": max_grad_norm_configured,
                "grad_clip_steps": int(grad_clip_steps),
                "grad_clip_rate": grad_clip_rate,
                "steady_grad_clip_rate": steady_grad_clip_rate,
                "max_grad_norm_seen": max(finite_grad_norms) if finite_grad_norms else None,
                "grad_norm_spike_count": len(gn_spike_steps),
                "grad_norm_spike_steps": gn_spike_steps[:_MAX_SPIKE_STEPS_SUMMARY],
                "loss_spike_count": len(loss_spike_steps),
                "loss_spike_steps": loss_spike_steps[:_MAX_SPIKE_STEPS_SUMMARY],
                "steady_alloc_retries_total": steady_alloc_retries_total,
                "steady_recompiles_total": steady_recompiles_total,
                "steady_triton_compiles_total": steady_triton_compiles_total,
                "max_straggler_ratio": max_straggler_ratio,
                "max_straggler_imbalance_ratio": max_straggler_imbalance_ratio,
                "adam_underflow_ratio_last": self._adam_underflow_ratio_last,
                "adam_extreme_ratio_count_max": self._adam_extreme_ratio_count_max,
                "adam_max_update_ratio_max": self._adam_max_update_ratio_max,
                "adam_update_rms_last": self._adam_update_rms_last,
            }

            summary: Dict[str, Any] = {
                "schema_version": 1,
                "status": "completed",
                "timestamp_utc": _utc_now_iso(),
                "total_steps": len(records),
                "warmup_step_count": len(warmup_records),
                "profiler_step_count": len(profiler_records),
                "steady_step_count": len(steady_records),
                "steady_fallback_used": steady_fallback_used,
                "steady_state": steady_state,
                "vram": vram_block,
                "host_memory": host_memory_block,
                "stability": stability_block,
                "loss_first_5": finite_losses[:5],
                "loss_last_5": finite_losses[-5:],
                "min_loss": min(finite_losses) if finite_losses else None,
                "nan_or_inf_steps": int(nan_or_inf_steps),
                "steady_alloc_retries_total": steady_alloc_retries_total,
                "steady_recompiles_total": steady_recompiles_total,
                "lifetime_max_allocated_gb": lifetime_max_alloc_gb,
                "lifetime_max_reserved_gb": lifetime_max_res_gb,
                "memory_headroom_min_gb": min(headroom_vals) if headroom_vals else None,
                "max_straggler_ratio": max_straggler_ratio,
                "steady_sync_wall_time_s": _safe_float(self._steady_sync_wall_time_s),
                "device_used_max_gb": device_used_max_gb,
                "outside_allocator_max_gb": outside_allocator_max_gb,
                "outside_allocator_leak_mb_per_step": outside_leak_mb,
                "host_rss_max_gb": host_rss_max_gb,
                "host_rss_growth_gb": host_rss_growth_gb,
                "max_frag_ratio": max(frag_vals) if frag_vals else None,
                "max_inactive_split_gb": max(inactive_split_vals) if inactive_split_vals else None,
                "steady_device_allocs_total": steady_device_allocs_total,
                "steady_device_frees_total": steady_device_frees_total,
                "total_ooms": total_ooms,
                "steady_triton_compiles_total": steady_triton_compiles_total,
                "steady_triton_cache_hits_total": steady_triton_cache_hits_total,
                "steady_triton_load_ms_total": steady_triton_load_ms_total,
                "startup_timing": self._startup_timing_completed or self._startup_timing_base,
            }
            raw_comm_audit = getattr(state, "comm_audit_summary", None)
            if isinstance(raw_comm_audit, Mapping):
                summary["comm_audit"] = {k: v for k, v in raw_comm_audit.items() if k != "ranks"}

            os.makedirs(output_dir, exist_ok=True)
            summary_path = os.path.join(output_dir, "run_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, allow_nan=False)
                f.write("\n")
        finally:
            self._close_jsonl()
