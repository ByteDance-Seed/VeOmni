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

import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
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


logger = logging.get_logger(__name__)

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


def _detect_git_commit() -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            return commit or None
    except Exception:
        pass
    return None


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


def _unwrap_trainer_core(trainer: Any) -> Any:
    if trainer is None:
        return None
    base = trainer.__dict__.get("base") if hasattr(trainer, "__dict__") else None
    return base if base is not None else trainer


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
        "mean": _safe_float(mean_val),
        "min": _safe_float(clean[0]),
        "max": _safe_float(clean[-1]),
        "cv": _safe_float(cv_val),
    }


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
    """Read local-rank allocator stats via veomni device abstraction with zero collectives."""
    snapshot: Dict[str, Any] = {
        "device_type": get_device_type(),
        "allocated_gb": None,
        "reserved_gb": None,
        "max_allocated_gb": None,
        "num_alloc_retries": None,
        "inactive_split_bytes": None,
    }
    if get_device_type() == "cpu":
        return snapshot

    dev_mod = get_torch_device()
    try:
        if hasattr(dev_mod, "is_available") and not dev_mod.is_available():
            return snapshot
        if hasattr(dev_mod, "memory_allocated"):
            snapshot["allocated_gb"] = _safe_float(dev_mod.memory_allocated() / (1024**3))
        if hasattr(dev_mod, "memory_reserved"):
            snapshot["reserved_gb"] = _safe_float(dev_mod.memory_reserved() / (1024**3))
        if hasattr(dev_mod, "max_memory_allocated"):
            snapshot["max_allocated_gb"] = _safe_float(dev_mod.max_memory_allocated() / (1024**3))
        if hasattr(dev_mod, "memory_stats"):
            stats = dev_mod.memory_stats() or {}
            retries = stats.get("num_alloc_retries")
            if retries is not None:
                snapshot["num_alloc_retries"] = int(retries)
            inactive = stats.get("inactive_split_bytes.all.current", stats.get("inactive_split_bytes"))
            if inactive is not None:
                snapshot["inactive_split_bytes"] = int(inactive)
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

    def _get_metrics_config(self) -> Tuple[bool, int, bool]:
        args = self._get_args()
        train_args = getattr(args, "train", None) if args is not None else None
        cfg = getattr(train_args, "metrics", None) if train_args is not None else None
        if cfg is None:
            return True, 3, False
        return (
            bool(getattr(cfg, "enable", True)),
            int(getattr(cfg, "steady_warmup_steps", 3)),
            bool(getattr(cfg, "sync_steady_window", False)),
        )

    def _resolve_parallel_and_memory_saving(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        args = self._get_args()
        core = _unwrap_trainer_core(self.trainer)
        model_args = getattr(args, "model", None) if args is not None else None
        accel = getattr(model_args, "accelerator", None) if model_args is not None else None

        model_obj = None
        for owner in (self.trainer, core):
            if owner is None:
                continue
            try:
                model_obj = getattr(owner, "model", None)
            except Exception:
                model_obj = None
            if model_obj is not None:
                break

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

    def _build_manifest(self) -> Dict[str, Any]:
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

        return {
            "schema_version": 1,
            "timestamp_utc": _utc_now_iso(),
            "git_commit": _detect_git_commit(),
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
        enabled, warmup_steps, sync_window = self._get_metrics_config()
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
        manifest = self._build_manifest()
        manifest_path = os.path.join(output_dir, "run_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
            f.write("\n")

        self._ensure_jsonl_open(output_dir)

    def on_step_end(
        self,
        state: TrainerState,
        loss: float = 0.0,
        loss_dict: Optional[Dict[str, float]] = None,
        grad_norm: Union[float, torch.Tensor] = 0.0,
        aux_metrics: Optional[Dict[str, float]] = None,
        **kwargs,
    ) -> None:
        enabled, warmup_steps, sync_window = self._get_metrics_config()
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

        output_dir = self._get_output_dir()
        if not output_dir or not self._is_rank0():
            self._last_step_end_perf = now_perf
            return

        step_wall_s = max(0.0, now_perf - self._last_step_end_perf)
        wall_elapsed_s = max(0.0, now_perf - self._train_start_perf)
        self._last_step_end_perf = now_perf

        core = _unwrap_trainer_core(self.trainer)
        train_metrics = getattr(self.trainer, "step_train_metrics", None)
        if train_metrics is None:
            train_metrics = getattr(core, "step_train_metrics", None) or {}
        env_metrics = getattr(self.trainer, "step_env_metrics", None)
        if env_metrics is None:
            env_metrics = getattr(core, "step_env_metrics", None) or {}

        step_timing = getattr(state, "step_timing", None) or {}

        args = self._get_args()
        profile_cfg = getattr(getattr(args, "train", None), "profile", None) if args is not None else None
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
            ("straggler_ratio", ("timing/straggler_ratio", "straggler_ratio", "environ/straggler_ratio")),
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
        headroom_gb = _safe_float(_lookup_metric(env_metrics, "memory/headroom(GB)", "headroom_gb"))
        if headroom_gb is None and vram_total_gb is not None:
            ref_res = step_peak_res_gb if step_peak_res_gb is not None else lifetime_max_res_gb
            if ref_res is not None:
                headroom_gb = _safe_float(vram_total_gb - ref_res)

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

        memory_dict: Dict[str, Any] = {
            "step_peak_allocated_gb": step_peak_alloc_gb,
            "rank_min_peak_allocated_gb": rank_min_peak_alloc_gb,
            "step_peak_reserved_gb": step_peak_res_gb,
            "lifetime_max_allocated_gb": lifetime_max_alloc_gb,
            "lifetime_max_reserved_gb": lifetime_max_res_gb,
            "active_allocated_gb": active_alloc_gb,
            "vram_total_gb": vram_total_gb,
            "headroom_gb": headroom_gb,
            "step_alloc_retries": step_alloc_retries,
            "total_alloc_retries": total_alloc_retries,
            "proc_rss_gb": proc_rss_gb,
        }

        curr_frames_ok = _read_dynamo_frames_ok()
        dynamo_delta = max(0, curr_frames_ok - self._last_frames_ok)
        self._last_frames_ok = curr_frames_ok
        explicit_compile_delta = _lookup_metric(
            env_metrics, "frames_compiled_delta", "recompiles_delta", "compile/frames_compiled_delta"
        )
        frames_compiled_delta = int(explicit_compile_delta) if explicit_compile_delta is not None else dynamo_delta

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
            "losses": extra_losses,
            "timing": timing_dict,
            "throughput": throughput_dict,
            "memory": memory_dict,
            "compile": {
                "frames_compiled_delta": frames_compiled_delta,
            },
        }

        router_metrics = {
            k.removeprefix("moe/"): _safe_float(v)
            for k, v in env_metrics.items()
            if k.startswith("moe/") and isinstance(v, (int, float))
        }
        if router_metrics:
            record["router"] = router_metrics

        lr_groups = {
            k.removeprefix("environ/"): _safe_float(v)
            for k, v in env_metrics.items()
            if k.startswith("environ/lr_group_") and isinstance(v, (int, float))
        }
        if lr_groups:
            record["lr_groups"] = lr_groups

        self._step_records.append(record)
        fh = self._ensure_jsonl_open(output_dir)
        fh.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        fh.flush()

    def on_train_end(self, state: TrainerState, **kwargs) -> None:
        enabled, warmup_steps, sync_window = self._get_metrics_config()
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

            steady_state = {
                "step_time_s": _summarize_distribution(_extract_steady("timing", "step_time_s")),
                "tokens_per_s": _summarize_distribution(_extract_steady("throughput", "tokens_per_s")),
                "tflops_per_gpu": _summarize_distribution(_extract_steady("throughput", "tflops_per_gpu")),
                "mfu_pct": _summarize_distribution(_extract_steady("throughput", "mfu_pct")),
            }

            finite_losses = [float(r["loss"]) for r in records if r["loss"] is not None and r["loss_is_finite"]]
            nan_or_inf_steps = sum(1 for r in records if not r["loss_is_finite"] or not r["grad_norm_is_finite"])
            steady_alloc_retries_total = int(
                sum(int(r["memory"].get("step_alloc_retries") or 0) for r in steady_records)
            )
            steady_recompiles_total = int(
                sum(int(r["compile"].get("frames_compiled_delta") or 0) for r in steady_records)
            )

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
            headroom_vals = [
                float(r["memory"]["headroom_gb"]) for r in records if r["memory"].get("headroom_gb") is not None
            ]
            straggler_vals = [
                float(r["timing"]["straggler_ratio"])
                for r in (steady_records or records)
                if r["timing"].get("straggler_ratio") is not None
            ]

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
                "loss_first_5": finite_losses[:5],
                "loss_last_5": finite_losses[-5:],
                "min_loss": min(finite_losses) if finite_losses else None,
                "nan_or_inf_steps": int(nan_or_inf_steps),
                "steady_alloc_retries_total": steady_alloc_retries_total,
                "steady_recompiles_total": steady_recompiles_total,
                "lifetime_max_allocated_gb": max(alloc_vals) if alloc_vals else None,
                "lifetime_max_reserved_gb": max(res_vals) if res_vals else None,
                "memory_headroom_min_gb": min(headroom_vals) if headroom_vals else None,
                "max_straggler_ratio": max(straggler_vals) if straggler_vals else None,
                "steady_sync_wall_time_s": _safe_float(self._steady_sync_wall_time_s),
            }

            os.makedirs(output_dir, exist_ok=True)
            summary_path = os.path.join(output_dir, "run_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, allow_nan=False)
                f.write("\n")
        finally:
            self._close_jsonl()
