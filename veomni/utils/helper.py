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


"""Helper utils"""

import datetime
import gc
import logging as builtin_logging
import math
import os
import random
import subprocess
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import psutil
import torch
import torch.distributed as dist
import torch.nn as nn
import transformers
from transformers import set_seed as set_seed_func

from ..distributed.parallel_state import get_parallel_state
from . import logging
from .constants import IGNORE_INDEX
from .count_flops import VeomniFlopsCounter
from .device import (
    IS_CUDA_AVAILABLE,
    IS_MLU_AVAILABLE,
    IS_NPU_AVAILABLE,
    IS_XPU_AVAILABLE,
    get_device_mem_info,
    get_device_total_memory_bytes,
    get_device_type,
    get_torch_device,
    reset_peak_memory_stats,
)
from .dist_utils import all_reduce
from .flops_meter import get_flops_metadata_callback
from .multisource_utils import parse_multisource_config
from .seqlen_pos_transform_utils import valid_seqlens_from_cu_seqlens
from .triton_metrics import get_and_reset_triton_metrics, maybe_install_triton_hooks, reset_triton_metrics


try:
    import hdfs_io
    from hdfs_io import copy
except (ImportError, ModuleNotFoundError):
    from veomni.utils import hdfs_io
    from veomni.utils.hdfs_io import copy

if IS_NPU_AVAILABLE:
    import torch_npu


# internal use
VALID_CONFIG_TYPE = None
VEOMNI_UPLOAD_CMD = None
FlopsCounter = None


def convert_hdfs_fuse_path(*args, **kwargs):
    if len(args) > 0:
        return args[0]
    return kwargs.get("path", None)


if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from transformers import PretrainedConfig

    from ..distributed.parallel_state import ParallelState
    from ..lora import VeOmniLoraConfig


logger = logging.get_logger(__name__)

CACHE_DIR = os.path.expanduser(os.getenv("CACHE_DIR", os.path.join("~/.cache", "veomni")))


def _compute_seqlens(micro_batch: Dict[str, "torch.Tensor"], *, per_sequence: bool = False) -> List[int]:
    cu = micro_batch.get("cu_seq_lens_q")
    if cu is None and per_sequence:
        cu = micro_batch.get("cu_seqlens")
    if cu is not None:
        # packed micro batch
        tail_padding_length = micro_batch.get("tail_padding_length", None if "cu_seq_lens_q" in micro_batch else 0)
        seqlens = valid_seqlens_from_cu_seqlens(
            cu,
            tail_padding_length=int(tail_padding_length) if tail_padding_length is not None else None,
        ).tolist()
        return seqlens

    elif "attention_mask" in micro_batch:
        # unpacked sample
        attention_mask = micro_batch["attention_mask"]
        if per_sequence and attention_mask.ndim == 2:
            return attention_mask.sum(dim=-1).tolist()
        seqlens = attention_mask.sum().item()
        return [seqlens]
    elif "chosen_attention_mask" in micro_batch:
        # DPO preference pair — report combined chosen + rejected length
        chosen_len = micro_batch["chosen_attention_mask"].sum().item()
        rejected_len = micro_batch["rejected_attention_mask"].sum().item()
        return [chosen_len + rejected_len]
    else:
        return [0]


def _modality_seqlens(
    micro_batch: Dict[str, "torch.Tensor"], config: Optional["PretrainedConfig"] = None
) -> tuple[list[int], list[int], list[int]]:
    """Split the existing encoder FLOP inputs by modality before flattening."""

    def grid_lengths(key):
        grid = micro_batch.get(key)
        if grid is None:
            return []
        return torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).tolist()

    vision = grid_lengths("image_grid_thw")
    if not vision and getattr(config, "model_type", None) == "gemma3":
        pixel_values = micro_batch.get("pixel_values")
        if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 4:
            patch_size = config.vision_config.patch_size
            tokens_per_image = (pixel_values.shape[-2] // patch_size) * (pixel_values.shape[-1] // patch_size)
            vision = [tokens_per_image] * pixel_values.shape[0]
    return vision, grid_lengths("video_grid_thw"), grid_lengths("audio_grid_thw")


def _compute_image_seqlens(
    micro_batch: Dict[str, "torch.Tensor"], config: Optional["PretrainedConfig"] = None
) -> List[int]:
    vision, video, audio = _modality_seqlens(micro_batch, config)
    return vision + video + audio


def _as_index_list(ds_idx: Any) -> List[int]:
    """Normalize a batch's per-sample source indices to a plain ``list[int]``.

    Three shapes reach this: a tensor (``PackingCollator`` concatenates per-sample
    indices), a list (a collator that keeps them per sample), or a bare int (a
    single-sample micro batch).
    """
    if isinstance(ds_idx, torch.Tensor):
        return ds_idx.tolist()
    if isinstance(ds_idx, list):
        return [int(idx) for idx in ds_idx]
    return [int(ds_idx)]


def _get_multisource_ds_idx(micro_batch: Dict[str, "torch.Tensor"]) -> List[int]:
    ds_idx = micro_batch.pop("ds_idx")
    micro_batch.pop("source_name", None)
    micro_batch.pop("cur_token_num", None)
    return _as_index_list(ds_idx)


_LIFETIME_MAX_ALLOCATED_GB: float = 0.0
_LIFETIME_MAX_RESERVED_GB: float = 0.0
_LAST_LOCAL_ALLOC_RETRIES: int = 0
_LAST_LOCAL_DEV_ALLOCS: int | None = None
_LAST_LOCAL_DEV_FREES: int | None = None
_LAST_LOCAL_OOMS: int | None = None


def _reset_memory_meter_state() -> None:
    """Start a new meter lifetime with fresh watermarks and local baselines."""
    global _LIFETIME_MAX_ALLOCATED_GB, _LIFETIME_MAX_RESERVED_GB, _LAST_LOCAL_ALLOC_RETRIES
    global _LAST_LOCAL_DEV_ALLOCS, _LAST_LOCAL_DEV_FREES, _LAST_LOCAL_OOMS
    _LIFETIME_MAX_ALLOCATED_GB = 0.0
    _LIFETIME_MAX_RESERVED_GB = 0.0
    _LAST_LOCAL_ALLOC_RETRIES = 0
    _LAST_LOCAL_DEV_ALLOCS = _LAST_LOCAL_DEV_FREES = _LAST_LOCAL_OOMS = None
    reset_triton_metrics()


def _allocator_step_deltas(stats: dict) -> tuple[int, int, int]:
    """Difference counters locally: the busiest rank may change between steps."""
    global _LAST_LOCAL_DEV_ALLOCS, _LAST_LOCAL_DEV_FREES, _LAST_LOCAL_OOMS
    allocs = int(stats.get("num_device_alloc", stats.get("segment.all.allocated", 0)))
    frees = int(stats.get("num_device_free", stats.get("segment.all.freed", 0)))
    ooms = int(stats.get("num_ooms", 0))
    deltas = (
        max(0, allocs - _LAST_LOCAL_DEV_ALLOCS) if _LAST_LOCAL_DEV_ALLOCS is not None else 0,
        max(0, frees - _LAST_LOCAL_DEV_FREES) if _LAST_LOCAL_DEV_FREES is not None else 0,
        max(0, ooms - _LAST_LOCAL_OOMS) if _LAST_LOCAL_OOMS is not None else 0,
    )
    _LAST_LOCAL_DEV_ALLOCS, _LAST_LOCAL_DEV_FREES, _LAST_LOCAL_OOMS = allocs, frees, ooms
    return deltas


def _get_process_rss_gb() -> float:
    """Return current process resident set size (RSS) in GiB."""
    try:
        with open("/proc/self/statm", encoding="utf-8") as f:
            fields = f.read().split()
        if len(fields) >= 2:
            return (int(fields[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024**3)
    except Exception:
        pass
    try:
        return psutil.Process().memory_info().rss / (1024**3)
    except Exception:
        return 0.0


def compute_device_memory_metrics(
    *,
    reset_step_peak: bool = True,
    step_compute_s: Optional[float] = None,
    data_wait_s: Optional[float] = None,
    extra_max_scalars: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Device + host memory metrics (and optional step timing), reduced across all ranks.

    Shared by :class:`EnvironMeter` (single model) and
    :class:`veomni.utils.omni_helper.OmniEnvironMeter` (OmniModel) — these are
    module-agnostic and depend only on the device, so both meters report them
    identically. Used memory and usage take the max over ranks, available host
    memory and minimum rank peak memory use negated max-reduction in the same
    single collective so zero extra collectives are issued.
    """
    global _LIFETIME_MAX_ALLOCATED_GB, _LIFETIME_MAX_RESERVED_GB, _LAST_LOCAL_ALLOC_RETRIES

    dev = get_torch_device()
    max_alloc_fn = getattr(dev, "max_memory_allocated", None)
    raw_peak_allocated = float(max_alloc_fn()) if callable(max_alloc_fn) else 0.0
    step_peak_allocated = raw_peak_allocated / (1024**3)

    max_res_fn = getattr(dev, "max_memory_reserved", None)
    raw_peak_reserved = float(max_res_fn()) if callable(max_res_fn) else 0.0

    active_alloc_fn = getattr(dev, "memory_allocated", None)
    active_allocated = float(active_alloc_fn()) / (1024**3) if callable(active_alloc_fn) else 0.0

    # The Intel GPU caching allocator does not count retries, and CPU exposes no memory_stats.
    memory_stats_fn = getattr(dev, "memory_stats", None)
    memory_stats = memory_stats_fn() if callable(memory_stats_fn) else {}
    if not isinstance(memory_stats, dict):
        memory_stats = {}
    num_alloc_retries = int(memory_stats.get("num_alloc_retries", 0))
    local_retry_delta = max(0, num_alloc_retries - _LAST_LOCAL_ALLOC_RETRIES)
    _LAST_LOCAL_ALLOC_RETRIES = num_alloc_retries
    step_dev_allocs, step_dev_frees, step_ooms = _allocator_step_deltas(memory_stats)
    frag_ratio = 1.0 - raw_peak_allocated / raw_peak_reserved if raw_peak_reserved > 0 else 0.0
    inactive_split_peak_gb = float(memory_stats.get("inactive_split_bytes.all.peak", 0)) / (1024**3)

    # Estimate physical peak on each rank before reducing: the largest allocator
    # peak and the largest outside-allocator usage need not share a device.
    reserved_fn = getattr(dev, "memory_reserved", None)
    cur_reserved_b = float(reserved_fn()) if callable(reserved_fn) else raw_peak_reserved
    mem_info = get_device_mem_info(dev)
    device_used_gb = peak_device_used_gb = non_pytorch_gb = -1.0
    if mem_info is not None:
        free_b, total_b = mem_info
        device_used_gb = (total_b - free_b) / (1024**3)
        non_pytorch_gb = max(0.0, (total_b - free_b - cur_reserved_b) / (1024**3))
        peak_device_used_gb = max(device_used_gb, raw_peak_reserved / (1024**3) + non_pytorch_gb)
    else:
        total_b = get_device_total_memory_bytes(dev)
    vram_total_gb = total_b / (1024**3)
    triton = get_and_reset_triton_metrics()
    proc_rss_gb = _get_process_rss_gb()

    try:
        cpu_memory_info = psutil.virtual_memory()
        cpu_used = float(cpu_memory_info.used)
        cpu_percent = float(cpu_memory_info.percent)
        cpu_avail = float(cpu_memory_info.available)
    except Exception:
        cpu_used = 0.0
        cpu_percent = 0.0
        cpu_avail = 0.0

    if reset_step_peak:
        reset_peak_memory_stats(dev)

    # One max-reduce: the min of a non-negative metric is -max(-x).
    # Keep the first 6 slots aligned with legacy callers/tests, and append new
    # per-step memory and optional timing metrics into the same collective.
    packed: List[float] = [
        raw_peak_allocated,
        raw_peak_reserved,
        float(num_alloc_retries),
        cpu_used,
        cpu_percent,
        -cpu_avail,
        -step_peak_allocated,
        active_allocated,
        proc_rss_gb,
    ]
    if step_compute_s is not None:
        step_s = float(step_compute_s)
        wait_s = float(data_wait_s or 0.0)
        packed.extend([step_s, -step_s, wait_s])

    ext = len(packed)
    packed.extend(
        [
            device_used_gb,
            peak_device_used_gb,
            non_pytorch_gb,
            frag_ratio,
            inactive_split_peak_gb,
            float(step_dev_allocs),
            float(step_dev_frees),
            float(step_ooms),
            float(triton["triton_compiles_delta"]),
            float(triton["triton_cache_hits_delta"]),
            float(triton["triton_loads_delta"]),
            float(triton["triton_load_ms"]),
            float(local_retry_delta),
        ]
    )
    extra_start = len(packed)
    if extra_max_scalars is not None:
        packed.extend(extra_max_scalars)

    reduced = list(all_reduce(tuple(packed), op="max"))
    if len(reduced) < len(packed):
        reduced.extend(packed[len(reduced) :])

    max_step_alloc = float(reduced[0]) / (1024**3)
    max_step_reserved = float(reduced[1]) / (1024**3)
    max_retries = int(round(float(reduced[2])))
    cpu_used_memory = float(reduced[3])
    cpu_memory_usage = float(reduced[4])
    neg_cpu_available_memory = float(reduced[5])
    min_step_alloc = max(0.0, -float(reduced[6]))
    max_active_alloc = float(reduced[7])
    max_proc_rss_gb = float(reduced[8])

    _LIFETIME_MAX_ALLOCATED_GB = max(_LIFETIME_MAX_ALLOCATED_GB, max_step_alloc)
    _LIFETIME_MAX_RESERVED_GB = max(_LIFETIME_MAX_RESERVED_GB, max_step_reserved)
    step_alloc_retries = int(round(float(reduced[ext + 12])))

    metrics: Dict[str, Any] = {
        "max_memory_allocated(GB)": _LIFETIME_MAX_ALLOCATED_GB,
        "max_memory_reserved(GB)": _LIFETIME_MAX_RESERVED_GB,
        "num_alloc_retries": max_retries,
        "max_num_alloc_retries": max_retries,
        "cpu_used_memory(GB)": cpu_used_memory / (1024**3),
        "cpu_available_memory(GB)": -neg_cpu_available_memory / (1024**3),
        "cpu_memory_usage(%)": cpu_memory_usage,
        "memory/step_peak_allocated(GB)": max_step_alloc,
        "memory/rank_min_peak_allocated(GB)": min_step_alloc,
        "memory/step_peak_reserved(GB)": max_step_reserved,
        "memory/active_allocated(GB)": max_active_alloc,
        "memory/step_alloc_retries": step_alloc_retries,
        "memory/proc_rss(GB)": max_proc_rss_gb,
        "memory/frag_ratio": reduced[ext + 3],
        "memory/inactive_split_peak(GB)": reduced[ext + 4],
        "memory/step_device_allocs": int(reduced[ext + 5]),
        "memory/step_device_frees": int(reduced[ext + 6]),
        "memory/step_ooms": int(reduced[ext + 7]),
        "compile/triton_compiles_delta": int(reduced[ext + 8]),
        "compile/triton_cache_hits_delta": int(reduced[ext + 9]),
        "compile/triton_loads_delta": int(reduced[ext + 10]),
        "compile/triton_load_ms": reduced[ext + 11],
    }
    if extra_max_scalars is not None:
        metrics["_extra_max_reduced"] = [float(x) for x in reduced[extra_start:]]
    max_peak_device_used_gb = reduced[ext + 1]
    if max_peak_device_used_gb >= 0:
        metrics["memory/device_used(GB)"] = reduced[ext]
        metrics["memory/peak_device_used(GB)"] = max_peak_device_used_gb
        metrics["memory/non_pytorch(GB)"] = reduced[ext + 2]
    if vram_total_gb > 0:
        metrics["memory/vram_total(GB)"] = vram_total_gb
        metrics["memory/allocator_headroom(GB)"] = vram_total_gb - max_step_reserved
        metrics["memory/headroom(GB)"] = vram_total_gb - (
            max_peak_device_used_gb if max_peak_device_used_gb >= 0 else max_step_reserved
        )

    if step_compute_s is not None:
        max_step_s = float(reduced[9])
        min_step_s = max(0.0, -float(reduced[10]))
        max_data_wait_s = float(reduced[11])
        metrics["timing/max_rank_step_time(s)"] = max_step_s
        metrics["timing/min_rank_step_time(s)"] = min_step_s
        metrics["timing/straggler_ratio"] = max_step_s / max(min_step_s, 1e-9) if max_step_s > 0 else 1.0
        metrics["timing/max_rank_data_wait_time(s)"] = max_data_wait_s

    return metrics


def _memory_and_skew_metrics(
    memory_fn: Callable[..., dict[str, Any]],
    *,
    step_compute_s: Optional[float],
    data_wait_s: Optional[float],
    step_time_sum: float,
    dp_size: int,
    skew: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Pair each (local value, DP sum) with its maximum from the memory collective."""
    try:
        metrics = memory_fn(
            step_compute_s=step_compute_s,
            data_wait_s=data_wait_s,
            extra_max_scalars=[float(local) for local, _ in skew.values()],
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        return memory_fn()  # Legacy zero-argument providers.

    maxima = metrics.pop("_extra_max_reduced", None)
    if maxima is not None:
        for (key, (_, total)), maximum in zip(skew.items(), maxima, strict=True):
            if total > 0:
                metrics[key] = maximum / (total / dp_size)
    if step_compute_s is not None and "timing/max_rank_step_time(s)" in metrics:
        mean_step_s = step_time_sum / dp_size
        metrics["timing/mean_rank_step_time(s)"] = mean_step_s
        metrics["timing/straggler_imbalance_ratio"] = metrics["timing/max_rank_step_time(s)"] / max(mean_step_s, 1e-9)
    return metrics


class EnvironMeter:
    """
    Computes the metrics about the training efficiency.

    Args:
        config (PretrainedConfig): The configuration of the model.
        global_batch_size (int): The global batch size.
        enable_multisource (bool, optional): Whether to enable the multi-source dataloader. Defaults to False.
        dataloader (DataLoader, optional): The training dataloader for multi-source dataloader. Defaults to None.
        data_path (str, optional): The data path for multi-source dataloader. Defaults to "".
        empty_cache_steps (int, optional): The number of steps to empty the cache. Defaults to 500.
    """

    supports_step_timing: bool = True
    _vision_tokens = _video_tokens = _audio_tokens = _seqlen_sq = 0

    def __init__(
        self,
        config: "PretrainedConfig",
        global_batch_size: int,
        enable_multisource: bool = False,
        dataloader: Optional["DataLoader"] = None,
        data_path: str = "",
        empty_cache_steps: int = 500,
        gc_steps: int = 0,
        parallel_state: Optional["ParallelState"] = None,
    ) -> None:
        maybe_install_triton_hooks()
        _reset_memory_meter_state()
        self.config = config
        self.global_batch_size = global_batch_size
        self.enable_multisource = enable_multisource
        self.empty_cache_steps = empty_cache_steps
        self.gc_steps = gc_steps

        self.parallel_state = parallel_state if parallel_state is not None else get_parallel_state()
        self.world_size = dist.get_world_size()
        self.consume_tokens = 0
        self.consume_chunks = 0
        self.batch_seqlens = []
        self.batch_ds_idx = []
        self.images_seqlens = []
        self._flops_metadata_callback = get_flops_metadata_callback(config)
        self._model_metadata = {}
        self._batch_token_stats = []
        self._batch_token_stats_complete = True
        self._padding_micro_batches = 0

        if self.enable_multisource:
            if dataloader is None or data_path is None:
                raise ValueError(
                    "`dataloader` and `data_path` is required for `EnvironMeter` with multi-source dataloader."
                )

            self.multisource_tracker = MultiSourceInfoTracker(
                dataloader=dataloader, data_path=data_path, parallel_state=self.parallel_state
            )

        # for internal use
        if VALID_CONFIG_TYPE is not None and isinstance(config, VALID_CONFIG_TYPE):
            self.estimate_flops = FlopsCounter(config).estimate_flops
            self.supports_lora_flops = False
        else:
            flops_counter = VeomniFlopsCounter(config)
            self.estimate_flops = flops_counter.estimate_flops
            self.supports_lora_flops = True
        self._warned_unsupported_lora_flops = False

        if self.gc_steps > 0:
            gc.disable()

    def state_dict(self) -> Dict[str, Any]:
        state_dict = {"consume_tokens": self.consume_tokens, "consume_chunks": self.consume_chunks}
        if self.enable_multisource:
            state_dict.update({"multisource_tracker": self.multisource_tracker.state_dict()})

        return state_dict

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.consume_tokens = state_dict["consume_tokens"]
        self.consume_chunks = state_dict["consume_chunks"]
        if self.enable_multisource:
            self.multisource_tracker.load_state_dict(state_dict["multisource_tracker"])

    def add(self, micro_batch: Union[Dict[str, "torch.Tensor"], List[Dict[str, "torch.Tensor"]]]) -> None:
        if isinstance(micro_batch, dict) and micro_batch.get("padding_flag", False):
            self._padding_micro_batches = getattr(self, "_padding_micro_batches", 0) + 1
            return

        if getattr(self.config, "condition_model_type", None) is None:  # hf model
            for sample in micro_batch if isinstance(micro_batch, list) else (micro_batch,):
                if sample.get("padding_flag", False):
                    self._padding_micro_batches = getattr(self, "_padding_micro_batches", 0) + 1
                    continue
                lengths = _compute_seqlens(sample, per_sequence=True)
                self._seqlen_sq += sum(s * s for s in lengths)
                if "cu_seq_lens_q" not in sample and "attention_mask" in sample:
                    # Keep the existing single chunk for the data cursor.
                    self.batch_seqlens.append(sum(lengths))
                else:
                    self.batch_seqlens.extend(lengths)
                vision, video, audio = _modality_seqlens(sample, self.config)
                self.images_seqlens.extend(vision + video + audio)
                pixels = sample.get("pixel_values")
                if not vision and isinstance(pixels, torch.Tensor) and pixels.ndim:
                    self._vision_tokens += pixels.shape[0]
                else:
                    self._vision_tokens += sum(vision)
                self._video_tokens += sum(video)
                self._audio_tokens += sum(audio)
                self._record_token_stats(sample)
                if self.enable_multisource:
                    self.batch_ds_idx.extend(_get_multisource_ds_idx(sample))
        else:
            if isinstance(micro_batch, List):
                filtered = []
                for sample in micro_batch:
                    if isinstance(sample, dict) and sample.get("padding_flag", False):
                        self._padding_micro_batches = getattr(self, "_padding_micro_batches", 0) + 1
                    else:
                        filtered.append(sample)
                if not filtered:
                    return
                micro_batch = filtered
            seq_lens, model_metadata = self._flops_metadata_callback(micro_batch)
            self.batch_seqlens.extend(seq_lens)
            self._seqlen_sq += sum(s * s for s in seq_lens)
            for name, values in model_metadata.items():
                self._model_metadata.setdefault(name, []).extend(values)

    def _record_token_stats(self, batch):
        """Meter standard packed batches without changing existing data-cursor accounting.

        Physical counts the padded SP window, aligned removes the known tail,
        and source counts valid global sequence lengths. ``loss_tokens`` is
        the generic shifted-label count; it is not an objective-specific loss
        denominator and is not comparable across SP for unshifted objectives.
        Ambiguous metadata is omitted from the new metrics.
        """
        ids, labels = batch.get("input_ids"), batch.get("labels")
        if (
            not isinstance(ids, torch.Tensor)
            or not isinstance(labels, torch.Tensor)
            or ids.ndim == 0
            or labels.ndim == 0
            or ids.shape != labels.shape
        ):
            self._batch_token_stats_complete = False
            return
        sp_enabled = getattr(self.parallel_state, "sp_enabled", False)
        if sp_enabled and "linear_attn_cu_seq_lens_q" not in batch:
            # A rank-local boundary list cannot prove a global token count.
            self._batch_token_stats_complete = False
            return
        sp_size = self.parallel_state.sp_size if sp_enabled else 1
        capacity = ids.numel() * sp_size
        has_boundaries = "linear_attn_cu_seq_lens_q" in batch or "cu_seq_lens_q" in batch
        if has_boundaries:
            cu = batch.get("linear_attn_cu_seq_lens_q", batch.get("cu_seq_lens_q"))
            trusted_lengths = (
                isinstance(cu, torch.Tensor)
                and cu.ndim == 1
                and cu.numel() >= 2
                and int(cu[0]) == 0
                and int(cu[-1]) == capacity
                and ("packed_sequence_slices" in batch or batch.get("tail_padding_length") is not None)
            )
        else:
            mask = batch.get("attention_mask")
            trusted_lengths = not sp_enabled and isinstance(mask, torch.Tensor) and mask.shape == ids.shape
        if not trusted_lengths:
            self._batch_token_stats_complete = False
            return
        tail = int(batch.get("tail_padding_length", 0) or 0)
        if tail < 0 or tail > capacity:
            self._batch_token_stats_complete = False
            return
        if has_boundaries and tail and not bool((cu == capacity - tail).any().item()):
            self._batch_token_stats_complete = False
            return
        source = (
            int(valid_seqlens_from_cu_seqlens(cu, tail_padding_length=tail).sum().item())
            if has_boundaries
            else int(mask.sum().item())
        )
        # SP collators already shift labels before slicing. This is a generic
        # shifted-label count, not an objective-specific loss denominator.
        shifted = labels if sp_enabled else labels[..., 1:]
        loss_tokens = int((shifted != IGNORE_INDEX).sum().item())
        self._batch_token_stats.append((capacity, capacity - tail, loss_tokens, source))

    def step(
        self,
        delta_time: float,
        global_step: int,
        lora_config: Optional["VeOmniLoraConfig"] = None,
        freeze_vit: Optional[bool] = None,
        *,
        step_compute_s: Optional[float] = None,
        data_wait_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        flops_kwargs = {}
        if self.images_seqlens:
            flops_kwargs["images_seqlens"] = self.images_seqlens
        lora_flops_unavailable = lora_config is not None and not self.supports_lora_flops
        if lora_config is not None:
            if self.supports_lora_flops:
                flops_kwargs["lora_config"] = lora_config
            elif not getattr(self, "_warned_unsupported_lora_flops", False):
                logger.warning_rank0(
                    "LoRA FLOPs are unavailable because the configured FLOP counter does not accept "
                    "VeOmniLoraConfig. Returning zero FLOPs so training can continue."
                )
                self._warned_unsupported_lora_flops = True
        if freeze_vit is not None and self.supports_lora_flops:
            flops_kwargs["freeze_vit"] = freeze_vit
        # Omit empty metadata for existing counters; metadata-aware estimators
        # must accept an omitted argument for steps without model-specific data.
        if self._model_metadata:
            flops_kwargs["model_metadata"] = self._model_metadata
        flops_achieved, flops_promised = self.estimate_flops(
            self.batch_seqlens,
            delta_time,
            **flops_kwargs,
        )
        if lora_flops_unavailable:
            flops_achieved = 0
        local_flops = flops_achieved
        local_tokens = sum(self.batch_seqlens)
        dp_group = self.parallel_state.dp_group
        dp_size = dist.get_world_size(group=dp_group) if dp_group is not None else dist.get_world_size()
        packed = [
            local_flops,
            local_tokens,
            len(self.batch_seqlens),
            self._vision_tokens,
            self._video_tokens,
            self._audio_tokens,
            float(self._seqlen_sq),
            float(step_compute_s or 0.0),
        ]
        flops_achieved, batch_tokens, real_global_batch_size, vision, video, audio, seqlen_sq, step_time_sum = (
            all_reduce(packed, op="sum", group=dp_group)
        )
        flops_known = float(math.isfinite(flops_promised) and flops_promised > 0)
        flops_promised = flops_promised * self.world_size
        mfu = flops_achieved / flops_promised if flops_promised else 0

        # calculate average effective len and tokens per second
        avg_effective_len = batch_tokens / self.global_batch_size if self.global_batch_size else 0
        avg_sample_seq_len = batch_tokens / real_global_batch_size if real_global_batch_size else 0
        tokens_per_second = batch_tokens / delta_time
        self.consume_tokens += batch_tokens
        self.consume_chunks += real_global_batch_size

        metrics = {
            "flops_achieved(T)": flops_achieved,
            "flops_promised(T)": flops_promised,
            "mfu": mfu,
            "environ/flops_known": flops_known,
            "training/avg_effective_len": avg_effective_len,
            "training/avg_sample_seq_len": avg_sample_seq_len,
            "tokens_per_second(M)": tokens_per_second / 1e6,
            "consume_tokens(M)": self.consume_tokens / 1e6,
            "consume_tokens(B)": self.consume_tokens / 1e9,
            "consumed_chunk_num": self.consume_chunks,
        }
        for modality, total in (("vision", vision), ("video", video), ("audio", audio)):
            if total > 0:
                metrics[f"multimodal/{modality}_tokens_sum"] = int(total)
        metrics.update(
            _memory_and_skew_metrics(
                compute_device_memory_metrics,
                step_compute_s=step_compute_s,
                data_wait_s=data_wait_s,
                step_time_sum=step_time_sum,
                dp_size=dp_size,
                skew={
                    "tokens/max_over_mean": (local_tokens, batch_tokens),
                    "tokens/seqlen_sq_max_over_mean": (self._seqlen_sq, seqlen_sq),
                    "multimodal/vision_tokens_max_over_mean": (self._vision_tokens, vision),
                    "multimodal/video_tokens_max_over_mean": (self._video_tokens, video),
                    "multimodal/audio_tokens_max_over_mean": (self._audio_tokens, audio),
                    "multimodal/flops_max_over_mean": (local_flops, flops_achieved),
                },
            )
        )

        stats = self._batch_token_stats
        local_loss = sum(item[2] for item in stats)
        complete = int(bool(stats) and getattr(self, "_batch_token_stats_complete", True))
        local_padding_mb = int(getattr(self, "_padding_micro_batches", 0))
        sp_enabled = getattr(self.parallel_state, "sp_enabled", False)
        sp_size = self.parallel_state.sp_size if sp_enabled else 1
        if sp_enabled:
            local_loss, complete = all_reduce(
                torch.tensor([local_loss, complete], dtype=torch.int64, device=get_device_type()),
                op="sum",
                group=self.parallel_state.sp_group,
            )
        capacity, aligned, loss_tokens, complete_ranks, source_tokens, padding_micro_batches = all_reduce(
            torch.tensor(
                [
                    sum(item[0] for item in stats),
                    sum(item[1] for item in stats),
                    local_loss,
                    complete,
                    sum(item[3] for item in stats),
                    local_padding_mb,
                ],
                dtype=torch.int64,
                device=get_device_type(),
            ),
            op="sum",
            group=self.parallel_state.dp_group,
        )
        if int(padding_micro_batches) > 0:
            metrics["environ/padding_micro_batches"] = int(padding_micro_batches)
        if complete_ranks and complete_ranks == sp_size * dp_size:
            metrics.update(
                {
                    "token_accounting/physical_window_tokens": capacity,
                    "token_accounting/aligned_compute_tokens": aligned,
                    "token_accounting/source_input_tokens": source_tokens,
                    "token_accounting/loss_tokens": loss_tokens,
                    "token_accounting/source_fill": source_tokens / capacity if capacity else 0.0,
                    "token_accounting/aligned_compute_fill": aligned / capacity if capacity else 0.0,
                    "token_accounting/loss_density": loss_tokens / source_tokens if source_tokens else 0.0,
                    "token_accounting/loss_fill": loss_tokens / capacity if capacity else 0.0,
                    "token_accounting/capacity_tokens_per_second(M)": capacity / delta_time / 1e6,
                    "token_accounting/aligned_compute_tokens_per_second(M)": aligned / delta_time / 1e6,
                    "token_accounting/source_tokens_per_second(M)": source_tokens / delta_time / 1e6,
                    "token_accounting/loss_tokens_per_second(M)": loss_tokens / delta_time / 1e6,
                }
            )

        if self.enable_multisource:
            metrics.update(self.multisource_tracker.step(self.batch_ds_idx, self.batch_seqlens))

        if self.empty_cache_steps > 0 and global_step % self.empty_cache_steps == 0:
            empty_cache()

        if self.gc_steps > 0 and global_step % self.gc_steps == 0:
            gc.collect()

        self.batch_seqlens = []
        self.batch_ds_idx = []
        self.images_seqlens = []
        self._vision_tokens = self._video_tokens = self._audio_tokens = self._seqlen_sq = 0
        self._model_metadata = {}
        self._batch_token_stats = []
        self._batch_token_stats_complete = True
        self._padding_micro_batches = 0

        return metrics


@dataclass
class MultiSourceCounterItem:
    num_tokens: int = 0
    num_samples: int = 0
    num_steps: int = 0

    def increment(self, num_tokens: int, num_samples: int) -> None:
        self.num_tokens += num_tokens
        self.num_samples += num_samples

    def step(self) -> None:
        self.num_steps += 1


class MultiSourceInfoTracker:
    """
    Tracks the statistics about the weighted multi-source dataset.
    """

    def __init__(
        self,
        dataloader: Optional["DataLoader"],
        data_path: str,
        parallel_state: Optional["ParallelState"] = None,
    ) -> None:
        self.dataloader = dataloader
        self.parallel_state = parallel_state if parallel_state is not None else get_parallel_state()
        self.accumulate_counter = dict()
        self.batch_idx = 0
        self.multisource_config = parse_multisource_config(data_path)
        self.names = self.multisource_config["names"]
        self.boundary_type = self.multisource_config.get("boundary_type", "token")

    def state_dict(self) -> Dict[str, Any]:
        return {"accumulate_counter": self.accumulate_counter, "batch_idx": self.batch_idx}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        self.accumulate_counter = state_dict["accumulate_counter"]
        self.batch_idx = state_dict["batch_idx"]

    def step(self, batch_ds_idx: List[int], batch_seqlens: List[int]) -> Dict[str, Any]:
        """
        Computes the statistics about the weighted multi-source dataset. It should be called at every rank to update dataloader.
        """
        counter = defaultdict(MultiSourceCounterItem)
        for ds_idx, seq_len in zip(batch_ds_idx, batch_seqlens):
            counter[ds_idx].increment(seq_len, 1)

        counter_list: List[Dict[int, MultiSourceCounterItem]] = [None for _ in range(self.parallel_state.dp_size)]
        dist.all_gather_object(counter_list, counter, group=self.parallel_state.dp_group)

        global_counter = defaultdict(MultiSourceCounterItem)
        for counter in counter_list:
            for ds_idx, item in counter.items():
                global_counter[ds_idx].increment(item.num_tokens, item.num_samples)
                self.accumulate_counter.setdefault(ds_idx, MultiSourceCounterItem()).increment(
                    item.num_tokens, item.num_samples
                )

        step_consumed_tokens = sum([item.num_tokens for item in global_counter.values()])
        global_consumed_tokens = sum([item.num_tokens for item in self.accumulate_counter.values()])
        step_consumed_samples = sum([item.num_samples for item in global_counter.values()])
        global_comsumed_samples = sum([item.num_samples for item in self.accumulate_counter.values()])

        if hasattr(self.dataloader, "update_consumed_tokens") and (
            not self.parallel_state.tp_enabled or self.parallel_state.tp_rank == 0
        ):  # update at every dp rank
            if self.boundary_type == "token":
                self.dataloader.update_consumed_tokens((self.batch_idx, global_consumed_tokens))
            elif self.boundary_type == "sample":
                self.dataloader.update_consumed_tokens((self.batch_idx, global_comsumed_samples))

        self.batch_idx += 1
        multisource_info = {}
        for ds_idx, _item in self.accumulate_counter.items():
            multisource_info.update(
                {
                    "multi_source/global_consumed_tokens": global_consumed_tokens,
                    "multi_source/step_consumed_tokens": step_consumed_tokens,
                    "multi_source/global_consumed_samples": global_comsumed_samples,
                    "multi_source/step_consumed_samples": step_consumed_samples,
                    f"multi_source/consumed_chunk_num/{self.names[ds_idx]}": self.accumulate_counter[
                        ds_idx
                    ].num_samples,
                    f"multi_source/step_consumed_chunk_num/{self.names[ds_idx]}": global_counter[ds_idx].num_samples,
                    f"multi_source/consume_tokens(M)/{self.names[ds_idx]}": self.accumulate_counter[ds_idx].num_tokens
                    / 1e6,
                    f"multi_source/estimated_avg_chunk_len/{self.names[ds_idx]}": self.accumulate_counter[
                        ds_idx
                    ].num_tokens
                    / max(self.accumulate_counter[ds_idx].num_samples, 1),
                    f"multi_source/step_consumed_tokens(M)/{self.names[ds_idx]}": global_counter[ds_idx].num_tokens
                    / 1e6,
                    f"multi_source/step_consumed_ratio/{self.names[ds_idx]}": global_counter[ds_idx].num_tokens
                    / max(step_consumed_tokens, 1),
                }
            )

        return multisource_info


def enable_high_precision_for_bf16():
    """
    Set high accumulation dtype for matmul and reduction.
    """
    if IS_CUDA_AVAILABLE:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    if IS_NPU_AVAILABLE:
        torch.npu.matmul.allow_tf32 = False
        torch.npu.matmul.allow_bf16_reduced_precision_reduction = False

    if IS_MLU_AVAILABLE:
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.mlu.matmul.allow_bf16_reduced_precision_reduction = False


def enable_full_determinism(seed: int, *, strict: bool | None = None):
    """
    Helper function for reproducibility in distributed training.
    See https://pytorch.org/docs/stable/notes/randomness.html for details.

    ``strict`` picks ``torch.use_deterministic_algorithms``'s ``warn_only``:

    * ``None`` (the default) reads ``VEOMNI_DETERMINISM_STRICT`` from the
      environment, so a launcher can opt in without a config field.
    * ``True`` / ``False`` forces the value.

    The two modes are not two strengths of one guarantee; only one of them is a
    guarantee at all. ``warn_only=True`` prints a warning for an operator that has
    no deterministic kernel and then runs the nondeterministic one anyway.
    SDPA's and FlashAttention's backwards both take that path, so on
    ``llada_v`` two runs of the same eight fixed steps still disagreed in the low
    bits of the SigLIP ``q_proj`` gradient (29 of 419 parameters, ~1e-12), and
    the divergence grew until the losses differed in the second decimal by step
    6. ``warn_only=False`` makes those calls raise, or pick a deterministic
    kernel where one exists, which is what a bitwise-reproducible run needs. It
    costs throughput, so it stays opt-in.

    Note what ``warn_only=False`` does *not* do: a masked SDPA call still has to
    land on a backend that can run deterministically, and narrowing
    ``torch.backends.cuda``'s SDPA backends is a separate concern this function
    does not touch. On a path that has not narrowed them, strict mode raises
    where the warning used to be.
    """
    if strict is None:
        raw = os.environ.get("VEOMNI_DETERMINISM_STRICT")
        strict = raw is not None and raw.strip().lower() not in ("", "0", "false", "no")

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["NCCL_DETERMINISTIC"] = "1"
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    if IS_NPU_AVAILABLE:
        # The environment variable required to enable deterministic mode on Ascend NPUs.
        os.environ["NCCL_DETERMINISTIC"] = "true"
        os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=not strict)
    # Enable CUDNN deterministic mode
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False

    if IS_NPU_AVAILABLE:
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)

    if IS_MLU_AVAILABLE:
        torch.mlu.manual_seed(seed)
        torch.mlu.manual_seed_all(seed)

    if IS_XPU_AVAILABLE:
        torch.xpu.manual_seed(seed)
        torch.xpu.manual_seed_all(seed)


def set_seed(seed: int, full_determinism: bool = False) -> None:
    """
    Sets a manual seed on all devices.
    """
    if full_determinism:
        enable_full_determinism(seed)
    else:
        set_seed_func(seed)


def create_logger(name: Optional[str] = None) -> "logging._Logger":
    """
    Creates a pretty logger for the third-party program.
    """
    logger = builtin_logging.getLogger(name)
    formatter = builtin_logging.Formatter(
        fmt="[%(levelname)s|%(pathname)s:%(lineno)s] %(asctime)s >> %(message)s", datefmt="%m/%d/%Y %H:%M:%S"
    )
    handler = builtin_logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(builtin_logging.INFO)
    logger.propagate = False
    return logger


def enable_third_party_logging() -> None:
    """
    Enables explicit logger of the third-party libraries.
    """
    transformers.logging.set_verbosity_info()
    transformers.logging.enable_default_handler()
    transformers.logging.enable_explicit_format()


def disable_warning() -> None:
    """
    Enables warning filter.
    """
    from pyiceberg.metrics import LoggingMetricsReporter

    builtin_logging.basicConfig(level=builtin_logging.ERROR)
    warnings.simplefilter("ignore")
    LoggingMetricsReporter()
    LoggingMetricsReporter._logger = builtin_logging.getLogger(LoggingMetricsReporter.__name__)
    LoggingMetricsReporter._logger.setLevel(builtin_logging.WARNING)
    LoggingMetricsReporter._logger.propagate = False


def print_device_mem_info(prompt: str = "VRAM usage") -> None:
    """
    Logs VRAM info.
    """
    if get_device_type() == "cpu":
        print_cpu_memory_info()
    else:
        memory_allocated = get_torch_device().memory_allocated() / (1024**3)
        max_memory_allocated = max(get_torch_device().max_memory_allocated() / (1024**3), _LIFETIME_MAX_ALLOCATED_GB)
        logger.info_rank0(f"{prompt}: cur {memory_allocated:.2f}GB, max {max_memory_allocated:.2f}GB.")


def print_cpu_memory_info():
    cpu_usage = psutil.cpu_percent(interval=1)  # sampling for 1 sec
    logger.info_rank0(f"CPU Usage: {cpu_usage}%")

    memory_info = psutil.virtual_memory()
    logger.info_rank0(f"Total Memory: {memory_info.total / (1024**3):.2f} GB")
    logger.info_rank0(f"Available Memory: {memory_info.available / (1024**3):.2f} GB")
    logger.info_rank0(f"Used Memory: {memory_info.used / (1024**3):.2f} GB")
    logger.info_rank0(f"Memory Usage: {memory_info.percent}%")


def empty_cache() -> None:
    """
    Collects system memory.
    """
    gc.collect()

    if IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE or IS_MLU_AVAILABLE or IS_XPU_AVAILABLE:
        from veomni.utils.device import empty_cache

        empty_cache()


def get_cache_dir(path: Optional[str] = None) -> str:
    """
    Returns the cache directory for the given path.
    """
    if path is None:
        return CACHE_DIR

    path = os.path.normpath(path)
    if not os.path.splitext(path)[-1]:  # is a dir
        path = os.path.join(path, "")

    path = os.path.split(os.path.dirname(path))[-1]
    return os.path.join(CACHE_DIR, path, "")  # must endswith os.path.sep


@lru_cache
def get_dtype_size(dtype: "torch.dtype") -> int:
    """
    Taken from https://github.com/huggingface/safetensors/blob/v0.4.5/bindings/python/py_src/safetensors/torch.py#L350
    """
    _float8_e4m3fn = getattr(torch, "float8_e4m3fn", None)
    _float8_e5m2 = getattr(torch, "float8_e5m2", None)
    _SIZE = {
        torch.int64: 8,
        torch.float32: 4,
        torch.int32: 4,
        torch.bfloat16: 2,
        torch.float16: 2,
        torch.int16: 2,
        torch.uint8: 1,
        torch.int8: 1,
        torch.bool: 1,
        torch.float64: 8,
        _float8_e4m3fn: 1,
        _float8_e5m2: 1,
    }
    return _SIZE[dtype]


def unwrap_model(model: "nn.Module") -> "nn.Module":
    """
    Recursively unwraps a model from potential containers (as used in distributed training).

    Taken from: https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/modeling_utils.py#L4808
    """
    if hasattr(model, "module"):
        return unwrap_model(model.module)
    else:
        return model


def print_example(example: Dict[str, "torch.Tensor"], rank: int, print_tensor: bool = True) -> None:
    """
    Logs a single example to screen.

    Nested dicts (e.g. ``multimodal_metadata`` from ``PackingCollator``)
    are expanded one level so inner tensor shapes/devices stay visible
    instead of being collapsed into a single dict-repr line.
    """

    def _log(key: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            if print_tensor:
                logger.info(f"[rank {rank}]: {key}'s shape: {value.shape}, device: {value.device}, {value}")
            else:
                logger.info(f"[rank {rank}]: {key}'s shape: {value.shape}, device: {value.device}")
        else:
            logger.info(f"[rank {rank}]: {key}'s value: {value}")

    for key, value in example.items():
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                _log(f"{key}[{inner_key!r}]", inner_value)
        else:
            _log(key, value)


def dict2device(input_dict: dict):
    """
    Move a dict of Tensor to GPUs.
    """
    output_dict = {}
    for k, v in input_dict.items():
        if isinstance(v, torch.Tensor):
            output_dict[k] = v.to(get_device_type())
        elif isinstance(v, dict):
            output_dict[k] = dict2device(v)
        else:
            output_dict[k] = v
    return output_dict


def make_list(item):
    if isinstance(item, List) or isinstance(item, np.ndarray):
        return item
    return [item]


class ProfilerWithMem:
    """Thin wrapper that records the CUDA-allocator history for the profiled steps.

    The history captures a stack trace on every allocation, so it follows the
    schedule rather than ``start()``: recorded from the first step, it costs
    every step before ``start_step`` and fills the snapshot with them.
    """

    def __init__(self, inner):
        self._p = inner
        self._recording = False

    def __getattr__(self, name):
        return getattr(self._p, name)

    # delegate ctx-manager behaviour
    def __enter__(self):
        self._p.__enter__()
        self._follow_schedule()
        return self

    def __exit__(self, *a):
        try:
            return self._p.__exit__(*a)
        finally:
            self._set_recording(False)

    def _set_recording(self, enabled: bool) -> None:
        if enabled == self._recording:
            return
        memory = get_torch_device().memory
        device_type = get_device_type()
        if enabled and device_type in ("cuda", "xpu"):
            # Cap the XPU event history so a long profiling window cannot grow it without bound.
            limits = {"max_entries": 100000} if device_type == "xpu" else {}
            try:
                # Keep stacks for live allocations; recording every free traceback
                # can crash profiler-enabled training during activation recomputation.
                memory._record_memory_history(enabled="all", context="state", **limits)
            except TypeError:
                memory._record_memory_history(enabled="all")
        else:
            memory._record_memory_history(enabled="all" if enabled else None)
        self._recording = enabled

    def _follow_schedule(self) -> None:
        # The trace handler dumps the snapshot inside the step that ends the
        # window, before this runs, so stopping here keeps the dumped history.
        action = getattr(self._p, "current_action", None)
        self._set_recording(action is None or action.name != "NONE")

    def start(self):
        out = self._p.start()
        self._follow_schedule()
        return out

    def stop(self):
        try:
            return self._p.stop()
        finally:
            self._set_recording(False)

    def step(self, *a, **kw):
        out = self._p.step(*a, **kw)
        self._follow_schedule()
        return out


def create_profiler(
    start_step: int,
    end_step: int,
    trace_dir: str,
    record_shapes: bool,
    profile_memory: bool,
    with_stack: bool,
    with_modules: bool,
    global_rank: int,
):
    """
    Creates a profiler to record the CPU and CUDA / MLU / XPU activities. Default export to trace.json.
    Profile steps in [start_step, end_step).

    When is_npu_available = True, the profiler will be created as torch_npu.profiler.

    Args:
        start_step (int): The step to start recording.
        end_step (int): The step to end recording.
        trace_dir (str): The path to save the profiling result.
        record_shapes (bool): Whether to record the shapes of the tensors.
        profile_memory (bool): Whether to profile the memory usage.
        with_stack (bool): Whether to include the stack trace.
    """

    def handler_fn(p):
        time = int(datetime.datetime.now().timestamp())

        trace_file_extention = "pt.trace.json.gz"
        gpu_memory_file_extension = "pkl"

        if trace_dir.startswith("hdfs://"):
            hdfs_io.makedirs(trace_dir, exist_ok=True)
            os.makedirs(CACHE_DIR, exist_ok=True)
            trace_file = os.path.join(CACHE_DIR, f"veomni_rank{global_rank}_{time}.{trace_file_extention}")
            gpu_memory_file = os.path.join(CACHE_DIR, f"veomni_rank{global_rank}_{time}.{gpu_memory_file_extension}")
        else:
            os.makedirs(trace_dir, exist_ok=True)
            trace_file = os.path.join(trace_dir, f"veomni_rank{global_rank}_{time}.{trace_file_extention}")
            gpu_memory_file = os.path.join(trace_dir, f"veomni_rank{global_rank}_{time}.{gpu_memory_file_extension}")

        if IS_NPU_AVAILABLE:
            nonlocal npu_trace_handler
            npu_trace_handler(p)
            trace_file = p.prof_if.prof_path
        elif IS_CUDA_AVAILABLE or IS_MLU_AVAILABLE or IS_XPU_AVAILABLE:
            p.export_chrome_trace(trace_file)
        logger.info(f"Profiling result saved at {trace_file}.")

        memory = getattr(get_torch_device(), "memory", None)
        if profile_memory and hasattr(memory, "_dump_snapshot"):
            memory._dump_snapshot(gpu_memory_file)
            logger.info(f"Profiling memory visualization saved at {gpu_memory_file}.")

        try:
            from .profile_summary import export_profile_summary

            summary_dir = CACHE_DIR if trace_dir.startswith("hdfs://") else trace_dir
            summary_file = export_profile_summary(
                trace_file,
                output_dir=summary_dir,
                global_rank=global_rank,
                gpu_memory_file=gpu_memory_file if profile_memory else None,
            )
            if summary_file and trace_dir.startswith("hdfs://"):
                copy(summary_file, trace_dir)
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Failed to generate profile summary from {trace_file}: {e}")

        if trace_dir.startswith("hdfs://"):
            copy(trace_file, trace_dir)
            logger.info(f"Profiling result uploaded to {trace_dir}.")

        if VEOMNI_UPLOAD_CMD:
            try:
                logger.info_rank0(f"upload trace file {trace_file}")
                if IS_NPU_AVAILABLE:
                    import gzip
                    import shutil

                    npu_trace_file = f"{trace_file}/ASCEND_PROFILER_OUTPUT/trace_view.json"
                    with open(npu_trace_file, "rb") as f_in, gzip.open(f"{npu_trace_file}.gz", "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    command2 = f"{VEOMNI_UPLOAD_CMD} {npu_trace_file}.gz"
                else:
                    command2 = f"{VEOMNI_UPLOAD_CMD} {trace_file}"
                subprocess.run(command2, shell=True, check=True, executable="/bin/bash")
            except Exception as e:
                logger.warning(f"failed to upload trace file {trace_file}, error: {e}")

    if IS_NPU_AVAILABLE:
        profiler_module = torch_npu.profiler
        activities = [profiler_module.ProfilerActivity.CPU, profiler_module.ProfilerActivity.NPU]
        npu_trace_handler = torch_npu.profiler.tensorboard_trace_handler(
            CACHE_DIR if trace_dir.startswith("hdfs://") else trace_dir
        )
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            data_simplification=False,
        )
    elif IS_MLU_AVAILABLE:
        profiler_module = torch.profiler
        activities = [profiler_module.ProfilerActivity.CPU, profiler_module.ProfilerActivity.MLU]
        experimental_config = None
    elif IS_XPU_AVAILABLE:
        profiler_module = torch.profiler
        activities = [profiler_module.ProfilerActivity.CPU, profiler_module.ProfilerActivity.XPU]
        experimental_config = None
    else:
        profiler_module = torch.profiler
        activities = [profiler_module.ProfilerActivity.CPU, profiler_module.ProfilerActivity.CUDA]
        experimental_config = None

    warmup = 0 if start_step == 1 else 1
    wait = start_step - warmup - 1
    active = end_step - start_step
    logger.info(f"build profiler schedule - wait: {wait}, warmup: {warmup}, active: {active}.")

    schedule = profiler_module.schedule(
        wait=wait,
        warmup=warmup,
        active=active,
        repeat=1,
    )
    base_profiler = profiler_module.profile(
        activities=activities,
        schedule=schedule,
        on_trace_ready=handler_fn,
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_modules=with_modules,
        with_stack=with_stack,
        experimental_config=experimental_config,
    )
    # Older XPU builds of PyTorch have no allocator history API.
    if (
        (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE or IS_XPU_AVAILABLE)
        and profile_memory
        and hasattr(getattr(get_torch_device(), "memory", None), "_record_memory_history")
    ):
        return ProfilerWithMem(base_profiler)
    else:
        return base_profiler


if os.getenv("DISABLE_WARNINGS", "0").lower() in ["true", "1"]:
    disable_warning()
