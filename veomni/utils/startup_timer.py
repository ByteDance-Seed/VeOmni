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

"""Minimal rank-local, zero-thread wall-clock accumulator for trainer startup phases."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager, nullcontext
from typing import Dict, Iterator, Optional


def _safe_float(val: Optional[float]) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), 6)


class StartupTimer:
    """Rank-local, zero-thread, zero-lock accumulator for trainer startup phases.

    Uses depth counters for ``track_model_build`` and ``track_dataloader_init`` so
    nested runtime builds (e.g. ``OmniModuleRuntime`` inside ``build_omni_model_runtime``)
    or overridden dataset/dataloader builders never double-count wall time.
    """

    __slots__ = (
        "setup_start_perf",
        "dist_setup_s",
        "model_build_s",
        "dataloader_init_s",
        "ckpt_load_s",
        "first_step_warmup_s",
        "total_time_to_first_step_s",
        "_model_build_depth",
        "_dataloader_init_depth",
    )

    def __init__(self, setup_start_perf: Optional[float] = None) -> None:
        self.setup_start_perf: Optional[float] = setup_start_perf
        self.dist_setup_s: Optional[float] = None
        self.model_build_s: float = 0.0
        self.dataloader_init_s: float = 0.0
        self.ckpt_load_s: float = 0.0
        self.first_step_warmup_s: Optional[float] = None
        self.total_time_to_first_step_s: Optional[float] = None
        self._model_build_depth: int = 0
        self._dataloader_init_depth: int = 0

    @contextmanager
    def track_model_build(self) -> Iterator[None]:
        is_outer = self._model_build_depth == 0
        self._model_build_depth += 1
        t0 = time.perf_counter() if is_outer else 0.0
        try:
            yield
        finally:
            self._model_build_depth -= 1
            if is_outer:
                self.model_build_s += max(0.0, time.perf_counter() - t0)

    @contextmanager
    def track_dataloader_init(self) -> Iterator[None]:
        is_outer = self._dataloader_init_depth == 0
        self._dataloader_init_depth += 1
        t0 = time.perf_counter() if is_outer else 0.0
        try:
            yield
        finally:
            self._dataloader_init_depth -= 1
            if is_outer:
                self.dataloader_init_s += max(0.0, time.perf_counter() - t0)

    @contextmanager
    def track_ckpt_load(self) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.ckpt_load_s += max(0.0, time.perf_counter() - t0)

    def record_first_step_done(self, train_start_perf: float, step_end_perf: Optional[float] = None) -> None:
        now = time.perf_counter() if step_end_perf is None else step_end_perf
        self.first_step_warmup_s = max(0.0, now - train_start_perf)
        if self.setup_start_perf is not None:
            self.total_time_to_first_step_s = max(0.0, now - self.setup_start_perf)

    def to_dict(self, *, include_first_step: bool = True) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {
            "dist_setup_s": _safe_float(self.dist_setup_s),
            "model_build_s": _safe_float(self.model_build_s) if self.model_build_s > 0.0 else None,
            "dataloader_init_s": _safe_float(self.dataloader_init_s) if self.dataloader_init_s > 0.0 else None,
            "ckpt_load_s": _safe_float(self.ckpt_load_s),
        }
        if include_first_step:
            out["first_step_warmup_s"] = _safe_float(self.first_step_warmup_s)
            out["total_time_to_first_step_s"] = _safe_float(self.total_time_to_first_step_s)
        return out


_ACTIVE_STARTUP_TIMER: Optional[StartupTimer] = None


def begin_startup_timer() -> StartupTimer:
    """Create and register a fresh :class:`StartupTimer` for the current trainer setup."""
    global _ACTIVE_STARTUP_TIMER
    timer = StartupTimer(setup_start_perf=time.perf_counter())
    _ACTIVE_STARTUP_TIMER = timer
    return timer


def get_active_startup_timer() -> Optional[StartupTimer]:
    """Return the active :class:`StartupTimer`, or ``None`` if setup was bypassed."""
    return _ACTIVE_STARTUP_TIMER


def clear_active_startup_timer() -> None:
    """Reset the active :class:`StartupTimer` to ``None``."""
    global _ACTIVE_STARTUP_TIMER
    _ACTIVE_STARTUP_TIMER = None


def track_active_model_build():
    """Context manager timing model construction into the active :class:`StartupTimer`."""
    timer = _ACTIVE_STARTUP_TIMER
    return timer.track_model_build() if timer is not None else nullcontext()


def track_active_dataloader_init():
    """Context manager timing dataset/dataloader init into the active :class:`StartupTimer`."""
    timer = _ACTIVE_STARTUP_TIMER
    return timer.track_dataloader_init() if timer is not None else nullcontext()


__all__ = [
    "StartupTimer",
    "begin_startup_timer",
    "clear_active_startup_timer",
    "get_active_startup_timer",
    "track_active_dataloader_init",
    "track_active_model_build",
]
