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

"""Rank-local Triton telemetry. In-memory kernel hits bypass both hooks."""

import importlib.util
import os
import threading
from time import perf_counter_ns


# TorchInductor AsyncCompile and C++ autograd threads can invoke Triton hooks off the main thread.
_LOCK = threading.Lock()
_TLS = threading.local()
_INSTALLED = False
_COMPILES = _CACHE_HITS = _LOADS = _LOAD_NS = 0


def _on_load_start(*args, **kwargs) -> None:
    # A failed binary load can skip the end hook. Always replace its timestamp.
    try:
        _TLS.load_start_ns = perf_counter_ns()
    except Exception:
        _TLS.load_start_ns = None


def _on_load_end(*args, **kwargs) -> None:
    global _LOADS, _LOAD_NS
    start = getattr(_TLS, "load_start_ns", None)
    _TLS.load_start_ns = None
    if start is None:
        return
    try:
        elapsed = max(0, perf_counter_ns() - start)
    except Exception:
        return
    with _LOCK:
        _LOADS += 1
        _LOAD_NS += elapsed


def maybe_install_triton_hooks() -> bool:
    """Attach once, allowing older runtimes to provide compile-only telemetry."""
    global _INSTALLED
    if os.getenv("VEOMNI_DISABLE_TRITON_HOOKS", "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    with _LOCK:
        if _INSTALLED:
            return True
        try:
            if importlib.util.find_spec("triton") is None:
                return False
            from triton import knobs

            previous = knobs.compilation.listener

            def on_compile(*args, **kwargs):
                global _COMPILES, _CACHE_HITS
                with _LOCK:
                    if kwargs.get("cache_hit", False):
                        _CACHE_HITS += 1
                    else:
                        _COMPILES += 1
                if previous is not None:
                    previous(*args, **kwargs)

            knobs.compilation.listener = on_compile
        except Exception:
            return False
        _INSTALLED = True
        try:
            start = knobs.runtime.kernel_load_start_hook
            end = knobs.runtime.kernel_load_end_hook
            if callable(start.add) and callable(end.add):
                end.add(_on_load_end)
                start.add(_on_load_start)
        except Exception:
            # Load hooks are optional; an unmatched end hook is a no-op.
            pass
        return True


def get_and_reset_triton_metrics() -> dict[str, int | float]:
    """Drain completed compile and load events atomically at step end."""
    global _COMPILES, _CACHE_HITS, _LOADS, _LOAD_NS
    with _LOCK:
        metrics = {
            "triton_compiles_delta": _COMPILES,
            "triton_cache_hits_delta": _CACHE_HITS,
            "triton_loads_delta": _LOADS,
            "triton_load_ms": _LOAD_NS / 1e6,
        }
        _COMPILES = _CACHE_HITS = _LOADS = _LOAD_NS = 0
        return metrics


def reset_triton_metrics() -> None:
    """Discard events from a previous meter lifetime."""
    _TLS.load_start_ns = None
    get_and_reset_triton_metrics()
