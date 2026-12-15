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

"""Compile/load telemetry without a Triton installation or accelerator."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils import triton_metrics as tm


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


ZERO = {
    "triton_compiles_delta": 0,
    "triton_cache_hits_delta": 0,
    "triton_loads_delta": 0,
    "triton_load_ms": 0.0,
}


@pytest.fixture
def knobs(monkeypatch):
    monkeypatch.delenv("VEOMNI_DISABLE_TRITON_HOOKS", raising=False)
    monkeypatch.setattr(tm, "_INSTALLED", False)
    tm.reset_triton_metrics()
    start = []
    end = []
    runtime = SimpleNamespace(
        kernel_load_start_hook=SimpleNamespace(add=start.append, calls=start),
        kernel_load_end_hook=SimpleNamespace(add=end.append, calls=end),
    )
    knobs = SimpleNamespace(compilation=SimpleNamespace(listener=None), runtime=runtime)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(knobs=knobs, __spec__=object()))
    yield knobs
    tm.reset_triton_metrics()


def test_unavailable_disabled_and_legacy_api(monkeypatch, knobs):
    monkeypatch.setenv("VEOMNI_DISABLE_TRITON_HOOKS", "True")
    assert not tm.maybe_install_triton_hooks()
    assert knobs.compilation.listener is None
    monkeypatch.delenv("VEOMNI_DISABLE_TRITON_HOOKS")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "triton", None)
        assert not tm.maybe_install_triton_hooks()
    del knobs.compilation.listener
    assert not tm.maybe_install_triton_hooks()
    assert tm.get_and_reset_triton_metrics() == ZERO
    knobs.compilation.listener = None
    del knobs.runtime
    assert tm.maybe_install_triton_hooks()
    knobs.compilation.listener(cache_hit=False)
    assert tm.get_and_reset_triton_metrics()["triton_compiles_delta"] == 1


def test_install_once_chains_listener_and_times_loads(monkeypatch, knobs):
    previous = Mock()
    knobs.compilation.listener = previous
    assert tm.maybe_install_triton_hooks()
    assert tm.maybe_install_triton_hooks()
    (start,) = knobs.runtime.kernel_load_start_hook.calls
    (end,) = knobs.runtime.kernel_load_end_hook.calls
    knobs.compilation.listener(src="kernel", cache_hit=False, extra=1)
    previous.assert_called_once_with(src="kernel", cache_hit=False, extra=1)
    knobs.compilation.listener(cache_hit=True)
    knobs.compilation.listener(cache_hit=True)
    monkeypatch.setattr(tm, "perf_counter_ns", Mock(side_effect=[10, 100, 1_500_100, 42, RuntimeError()]))
    start()  # Load raised before its end hook. The next start replaces it.
    start()
    end()
    end()
    start()
    end()  # Even a failing timer must clear the thread's pending start.
    assert tm._TLS.load_start_ns is None
    assert tm.get_and_reset_triton_metrics() == {
        **ZERO,
        "triton_compiles_delta": 1,
        "triton_cache_hits_delta": 2,
        "triton_loads_delta": 1,
        "triton_load_ms": 1.5,
    }
    assert tm.get_and_reset_triton_metrics() == ZERO
    knobs.compilation.listener(cache_hit=False)
    tm.reset_triton_metrics()
    assert tm.get_and_reset_triton_metrics() == ZERO


def test_concurrent_compiles_and_load_timers(knobs):
    barrier = Barrier(4, timeout=10)

    def compile_and_load(index):
        assert tm.maybe_install_triton_hooks()
        for _ in range(100):
            knobs.compilation.listener(cache_hit=index % 2 == 0)
        knobs.runtime.kernel_load_start_hook.calls[0]()
        barrier.wait()
        knobs.runtime.kernel_load_end_hook.calls[0]()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(compile_and_load, range(4)))
    assert len(knobs.runtime.kernel_load_start_hook.calls) == 1
    assert len(knobs.runtime.kernel_load_end_hook.calls) == 1
    metrics = tm.get_and_reset_triton_metrics()
    assert metrics["triton_compiles_delta"] == 200
    assert metrics["triton_cache_hits_delta"] == 200
    assert metrics["triton_loads_delta"] == 4
    assert metrics["triton_load_ms"] > 0
