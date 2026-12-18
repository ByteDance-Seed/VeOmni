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

"""Unit tests for veomni.utils.moe_monitor.

Single-process tests covering the public surface:
* extractor registry resolves router classes by name and returns indices
* attach_moe_router_monitor wires hooks; record() accumulates correctly
* pause()/resume() gate accumulation
* get_load_matrix() normalizes rows and resets counts
* compute_vio() numerical correctness on hand-built inputs
* compute_metrics() returns the documented key set
* unknown router class is silently skipped at attach time
* extractor returning None fails loudly
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils import moe_monitor
from veomni.utils.device import get_device_type
from veomni.utils.moe_monitor import (
    EXTERNAL_RECORD_ROUTERS,
    ROUTER_EXTRACTORS,
    MoERouterMonitor,
    attach_moe_router_monitor,
    get_active_monitor,
    record_router_indices,
    register_external_record_router,
    register_router_extractor,
    set_active_monitor,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


# ---------------------------------------------------------------------------
# Fake router modules — one whose forward returns the qwen3-style tuple, one
# that returns nothing useful (to exercise the None-extractor path).
# ---------------------------------------------------------------------------


class FakeQwenRouter(nn.Module):
    """Mimics Qwen3MoeTopKRouter's patched output shape: (logits, scores, indices)."""

    def __init__(self, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        # Deterministic "indices" we return on every call; tests parameterize them.
        self._next_indices: torch.Tensor | None = None

    def set_next_indices(self, indices: torch.Tensor) -> None:
        self._next_indices = indices

    def forward(self, hidden_states: torch.Tensor):
        # Shape conventions match the patched Qwen3 router.
        num_tokens = hidden_states.shape[0]
        device = hidden_states.device
        if self._next_indices is None:
            indices = torch.zeros(num_tokens, self.top_k, dtype=torch.long, device=device)
        else:
            indices = self._next_indices.to(device)
        logits = torch.zeros(num_tokens, self.num_experts, device=device)
        scores = torch.zeros(num_tokens, self.top_k, device=device)
        return logits, scores, indices


# Register the fake router under its class name so the registry finds it.
register_router_extractor("FakeQwenRouter")(ROUTER_EXTRACTORS["Qwen3MoeTopKRouter"])


class TwoLayerModel(nn.Module):
    def __init__(self, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.router0 = FakeQwenRouter(num_experts, top_k)
        self.router1 = FakeQwenRouter(num_experts, top_k)
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, hidden_states: torch.Tensor):
        self.router0(hidden_states)
        self.router1(hidden_states)
        return hidden_states


def _make_monitor_and_attach(num_experts: int = 4, top_k: int = 2):
    """Fresh monitor + model with hooks wired in. Activates the singleton."""
    monitor = MoERouterMonitor(num_experts=num_experts)
    model = TwoLayerModel(num_experts=num_experts, top_k=top_k)
    attached = attach_moe_router_monitor(model, monitor)
    assert attached == 2, f"expected 2 routers attached, got {attached}"
    set_active_monitor(monitor)
    return monitor, model


def test_attach_and_record_basic():
    monitor, model = _make_monitor_and_attach()
    try:
        # 6 tokens, top_k=2, all routed to expert 0 in layer 0, expert 3 in layer 1.
        idx_layer0 = torch.zeros(6, 2, dtype=torch.long)
        idx_layer1 = torch.full((6, 2), 3, dtype=torch.long)

        model.router0.set_next_indices(idx_layer0)
        model.router1.set_next_indices(idx_layer1)
        model(torch.zeros(6, 8))

        # 6 tokens * top_k=2 = 12 selections per layer.
        # Layer 0: expert 0 got all 12; others 0.
        # Layer 1: expert 3 got all 12; others 0.
        # get_load_matrix normalizes, so each row sums to 1.
        load = monitor.get_load_matrix(current_step=0)
        assert load.shape == (2, 4)
        assert torch.allclose(load[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        assert torch.allclose(load[1], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    finally:
        set_active_monitor(None)


def test_disable_is_sticky_against_resume():
    """A subsequent ``resume()`` must not un-do an explicit ``disable()``."""
    monitor, model = _make_monitor_and_attach()
    try:
        model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model.router1.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        monitor.disable()
        monitor.resume()  # phase-scoped callers (e.g. verl) call this every batch
        model(torch.zeros(4, 8))
        assert not any(c.any() for c in monitor._counts.values())
    finally:
        set_active_monitor(None)


def test_pause_resume_gates_accumulation():
    monitor, model = _make_monitor_and_attach()
    try:
        model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model.router1.set_next_indices(torch.zeros(4, 2, dtype=torch.long))

        # Run once normally — counts should accumulate.
        model(torch.zeros(4, 8))
        # Pause and run again — counts must NOT change.
        monitor.pause()
        before = {mid: c.clone() for mid, c in monitor._counts.items()}
        model(torch.zeros(4, 8))
        for mid, c in monitor._counts.items():
            assert torch.equal(c, before[mid]), "pause() should freeze accumulation"
        # Resume — counts grow again.
        monitor.resume()
        model(torch.zeros(4, 8))
        for mid, c in monitor._counts.items():
            assert (c > before[mid]).any(), "resume() should re-enable accumulation"
    finally:
        set_active_monitor(None)


def test_get_load_matrix_resets_counts():
    monitor, model = _make_monitor_and_attach()
    try:
        model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model.router1.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model(torch.zeros(4, 8))
        _ = monitor.get_load_matrix(current_step=5)
        for c in monitor._counts.values():
            assert c.sum().item() == 0, "counts must be zeroed after get_load_matrix"
        # Step range bookkeeping.
        assert monitor._last_step_range[1] == 5
        assert monitor._accumulate_start_step == 6
    finally:
        set_active_monitor(None)


def test_compute_vio_numerics():
    # 1 layer, 4 experts. Uniform: each expert gets 1/4. deviation = 0.
    uniform = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
    vio_uniform = MoERouterMonitor.compute_vio(uniform)
    assert torch.allclose(vio_uniform["max_vio"], torch.tensor([0.0]))
    assert torch.allclose(vio_uniform["min_vio"], torch.tensor([0.0]))
    assert torch.allclose(vio_uniform["avg_vio"], torch.tensor([0.0]))

    # Fully collapsed: expert 0 gets all tokens.
    # deviation = [4*1 - 1, 4*0 - 1, 4*0 - 1, 4*0 - 1] = [3, -1, -1, -1].
    collapsed = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    vio_c = MoERouterMonitor.compute_vio(collapsed)
    assert torch.allclose(vio_c["max_vio"], torch.tensor([3.0]))
    assert torch.allclose(vio_c["min_vio"], torch.tensor([-1.0]))
    # |dev| mean = (3 + 1 + 1 + 1) / 4 = 1.5
    assert torch.allclose(vio_c["avg_vio"], torch.tensor([1.5]))


def test_compute_metrics_key_shape():
    monitor, model = _make_monitor_and_attach(num_experts=4, top_k=2)
    try:
        model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model.router1.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model(torch.zeros(4, 8))
        metrics = monitor.compute_metrics(current_step=10)
        expected_keys = (
            {f"moe/max_vio/layer_{i}" for i in range(2)}
            | {f"moe/min_vio/layer_{i}" for i in range(2)}
            | {f"moe/avg_vio/layer_{i}" for i in range(2)}
            | {
                "moe/max_vio/max",
                "moe/max_vio/avg",
                "moe/min_vio/max",
                "moe/min_vio/avg",
                "moe/avg_vio/max",
                "moe/avg_vio/avg",
                "moe/expert_load_heatmap",
                "moe/neff2_mean",
                "moe/neff2_min",
                "moe/neff2_ratio_mean",
                "moe/dead_experts_avg",
                "moe/dead_experts_max",
                "moe/healthy_experts_avg",
                "moe/normal_experts_avg",
            }
        )
        assert set(metrics.keys()) == expected_keys
        assert metrics["moe/expert_load_heatmap"].__class__.__module__.startswith("PIL.")
    finally:
        set_active_monitor(None)


def test_compute_metrics_empty_returns_empty():
    monitor = MoERouterMonitor(num_experts=4)
    # No record() ever called.
    assert monitor.compute_metrics(current_step=0) == {}


def test_active_monitor_singleton_roundtrip():
    assert get_active_monitor() is None
    m = MoERouterMonitor(num_experts=4)
    set_active_monitor(m)
    try:
        assert get_active_monitor() is m
    finally:
        set_active_monitor(None)
    assert get_active_monitor() is None


def test_hook_noop_when_inactive():
    """The forward hook should be a cheap no-op when no monitor is active."""
    monitor = MoERouterMonitor(num_experts=4)
    model = TwoLayerModel(num_experts=4, top_k=2)
    attach_moe_router_monitor(model, monitor)
    # Do NOT call set_active_monitor — monitor remains inactive.
    assert get_active_monitor() is None
    model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
    model.router1.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
    model(torch.zeros(4, 8))
    # Inactive hooks leave the preallocated tables unchanged.
    assert not any(c.any() for c in monitor._counts.values())


def test_extractor_returning_none_fails_loud():
    """A registered extractor that returns None means the router shape drifted."""

    class _DriftRouter(nn.Module):
        def forward(self, x):
            return x  # not a 3-tuple, extractor returns None

    _DriftRouter.__name__ = "_DriftRouter"
    register_router_extractor("_DriftRouter")(lambda out: None)

    monitor = MoERouterMonitor(num_experts=4)
    model = nn.Sequential(_DriftRouter())
    attach_moe_router_monitor(model, monitor)
    set_active_monitor(monitor)
    try:
        with pytest.raises(AssertionError, match="returned None"):
            model(torch.zeros(2, 4))
    finally:
        set_active_monitor(None)


def test_attach_is_idempotent():
    """Re-attaching to the same model must not duplicate heatmap rows."""
    monitor = MoERouterMonitor(num_experts=4)
    model = TwoLayerModel(num_experts=4, top_k=2)
    attach_moe_router_monitor(model, monitor)
    attach_moe_router_monitor(model, monitor)  # second attach must be a no-op for _layer_order

    set_active_monitor(monitor)
    try:
        model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model.router1.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model(torch.zeros(4, 8))
        # Two routers in the model -> exactly 2 rows.
        load = monitor.get_load_matrix(current_step=0)
        assert load.shape == (2, 4), f"expected 2 rows, got {load.shape}"
    finally:
        set_active_monitor(None)


def test_unfired_layers_appear_as_zero_rows():
    """A router registered at attach time but never invoked must not crash.

    Some MoE families have conditionally-routed layers (e.g. capacity gating
    that skips a layer when no tokens are routed to it). The heatmap shape
    must stay stable; the skipped layer just shows up cold.
    """
    monitor = MoERouterMonitor(num_experts=4)
    model = TwoLayerModel(num_experts=4, top_k=2)
    attach_moe_router_monitor(model, monitor)

    set_active_monitor(monitor)
    try:
        # Only router0 fires; router1 stays cold this interval.
        model.router0.set_next_indices(torch.zeros(4, 2, dtype=torch.long))
        model.router0(torch.zeros(4, 8))

        load = monitor.get_load_matrix(current_step=1)
        assert load.shape == (2, 4)
        # Router0 routed every token to expert 0 -> first row [1, 0, 0, 0].
        assert torch.allclose(load[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        # Router1 never fired -> normalized row is all-zero (clamp(min=1.0) keeps it cold).
        assert torch.allclose(load[1], torch.zeros(4))
    finally:
        set_active_monitor(None)


def test_legacy_external_record_path():
    """Third-party logits-only routers can still record their selections explicitly."""

    class FakeDeepSeekRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(8, 4))  # 8 experts, hidden=4

        def forward(self, x):
            return x @ self.weight.T

    register_external_record_router("FakeDeepSeekRouter")
    assert "FakeDeepSeekRouter" in EXTERNAL_RECORD_ROUTERS

    class FakeDeepSeekMoE(nn.Module):
        """Mimics DeepseekV3MoE.forward calling record_router_indices."""

        def __init__(self):
            super().__init__()
            self.gate = FakeDeepSeekRouter()

        def forward(self, hidden_states, topk_indices):
            self.gate(hidden_states)  # produces logits (unused here)
            record_router_indices(self.gate, topk_indices)
            return hidden_states

    monitor = MoERouterMonitor(num_experts=8)
    model = nn.ModuleList([FakeDeepSeekMoE(), FakeDeepSeekMoE()])
    attached = attach_moe_router_monitor(model, monitor)
    # Both router instances pre-registered, no hooks attached (no extractor for this class).
    assert attached == 2, f"expected 2 external-record routers, got {attached}"

    set_active_monitor(monitor)
    try:
        # Layer 0: 6 tokens, top_k=2, every token chooses expert 0.
        # Layer 1: 6 tokens, top_k=2, every token chooses expert 7.
        idx0 = torch.zeros(6, 2, dtype=torch.long)
        idx1 = torch.full((6, 2), 7, dtype=torch.long)
        model[0](torch.zeros(6, 4), idx0)
        model[1](torch.zeros(6, 4), idx1)

        load = monitor.get_load_matrix(current_step=0)
        assert load.shape == (2, 8)
        assert torch.allclose(load[0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        assert torch.allclose(load[1], torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    finally:
        set_active_monitor(None)


def test_record_router_indices_noop_when_paused_or_inactive():
    """record_router_indices must be a cheap no-op when the monitor is paused/off."""

    class R(nn.Module):
        def forward(self, x):
            return x

    register_external_record_router("R")
    monitor = MoERouterMonitor(num_experts=4)
    router = R()
    attach_moe_router_monitor(nn.ModuleList([router]), monitor)

    # Monitor not active — call must not crash and not record.
    record_router_indices(router, torch.zeros(2, 1, dtype=torch.long))
    assert not any(c.any() for c in monitor._counts.values())

    set_active_monitor(monitor)
    try:
        monitor.pause()
        record_router_indices(router, torch.zeros(2, 1, dtype=torch.long))
        assert not any(c.any() for c in monitor._counts.values()), "paused monitor must drop the record"
        monitor.resume()
        record_router_indices(router, torch.zeros(2, 1, dtype=torch.long))
        assert monitor._counts[id(router)].sum() == 2, "resumed monitor must accept the record"
    finally:
        set_active_monitor(None)


def test_register_external_record_router_is_idempotent():
    """Registering the same class twice must not break anything."""
    register_external_record_router("LegacyRouter")
    before = len(EXTERNAL_RECORD_ROUTERS)
    register_external_record_router("LegacyRouter")
    register_external_record_router("LegacyRouter")
    assert len(EXTERNAL_RECORD_ROUTERS) == before


def test_attach_returns_zero_when_no_routers():
    class Plain(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)

        def forward(self, x):
            return self.lin(x)

    monitor = MoERouterMonitor(num_experts=4)
    assert attach_moe_router_monitor(Plain(), monitor) == 0


def test_qwen3_extractor_handles_non_tensor_output():
    """Defensive: malformed router output must not crash the extractor."""
    extract = ROUTER_EXTRACTORS["Qwen3MoeTopKRouter"]
    assert extract(None) is None
    assert extract((torch.zeros(1),)) is None  # too short
    assert extract((torch.zeros(1), torch.zeros(1), torch.zeros(1, dtype=torch.float))) is None
    indices = torch.zeros(2, 2, dtype=torch.long)
    assert extract((torch.zeros(1), torch.zeros(1), indices)) is indices


def test_module_dunder_safety():
    # moe_monitor.__name__ sanity — guards against stray import-time errors
    # when the module is loaded by callbacks early in trainer init.
    assert moe_monitor.MoERouterMonitor.__name__ == "MoERouterMonitor"


@pytest.fixture
def active_monitor():
    monitor = MoERouterMonitor()
    set_active_monitor(monitor)
    try:
        yield monitor
    finally:
        set_active_monitor(None)


def test_health_and_bias_delta(active_monitor, monkeypatch):
    model = TwoLayerModel()
    model.router0.register_buffer("e_score_correction_bias", torch.tensor([-1.0, 0, 1, 2]))
    model.router0.register_buffer("e_score_correction_bias_vl", torch.tensor([3.0, 0, 0, 0]))
    model.router0.set_next_indices(torch.arange(4, dtype=torch.int32))
    active_monitor.ep_size = 2
    attach_moe_router_monitor(model, active_monitor)
    monkeypatch.setattr(active_monitor, "build_heatmap_image", lambda *args: pytest.fail("unexpected render"))
    model(torch.zeros(2, 4))
    metrics = active_monitor.compute_metrics(1, render_heatmap=False)
    assert metrics["moe/neff2_mean"] == 2.5
    assert metrics["moe/neff2_min"] == 1
    assert metrics["moe/neff2_ratio_mean"] == 0.625
    assert metrics["moe/dead_experts_avg"] == 1.5
    assert metrics["moe/dead_experts_max"] == 3
    assert metrics["moe/healthy_experts_avg"] == 2
    assert metrics["moe/normal_experts_avg"] == 2.5
    assert metrics["moe/ep_load_max_over_mean"] == 2
    assert metrics["moe/bias_spread_max"] == 3
    assert metrics["moe/bias_absmean"] == 1
    assert metrics["moe/bias_vl_absmean"] == 0.75
    assert metrics["moe/bias_delta_absmean"] == 0
    assert "moe/expert_load_heatmap" not in metrics
    model.router0.e_score_correction_bias.add_(0.5)
    model(torch.zeros(2, 4))
    assert active_monitor.compute_metrics(2, render_heatmap=False)["moe/bias_delta_absmean"] == 0.5
    model(torch.zeros(2, 4))
    assert active_monitor.compute_metrics(3, format_only_on=False) == {}
    assert all(not row.any() for row in active_monitor._counts.values())


@pytest.mark.parametrize(
    "name",
    [
        "Qwen3MoeTopKRouter",
        "Qwen3VLMoeTextTopKRouter",
        "Qwen3OmniMoeTextTopKRouter",
        "Qwen3OmniMoeThinkerTextTopKRouter",
        "Qwen3_5MoeTopKRouter",
        "Qwen4ExpTextTopKRouter",
        "GptOssTopKRouter",
        "MiniMaxM3VLTopKRouter",
        "DeepseekV3TopkRouter",
        "GlmMoeDsaTopkRouter",
        "DeepseekV4TopKRouter",
        "DeepseekV4HashRouter",
        "DeepseekV41TopKRouter",
        "Glm5NextTextTopkRouter",
        "LLaDATopKRouter",
    ],
)
def test_router_discovery(active_monitor, name):
    router = type(name, (nn.Module,), {"n_routed_experts": 3, "forward": lambda self, x: (None, None, x)})()
    assert attach_moe_router_monitor(SimpleNamespace(unwrapped_module=router), active_monitor) == 1
    router(torch.tensor([0, 1, 1]))
    assert torch.equal(active_monitor._counts[id(router)], torch.tensor([1, 2, 0]))


def test_omni_groups_and_kimi(active_monitor):
    class KimiMoEGate(nn.Module):
        num_local_experts = 2

        def forward(self, indices):
            return indices, indices.float()

    llm = TwoLayerModel()
    mtp = KimiMoEGate()
    model = SimpleNamespace(module_runtimes={"llm": SimpleNamespace(model=llm), "mtp": SimpleNamespace(model=mtp)})
    assert attach_moe_router_monitor(model, active_monitor) == 3
    llm(torch.zeros(3, 4))
    mtp(torch.tensor([0, 1]))
    metrics = active_monitor.compute_metrics(1, render_heatmap=False)
    assert metrics["moe/llm/neff2_ratio_mean"] == 0.25
    assert metrics["moe/mtp/neff2_ratio_mean"] == 1
    assert metrics["moe/neff2_ratio_mean"] == 0.5


def test_large_counts_and_inclusive_health_boundaries(active_monitor):
    router = FakeQwenRouter(8, 2)
    attach_moe_router_monitor(router, active_monitor)
    # Ratios: 0, .05, .1, .5, 2, 5, .35, 0. Squaring the total as int64 overflows.
    counts = torch.tensor([0, 1, 2, 10, 40, 100, 7, 0])
    active_monitor._counts[id(router)].copy_(counts * 100_000_000)
    metrics = active_monitor.compute_metrics(1, render_heatmap=False)
    assert metrics["moe/neff2_mean"] == pytest.approx(160**2 / 11754)
    assert metrics["moe/dead_experts_avg"] == 2
    assert metrics["moe/healthy_experts_avg"] == 2
    assert metrics["moe/normal_experts_avg"] == 5


def test_fullgraph_counting_and_pause(active_monitor):
    model = TwoLayerModel()
    attach_moe_router_monitor(model, active_monitor)
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    for active in (True, False, True):
        active_monitor.resume() if active else active_monitor.pause()
        compiled(torch.zeros(2, 4))
    assert all(row.tolist() == [8, 0, 0, 0] for row in active_monitor._counts.values())


def test_checkpoint_recompute_does_not_count(active_monitor):
    model = TwoLayerModel()
    attach_moe_router_monitor(model, active_monitor)
    x = torch.ones(2, 4, requires_grad=True)
    checkpoint(lambda x: model(x).sin(), x, use_reentrant=True).sum().backward()
    assert all(row.tolist() == [4, 0, 0, 0] for row in active_monitor._counts.values())


@pytest.mark.parametrize("per_layer", [True, False])
def test_monitor_callback_composite_config_without_wandb(tmp_path, monkeypatch, per_layer):
    import sys

    from veomni.arguments.arguments_types import VeOmniArguments
    from veomni.arguments.parser import parse_args
    from veomni.trainer.callbacks.trace_callback import MoERouterMonitorCallback

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "model:\n  model_path: dummy\n"
        "data:\n  train_path: dummy\n"
        "train:\n"
        "  moe_load_balance_monitor_interval: 1\n"
        f"  moe_monitor_log_per_layer: {'true' if per_layer else 'false'}\n"
        "  wandb:\n    enable: false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["prog", str(cfg)])
    parsed = parse_args(VeOmniArguments)
    assert parsed.train.moe_monitor_log_per_layer is per_layer
    assert parsed.train.wandb.enable is False

    model = SimpleNamespace(model_config=SimpleNamespace(), unwrapped_module=TwoLayerModel())
    trainer = SimpleNamespace(args=parsed, model=model)
    callback = MoERouterMonitorCallback(trainer)
    state = SimpleNamespace(global_step=1)
    callback.on_train_begin(state)
    try:
        monkeypatch.setattr(callback.monitor, "build_heatmap_image", lambda *args: pytest.fail("unexpected render"))
        model.unwrapped_module(torch.zeros(2, 4))
        callback.on_step_end(state)
        assert trainer.step_env_metrics["moe/neff2_ratio_mean"] == 0.25
        assert ("moe/max_vio/layer_0" in trainer.step_env_metrics) == per_layer
    finally:
        callback.on_train_end(state)
    assert not model.unwrapped_module.router0._forward_hooks


def test_seed_omni_router_classes_and_non_ep_extra_parallel(active_monitor):
    class LLaDA2UniGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_routed_experts = 4

        def forward(self, x):
            return torch.tensor([[0, 1], [2, 3]], dtype=torch.int64), torch.ones(2, 2)

    class DiffusionGemmaTextRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_experts=4)

        def forward(self, x):
            return torch.ones(2, 4), torch.ones(2, 2), torch.tensor([[0, 2], [1, 3]], dtype=torch.int64)

    class OmniStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.llada_gate = LLaDA2UniGate()
            self.gemma_router = DiffusionGemmaTextRouter()

        def forward(self, x):
            self.llada_gate(x)
            self.gemma_router(x)
            return x

    stub = OmniStub()
    ps_non_ep = SimpleNamespace(extra_parallel_sizes={"emb": 2})
    omni_runtime = SimpleNamespace(
        module_runtimes={"llm": SimpleNamespace(unwrapped_module=stub, parallel_state=ps_non_ep)}
    )
    assert attach_moe_router_monitor(omni_runtime, active_monitor) == 2
    assert active_monitor._groups[0].ep_size == 1
    stub(torch.zeros(2, 4))
    metrics = active_monitor.compute_metrics(1, render_heatmap=False)
    assert metrics["moe/neff2_ratio_mean"] == 1.0


def test_moe_monitor_log_per_layer_declared_and_reaches_callback(tmp_path, monkeypatch):
    import sys

    from veomni.arguments.arguments_types import TrainingArguments, VeOmniArguments
    from veomni.arguments.omni_arguments_types import OmniTrainingArguments
    from veomni.arguments.parser import parse_args
    from veomni.trainer.callbacks.trace_callback import MoERouterMonitorCallback

    assert TrainingArguments().moe_monitor_log_per_layer is False
    assert OmniTrainingArguments().moe_monitor_log_per_layer is False

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "model:\n  model_path: dummy\n"
        "data:\n  train_path: dummy\n"
        "train:\n  moe_load_balance_monitor_interval: 1\n  moe_monitor_log_per_layer: true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["prog", str(cfg)])
    parsed = parse_args(VeOmniArguments)
    assert parsed.train.moe_monitor_log_per_layer is True

    calls = []
    callback = object.__new__(MoERouterMonitorCallback)
    callback.monitor = SimpleNamespace(
        _last_step_range=(0, 1),
        compute_metrics=lambda **kw: (
            calls.append(kw)
            or {
                "moe/max_vio/max": 0.0,
                "moe/max_vio/avg": 0.0,
                "moe/min_vio/max": 0.0,
                "moe/min_vio/avg": 0.0,
                "moe/avg_vio/max": 0.0,
                "moe/avg_vio/avg": 0.0,
                "moe/max_vio/layer_0": 0.0,
            }
        ),
    )
    callback.trainer = SimpleNamespace(args=parsed, step_env_metrics={})
    callback.on_step_end(SimpleNamespace(global_step=1))
    assert calls[0]["log_per_layer"] is True
    assert "moe/max_vio/layer_0" in callback.trainer.step_env_metrics


def test_unregistered_router_is_not_hooked_and_late_record_keys_are_unique(active_monitor):
    class CustomRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4

        def forward(self, x):
            return torch.zeros(x.size(0), 4)

    custom = CustomRouter()
    assert attach_moe_router_monitor(custom, active_monitor) == 0
    # Forward must succeed cleanly without an extractor assertion.
    assert custom(torch.zeros(2, 4)).shape == (2, 4)

    r1, r2 = CustomRouter(), CustomRouter()
    active_monitor.record(r1, torch.tensor([[0, 0]]))
    active_monitor.record(r2, torch.tensor([[0, 1], [2, 3]]))
    metrics = active_monitor.compute_metrics(1, render_heatmap=False)
    assert "moe/e4_0/neff2_ratio_mean" in metrics
    assert "moe/e4_1/neff2_ratio_mean" in metrics
    assert metrics["moe/e4_0/neff2_ratio_mean"] == 0.25
    assert metrics["moe/e4_1/neff2_ratio_mean"] == 1.0


def test_telemetry_config_rejects_quoted_booleans_and_float_audit_steps():
    from veomni.arguments.arguments_types import CommAuditConfig, TrainingArguments
    from veomni.arguments.omni_arguments_types import OmniTrainingArguments

    with pytest.raises(ValueError, match="bool"):
        CommAuditConfig(enable="false")
    with pytest.raises(ValueError, match="integer"):
        CommAuditConfig(enable=True, start_step=2.1, end_step=2.9)
    with pytest.raises(ValueError, match="bool"):
        TrainingArguments(moe_monitor_log_per_layer="false")
    with pytest.raises(ValueError, match="bool"):
        OmniTrainingArguments(moe_monitor_log_per_layer="false")


@pytest.mark.launch_plan(provider=LaunchSpec())
def test_ep_monitor_counts_repeated_routes_and_resets():
    device = get_device_type()
    if device == "cpu":
        pytest.skip("Requires an accelerator")
    monitor = MoERouterMonitor(num_experts=4, collect_ep_balance=True)
    router = nn.Identity()
    monitor.record(router, torch.tensor([[0, 1], [1, 1], [3, 0]], device=device))
    torch.testing.assert_close(monitor._stack_and_reduce(), torch.tensor([[2, 3, 0, 1]], device=device))
    # Opposite hotspots cancel in cumulative counts but not per-plan imbalance.
    monitor.record_ep_balance(0, (4, 0), (2, 2), 1, 2)
    monitor.record_ep_balance(0, (0, 4), (2, 2), 1, 2)
    metrics = monitor.compute_metrics(current_step=1, render_heatmaps=False)
    assert metrics["moe/ep_rank_imbalance_before/avg"] == 1
    assert metrics["moe/ep_rank_imbalance_after/avg"] == 0
    assert metrics["moe/ep_rank_cumulative_imbalance_before/layer_0"] == 0
    assert metrics["moe/ep_moved_tokens/sum"] == 4
    assert not any(k.startswith("moe/ep_") for k in monitor.compute_metrics(current_step=2, render_heatmaps=False))
