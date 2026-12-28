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

"""Unit tests for veomni.utils.moe_router_replay.

These tests cover the module's full surface without requiring GPU or any
real MoE model weights:

* ``maybe_replay_indices`` is a bit-identical passthrough when no manager is
  active.
* ``set_active_replay`` / ``get_active_replay`` round-trip correctly.
* A duck-typed mock manager receives the documented call signature and its
  return value is honoured by ``maybe_replay_indices``.
* ``validate_model_for_replay`` accepts declared-supported ``model_type``
  values and fails fast with an actionable message otherwise.

It also includes a static wiring guard: the ``modeling_*.py`` files for every
wired MoE family MUST import and call ``maybe_replay_indices`` so no edit
drops a call site silently.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.utils import moe_router_replay
from veomni.utils.moe_router_replay import (
    SUPPORTED_MOE_MODEL_TYPES,
    get_active_replay,
    maybe_replay_indices,
    set_active_replay,
    validate_model_for_replay,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(autouse=True)
def _restore_active_manager():
    """Guarantee the module-level singleton is reset between tests."""
    prior = get_active_replay()
    try:
        set_active_replay(None)
        yield
    finally:
        set_active_replay(prior)


def _make_routing(num_tokens: int = 6, num_experts: int = 8, top_k: int = 2):
    """Return (module, routing_scores, top_indices) matching the hook contract."""
    torch.manual_seed(0)
    logits = torch.randn(num_tokens, num_experts)
    scores = torch.softmax(logits, dim=-1)
    _, top_indices = torch.topk(scores, k=top_k, dim=-1)
    return nn.Linear(4, num_experts), scores, top_indices


# ---------------------------------------------------------------- disabled path


def test_maybe_replay_indices_passthrough_when_no_manager():
    module, scores, indices = _make_routing()

    out = maybe_replay_indices(module, scores, indices)

    # Must be the SAME tensor object, not a copy — default path adds no overhead.
    assert out is indices


def test_get_and_set_active_replay_roundtrip():
    assert get_active_replay() is None
    sentinel = object()
    set_active_replay(sentinel)
    assert get_active_replay() is sentinel
    set_active_replay(None)
    assert get_active_replay() is None


# --------------------------------------------------------------- mock manager


class _RecordingManager:
    """Minimal duck-typed manager: records every call, optionally substitutes indices."""

    def __init__(self, substitute_indices: torch.Tensor | None = None):
        self.calls: list[dict] = []
        self.substitute_indices = substitute_indices

    def on_router_forward(self, module, routing_scores, top_indices):
        self.calls.append(
            dict(
                module=module,
                routing_scores=routing_scores,
                top_indices=top_indices,
            )
        )
        if self.substitute_indices is None:
            return top_indices
        return self.substitute_indices


def test_minimax_router_replays_indices_before_weight_normalization():
    from veomni.models.transformers.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLTopKRouter

    router = MiniMaxM3VLTopKRouter(SimpleNamespace(hidden_size=4, num_local_experts=4, num_experts_per_tok=2))
    with torch.no_grad():
        router.weight.copy_(torch.eye(4))
        router.e_score_correction_bias.copy_(torch.tensor([1.0, 1.0, 0.0, 0.0]))
    inputs = torch.tensor([[-2.0, -1.0, 1.0, 2.0]])
    _, native_weights, native_indices = router(inputs)
    assert native_indices.sort().values.tolist() == [[0, 1]]
    scores = inputs.sigmoid()
    expected = scores.gather(1, native_indices)
    torch.testing.assert_close(native_weights, expected / expected.sum(dim=-1, keepdim=True))

    targets = torch.tensor([[3, 1]])
    manager = _RecordingManager(substitute_indices=targets)
    set_active_replay(manager)
    _, weights, indices = router(inputs)
    assert len(manager.calls) == 1
    assert manager.calls[0]["module"] is router
    torch.testing.assert_close(manager.calls[0]["routing_scores"], scores + router.e_score_correction_bias)
    torch.testing.assert_close(manager.calls[0]["top_indices"], native_indices)
    torch.testing.assert_close(indices, targets)
    expected = scores.gather(1, targets)
    torch.testing.assert_close(weights, expected / expected.sum(dim=-1, keepdim=True))


def test_manager_receives_documented_arguments():
    module, scores, indices = _make_routing()
    mgr = _RecordingManager()
    set_active_replay(mgr)

    out = maybe_replay_indices(module, scores, indices)

    assert len(mgr.calls) == 1
    call = mgr.calls[0]
    assert call["module"] is module
    assert call["routing_scores"] is scores
    assert call["top_indices"] is indices
    # Passthrough manager returns the input unchanged.
    assert out is indices


def test_manager_substitution_is_honoured():
    module, scores, indices = _make_routing()
    substitute = torch.zeros_like(indices)
    mgr = _RecordingManager(substitute_indices=substitute)
    set_active_replay(mgr)

    out = maybe_replay_indices(module, scores, indices)

    assert out is substitute
    assert torch.equal(out, torch.zeros_like(indices))


def test_manager_reentrancy_across_layers():
    """Two routers calling maybe_replay_indices in sequence both reach the manager."""
    m1, s1, i1 = _make_routing(num_tokens=4, num_experts=8, top_k=2)
    m2, s2, i2 = _make_routing(num_tokens=4, num_experts=8, top_k=2)
    mgr = _RecordingManager()
    set_active_replay(mgr)

    maybe_replay_indices(m1, s1, i1)
    maybe_replay_indices(m2, s2, i2)

    assert [c["module"] for c in mgr.calls] == [m1, m2]


def test_clearing_manager_restores_passthrough():
    module, scores, indices = _make_routing()
    mgr = _RecordingManager(substitute_indices=torch.zeros_like(indices))
    set_active_replay(mgr)
    maybe_replay_indices(module, scores, indices)
    assert len(mgr.calls) == 1

    set_active_replay(None)
    out = maybe_replay_indices(module, scores, indices)
    assert out is indices
    # Manager did NOT receive the second call.
    assert len(mgr.calls) == 1


# ---------------------------------------------------------- validator behaviour


@pytest.mark.parametrize("model_type", sorted(SUPPORTED_MOE_MODEL_TYPES))
def test_validate_accepts_supported_model_types(model_type):
    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    validate_model_for_replay(model)  # must not raise


def test_validate_rejects_unknown_model_type():
    model = SimpleNamespace(config=SimpleNamespace(model_type="llama"))
    with pytest.raises(RuntimeError, match="router replay is not wired"):
        validate_model_for_replay(model)


def test_validate_error_points_at_extension_surface():
    model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v3"))
    with pytest.raises(RuntimeError) as exc:
        validate_model_for_replay(model)
    msg = str(exc.value)
    # Error must name both the registry and the patch surface the maintainer touches.
    assert "SUPPORTED_MOE_MODEL_TYPES" in msg
    assert "maybe_replay_indices" in msg


def test_validate_rejects_missing_config():
    model = SimpleNamespace()  # no .config
    with pytest.raises(RuntimeError, match="cannot determine model.config.model_type"):
        validate_model_for_replay(model)


def test_validate_rejects_config_without_model_type():
    model = SimpleNamespace(config=SimpleNamespace())
    with pytest.raises(RuntimeError, match="cannot determine model.config.model_type"):
        validate_model_for_replay(model)


def test_validate_accepts_ddp_style_module_wrapper():
    """DDP / PeftModel-style wrappers hide the real model under ``.module``.

    The validator's fallback walk must see through one level of wrapper.
    """
    inner = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_moe"))
    wrapper = SimpleNamespace(module=inner)  # no .config on wrapper
    validate_model_for_replay(wrapper)  # must not raise


# --------------------------------------------------- router replay wiring guard
#
# The router-replay wiring lives inside HF-derived modeling_*.py files.
# These checks ensure no edit drops a `maybe_replay_indices`
# import or call site silently.


_REPO_ROOT = Path(moe_router_replay.__file__).resolve().parents[2]

# path -> number of router forwards that must call the hook.
#
# The count is asserted exactly, not as a lower bound, because a *missing*
# call site is silent rather than fatal downstream. Some replay consumers match
# recorded routing to routers by fire order, while rollout backends index
# their recorded tensor by absolute decoder-layer index (vLLM sizes its
# capture buffer to ``num_hidden_layers`` and writes at
# ``extract_layer_index(layer_name)``). Those two agree only when every
# decoder layer contributes exactly one hook call, so a family whose layers
# use more than one router class must wire all of them: DeepSeek-V4's first
# three layers are hash-routed (``mlp_layer_types``) and leaving that class
# unhooked shifts every learned router's target by three layers, which just
# degrades the trained policy instead of raising.
_MODELING_FILES = {
    _REPO_ROOT / "veomni/models/transformers/minimax_m3_vl/modeling_minimax_m3_vl.py": 1,
    _REPO_ROOT / "veomni/models/transformers/qwen3_moe/modeling_qwen3_moe.py": 1,
    _REPO_ROOT / "veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py": 1,
    _REPO_ROOT / "veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py": 1,
    # TopKRouter + HashRouter.
    _REPO_ROOT / "veomni/models/transformers/deepseek_v4/modeling_deepseek_v4.py": 2,
    _REPO_ROOT / "veomni/models/seed_omni/modules/deepseek_v41/llm/modeling.py": 1,
}


@pytest.mark.parametrize(("path", "expected_calls"), _MODELING_FILES.items(), ids=lambda p: getattr(p, "name", p))
def test_generated_file_wires_maybe_replay_indices(path: Path, expected_calls: int):
    assert path.is_file(), f"modeling file missing: {path}"
    src = path.read_text()
    # Import must be present. The patch site imports `maybe_replay_indices`
    # alongside `get_active_replay` (to skip the guarded block on the default
    # path), so match module path + imported name rather than a fixed line.
    assert re.search(
        r"from\s+(?:veomni\.|\.+)\s*utils\.moe_router_replay\s+import\s+[^\n]*\bmaybe_replay_indices\b",
        src,
    ), f"{path.name} dropped the maybe_replay_indices import"
    # Call sites must be present (match arbitrary whitespace/newlines after the name).
    num_calls = len(re.findall(r"\bmaybe_replay_indices\s*\(", src))
    assert num_calls == expected_calls, (
        f"{path.name} calls maybe_replay_indices {num_calls} time(s), expected "
        f"{expected_calls} — one per router class in this family. Fewer means some "
        "layers route natively while their slot is still consumed, shifting every "
        "later layer's replayed experts; more means a slot is claimed twice."
    )
