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

"""CPU wiring checks; a reference executor does not validate native MegaMoE."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.moe_experts.standard import hyper_megamoe


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _reference(hidden, ids, probabilities, *, expert_weights):
    output = torch.zeros_like(hidden)
    for expert, (gate_up, down) in enumerate(zip(*expert_weights)):
        tokens, slots = torch.where(ids == expert)
        gate, up = (hidden[tokens] @ gate_up.T).chunk(2, dim=-1)
        values = (torch.nn.functional.silu(gate) * up) @ down.T
        output = output.index_add(0, tokens, (values.float() * probabilities[tokens, slots, None]).bfloat16())
    return output


@pytest.fixture
def operands(monkeypatch):
    torch.manual_seed(42)
    executor = Mock(side_effect=_reference)
    package = ModuleType("hyper_multicore")
    package.MegaMoeExperts = Mock(return_value=executor)
    monkeypatch.setitem(sys.modules, "hyper_multicore", package)
    state = SimpleNamespace(ep_enabled=True, ep_group=object())
    monkeypatch.setattr(hyper_megamoe, "get_parallel_state", lambda: state)
    hidden = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    routing = torch.rand(4, 2, requires_grad=True)
    ids = torch.tensor([[0, 1]] * 4)
    gate_up = torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True)
    down = torch.randn(2, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    empty = torch.empty(0)
    hyper_megamoe._executor.cache_clear()
    yield (hidden, routing, ids, empty, empty, down, gate_up), executor, package, state
    hyper_megamoe._executor.cache_clear()


def test_hyper_megamoe_direct_weights_and_gradients(operands):
    values, executor, package, state = operands
    hidden, routing, ids, _, _, down, gate_up = values
    actual = hyper_megamoe.wrapper(*values, num_experts=2)
    references = [value.detach().clone().requires_grad_() for value in (hidden, routing, gate_up, down)]
    ref_hidden, ref_routing, ref_gate_up, ref_down = references
    expected = _reference(ref_hidden, ids, ref_routing.bfloat16().float(), expert_weights=(ref_gate_up, ref_down))
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for value, reference in zip((hidden, routing, gate_up, down), references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)
    assert executor.call_args.kwargs["expert_weights"][0] is gate_up
    assert executor.call_args.kwargs["expert_weights"][1] is down
    with torch.no_grad():
        gate_up.add_(0.01)
    hyper_megamoe.wrapper(*values, num_experts=2)
    package.MegaMoeExperts.assert_called_once_with(
        hidden_size=8, intermediate_size=8, num_experts=2, top_k=2, ep_group=state.ep_group
    )


def test_hyper_megamoe_rejects_unsupported_inputs(operands):
    values, _, package, _ = operands
    for kwargs in ({"activation": "gelu"}, {"swiglu_limit": 1.0}):
        with pytest.raises(ValueError, match="SwiGLU"):
            hyper_megamoe.wrapper(*values, num_experts=2, **kwargs)
    with pytest.raises(ValueError, match="merged"):
        hyper_megamoe.wrapper(*values[:3], values[-1], *values[4:], num_experts=2)
    package.MegaMoeExperts.assert_not_called()
