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

"""MegaMoE adapter tests and native expert-parallel smoke test."""

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.tools.launch_utils import torchrun
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.ops import VeomniOp
from veomni.ops.kernels.moe_experts.standard import hyper_megamoe
from veomni.utils.device import get_device_type, get_torch_device


_EP_PLAN = LaunchSpec(nproc=2, device="accelerator")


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


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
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


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_hyper_megamoe_rejects_unsupported_inputs(operands):
    values, _, package, _ = operands
    for kwargs in ({"activation": "gelu"}, {"swiglu_limit": 1.0}):
        with pytest.raises(ValueError, match="SwiGLU"):
            hyper_megamoe.wrapper(*values, num_experts=2, **kwargs)
    with pytest.raises(ValueError, match="merged"):
        hyper_megamoe.wrapper(*values[:3], values[-1], *values[4:], num_experts=2)
    package.MegaMoeExperts.assert_not_called()


def _run_megamoe():
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device(get_device_type(), get_torch_device().current_device())
    state = _init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        device_type=get_device_type(),
        extra_parallel_sizes=(world_size,),
    )
    try:
        tokens, hidden_size, intermediate_size, num_experts, top_k = 128, 512, 128, 8, 2
        generator = torch.Generator().manual_seed(42 + rank)

        def operand(*shape):
            return (torch.randn(*shape, generator=generator) * 0.05).to(device, torch.bfloat16).requires_grad_()

        local_experts = num_experts // world_size
        hidden = operand(tokens, hidden_size)
        routing = torch.rand(tokens, top_k, generator=generator).to(device).requires_grad_()
        gate_up = operand(local_experts, 2 * intermediate_size, hidden_size)
        down = operand(local_experts, hidden_size, intermediate_size)
        # Send tokens to both ranks and leave the last expert empty.
        selected = torch.arange(tokens * top_k, device=device).view(tokens, top_k).remainder(num_experts - 1)
        empty = hidden.new_empty(0)

        with use_parallel_state(state):
            impl = VeomniOp("moe_experts", "standard", "fused_hyper_megamoe")
            output = impl(hidden, routing, selected, empty, empty, down, gate_up, num_experts=num_experts)
            assert output.shape == hidden.shape
            assert output.dtype == hidden.dtype
            output.float().square().mean().backward()

        for result in (output, hidden.grad, routing.grad, gate_up.grad, down.grad):
            assert result is not None and torch.isfinite(result).all() and torch.count_nonzero(result)
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_EP_PLAN)
@pytest.mark.skipif(
    os.environ.get("VEOMNI_RUN_MEGAMOE_NPU_TEST") != "1",
    reason="Enable with VEOMNI_RUN_MEGAMOE_NPU_TEST=1 after installing HyperMulticore.",
)
def test_hyper_megamoe_ep2_forward_backward():
    assert get_device_type() == "npu" and runner_device_count() >= _EP_PLAN.nproc
    torchrun(_run_megamoe, world_size=_EP_PLAN.nproc)
