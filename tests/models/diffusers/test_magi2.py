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

"""CPU coverage for the MAGI-2 checkpoint layout and training path."""

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.tiny_configs import tiny_magi2_config
from tests.ops.tol import EAGER_ATOL, EAGER_GRAD_ATOL, EAGER_GRAD_RTOL, EAGER_RTOL
from veomni.models.diffusers.magi2.attention import FourierRope, apply_rope, attention_with_sinks
from veomni.models.diffusers.magi2.moe import Magi2Experts


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_gqa_sinks_match_explicit_zero_value_token():
    rng = torch.Generator().manual_seed(43)
    inputs = [
        torch.randn(*shape, generator=rng, requires_grad=True) for shape in ((6, 4, 8), (6, 2, 8), (6, 2, 8), (4,))
    ]
    q, k, v, sinks = inputs
    valid = 5
    actual = attention_with_sinks(q, k, v, sinks, valid)

    # Independent oracle: append one key logit and one zero value to every head, then use a single softmax.
    keys, values = (t[:valid].repeat_interleave(2, dim=1).transpose(0, 1) for t in (k, v))
    logits = (q[:valid].transpose(0, 1) @ keys.transpose(1, 2)) / 8**0.5
    weights = torch.cat((logits, sinks[:, None, None].expand(-1, valid, 1)), dim=-1).softmax(-1)
    expected = (weights @ F.pad(values, (0, 0, 0, 1))).transpose(0, 1)
    expected = F.pad(expected, (0, 0, 0, 0, 0, 1))
    torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad = torch.randn(actual.shape, generator=rng)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(actual_grads, expected_grads, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_four_axis_rope_rotates_only_first_96_channels():
    coords = torch.tensor([[3, 1.5, 0, 7, 3, 5, 9, 5, 3, 5], [4, 2, 0, 0, 1, 1, 1, 1, 1, 1]])
    rope = FourierRope(96, multimodal=True).bfloat16()(coords)
    x = torch.randn(2, 3, 128, generator=torch.Generator().manual_seed(7))
    actual = apply_rope(x, rope)

    positions = torch.tensor([[3, 3, -1, 1.5], [4, 2, 0, 0]])
    angles = (positions[..., None] * 10000 ** (-torch.arange(12) / 12)).flatten(1)
    rotated = torch.complex(x[..., :48], x[..., 48:96]) * torch.polar(torch.ones_like(angles), angles)[:, None]
    expected = torch.cat((rotated.real, rotated.imag, x[..., 96:]), dim=-1)
    torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)


def _all_experts(module, config, inputs):
    outputs = []
    for head, x in enumerate(inputs.chunk(config.num_heads, dim=-1)):
        start = head * config.num_experts
        bank = slice(start, start + config.num_experts)
        scores = F.linear(x, module.router.weight[bank]).sigmoid()
        rank = (scores + module.router.expert_bias[bank]).argsort(descending=True)
        mask = torch.zeros_like(scores).scatter_(1, rank[:, : config.top_k], 1)
        active = scores * mask
        weights = active / active.sum(-1, keepdim=True) * config.route_scale
        values = []
        for expert in range(start, start + config.num_experts):
            gate, up = F.linear(x, module.W_gate_up[expert]).chunk(2, dim=-1)
            gate = gate.clamp(max=7)
            hidden = gate * (gate * 1.702).sigmoid() * (up.clamp(-7, 7) + 1)
            values.append(F.linear(hidden, module.W_down[expert]))
        outputs.append((torch.stack(values, dim=1) * weights.unsqueeze(-1)).sum(1))
    return torch.cat(outputs, dim=-1)


@pytest.mark.parametrize("frozen", [False, True])
def test_magi2_routed_experts(frozen):
    torch.manual_seed(532)
    config = tiny_magi2_config().moe_config
    width = config.split_merge_intermediate_size
    module = Magi2Experts(width, config).requires_grad_(not frozen)
    # Force one selected and one unused expert per head, regardless of their uncorrected scores.
    bias = module.router.expert_bias.view(config.num_heads, -1)
    bias[:, 0] = 2.0
    bias[:, -1] = -2.0
    x = torch.randn(7, width, requires_grad=True)
    # Exercise both clamp directions on the selected expert.
    with torch.no_grad():
        x[0, 0] = 1.0
        module.W_gate_up[0, 0, 0] = 12.0
        module.W_gate_up[0, -1, 0] = -12.0
    actual = module(x)
    expected = _all_experts(module, config, x)
    torch.testing.assert_close(actual, expected, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    wrt = [x, *(p for p in module.parameters() if p.requires_grad)]
    probe = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, wrt, probe)
    reference = torch.autograd.grad(expected, wrt, probe)
    assert grads[0].abs().sum() > 0
    torch.testing.assert_close(grads, reference, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
