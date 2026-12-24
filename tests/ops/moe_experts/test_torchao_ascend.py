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


"""CPU contract checks for torchao_ascend grouped projections and routing."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.moe_experts.standard import npu, torchao_ascend


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _grouped_mm(x, w, ends):
    counts = ends.diff(prepend=ends.new_zeros(1))
    return torch.cat([chunk @ expert for chunk, expert in zip(x.split(counts.tolist()), w.unbind(), strict=True)])


def _permute(x, ids):
    order = ids.flatten().argsort(stable=True)
    return x[order // ids.size(1)], order


def _combine(values, order, probs):
    ordered = values[order.argsort()].reshape(*probs.shape, -1)
    return (ordered * probs.unsqueeze(-1)).sum(1)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("limit", [None, 0.5])
def test_topk_routing_outputs_and_gradients(monkeypatch, merged, limit):
    torch.manual_seed(5)
    ids = torch.tensor([[2, 0], [0, 2], [2, 0]])
    x = torch.randn(1, 3, 32, requires_grad=True)
    scores = torch.rand(3, 2, requires_grad=True)
    gate, up = (torch.randn(3, 64, 32).mul_(0.1).requires_grad_() for _ in range(2))
    down = torch.randn(3, 32, 64).mul_(0.1).requires_grad_()
    ends_seen = []

    def project(x, w, ends):
        ends_seen.append(ends)
        return _grouped_mm(x, w, ends)

    def bind(w, a, g, b):
        assert (w, a, g, b) == ("mxfp4", "bf16", None, 32)
        return project

    monkeypatch.setattr(torchao_ascend, "expert_parallel_size", lambda: 1)
    monkeypatch.setattr(torchao_ascend, "grouped_projection", bind)
    monkeypatch.setattr(npu, "_is_triton_ascend_available", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            npu_moe_token_permute=_permute,
            npu_moe_token_unpermute=_combine,
            npu_swiglu=lambda v, dim: F.silu(v.chunk(2, dim)[0]) * v.chunk(2, dim)[1],
        ),
    )
    # CPU histc accepts floats. Ascend histc additionally accepts integer IDs.
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda ids, **kwargs: histc(ids.float(), **kwargs))
    empty = x.new_empty(0)
    actual = torchao_ascend.wrapper(
        x,
        scores,
        ids,
        empty if merged else gate,
        empty if merged else up,
        down,
        torch.cat((gate, up), dim=1) if merged else empty,
        num_experts=3,
        swiglu_limit=limit,
        weight_dtype="mxfp4",
        act_dtype="bf16",
    )
    rows = []
    for token, experts, probs in zip(x.flatten(0, 1), ids, scores.bfloat16(), strict=True):
        contributions = []
        for expert, prob in zip(experts, probs, strict=True):
            g, u = F.linear(token, gate[expert]), F.linear(token, up[expert])
            if limit is not None:
                g, u = g.clamp(max=limit), u.clamp(-limit, limit)
            contributions.append(F.linear(F.silu(g) * u, down[expert]) * prob)
        rows.append(sum(contributions))
    expected = torch.stack(rows).reshape_as(x)
    assert len(ends_seen) == 2
    for ends in ends_seen:
        torch.testing.assert_close(ends, torch.tensor([3, 3, 6]))
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(x)
    params = (x, gate, up, down, scores)
    # A BF16 router-gradient cast can round on either side of a midpoint.
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, grad),
        torch.autograd.grad(expected, params, grad),
        rtol=0.008,
        atol=1e-5,
    )


@pytest.mark.parametrize("shape", [(0, 32), (3, 32), (2, 3, 32)])
def test_ep_passes_cumulative_local_counts_to_both_projections(monkeypatch, shape):
    x = torch.randn(*shape, requires_grad=True)
    rows = x.reshape(-1, shape[-1]).shape[0]
    fc1 = torch.randn(2, 64, 32, requires_grad=True)
    fc2 = torch.randn(2, 32, 32, requires_grad=True)
    ends = torch.tensor([0, rows])
    seen = []

    def grouped(x, w, group_list):
        seen.append(group_list)
        return _grouped_mm(x, w, group_list)

    def dispatch(callback, global_experts, probs, ids, tokens, *args):
        assert global_experts == 4 and probs.dtype == torch.bfloat16
        assert tokens.shape == (rows, 32)
        return callback(tokens, ends, *args)

    monkeypatch.setattr(torchao_ascend, "expert_parallel_size", lambda: 2)
    monkeypatch.setattr(torchao_ascend, "dispatch_to_ep_class", dispatch)
    monkeypatch.setattr(torchao_ascend, "grouped_projection", lambda *args: grouped)
    monkeypatch.setattr(torchao_ascend, "_swiglu", lambda x, limit: F.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1])
    unused = x.new_empty(0)
    y = torchao_ascend.wrapper(
        x,
        x.new_ones((rows, 1)),
        torch.zeros(rows, 1, dtype=torch.long),
        unused,
        unused,
        fc2,
        fc1,
        num_experts=4,
        weight_dtype="mxfp8",
        act_dtype="mxfp8",
    )
    assert len(seen) == 2 and all(value is ends for value in seen)
    assert y.shape == x.shape
    y.sum().backward()
    for param in (fc1, fc2):
        torch.testing.assert_close(param.grad[0], torch.zeros_like(param[0]))


def test_empty_single_rank_keeps_model_and_router_gradients(monkeypatch):
    monkeypatch.setattr(torchao_ascend, "expert_parallel_size", lambda: 1)
    monkeypatch.setattr(torchao_ascend, "grouped_projection", lambda *args: _grouped_mm)
    x = torch.empty(2, 0, 32, requires_grad=True)
    scores = torch.empty(0, 2, requires_grad=True)
    ids = torch.empty(0, 2, dtype=torch.long)
    unused = x.new_empty(0)
    fc1 = torch.randn(3, 128, 32, requires_grad=True)
    fc2 = torch.randn(3, 32, 64, requires_grad=True)
    y = torchao_ascend.wrapper(
        x, scores, ids, unused, unused, fc2, fc1, num_experts=3, weight_dtype="mxfp4", act_dtype="bf16", dtype="fp4"
    )
    assert y.shape == x.shape
    y.sum().backward()
    for param in (x, scores, fc1, fc2):
        torch.testing.assert_close(param.grad, torch.zeros_like(param))


def test_torchao_ascend_experts_reject_unsupported_activation():
    unused = torch.empty(0)
    with pytest.raises(ValueError, match="require SiLU"):
        torchao_ascend.wrapper(*(unused,) * 7, num_experts=1, activation="gelu")
