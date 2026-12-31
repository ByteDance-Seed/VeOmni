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
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.tools.launch_utils import torchrun
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.ops import VeomniOp
from veomni.ops.kernels.moe_experts.standard import hyper_megamoe
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_name, get_device_type, get_torch_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_EP_PLAN = LaunchSpec(nproc=2, device="accelerator")
_HOT_PLAN = LaunchSpec(nproc=4, device="accelerator")
_requires_megamoe = pytest.mark.skipif(
    not IS_NPU_AVAILABLE or os.environ.get("VEOMNI_RUN_MEGAMOE_NPU_TEST") != "1",
    reason="Enable with VEOMNI_RUN_MEGAMOE_NPU_TEST=1 after installing HyperMulticore.",
)


def test_hyper_megamoe_rejects_unsupported_inputs(monkeypatch):
    empty, weight = torch.empty(0), torch.ones(1)
    args = (weight, weight, weight, empty, empty, weight, weight)
    with pytest.raises(ValueError, match="SwiGLU"):
        hyper_megamoe.wrapper(*args, num_experts=2, activation="gelu")
    with pytest.raises(ValueError, match="merged"):
        hyper_megamoe.wrapper(*args[:3], weight, *args[4:], num_experts=2)
    state = SimpleNamespace(ep_enabled=False, ep_group=None)
    monkeypatch.setattr(hyper_megamoe, "get_parallel_state", lambda: state)
    with pytest.raises(ValueError, match="EP > 1"):
        hyper_megamoe.wrapper(*args, num_experts=2)
    state.ep_enabled = True
    with pytest.raises(ValueError, match="EP group"):
        hyper_megamoe.wrapper(*args, num_experts=2)

    state.ep_group = object()
    bf16 = weight.bfloat16()
    for hidden, down, gate_up in ((weight, bf16, bf16), (bf16, weight, bf16), (bf16, bf16, weight)):
        with pytest.raises(ValueError, match="BF16"):
            hyper_megamoe.wrapper(hidden, weight, weight.long(), empty, empty, down, gate_up, num_experts=2)


def _run_megamoe(limit):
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
        # Recreate the same global batch and experts on each rank for the FP32 reference.
        generator = torch.Generator().manual_seed(42)

        def operand(*shape):
            return (torch.randn(*shape, generator=generator) * 0.05).bfloat16().float().requires_grad_()

        def local(tensor):
            return tensor.detach().chunk(world_size)[rank].to(device, torch.bfloat16).requires_grad_()

        x = operand(world_size * tokens, hidden_size)
        probs = torch.rand(world_size * tokens, top_k, generator=generator, requires_grad=True)
        up = operand(num_experts, 2 * intermediate_size, hidden_size)
        proj = operand(num_experts, hidden_size, intermediate_size)
        # Route across both ranks and leave the last expert empty.
        ids = torch.arange(probs.numel()).view_as(probs).remainder(num_experts - 1)
        expected = torch.zeros_like(x)
        for expert in range(num_experts):
            rows, slots = torch.where(ids == expert)
            gate, value = (x[rows] @ up[expert].T).chunk(2, dim=-1)
            if limit is not None:
                # Match the BF16 FC1 output before deciding which elements pass the clamp gradient.
                gate, value = gate.bfloat16().float(), value.bfloat16().float()
                gate = gate.clamp(max=limit)
                value = value.clamp(-limit, limit)
            expert_out = (torch.nn.functional.silu(gate) * value) @ proj[expert].T
            expected.index_add_(0, rows, expert_out * probs[rows, slots, None].bfloat16().float())
        expected.square().sum().backward()

        hidden, gate_up, down = map(local, (x, up, proj))
        routing = probs.detach().chunk(world_size)[rank].to(device).requires_grad_()
        selected = ids.chunk(world_size)[rank].to(device)
        empty = hidden.new_empty(0)

        with use_parallel_state(state):
            impl = VeomniOp("moe_experts", "standard", "fused_hyper_megamoe")
            output = impl(
                hidden, routing, selected, empty, empty, down, gate_up, num_experts=num_experts, swiglu_limit=limit
            )
            assert output.shape == hidden.shape
            assert output.dtype == hidden.dtype
            output.float().square().sum().backward()

        for actual, reference in (
            (output, expected),
            (hidden.grad, x.grad),
            (routing.grad, probs.grad),
            (gate_up.grad, up.grad),
            (down.grad, proj.grad),
        ):
            target = reference.detach().chunk(world_size)[rank]
            error = (actual.detach().float().cpu() - target).norm() / target.norm()
            assert error < 0.03, error
        if rank == world_size - 1:
            assert not gate_up.grad[-1].count_nonzero() and not down.grad[-1].count_nonzero()
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_EP_PLAN)
@_requires_megamoe
@pytest.mark.parametrize("limit", [None, 0.05], ids=["swiglu", "clamped_swiglu"])
def test_hyper_megamoe_ep2_forward_backward(limit):
    pytest.importorskip("hyper_multicore")
    if runner_device_count() < _EP_PLAN.nproc:
        pytest.skip("MegaMoE EP=2 requires two NPUs.")
    torchrun(_run_megamoe, world_size=_EP_PLAN.nproc, limit=limit)


def _run_hot_replica():
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device(get_device_type(), get_torch_device().current_device())
    state = _init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        device_type=get_device_type(),
        extra_parallel_sizes=(world_size,),
    )
    try:
        tokens, hidden_size, intermediate_size, num_experts, top_k = 8192, 2048, 512, 256, 8
        local_experts = num_experts // world_size
        torch.manual_seed(100 + rank)

        def operand(*shape, scale=1.0):
            return torch.randn(*shape, device=device, dtype=torch.bfloat16).mul_(scale).requires_grad_()

        hidden = operand(tokens, hidden_size)
        gate_up = operand(local_experts, 2 * intermediate_size, hidden_size, scale=0.02)
        down = operand(local_experts, hidden_size, intermediate_size, scale=0.02)
        routing = torch.rand(tokens, top_k, device=device).softmax(-1).bfloat16().requires_grad_()
        # Concentrate all requests on rank 0 so the planner has work to redistribute.
        selected = torch.rand(tokens, local_experts, device=device).topk(top_k, dim=-1).indices
        upstream = torch.randn_like(hidden)
        empty = hidden.new_empty(0)

        def run(name):
            op = VeomniOp("moe_experts", "standard", name)
            out = op(hidden, routing, selected, empty, empty, down, gate_up, num_experts=num_experts)
            return out.detach(), *torch.autograd.grad(out, (hidden, routing, gate_up, down), upstream)

        with use_parallel_state(state):
            expected = run("fused_hyper_megamoe")
            actual = run("fused_hyper_megamoe_hot_replica")
            # Inspect the cached executor's committed placements, not just planner proposals.
            executor = hyper_megamoe._executor(
                hidden_size, intermediate_size, num_experts, top_k, state.ep_group, 128, None, True
            )
            stats = executor._resource_group.resources.placement.statistics

        # Reduce squared norms over EP because only rank 0 owns nonempty experts.
        for name, result, ref in zip(
            ("output", "hidden", "routing", "gate_up", "down"), actual, expected, strict=True
        ):
            ref = ref.float()
            norms = torch.stack(((result.float() - ref).square().sum(), ref.square().sum()))
            dist.all_reduce(norms)
            error = (norms[0] / norms[1].clamp_min(1e-20)).sqrt().item()
            assert error < 0.03, (name, error)
        assert stats["placements"] > 0, stats
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_HOT_PLAN)
@_requires_megamoe
def test_hyper_megamoe_hot_replica_ep4_forward_backward(monkeypatch):
    pytest.importorskip("hyper_multicore")
    if runner_device_count() < _HOT_PLAN.nproc or not get_device_name().startswith(("Ascend910_93", "Ascend910C")):
        pytest.skip("HotReplica EP=4 requires four Ascend A3 NPUs.")
    monkeypatch.delenv("VEOMNI_MEGAMOE_SPLIT", raising=False)
    torchrun(_run_hot_replica, world_size=_HOT_PLAN.nproc)
