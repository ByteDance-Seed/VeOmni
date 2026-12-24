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

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from scripts.ci.accelerator.launch_plan import from_parameter
from tests.ops.moe_experts.reference import standard_ep_reference
from tests.tools.launch_utils import torchrun
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
from veomni.ops.kernels.moe_experts.standard.npu import npu_fused_moe_forward, npu_group_gemm
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires torch_npu")


@pytest.fixture
def grouped_inputs():
    generator = torch.Generator().manual_seed(34)
    group_sizes = (17, 0, 9, 5)
    x = (torch.randn(sum(group_sizes), 32, generator=generator) * 0.125).bfloat16()
    weight = (torch.randn(len(group_sizes), 64, 32, generator=generator) * 0.125).bfloat16().transpose(1, 2)
    grad_output = (torch.randn(sum(group_sizes), 64, generator=generator) * 0.125).bfloat16()
    return x, weight, grad_output, group_sizes


@pytest.mark.parametrize("need_dx,need_dw", [(True, True), (True, False), (False, True), (False, False)])
def test_grouped_gemm_gradients(grouped_inputs, need_dx, need_dw):
    x, weight, grad_output, group_sizes = grouped_inputs
    ref_x = x.float().requires_grad_(need_dx)
    ref_weight = weight.float().requires_grad_(need_dw)
    expected = torch.cat([rows @ w for rows, w in zip(ref_x.split(group_sizes), ref_weight)])

    npu_x = x.to("npu").requires_grad_(need_dx)
    npu_weight = weight.to("npu").requires_grad_(need_dw)
    groups = torch.tensor(group_sizes, dtype=torch.int64, device="npu")
    actual = npu_group_gemm(npu_x * 0.5, npu_weight, groups)
    torch.testing.assert_close(actual.cpu().float(), expected * 0.5, atol=5e-4, rtol=2e-2)

    if need_dx or need_dw:
        actual.backward(grad_output.to("npu"))
        (expected * 0.5).backward(grad_output.float())
    else:
        assert not actual.requires_grad
    for got, want in ((npu_x.grad, ref_x.grad), (npu_weight.grad, ref_weight.grad)):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got.cpu().float(), want, atol=5e-4, rtol=2e-2)


@pytest.mark.parametrize(
    "need_dx,need_dw,expected", [(True, True, [0, 2]), (True, False, [0]), (False, True, [2]), (False, False, [])]
)
def test_grouped_gemm_backward_launches(grouped_inputs, need_dx, need_dw, expected):
    import torch_npu

    x, weight, grad_output, group_sizes = grouped_inputs
    x = x.to("npu").requires_grad_(need_dx)
    weight = weight.to("npu").requires_grad_(need_dw)
    groups = torch.tensor(group_sizes, dtype=torch.int64, device="npu")
    with patch.object(torch_npu, "npu_grouped_matmul", wraps=torch_npu.npu_grouped_matmul) as grouped_matmul:
        output = npu_group_gemm(x, weight, groups)
        grouped_matmul.assert_called_once()
        grouped_matmul.reset_mock()
        if output.requires_grad:
            output.backward(grad_output.to("npu"))
        assert [call.kwargs["group_type"] for call in grouped_matmul.call_args_list] == expected


@pytest.mark.parametrize("need_dx,need_dw", [(True, True), (True, False), (False, True), (False, False)])
def test_grouped_gemm_saved_operands(grouped_inputs, need_dx, need_dw):
    x, weight, _, group_sizes = grouped_inputs
    x = x.to("npu").requires_grad_(need_dx)
    weight = weight.to("npu").requires_grad_(need_dw)
    groups = torch.tensor(group_sizes, dtype=torch.int64, device="npu")
    packed = []

    def pack(tensor):
        packed.append(tensor.data_ptr())
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        npu_group_gemm(x, weight, groups)

    expected = []
    if need_dw:
        expected.append(x.data_ptr())
    if need_dx:
        expected.append(weight.data_ptr())
    assert sorted(packed) == sorted(expected)


def _ep_grad_worker(frozen, empty_rank):
    rank = dist.get_rank()
    world = dist.get_world_size()
    _init_parallel_state(dp_size=world, dp_shard_size=world, extra_parallel_sizes=(world,))
    try:
        _check_ep_gradients(rank, frozen, empty_rank)
    finally:
        clear_parallel_state()


def _check_ep_gradients(rank, frozen, empty_rank):
    generator = torch.Generator().manual_seed(63)

    def values(*shape):
        return (torch.randn(shape, generator=generator) * 0.25).bfloat16().to("npu")

    num_experts, tokens, hidden_size, intermediate = 4, 8, 32, 32
    owned = slice(2 * rank, 2 * (rank + 1))
    hidden = values(2, tokens, hidden_size)
    grad_output = values(2, tokens, hidden_size)
    gate_up = values(num_experts, 2 * intermediate, hidden_size)
    down = values(num_experts, hidden_size, intermediate)
    routes = torch.arange(tokens, device="npu") % (2 if empty_rank else num_experts)
    routes = routes.reshape(1, tokens, 1).expand(2, -1, -1).contiguous()
    routing = torch.full_like(routes, 0.75, dtype=torch.bfloat16)

    upstream = hidden[rank].detach().requires_grad_()
    local_routing = routing[rank].detach().requires_grad_()
    local_gate_up = gate_up[owned].detach().requires_grad_(not frozen)
    local_down = down[owned].detach().requires_grad_(not frozen)
    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as all_to_all:
        actual = npu_fused_moe_forward(
            num_experts, local_routing, routes[rank], upstream * 0.5, None, None, local_down, local_gate_up
        )
        actual.backward(grad_output[rank])
    assert all_to_all.call_count == 4
    assert all_to_all.call_args_list[0].args[0].size(0) == ((2 * tokens if rank == 0 else 0) if empty_rank else tokens)

    ref_hidden = hidden.float().requires_grad_()
    ref_gate_up = gate_up.float().requires_grad_(not frozen)
    ref_down = down.float().requires_grad_(not frozen)
    ref_routing = routing.float().requires_grad_()
    gate, up = ref_gate_up.chunk(2, dim=1)
    reference = standard_ep_reference(
        ref_hidden.flatten(0, 1) * 0.5,
        ref_routing.flatten(0, 1),
        routes.flatten(0, 1),
        gate,
        up,
        ref_down,
        num_experts=num_experts,
    ).view_as(hidden)
    reference.backward(grad_output.float())
    comparisons = [(actual, reference[rank]), (upstream.grad, ref_hidden.grad[rank])]
    comparisons.append((local_routing.grad, ref_routing.grad[rank]))
    if frozen:
        assert local_gate_up.grad is None and local_down.grad is None
    else:
        comparisons.extend([(local_gate_up.grad, ref_gate_up.grad[owned]), (local_down.grad, ref_down.grad[owned])])
    for got, want in comparisons:
        torch.testing.assert_close(got.float(), want, atol=5e-4, rtol=4e-2)
    assert torch.count_nonzero(upstream.grad).item() > 0


@pytest.mark.launch_plan(provider=from_parameter("world_size"))
@pytest.mark.parametrize("world_size", [2])
@pytest.mark.parametrize("frozen", [False, True], ids=["trainable", "frozen"])
@pytest.mark.parametrize("empty_rank", [False, True], ids=["balanced", "empty_rank"])
def test_ep_grouped_gemm_gradients(world_size, frozen, empty_rank):
    torchrun(_ep_grad_worker, world_size, frozen, empty_rank)


def _ep_allgather_grad_worker():
    from veomni.ops import VeomniOp

    rank = dist.get_rank()
    world = dist.get_world_size()
    _init_parallel_state(dp_size=world, dp_shard_size=world, extra_parallel_sizes=(world,))
    try:
        op = VeomniOp("moe_experts", "standard", "fused_npu_allgather")
        num_experts, hidden_size, intermediate, top_k = 4, 32, 32, 2
        owned = slice(2 * rank, 2 * (rank + 1))
        empty = torch.empty(0, device="npu", dtype=torch.bfloat16)

        for case_idx, (frozen, mode) in enumerate(
            (frozen, mode) for frozen in (False, True) for mode in ("balanced", "uneven", "empty_rank")
        ):
            generator = torch.Generator().manual_seed(97 + case_idx)

            def values(*shape, gen=generator):
                return (torch.randn(shape, generator=gen) * 0.25).bfloat16().to("npu")

            rank_counts = (6, 10) if mode == "uneven" else (8, 8)
            total_tokens = sum(rank_counts)
            start = sum(rank_counts[:rank])
            token_slice = slice(start, start + rank_counts[rank])

            hidden = values(total_tokens, hidden_size)
            grad_output = values(total_tokens, hidden_size)
            gate_up = values(num_experts, 2 * intermediate, hidden_size)
            down = values(num_experts, hidden_size, intermediate)
            token_ids = torch.arange(total_tokens, device="npu")
            if mode == "empty_rank":
                routes = torch.stack((token_ids % 2, (token_ids + 1) % 2), dim=1)
            else:
                routes = torch.stack((token_ids % num_experts, (token_ids + 1) % num_experts), dim=1)
            routing = (
                torch.tensor([0.75, 0.25], device="npu", dtype=torch.float32).expand(total_tokens, top_k).contiguous()
            )

            upstream = hidden[token_slice].detach().requires_grad_()
            local_routing = routing[token_slice].detach().requires_grad_()
            local_gate_up = gate_up[owned].detach().requires_grad_(not frozen)
            local_down = down[owned].detach().requires_grad_(not frozen)

            actual = op(
                upstream * 0.5,
                local_routing,
                routes[token_slice],
                empty,
                empty,
                local_down,
                local_gate_up,
                num_experts=num_experts,
            )
            actual.backward(grad_output[token_slice])

            ref_hidden = hidden.float().requires_grad_()
            ref_gate_up = gate_up.float().requires_grad_(not frozen)
            ref_down = down.float().requires_grad_(not frozen)
            ref_routing = routing.float().requires_grad_()
            gate, up = ref_gate_up.chunk(2, dim=1)
            reference = standard_ep_reference(
                ref_hidden * 0.5,
                ref_routing,
                routes,
                gate,
                up,
                ref_down,
                num_experts=num_experts,
            )
            reference.backward(grad_output.float())

            comparisons = [
                (actual, reference[token_slice]),
                (upstream.grad, ref_hidden.grad[token_slice]),
                (local_routing.grad, ref_routing.grad[token_slice]),
            ]
            if frozen:
                assert local_gate_up.grad is None and local_down.grad is None
            else:
                comparisons.extend(
                    [(local_gate_up.grad, ref_gate_up.grad[owned]), (local_down.grad, ref_down.grad[owned])]
                )
            for got, want in comparisons:
                torch.testing.assert_close(got.float(), want, atol=5e-4, rtol=4e-2)
            assert torch.count_nonzero(upstream.grad).item() > 0
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=from_parameter("world_size"))
@pytest.mark.parametrize("world_size", [2])
def test_ep_allgather_gradients(world_size):
    torchrun(_ep_allgather_grad_worker, world_size)
