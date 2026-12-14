"""Real Gloo dispatch, replica exchange and validation behind both fused rows."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe.ep_load_balance import cat_local_and_replica_weights
from veomni.distributed.moe.ep_load_balance.buffer import ReplicaBufferPool
from veomni.distributed.moe.ep_load_balance.chunk_permutation import ChunkPermutation
from veomni.distributed.moe.ep_load_balance.dispatch import _validate_ep_balance_dispatch
from veomni.distributed.moe.ep_load_balance.replicas import (
    _build_ep_balance_plan_from_counts,
    _Qwen3_5MoEEPLoadBalancer,
)
from veomni.distributed.moe.moe_utils import _OrderedAliasGather, alias_permute, compact_permute, permute
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.ops.kernels.moe_experts.standard import npu, triton


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_CPU_2_RANKS = LaunchSpec(nproc=2, device="cpu")


@pytest.mark.parametrize("subclassed", [False, True])
def test_custom_balancer_validates_actual_routes_and_discards_host_copy(monkeypatch, subclassed):
    from veomni.distributed.moe.ep_load_balance import dispatch

    group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(dispatch, "get_parallel_state", lambda: SimpleNamespace(ep_group=group))
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    selected = torch.tensor([[0, 1], [0, 2]])
    counts = torch.bincount(selected.flatten(), minlength=4).repeat(2, 1)
    original = _build_ep_balance_plan_from_counts(selected, counts, 4, 0, 1)
    gate, down = torch.empty(2, 4, 3), torch.empty(2, 3, 2)
    assert original.replicas

    class CustomBalancer(_Qwen3_5MoEEPLoadBalancer):
        def build_plan(self, selected_experts, *, _input_error=None):
            return plan

    balancer = (
        CustomBalancer(group, 4, 1, 0)
        if subclassed
        else SimpleNamespace(ep_group=group, build_plan=lambda selected_experts: plan)
    )
    plan = replace(original, _host_routing=(torch.full_like(selected, 99), selected))
    validated = _validate_ep_balance_dispatch(4, selected, gate, down, balancer)
    assert validated.selected_physical_experts is original.selected_physical_experts
    assert validated._host_routing is None
    assert plan._host_routing is not None

    for wrong_ids in (torch.full_like(selected, 99), torch.zeros_like(selected)):
        plan = replace(
            original,
            selected_physical_experts=wrong_ids,
            _host_routing=(original.selected_physical_experts, selected),
        )
        with pytest.raises(ValueError, match="physical expert IDs|splits"):
            _validate_ep_balance_dispatch(4, selected, gate, down, balancer)


@pytest.mark.parametrize("sizes", [(0, 4, 1, 0, 3, 2), (0,) * 6])
def test_chunk_maps_preserve_rows_and_input_gradients(sizes):
    order = [0, 3, 1, 4, 2, 5]
    permutation = ChunkPermutation(sizes, order, "cpu")
    tokens = torch.randn(sum(sizes), 8, requires_grad=True)
    chunks = tokens.split(sizes)
    expected = torch.cat([chunks[i] for i in order])
    actual = permutation.apply(tokens)
    assert torch.equal(actual, expected)
    assert torch.equal(permutation.apply(actual, inverse=True), tokens)
    grad = torch.randn_like(actual)
    assert torch.equal(torch.autograd.grad(actual, tokens, grad)[0], torch.autograd.grad(expected, tokens, grad)[0])


@pytest.mark.parametrize("layout", ["compact", "alias", "host_alias"])
def test_balanced_permute_matches_ep_input_gradients(layout):
    generator = torch.Generator().manual_seed(372)
    topk = 8
    tokens = torch.randn(64, 12, generator=generator, dtype=torch.bfloat16).T.requires_grad_()
    reference_tokens = tokens.detach().clone().requires_grad_()
    logical = torch.rand(12, 12, generator=generator).argsort(dim=1)[:, :topk]
    routing_map = F.one_hot(logical, num_classes=12).sum(dim=1).T
    reference, _ = permute(reference_tokens, routing_map, topk)
    gradient = torch.randn(reference.shape, generator=generator, dtype=torch.bfloat16)
    if layout == "compact":
        actual, _ = compact_permute(tokens, logical)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        actual_gradient = gradient
    else:
        physical = torch.rand(12, 16, generator=generator).argsort(dim=1)[:, :topk]
        actual, (logical_order, logical_to_physical) = alias_permute(tokens, physical, logical)
        if layout == "host_alias":
            physical_order = torch.argsort(physical.flatten(), stable=True)
            rows = logical_to_physical[(logical_order // topk).argsort(stable=True)]
            actual = _OrderedAliasGather.apply(tokens, physical_order // topk, rows.view(len(tokens), topk))
        torch.testing.assert_close(actual.index_select(0, logical_to_physical), reference, rtol=0, atol=0)
        actual_gradient = torch.empty_like(gradient).index_copy_(0, logical_to_physical, gradient)
    actual.backward(actual_gradient)
    reference.backward(gradient)
    torch.testing.assert_close(tokens.grad, reference_tokens.grad, rtol=0, atol=0)


def _reference_mlp(tokens, gates, downs):
    projected = torch.bmm(gates, tokens.unsqueeze(-1)).squeeze(-1)
    gate, up = projected.chunk(2, dim=-1)
    return torch.bmm(downs, (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)


def _cpu_experts(tokens, gate, down, plan, group, gate_transfer, down_transfer, memory, limit, activation):
    # Keep Gloo exchange and the actual replica ownership path. Only substitute
    # the accelerator-specific GEMM for a reference tensor implementation.
    assert plan.rank_loads_before == (28, 4) and plan.rank_loads_after == (16, 16)
    assert limit is None and activation == "silu"
    assert gate_transfer is not None and down_transfer is not None
    gates = cat_local_and_replica_weights(gate, gate_transfer.wait(), plan, group)
    downs = cat_local_and_replica_weights(down, down_transfer.wait(), plan, group)
    counts = plan.tokens_per_local_physical_expert.sum(dim=0)
    result = _reference_mlp(tokens, gates.repeat_interleave(counts, dim=0), downs.repeat_interleave(counts, dim=0))
    if memory:
        gate_transfer.record_stream_use()
        down_transfer.record_stream_use()
    return result


def _worker(rank, rendezvous, backend_name, memory, subclassed):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        state = _init_parallel_state(dp_size=2, dp_shard_size=2, device_type="cpu", extra_parallel_sizes=(2,))
        backend = {"npu": npu, "triton": triton}[backend_name]

        class InheritedBalancer(_Qwen3_5MoEEPLoadBalancer):
            pass

        controller_type = InheritedBalancer if subclassed else _Qwen3_5MoEEPLoadBalancer
        with use_parallel_state(state), patch.object(backend, "_balanced_experts", _cpu_experts):
            controller = controller_type(
                ep_group=state.ep_group,
                num_experts=4,
                max_replicas_per_rank=1,
                layer_index=0,
                buffer_pool=ReplicaBufferPool() if memory else None,
            )
            all_tokens = torch.arange(32, dtype=torch.float32).reshape(16, 2).mul_(0.01).requires_grad_()
            all_gate = torch.arange(32, dtype=torch.float32).reshape(4, 4, 2).mul_(0.01).requires_grad_()
            all_down = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2).mul_(0.01).requires_grad_()
            # Both senders contribute multiple chunks to the replica rank.
            all_ids = torch.tensor(
                [
                    [0, 1],
                    [0, 2],
                    [0, 1],
                    [0, 1],
                    [1, 0],
                    [0, 3],
                    [1, 0],
                    [0, 1],
                    [0, 1],
                    [3, 0],
                    [0, 1],
                    [1, 0],
                    [0, 1],
                    [0, 2],
                    [0, 1],
                    [0, 1],
                ]
            )
            all_routing = torch.linspace(0.25, 0.75, all_ids.numel()).reshape_as(all_ids).requires_grad_()
            token_slice = slice(8 * rank, 8 * (rank + 1))
            expert_slice = slice(2 * rank, 2 * (rank + 1))
            tokens, routing = [t[token_slice].detach().clone().requires_grad_() for t in (all_tokens, all_routing)]
            gate, down = [t[expert_slice].detach().clone().requires_grad_() for t in (all_gate, all_down)]
            ids = all_ids[token_slice]
            empty = torch.empty(0)

            def actual(down_weight):
                return backend.wrapper(
                    tokens, routing, ids, empty, empty, down_weight, gate, num_experts=4, load_balancer=controller
                )

            # Invalid local weights propagate through the same histogram gather
            # on both public rows, before either rank can start replica sends.
            with pytest.raises(ValueError, match="same expert-row count|counts must be non-negative"):
                actual(down[:1] if rank else down)

            result = actual(down)
            result.sum().backward()
            selected = all_ids.flatten()
            per_expert = _reference_mlp(
                all_tokens.repeat_interleave(all_ids.shape[1], dim=0), all_gate[selected], all_down[selected]
            )
            expected = (per_expert.reshape(*all_ids.shape, -1) * all_routing.unsqueeze(-1)).sum(dim=1)
            expected.sum().backward()
            torch.testing.assert_close(result, expected[token_slice])
            torch.testing.assert_close(tokens.grad, all_tokens.grad[token_slice])
            torch.testing.assert_close(routing.grad, all_routing.grad[token_slice])
            torch.testing.assert_close(gate.grad, all_gate.grad[expert_slice])
            torch.testing.assert_close(down.grad, all_down.grad[expert_slice])
    finally:
        dist.destroy_process_group()
        clear_parallel_state()


@pytest.mark.parametrize("backend", ["npu", "triton"])
@pytest.mark.parametrize("memory", [False, True])
@pytest.mark.parametrize("subclassed", [False, True])
@pytest.mark.launch_plan(provider=_CPU_2_RANKS)
def test_fused_row_dispatches_replicas_and_recovers_from_rank_local_validation(tmp_path, backend, memory, subclassed):
    mp.spawn(
        _worker,
        args=((tmp_path / "balanced-dispatch").as_uri(), backend, memory, subclassed),
        nprocs=_CPU_2_RANKS.nproc,
        join=True,
    )
