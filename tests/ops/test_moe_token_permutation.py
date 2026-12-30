# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Determinism and FP32 accumulation tests for EP MoE token permute/unpermute.

A token is sent to each of its ``top_k`` experts, so the permutation index carries
duplicates, and both directions reduce over them: ``unpermute`` sums a token's
weighted expert outputs, and ``permute``'s backward sums the gradients of its
copies. Using CUDA atomics (``scatter_add_`` or autograd's ``index_select``
backward ``index_add_``) makes accumulation order nondeterministic across calls
and causes large BF16 gradient drift on ``permute`` backward even under
``torch.use_deterministic_algorithms(True)``.

Both directions are tested here against a CPU FP64 oracle within the FP32-accumulator
rounding budget, for bit-for-bit reproducibility across repeated calls, for uneven
per-token counts (hash routing with repeated expert slots), for ``eager`` vs
``triton`` forward/backward parity under deterministic mode, for empty-tensor /
zero-width edge cases, and for early ``top_k`` validation before EP collectives.
"""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe.moe_utils import permute, unpermute
from veomni.ops import VeomniOp
from veomni.ops.kernels.moe_experts.shared.unpermute import _segment_sum_fp32_index_put, segment_sum_fp32_eager
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type, is_nvidia_cuda_device


NUM_EXPERTS, TOP_K, HIDDEN = 128, 8, 128

UNIT_ROUNDOFF = {torch.float32: 2**-24, torch.bfloat16: 2**-8, torch.float16: 2**-11}
ACCUMULATOR_UNIT_ROUNDOFF = 2**-24


def build_routing(num_tokens: int, device: str, dtype: torch.dtype = torch.bfloat16):
    """Build the tensors the EP path produces in its entry order."""
    generator = torch.Generator(device=device).manual_seed(0)
    logits = torch.randn(num_tokens, NUM_EXPERTS, device=device, generator=generator)
    weights, experts = torch.topk(torch.softmax(logits, dim=-1), TOP_K, dim=-1)

    routing_map = torch.zeros(num_tokens, NUM_EXPERTS, device=device)
    routing_map.scatter_(1, experts, 1.0)
    routing_map = routing_map.T.contiguous()

    weights_idx = torch.zeros(num_tokens, NUM_EXPERTS, device=device, dtype=dtype)
    weights_idx.scatter_(1, experts, weights.to(dtype))

    hidden = torch.randn(num_tokens, HIDDEN, device=device, dtype=torch.float32, generator=generator).to(dtype)
    entries, mapping = permute(hidden, routing_map, TOP_K)
    return hidden, entries, weights_idx, mapping, routing_map


def oracle_sum_per_token(values: torch.Tensor, mapping: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Reference per-token sum computed in float64 on CPU (safe for NPU and fast on GPU)."""
    vals_cpu = values.detach().cpu().double()
    mapping_cpu = mapping.detach().cpu().tolist()
    out = torch.zeros(num_tokens, vals_cpu.shape[-1], dtype=torch.float64)
    for position, token in enumerate(mapping_cpu):
        out[token] += vals_cpu[position]
    return out


def assert_within_rounding_budget(actual, expected, terms, mapping, num_tokens, dtype):
    """Hold each summed element within ``(top_k - 1)`` FP32 roundings plus one cast to ``dtype``."""
    scale = oracle_sum_per_token(terms.abs(), mapping, num_tokens)
    budget = UNIT_ROUNDOFF[dtype] * expected.abs() + (TOP_K - 1) * ACCUMULATOR_UNIT_ROUNDOFF * scale

    actual_cpu = actual.detach().cpu().double()
    excess = (actual_cpu - expected).abs() - budget
    worst = excess.max().item()
    assert worst <= 0, (
        f"the sum is off by more than {TOP_K - 1} FP32 roundings plus a cast to {dtype}: worst element exceeds "
        f"its budget by {worst:.3e}"
    )


def _device_params():
    params = [pytest.param("cpu", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="cpu")))]
    device = get_device_type()
    if device != "cpu":
        params.append(pytest.param(device, marks=pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))))
    return params


@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("dtype", list(UNIT_ROUNDOFF))
@pytest.mark.parametrize("num_tokens", [64, 257])
def test_the_unpermute_sums_each_token_s_own_entries(device, dtype, num_tokens):
    """The grouping must align each token's entries and accumulate in FP32."""
    hidden, _, weights_idx, mapping, routing_map = build_routing(num_tokens, device, dtype)

    gen = torch.Generator(device=device).manual_seed(1)
    entries = torch.randn(mapping.numel(), HIDDEN, device=device, dtype=torch.float32, generator=gen).to(dtype)
    out = unpermute(entries, weights_idx, hidden.shape, mapping, routing_map, TOP_K)

    weights = weights_idx.T.contiguous().masked_select(routing_map.bool())
    terms = entries * weights.unsqueeze(-1)
    expected = oracle_sum_per_token(terms, mapping, num_tokens)

    assert out.shape == (num_tokens, HIDDEN)
    assert_within_rounding_budget(out, expected, terms, mapping, num_tokens, dtype)


@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("dtype", list(UNIT_ROUNDOFF))
@pytest.mark.parametrize("num_tokens", [64, 257])
def test_the_permute_backward_sums_each_token_s_own_copies(device, dtype, num_tokens):
    hidden, _, _, mapping, routing_map = build_routing(num_tokens, device, dtype)
    gen = torch.Generator(device=device).manual_seed(2)
    upstream = torch.randn(mapping.numel(), HIDDEN, device=device, dtype=torch.float32, generator=gen).to(dtype)

    leaf = hidden.detach().clone().requires_grad_(True)
    permute(leaf, routing_map, TOP_K)[0].backward(upstream)

    expected = oracle_sum_per_token(upstream, mapping, num_tokens)
    assert_within_rounding_budget(leaf.grad, expected, upstream, mapping, num_tokens, dtype)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
@pytest.mark.parametrize("dtype", list(UNIT_ROUNDOFF))
@pytest.mark.parametrize("num_tokens", [512, 1024])
def test_the_unpermute_agrees_bit_for_bit(dtype, num_tokens):
    device = get_device_type()
    if device == "cpu":
        pytest.skip("Requires an accelerator.")

    hidden, entries, weights_idx, mapping, routing_map = build_routing(num_tokens, device, dtype)
    args = (entries, weights_idx, hidden.shape, mapping, routing_map, TOP_K)

    first = unpermute(*args)
    for _ in range(16):
        assert torch.equal(unpermute(*args), first), (
            "unpermute returned a different sum for the same input across repeated calls"
        )


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
@pytest.mark.parametrize("dtype", list(UNIT_ROUNDOFF))
@pytest.mark.parametrize("num_tokens", [512, 1024])
def test_the_permute_backward_agrees_bit_for_bit(dtype, num_tokens):
    device = get_device_type()
    if device == "cpu":
        pytest.skip("Requires an accelerator.")

    hidden, _, _, mapping, routing_map = build_routing(num_tokens, device, dtype)
    gen = torch.Generator(device=device).manual_seed(3)
    upstream = torch.randn(mapping.numel(), HIDDEN, device=device, dtype=dtype, generator=gen)

    def gradient():
        leaf = hidden.detach().clone().requires_grad_(True)
        permute(leaf, routing_map, TOP_K)[0].backward(upstream)
        return leaf.grad

    first = gradient()
    for _ in range(16):
        assert torch.equal(gradient(), first), (
            "permute backward returned a different gradient for the same upstream across repeated calls"
        )


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
def test_triton_and_eager_unpermute_agree_bit_for_bit_under_deterministic_mode():
    device = get_device_type()
    if not (IS_CUDA_AVAILABLE and is_nvidia_cuda_device(device)):
        pytest.skip("Requires NVIDIA CUDA with Triton.")

    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        hidden, entries, weights_idx, mapping, routing_map = build_routing(257, device, torch.float32)
        weights = weights_idx.T.contiguous().masked_select(routing_map.bool())
        gen = torch.Generator(device=device).manual_seed(4)
        grad_out = torch.randn(257, HIDDEN, device=device, dtype=torch.float32, generator=gen)

        e_x, e_w = entries.detach().clone().requires_grad_(True), weights.detach().clone().requires_grad_(True)
        t_x, t_w = entries.detach().clone().requires_grad_(True), weights.detach().clone().requires_grad_(True)

        eager_out = VeomniOp("moe_unpermute", "standard", "eager")(e_x, e_w, mapping, num_tokens=257)
        triton_out = VeomniOp("moe_unpermute", "standard", "triton")(t_x, t_w, mapping, num_tokens=257)
        assert torch.equal(triton_out, eager_out)

        eager_out.backward(grad_out)
        triton_out.backward(grad_out)
        torch.testing.assert_close(t_x.grad, e_x.grad, rtol=0, atol=0)
        torch.testing.assert_close(t_w.grad, e_w.grad, atol=1e-5, rtol=1e-5)

        # Permute backward (Triton gather_sum) must agree bit-for-bit with eager segment_sum under deterministic mode.
        upstream = torch.randn(entries.shape, device=device, dtype=entries.dtype, generator=gen)
        leaf = hidden.detach().clone().requires_grad_(True)
        permute(leaf, routing_map, TOP_K)[0].backward(upstream)
        expected_grad = segment_sum_fp32_eager(upstream, mapping, 257).to(upstream.dtype)
        assert torch.equal(leaf.grad, expected_grad)
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.mark.parametrize("device", _device_params())
def test_uneven_hash_routing_with_repeated_expert_slots(device):
    """Hash routing (e.g. DeepSeek V4) can select the same expert twice, yielding < top_k entries per token."""
    num_tokens, num_experts, top_k, hidden_dim = 17, 8, 4, 32
    gen = torch.Generator(device=device).manual_seed(7)
    selected = torch.randint(0, num_experts, (num_tokens, top_k), device=device, generator=gen)
    selected[::2, 1] = selected[::2, 0]
    routing_weights = torch.softmax(torch.randn(num_tokens, top_k, device=device, generator=gen), dim=-1).to(
        torch.bfloat16
    )

    expert_mask = torch.nn.functional.one_hot(selected, num_classes=num_experts).permute(2, 1, 0)
    routing_map = expert_mask.sum(dim=1)
    weights_idx = torch.zeros((num_tokens, num_experts), dtype=torch.bfloat16, device=device)
    weights_idx.scatter_add_(1, selected, routing_weights)

    hidden = torch.randn(num_tokens, hidden_dim, device=device, dtype=torch.bfloat16, generator=gen).requires_grad_(
        True
    )
    entries, mapping = permute(hidden, routing_map, top_k)
    assert num_tokens <= mapping.numel() < num_tokens * top_k

    out = unpermute(entries, weights_idx, hidden.shape, mapping, routing_map, top_k)
    grad_out = torch.randn(out.shape, device=device, dtype=out.dtype, generator=gen)
    out.backward(grad_out)
    assert out.shape == (num_tokens, hidden_dim)
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    weights = weights_idx.T.contiguous().masked_select(routing_map.bool())
    terms = entries.detach() * weights.unsqueeze(-1)
    expected = oracle_sum_per_token(terms, mapping, num_tokens)
    assert_within_rounding_budget(out.detach(), expected, terms, mapping, num_tokens, torch.bfloat16)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_eager_edge_cases_and_index_put_fallback():
    """Verify zero-token autograd preservation, shape validation, and the NPU/MLU ``index_put`` fallback."""
    # num_tokens == 0 preserves autograd
    x0 = torch.empty(0, 8, dtype=torch.bfloat16, requires_grad=True)
    idx0 = torch.empty(0, dtype=torch.int64)
    out0 = segment_sum_fp32_eager(x0, idx0, num_tokens=0)
    assert out0.shape == (0, 8) and out0.requires_grad
    out0.sum().backward()
    assert x0.grad is not None and x0.grad.shape == (0, 8)

    # Mismatched row counts and routing into empty output are refused
    with pytest.raises(ValueError, match="expects"):
        segment_sum_fp32_eager(torch.zeros(4, 8), torch.zeros(3, dtype=torch.int64), num_tokens=2)
    with pytest.raises(ValueError, match="empty output"):
        segment_sum_fp32_eager(torch.zeros(2, 8), torch.zeros(2, dtype=torch.int64), num_tokens=0)

    # NPU/MLU fallback matches segment_reduce bit-for-bit on int32 indices with 0-length segments
    gen = torch.Generator().manual_seed(11)
    vals = torch.randn(7, 16, dtype=torch.bfloat16, generator=gen)
    indices = torch.tensor([0, 3, 0, 1, 3, 3, 0], dtype=torch.int32)
    sorted_vals, order = torch.sort(indices, stable=True)
    bounds = torch.searchsorted(sorted_vals, torch.arange(5, dtype=sorted_vals.dtype))

    v_ref = vals.clone().requires_grad_(True)
    v_fb = vals.clone().requires_grad_(True)
    ref = segment_sum_fp32_eager(v_ref, indices, num_tokens=5)
    fb = _segment_sum_fp32_index_put(v_fb[order].float(), sorted_vals, bounds, num_tokens=5)
    torch.testing.assert_close(fb, ref, rtol=0, atol=0)
    ref.sum().backward()
    fb.sum().backward()
    torch.testing.assert_close(v_fb.grad, v_ref.grad, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
def test_triton_gather_sum_zero_hidden_width_and_validation():
    device = get_device_type()
    if not (IS_CUDA_AVAILABLE and is_nvidia_cuda_device(device)):
        pytest.skip("Requires NVIDIA CUDA with Triton.")

    from veomni.ops.kernels.moe_experts.shared.unpermute_triton import gather_sum_triton

    x = torch.empty(4, 0, device=device, dtype=torch.bfloat16)
    idx = torch.tensor([0, 1, 0, 1], device=device, dtype=torch.int64)
    out = gather_sum_triton(x, idx, num_tokens=2)
    assert out.shape == (2, 0)

    with pytest.raises(ValueError, match="expects"):
        gather_sum_triton(torch.zeros(4, 8, device=device), torch.zeros(3, dtype=torch.int64, device=device), 2)


@pytest.mark.parametrize("device", _device_params())
def test_a_permutation_it_cannot_group_is_refused(device):
    """Entry counts outside ``[num_tokens, num_tokens * top_k]`` are refused."""
    hidden, entries, weights_idx, mapping, routing_map = build_routing(64, device)

    with pytest.raises(ValueError, match="covers"):
        unpermute(entries[:32], weights_idx, hidden.shape, mapping[:32], routing_map, TOP_K)

    with pytest.raises(ValueError, match="covers"):
        unpermute(entries, weights_idx, hidden.shape, mapping, routing_map, TOP_K - 1)


@pytest.mark.parametrize("device", _device_params())
def test_a_top_k_the_routing_contradicts_is_refused_before_the_experts_run(device):
    """``permute`` rejects an inconsistent ``top_k`` before entering EP collectives."""
    hidden, _, _, _, routing_map = build_routing(64, device)
    leaf = hidden.detach().clone().requires_grad_(True)

    with pytest.raises(ValueError, match="covers"):
        permute(leaf, routing_map, TOP_K - 1)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("duplicate_slots", [False, True])
def test_build_routing_map_matches_one_hot_reference(duplicate_slots):
    """The 2-D ``scatter_add_`` routing map matches the 3-D one-hot sum, including duplicate slots."""
    from veomni.distributed.moe.moe_utils import build_routing_map
    from veomni.ops.kernels.moe_experts.shared.token_permute import permute_eager, unpermute_eager

    num_tokens, num_experts, top_k, hidden_dim = 17, 8, 4, 32
    gen = torch.Generator().manual_seed(19 if duplicate_slots else 23)
    # distinct top-k slots per token, so the False case has no repeated expert within a token
    selected = torch.argsort(torch.rand(num_tokens, num_experts, generator=gen), dim=1)[:, :top_k]
    if duplicate_slots:
        selected[::2, 1] = selected[::2, 0]
    probs = torch.softmax(torch.randn(num_tokens, top_k, generator=gen), dim=-1).to(torch.bfloat16)

    expert_mask = torch.nn.functional.one_hot(selected, num_classes=num_experts).permute(2, 1, 0)
    expected = expert_mask.sum(dim=1)
    routing_map = build_routing_map(selected, num_experts)
    assert routing_map.dtype == torch.int32 and routing_map.shape == (num_experts, num_tokens)
    assert torch.equal(routing_map, expected)
    assert torch.equal(routing_map.ne(0).sum(dim=1), expert_mask.any(dim=1).sum(dim=1))

    hidden = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, generator=gen)
    entries, mapping, returned_map = permute_eager(hidden, selected, routing_map=routing_map)
    # the default eager path derives the same map from indices + num_experts
    assert permute_eager(hidden, selected, num_experts=num_experts)[2].equal(routing_map)
    ref_entries, ref_mapping = permute(hidden, expected, top_k)
    assert torch.equal(returned_map, expected)
    assert torch.equal(entries, ref_entries) and torch.equal(mapping, ref_mapping)

    out = unpermute_eager(
        entries, mapping, probs, selected_experts=selected, routing_map=routing_map, num_experts=num_experts
    )
    weights_idx = torch.zeros((num_tokens, num_experts), dtype=torch.bfloat16)
    weights_idx.scatter_add_(1, selected, probs)
    expected_out = unpermute(ref_entries, weights_idx, hidden.shape, ref_mapping, expected, top_k)
    assert torch.equal(out, expected_out)
    # the default fallback derives the same map from selected_experts + num_experts
    fallback = unpermute_eager(entries, mapping, probs, selected_experts=selected, num_experts=num_experts)
    assert torch.equal(fallback, expected_out)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_build_routing_map_refuses_non_2d_indices():
    """``build_routing_map`` (and ``preprocess``) name a 3-D mask instead of failing inside scatter_add_."""
    from veomni.distributed.moe.moe_utils import build_routing_map

    with pytest.raises(ValueError, match="indices"):
        build_routing_map(torch.zeros(2, 3, 4, dtype=torch.long), 4)
