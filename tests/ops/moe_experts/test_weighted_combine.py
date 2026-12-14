"""Native alias-combine output and gradient parity."""

from unittest.mock import patch

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.moe.ep_load_balance.replicas import _build_ep_balance_plan_from_counts
from veomni.distributed.moe.moe_utils import alias_permute, compact_unpermute, generate_weights_idx, unpermute
from veomni.ops import VeomniOp, resolve_op
from veomni.ops.kernels.moe_experts.shared.unpermute import eager
from veomni.ops.kernels.moe_experts.shared.weighted_combine import _WeightedCombine
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_device_type,
    get_torch_device,
    is_nvidia_cuda_device,
)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_alias_dispatch_without_ascend_compiler(monkeypatch):
    from veomni.ops.kernels.moe_experts.standard import npu

    monkeypatch.setattr("veomni.ops.registry.get_device_type", lambda: "npu")
    monkeypatch.setattr("veomni.ops.platform.requirement.IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(npu, "_is_triton_ascend_available", lambda: False)
    assert resolve_op("moe_unpermute", "alias").impl == "eager"
    with pytest.raises(RuntimeError, match="Triton-Ascend"):
        resolve_op("moe_unpermute", "alias", "triton")


@pytest.mark.skipif(
    not ((IS_CUDA_AVAILABLE and is_nvidia_cuda_device("cuda")) or IS_NPU_AVAILABLE),
    reason="Requires NVIDIA CUDA or Ascend",
)
@pytest.mark.parametrize(
    "tokens,hidden,topk",
    [
        (7, 16, 1),
        (7, 16, 2),
        (17, 48, 4),
        (128, 512, 8),
        (5, 32, 16),
        (2048, 2048, 8),
        pytest.param(
            8192,
            2048,
            1,
            marks=pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="Exercises the Ascend forward grid limit"),
            id="npu-forward-grid-over-limit",
        ),
    ],
)
def test_native_weighted_combine_matches_standard(tokens, hidden, topk):
    device = get_device_type()
    if device == "npu":
        from veomni.ops.kernels.moe_experts.standard.npu import _is_triton_ascend_available

        if not _is_triton_ascend_available():
            pytest.skip("Native alias combine requires Triton-Ascend")
    torch.manual_seed(851)
    selections = []
    for _ in range(2):
        scores = torch.rand(tokens, 256, device="cpu")
        scores[:, 0] = 2
        selections.append(scores.topk(topk, dim=1).indices)
    counts = torch.stack([torch.bincount(x.flatten(), minlength=256) for x in selections])
    plan = _build_ep_balance_plan_from_counts(selections[0], counts, 256, 0, 1)
    _, maps = alias_permute(torch.zeros(tokens, 1, device="cpu"), plan.selected_physical_experts, selections[0])
    logical_order, logical_to_physical = (value.to(device) for value in maps)
    values = torch.randn(tokens * topk, hidden, dtype=torch.bfloat16, device=device).requires_grad_()
    weights = torch.rand(tokens, topk, dtype=torch.bfloat16, device=device).requires_grad_()
    gradient = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    # Cancellation distinguishes the backend's hidden-reduction tree from a
    # differently grouped, though deterministic, sum of the same BF16 products.
    with torch.no_grad():
        values[0].zero_()
        values[0, :3] = torch.tensor([2.0**15, 2.0**-12, -(2.0**15)], device=device)
        token = logical_order[logical_to_physical.argmin()] // topk
        gradient[token] = 1
    reference_values = values.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    expected = compact_unpermute(
        reference_values.index_select(0, logical_to_physical),
        reference_weights,
        (tokens, hidden),
        logical_order,
    )
    expected_gradients = torch.autograd.grad(expected, (reference_values, reference_weights), gradient)
    with patch.object(_WeightedCombine, "apply", wraps=_WeightedCombine.apply) as fused:
        actual = VeomniOp("moe_unpermute", "alias")(values, weights, logical_order, logical_to_physical)
        fused.assert_called_once()
    actual_gradients = torch.autograd.grad(actual, (values, weights), gradient)
    get_torch_device().synchronize()
    for result, reference in zip((actual, *actual_gradients), (expected, *expected_gradients), strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=1))
@pytest.mark.skipif(not is_nvidia_cuda_device(get_device_type()), reason="Requires NVIDIA CUDA")
@pytest.mark.parametrize(
    "dtype,hidden,strided",
    [
        pytest.param(torch.float16, 128, False, id="fp16"),
        pytest.param(torch.bfloat16, 33, False, id="bf16-unaligned"),
        pytest.param(torch.bfloat16, 64, True, id="bf16-strided"),
        pytest.param(torch.float16, 2048, False, id="fp16-full-width"),
        pytest.param(torch.bfloat16, 2048, True, id="bf16-strided-full-width"),
    ],
)
def test_cuda_alias_fallback_matches_standard_output_and_gradients(dtype, hidden, strided):
    from veomni.ops.kernels.moe_experts.shared.unpermute_triton import WeightedUnpermute

    torch.manual_seed(851)
    tokens, topk, experts = 257, 8, 16
    selections = []
    for _ in range(2):
        scores = torch.rand(tokens, experts)
        scores[:, 0] = 2
        selections.append(scores.topk(topk, dim=1).indices)
    counts = torch.stack([torch.bincount(ids.flatten(), minlength=experts) for ids in selections])
    plan = _build_ep_balance_plan_from_counts(selections[0], counts, experts, 0, 1)
    assert plan.replicas
    _, maps = alias_permute(torch.zeros(tokens, 1), plan.selected_physical_experts, selections[0])
    assert not torch.equal(maps[1], torch.arange(tokens * topk))
    device = get_device_type()
    logical_order, logical_to_physical = (mapping.to(device) for mapping in maps)
    values = torch.randn(tokens * topk, hidden * (2 if strided else 1), dtype=dtype, device=device)
    values = (values[:, ::2] if strided else values).detach().requires_grad_()
    weights = torch.rand(tokens, topk, dtype=dtype, device=device).requires_grad_()
    reference_values = values.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    gradient = torch.randn(tokens, hidden, dtype=dtype, device=device)
    selected = selections[0].to(device)
    routing_map = torch.nn.functional.one_hot(selected, experts).sum(1).T
    expected = unpermute(
        reference_values.index_select(0, logical_to_physical),
        generate_weights_idx(reference_weights, selected, experts),
        (tokens, hidden),
        logical_order // topk,
        routing_map,
    )
    expected_gradients = torch.autograd.grad(expected, (reference_values, reference_weights), gradient)
    with (
        patch.object(_WeightedCombine, "apply", side_effect=AssertionError("Expected the alias fallback")),
        patch.object(WeightedUnpermute, "apply", wraps=WeightedUnpermute.apply) as fused_fallback,
    ):
        actual = VeomniOp("moe_unpermute", "alias")(values, weights, logical_order, logical_to_physical)
        fused_fallback.assert_called_once()
        actual_gradients = torch.autograd.grad(actual, (values, weights), gradient)
    get_torch_device().synchronize()
    for result, reference in zip((actual, *actual_gradients), (expected, *expected_gradients), strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)

    # Retain an independent autograd oracle for the fallback edge layouts.
    # Standard CUDA EP owns the reduction tree for the full-width comparison.
    if hidden < 2048:
        expected = eager(
            reference_values.index_select(0, logical_to_physical),
            reference_weights.flatten().index_select(0, logical_order),
            logical_order // topk,
            num_tokens=tokens,
        )
        expected_gradients = torch.autograd.grad(expected, (reference_values, reference_weights), gradient)
        for result, reference in zip((actual, *actual_gradients), (expected, *expected_gradients), strict=True):
            torch.testing.assert_close(result, reference, rtol=1e-3, atol=1e-4)
