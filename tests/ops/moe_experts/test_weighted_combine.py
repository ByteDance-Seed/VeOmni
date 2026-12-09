"""Native alias-combine output and gradient parity."""

from unittest.mock import patch

import pytest
import torch

from veomni.distributed.moe.ep_load_balance.replicas import _build_ep_balance_plan_from_counts
from veomni.distributed.moe.ep_load_balance.weighted_combine import _WeightedCombine, weighted_combine
from veomni.distributed.moe.moe_utils import alias_permute
from veomni.ops.kernels.moe_experts.shared.unpermute import eager
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_device_type,
    get_torch_device,
    is_nvidia_cuda_device,
)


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
def test_native_weighted_combine_matches_eager(tokens, hidden, topk):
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
    reference_values = values.detach().clone().requires_grad_()
    reference_weights = weights.detach().clone().requires_grad_()
    expected = eager(
        reference_values.index_select(0, logical_to_physical),
        reference_weights.flatten().index_select(0, logical_order),
        logical_order // topk,
        num_tokens=tokens,
    )
    expected_gradients = torch.autograd.grad(expected, (reference_values, reference_weights), gradient)
    with patch.object(_WeightedCombine, "apply", wraps=_WeightedCombine.apply) as fused:
        actual = weighted_combine(values, weights, (tokens, hidden), logical_order, logical_to_physical)
        fused.assert_called_once()
    actual_gradients = torch.autograd.grad(actual, (values, weights), gradient)
    get_torch_device().synchronize()
    for result, reference in zip((actual, *actual_gradients), (expected, *expected_gradients), strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
