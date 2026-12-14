"""Check the real two-storage CUDA launcher against concatenated weights and PyTorch."""

import pytest
import torch

from veomni.utils.device import get_device_type, is_nvidia_cuda_device


pytestmark = pytest.mark.skipif(not is_nvidia_cuda_device(get_device_type()), reason="Requires NVIDIA CUDA")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("counts", [(0, 5, 0, 131, 1), (3, 0, 1, 0, 0), (0, 0, 0, 0, 0)])
def test_cuda_two_storage_group_gemm_matches_concat(dtype, transpose, counts):
    from veomni.ops.kernels.moe_experts.shared.group_gemm import group_gemm_same_nk

    torch.manual_seed(71)
    shape = (65, 33) if transpose else (33, 65)
    a = torch.randn(sum(counts), 33, device=get_device_type(), dtype=dtype)
    b = torch.randn(2, *shape, device=get_device_type(), dtype=dtype)
    extra = torch.randn(3, *shape, device=get_device_type(), dtype=dtype)
    combined = torch.cat((b, extra))
    cumsum = torch.tensor(counts, device=get_device_type(), dtype=torch.int64).cumsum(0)
    actual = group_gemm_same_nk(a, b, cumsum, max(counts), transpose_b=transpose, b_extra=extra)
    baseline = group_gemm_same_nk(a, combined, cumsum, sum(counts), transpose_b=transpose)
    assert torch.equal(actual, baseline)
    expected = []
    for index, chunk in enumerate(a.split(counts)):
        weight = combined[index].float()
        expected.append(chunk.float() @ (weight.T if transpose else weight))
    tolerance = 0.03 if dtype == torch.bfloat16 else 0.004
    torch.testing.assert_close(actual.float(), torch.cat(expected), rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transpose", [False, True])
def test_cuda_tight_group_bound_preserves_partial_tile_groups(dtype, transpose):
    from veomni.ops.kernels.moe_experts.shared.group_gemm import group_gemm_same_nk

    torch.manual_seed(73)
    counts = (1031, 5, 129, 0, 257)
    shape = (1025, 33) if transpose else (33, 1025)
    a = torch.randn(sum(counts), 33, device=get_device_type(), dtype=dtype)
    original = torch.randn(2, *shape, device=get_device_type(), dtype=dtype)
    replica = torch.randn(3, *shape, device=get_device_type(), dtype=dtype)
    combined = torch.cat((original, replica))
    cumsum = torch.tensor(counts, device=get_device_type(), dtype=torch.int64).cumsum(0)
    reference = group_gemm_same_nk(a, combined, cumsum, sum(counts), transpose_b=transpose)
    for extra in (False, True):
        result = group_gemm_same_nk(
            a,
            original if extra else combined,
            cumsum,
            max(counts),
            transpose_b=transpose,
            **({"b_extra": replica} if extra else {}),
        )
        assert torch.equal(result, reference)
