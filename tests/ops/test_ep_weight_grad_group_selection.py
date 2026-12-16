"""Expert selection must preserve each selected GEMM's exact arithmetic."""

import pytest
import torch

from veomni.utils.device import get_device_type, is_nvidia_cuda_device


pytestmark = pytest.mark.skipif(not is_nvidia_cuda_device(get_device_type()), reason="CUDA Triton kernel test")


@pytest.mark.parametrize(
    "dtype,shape,selected,accumulate",
    [
        (torch.bfloat16, (3, 5), [], False),
        (torch.float16, (129, 63), [0], True),
        (torch.bfloat16, (512, 2048), [1, 3], False),
        (torch.float16, (512, 2048), [1, 3], True),
        (torch.bfloat16, (129, 63), [3, 1, 0, 2], True),
    ],
)
def test_selected_groups_exact_and_unselected_untouched(dtype, shape, selected, accumulate):
    from veomni.ops.kernels.moe_experts.shared.group_gemm import group_gemm_weight_grad

    torch.manual_seed(1038)
    sizes = [0, 32, 65, 129]
    m, n = shape
    a = torch.randn(sum(sizes), m, device=get_device_type(), dtype=dtype)
    b = torch.randn(sum(sizes), n, device=get_device_type(), dtype=dtype)
    ends = torch.tensor(sizes, device=get_device_type(), dtype=torch.long).cumsum(0)
    seed = torch.randn(4, m, n, device=get_device_type(), dtype=torch.float32)
    expected, actual = seed.clone(), seed.clone()
    group_gemm_weight_grad(a, b, expected, ends, sum(sizes), accumulate)
    group_gemm_weight_grad(
        a,
        b,
        actual,
        ends,
        sum(sizes),
        accumulate,
        group_indices=torch.tensor(selected, device=get_device_type(), dtype=torch.long),
    )
    for index in range(4):
        reference = expected[index] if index in selected else seed[index]
        assert torch.equal(actual[index].view(torch.int32), reference.view(torch.int32))


@pytest.mark.parametrize("m,n,suffix", [(3, 5, 0), (33, 65, 1), (64, 64, 31), (129, 63, 33)])
def test_cuda_seeded_weight_gradient_preserves_original_order_and_masks_tails(m, n, suffix):
    from veomni.ops.kernels.moe_experts.shared.group_gemm import group_gemm_weight_grad, weight_grad_tile_size

    torch.manual_seed(41)
    device = get_device_type()
    tile = weight_grad_tile_size()
    count = tile + suffix
    a = torch.randint(-2, 3, (count, m), device=device).to(torch.bfloat16)
    b = torch.randint(-2, 3, (count, n), device=device).to(torch.bfloat16)
    expected = a.float().T @ b.float()
    c = torch.empty((1, m, n), device=device, dtype=torch.float32)
    group_gemm_weight_grad(a[:tile], b[:tile], c, torch.tensor([tile], device=device), count, False)
    group_gemm_weight_grad(a[tile:], b[tile:], c, torch.tensor([suffix], device=device), count, True)
    torch.testing.assert_close(c[0], expected, rtol=0, atol=0)


def test_seeded_tiles_extend_the_fp32_prefix_in_order():
    from veomni.ops.kernels.moe_experts.shared.group_gemm import group_gemm_weight_grad, weight_grad_tile_size

    tile = weight_grad_tile_size()
    a = torch.zeros(3 * tile, 1, dtype=torch.bfloat16, device=get_device_type())
    a[0], a[tile], a[2 * tile] = float(2**60), -float(2**60), 1.0
    b = torch.ones_like(a)
    c = torch.empty(1, 1, 1, dtype=torch.float32, device=a.device)
    for start, end in ((0, tile), (tile, 3 * tile)):
        counts = torch.tensor([end - start], device=a.device)
        group_gemm_weight_grad(a[start:end], b[start:end], c, counts, len(a), accumulate=start > 0)
    # Summing the suffix before adding the prefix would round away the unit.
    assert c.item() == 1.0
