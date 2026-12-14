"""Expert selection must preserve each selected GEMM's exact arithmetic."""

import pytest
import torch

from veomni.utils.device import get_device_type, is_nvidia_cuda_device


@pytest.mark.skipif(not is_nvidia_cuda_device(get_device_type()), reason="CUDA Triton kernel test")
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
    from veomni.distributed.moe.ep_load_balance.grad import _launch_weight_grad

    torch.manual_seed(1038)
    sizes = [0, 32, 65, 129]
    m, n = shape
    a = torch.randn(sum(sizes), m, device=get_device_type(), dtype=dtype)
    b = torch.randn(sum(sizes), n, device=get_device_type(), dtype=dtype)
    ends = torch.tensor(sizes, device=get_device_type(), dtype=torch.long).cumsum(0)
    seed = torch.randn(4, m, n, device=get_device_type(), dtype=torch.float32)
    expected, actual = seed.clone(), seed.clone()
    _launch_weight_grad(a, b, expected, ends, sum(sizes), accumulate)
    _launch_weight_grad(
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
