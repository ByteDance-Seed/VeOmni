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

"""Large-address regression for the fused ``situ_and_mul``/kimi_k3 Triton kernels.

Both kernels walk the rows with a 32-bit program id, so ``row * 2 * d`` wraps
once the packed input passes 2^31 elements. The ``triton`` row is registered
for NPU only, but the kernel is plain Triton, so each case runs on whichever of
CUDA and NPU is present. On NPU it goes through the module's ``situ_and_mul``,
the entry the MoE experts call. On CUDA the kernels are launched directly with
the same grid: the launcher passes ``multibuffer``, a Triton-Ascend option that
stock Triton rejects.
"""

import pytest
import torch

from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_torch_device


_D = 4096
_TAIL = 3
needs_triton_device = pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE),
    reason="situ_and_mul Triton kernels need a CUDA or NPU device",
)


def _require_free_gib(gib: float):
    device_api = get_torch_device()
    if hasattr(device_api, "empty_cache"):
        device_api.empty_cache()
    if device_api.mem_get_info()[0] < gib * 2**30:
        pytest.skip(f"Requires {gib:g} GiB free for the large-address regression.")


def _large_input():
    """Packed ``[rows, 2d]`` bf16 input whose last rows start past 2^31 elements.

    ``2**18 + 3`` rows of ``2 * 4096`` elements: row ``2**18`` starts at
    ``2**18 * 8192 = 2^31``. The last three rows repeat the first three, so
    the kernel's own output on the head rows is an exact reference for the
    tail. Only those rows are checked.
    """
    rows = 2**31 // (2 * _D) + _TAIL
    x = torch.randn(rows, 2 * _D, device=get_device_type(), dtype=torch.bfloat16)
    x[-_TAIL:].copy_(x[:_TAIL])
    return x


def _on_npu() -> bool:
    return IS_NPU_AVAILABLE and get_device_type() == "npu"


def _launch_direct(kernel, tensors, total_rows: int):
    """Launch one fused kernel with the grid the launcher uses, minus ``multibuffer``."""
    from veomni.ops.kernels.situ_and_mul.kimi_k3 import triton as situ

    num_cores = situ._get_num_cores()
    grid = (total_rows if total_rows < num_cores else num_cores,)
    kernel[grid](*tensors, total_rows, _D, 1.0, False, 1.0, BLOCK=situ._select_block(_D))


def _fwd(x):
    if _on_npu():
        from veomni.ops.kernels.situ_and_mul.kimi_k3.triton import situ_and_mul

        return situ_and_mul(x)
    from veomni.ops.kernels.situ_and_mul.kimi_k3 import triton as situ

    x2 = x.contiguous().view(-1, 2 * _D)
    y = torch.empty((x2.shape[0], _D), dtype=x.dtype, device=x.device)
    _launch_direct(situ._situ_and_mul_fwd_kernel, (x2, y), x2.shape[0])
    return y


def _bwd(x, dout):
    if _on_npu():
        from veomni.ops.kernels.situ_and_mul.kimi_k3.triton import situ_and_mul

        x = x.detach().requires_grad_()
        situ_and_mul(x).backward(dout)
        return x.grad
    from veomni.ops.kernels.situ_and_mul.kimi_k3 import triton as situ

    x2 = x.contiguous().view(-1, 2 * _D)
    dout2 = dout.contiguous().view(-1, _D)
    dx = torch.empty_like(x2)
    _launch_direct(situ._situ_and_mul_bwd_kernel, (x2, dout2, dx), x2.shape[0])
    return dx


@needs_triton_device
def test_situ_and_mul_triton_offsets_above_int32():
    pytest.importorskip("triton")
    # x is 4 GiB and y 2 GiB.
    _require_free_gib(8)
    from veomni.ops.kernels.situ_and_mul.kimi_k3.eager import situ_and_mul as eager

    torch.manual_seed(0)
    x = _large_input()
    with torch.no_grad():
        y = _fwd(x)
    # Where the address wraps, the kernel must agree with itself on the same
    # values at the start of the tensor ...
    torch.testing.assert_close(y[-_TAIL:], y[:_TAIL], rtol=0, atol=0)
    # ... and with eager on the rows past 2^31.
    torch.testing.assert_close(y[-_TAIL:], eager(x[-_TAIL:]))


@needs_triton_device
def test_situ_and_mul_triton_grad_offsets_above_int32():
    pytest.importorskip("triton")
    # x, y, dout and dx: 12 GiB at the peak of the backward on NPU (10 GiB with a direct launch).
    _require_free_gib(14)
    from veomni.ops.kernels.situ_and_mul.kimi_k3.eager import situ_and_mul as eager

    torch.manual_seed(0)
    x = _large_input()
    dout = torch.randn(x.shape[0], _D, device=x.device, dtype=torch.bfloat16)
    dout[-_TAIL:].copy_(dout[:_TAIL])
    dx = _bwd(x, dout)
    torch.testing.assert_close(dx[-_TAIL:], dx[:_TAIL], rtol=0, atol=0)
    x_tail = x[-_TAIL:].detach().clone().requires_grad_()
    eager(x_tail).backward(dout[-_TAIL:])
    torch.testing.assert_close(dx[-_TAIL:], x_tail.grad)
