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

"""MoE wgrad grouped GEMM: kernel fallback order and numerics once Triton drops block pointers."""

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.utils import require_nvidia_cuda
from veomni.utils.device import IS_XPU_AVAILABLE, get_device_type


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_fallback_order_is_per_device():
    """XPU prefers the tensor-descriptor kernel; every other device starts with pointer arithmetic."""
    pytest.importorskip("triton")
    import triton.language as tl

    from veomni.ops.kernels.moe_experts.shared import group_gemm as gemm

    if not hasattr(tl, "make_tensor_descriptor"):
        pytest.skip("Triton without tensor descriptors")
    assert gemm._fallback_kernels("xpu") == [gemm.group_gemm_same_mn_td_kernel, gemm.group_gemm_same_mn_ptr_kernel]
    for device in ("cuda", "npu", "mlu"):
        assert gemm._fallback_kernels(device) == [
            gemm.group_gemm_same_mn_ptr_kernel,
            gemm.group_gemm_same_mn_td_kernel,
        ]


def _reference(a, b, cumsum_k, g, m, n):
    ref = torch.zeros(g, m, n, device=a.device, dtype=torch.float32)
    start = 0
    for i, end in enumerate(cumsum_k.tolist()):
        if end > start:
            ref[i] = a[start:end].float().T @ b[start:end].float()
        start = end
    return ref


def _inputs(device):
    torch.manual_seed(0)
    ks = [96, 0, 64, 160]  # includes an expert that received no tokens
    m, n = 256, 192
    a = torch.randn(sum(ks), m, device=device, dtype=torch.bfloat16) * 0.1
    b = torch.randn(sum(ks), n, device=device, dtype=torch.bfloat16) * 0.1
    cumsum_k = torch.tensor(ks, device=device).cumsum(0)
    return a, b, cumsum_k, len(ks), m, n, max(ks)


def _require_triton_gpu():
    """Run on NVIDIA CUDA or Intel XPU, where both fallbacks are measured; skip ROCm and the rest."""
    pytest.importorskip("triton")
    if IS_XPU_AVAILABLE:
        return
    require_nvidia_cuda()


def _rel_err(c, ref):
    return ((c.float() - ref).norm() / ref.norm().clamp_min(1e-9)).item()


@pytest.mark.parametrize("kernel_name", ["group_gemm_same_mn_ptr_kernel", "group_gemm_same_mn_td_kernel"])
def test_fallback_kernels_match_reference(kernel_name, monkeypatch):
    """Both fallback kernels reproduce the per-expert ``a_g.T @ b_g`` reference."""
    _require_triton_gpu()
    from veomni.ops.kernels.moe_experts.shared import group_gemm as gemm

    device = get_device_type()
    a, b, cumsum_k, g, m, n, max_k = _inputs(device)
    monkeypatch.setattr(gemm, "_SAME_MN_KERNEL", getattr(gemm, kernel_name))
    c = torch.empty(g, m, n, device=device, dtype=torch.bfloat16)
    gemm.group_gemm_same_mn(a, b, c, cumsum_k, max_k, transpose_a=True, transpose_b=False)
    assert gemm._SAME_MN_KERNEL is getattr(gemm, kernel_name)  # the requested kernel ran, no fallback
    assert _rel_err(c, _reference(a, b, cumsum_k, g, m, n)) < 1e-2


def test_block_pointer_removal_switches_kernel_and_stays_correct(monkeypatch):
    """A 'Block pointers have been removed' compile error selects the device's first fallback for good."""
    _require_triton_gpu()
    from veomni.ops.kernels.moe_experts.shared import group_gemm as gemm

    class RemovedBlockPtrKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise NotImplementedError("Block pointers have been removed in favor of the tensor descriptor API")

            return launch

    device = get_device_type()
    fake = RemovedBlockPtrKernel()
    monkeypatch.setattr(gemm, "group_gemm_same_mn_kernel", fake)
    monkeypatch.setattr(gemm, "_SAME_MN_KERNEL", fake)

    a, b, cumsum_k, g, m, n, max_k = _inputs(device)
    c = torch.empty(g, m, n, device=device, dtype=torch.bfloat16)
    gemm.group_gemm_same_mn(a, b, c, cumsum_k, max_k, transpose_a=True, transpose_b=False)

    assert gemm._SAME_MN_KERNEL is gemm._fallback_kernels(a.device.type)[0]
    assert _rel_err(c, _reference(a, b, cumsum_k, g, m, n)) < 1e-2


@pytest.mark.parametrize("block_ptr_removed", [False, True])
def test_weight_grad_with_group_indices_and_accumulate(block_ptr_removed, monkeypatch):
    """The EP load-balancing launcher extends selected FP32 prefixes, with or without block pointers."""
    _require_triton_gpu()
    from veomni.ops.kernels.moe_experts.shared import group_gemm as gemm

    if block_ptr_removed:

        class RemovedBlockPtrKernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    raise NotImplementedError("Block pointers have been removed in favor of the tensor descriptor API")

                return launch

        fake = RemovedBlockPtrKernel()
        monkeypatch.setattr(gemm, "group_gemm_same_mn_kernel", fake)
        monkeypatch.setattr(gemm, "_SAME_MN_KERNEL", fake)
        monkeypatch.setattr(gemm, "_BLOCK_PTR_REMOVED", False)

    device = get_device_type()
    a, b, cumsum_k, g, m, n, _ = _inputs(device)
    chosen = torch.tensor([3, 0], device=device)
    seed = torch.randn(g, m, n, device=device, dtype=torch.float32)
    out = seed.clone()
    gemm.group_gemm_weight_grad(a, b, out, cumsum_k, len(a), accumulate=True, group_indices=chosen)

    ref = seed + _reference(a, b, cumsum_k, g, m, n)
    ref[[1, 2]] = seed[[1, 2]]  # experts that were not selected stay untouched
    assert torch.equal(out[[1, 2]], seed[[1, 2]])
    assert _rel_err(out, ref) < 1e-2
    if block_ptr_removed:
        assert gemm._BLOCK_PTR_REMOVED
