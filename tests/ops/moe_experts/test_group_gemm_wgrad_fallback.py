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


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
ACCELERATOR = pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))


@pytest.fixture
def fresh_fallback_state(monkeypatch):
    """Start from 'block pointers not yet known to be removed'."""
    pytest.importorskip("triton")
    from veomni.ops.kernels.moe_experts.shared import group_gemm as gemm

    monkeypatch.setattr(gemm, "_BLOCK_PTR_REMOVED", False)
    return gemm


def test_the_fallback_kernel_follows_device_layout_and_alignment(fresh_fallback_state):
    """Only Intel XPU takes the descriptor kernel; every other device, a misaligned or an unusual layout takes pointers."""
    gemm = fresh_fallback_state
    a, b = torch.empty(64, 256, dtype=torch.bfloat16), torch.empty(64, 192, dtype=torch.bfloat16)
    c = torch.empty(4, 256, 192, dtype=torch.bfloat16)
    for transpose_a, transpose_b in ((True, False), (False, False), (True, True)):
        kernel = gemm._fallback_kernel(a, b, c, 256, 192, transpose_a, transpose_b)
        assert kernel is gemm.group_gemm_same_mn_ptr_kernel  # a CPU tensor is not on XPU

    assert gemm._descriptor_compatible(a, b, c, 256, 192)
    assert not gemm._descriptor_compatible(a, b, c, 256, 4)  # rank-4 bf16: 8-byte row stride
    shifted = torch.empty(64 * 256 + 1, dtype=torch.bfloat16)[1:].view(64, 256)  # base 2 bytes off 16-byte alignment
    assert not gemm._descriptor_compatible(shifted, b, c, 256, 192)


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


@ACCELERATOR
@pytest.mark.parametrize("kernel_name", ["group_gemm_same_mn_ptr_kernel", "group_gemm_same_mn_td_kernel"])
def test_fallback_kernels_match_reference(kernel_name, fresh_fallback_state):
    """Both fallback kernels, launched directly, reproduce the per-expert ``a_g.T @ b_g`` reference."""
    _require_triton_gpu()
    gemm = fresh_fallback_state
    if kernel_name.endswith("td_kernel"):
        import triton.language as tl

        if not IS_XPU_AVAILABLE or not hasattr(tl, "make_tensor_descriptor"):
            pytest.skip("the descriptor kernel is only used on Intel XPU with tensor-descriptor Triton")
    kernel = getattr(gemm, kernel_name)

    device = get_device_type()
    a, b, cumsum_k, g, m, n, _ = _inputs(device)
    assert gemm._descriptor_compatible(a, b, a.new_empty(g, m, n), m, n)
    c = torch.empty(g, m, n, device=device, dtype=torch.bfloat16)
    gemm._launch_same_mn(kernel, a, b, c, cumsum_k, g, m, n, True, False)
    assert _rel_err(c, _reference(a, b, cumsum_k, g, m, n)) < 1e-2


@ACCELERATOR
def test_block_pointer_removal_picks_a_fallback_and_stays_correct(fresh_fallback_state, monkeypatch):
    """A 'Block pointers have been removed' compile error marks them removed and picks a working fallback."""
    _require_triton_gpu()
    gemm = fresh_fallback_state

    class RemovedBlockPtrKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise NotImplementedError("Block pointers have been removed in favor of the tensor descriptor API")

            return launch

    monkeypatch.setattr(gemm, "group_gemm_same_mn_kernel", RemovedBlockPtrKernel())

    device = get_device_type()
    a, b, cumsum_k, g, m, n, max_k = _inputs(device)
    reference = _reference(a, b, cumsum_k, g, m, n)
    for _ in range(2):  # the second call reuses the remembered choice
        c = torch.empty(g, m, n, device=device, dtype=torch.bfloat16)
        gemm.group_gemm_same_mn(a, b, c, cumsum_k, max_k, transpose_a=True, transpose_b=False)
        assert _rel_err(c, reference) < 1e-2

    assert gemm._BLOCK_PTR_REMOVED
    expected = gemm.group_gemm_same_mn_td_kernel if IS_XPU_AVAILABLE else gemm.group_gemm_same_mn_ptr_kernel
    assert gemm._fallback_kernel(a, b, c, m, n, True, False) is expected


@ACCELERATOR
@pytest.mark.parametrize("block_ptr_removed", [False, True])
def test_weight_grad_with_group_indices_and_accumulate(block_ptr_removed, fresh_fallback_state, monkeypatch):
    """The EP load-balancing launcher extends selected FP32 prefixes, with or without block pointers."""
    _require_triton_gpu()
    gemm = fresh_fallback_state

    if block_ptr_removed:

        class RemovedBlockPtrKernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    raise NotImplementedError("Block pointers have been removed in favor of the tensor descriptor API")

                return launch

        fake = RemovedBlockPtrKernel()
        monkeypatch.setattr(gemm, "group_gemm_same_mn_kernel", fake)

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
