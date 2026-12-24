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

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.compressor.deepseek_v41 import cann, eager
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))

# The CI Ascend image (CANN 9.1.0, cann_ops_transformer 1.0.0) has no compressor kernel, so these
# kernel parity tests only run where the kernel exists (CANN 9.3.0-beta.2 or newer).
_CANN_COMPRESSOR = (
    IS_NPU_AVAILABLE and find_spec("cann_ops_transformer") is not None and cann.compressor_supported()
)


def _packed_batch(lengths, ratio, hidden, dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, sum(lengths), hidden, generator=g, dtype=torch.bfloat16)
    wkv = torch.randn(dim, hidden, generator=g, dtype=torch.bfloat16) * 0.3
    wgate = torch.randn(dim, hidden, generator=g, dtype=torch.bfloat16) * 0.3
    starts, offset = [], 0
    for length in lengths:
        starts.extend(offset + k * ratio for k in range(length // ratio))
        offset += length
    window_indices = torch.tensor(starts, dtype=torch.long)[:, None] + torch.arange(ratio)[None, :]
    return x, wkv, wgate, window_indices


def _inline_reference(x, wkv, wgate, window_indices):
    """The math the modeling file ran inline before this family existed."""
    x = x.float()
    kv = F.linear(x, wkv.float())[:, window_indices]
    gate = F.linear(x, wgate.float())[:, window_indices]
    return (kv * gate.softmax(dim=2)).sum(dim=2).to(torch.bfloat16)


def test_eager_matches_inline_reference():
    for lengths, ratio in [((16, 11, 7), 4), ((9, 1), 3), ((10,), 2)]:
        x, wkv, wgate, window_indices = _packed_batch(lengths, ratio, 32, 16, seed=len(lengths))
        out = eager.wrapper(x, wkv, wgate, window_indices, ())
        torch.testing.assert_close(out, _inline_reference(x, wkv, wgate, window_indices), rtol=0, atol=0)


class _FakeOps:
    """Records one call and returns row-indexed rows over the kernel's upper-bound size."""

    def __init__(self):
        self.x_ptr = None
        self.cu_seqlens = None
        self.placeholders = None
        self.block_table = None
        self.upper = None

    def compressor(
        self, x, wkv, wgate, state_cache, ape, cmp_ratio, *, state_block_table=None, cu_seqlens=None, **kwargs
    ):
        self.x_ptr = x.data_ptr()
        self.cu_seqlens = cu_seqlens.clone()
        self.placeholders = (tuple(state_cache.shape), tuple(ape.shape), state_cache.dtype, ape.dtype)
        self.block_table = (tuple(state_block_table.shape), state_block_table.dtype, state_block_table.tolist())
        self.upper = min(x.shape[0], x.shape[0] // cmp_ratio + cu_seqlens.numel() - 1)
        return (torch.arange(self.upper, dtype=torch.float32)[:, None].expand(self.upper, wkv.shape[0]).to(x.dtype),)


def test_cann_call_layout(monkeypatch):
    lengths, ratio, hidden, dim = (12, 7, 5), 4, 32, 16
    x, wkv, wgate, window_indices = _packed_batch(lengths, ratio, hidden, dim)
    slices = ((0, 12), (12, 19), (19, 24))
    fake = _FakeOps()
    monkeypatch.setattr(cann, "_ops", lambda: fake)
    out = cann.wrapper(x, wkv, wgate, window_indices, slices)
    num_groups = sum(length // ratio for length in lengths)
    assert out.shape == (1, num_groups, dim)
    assert torch.equal(out[0, :, 0], torch.arange(num_groups).to(x.dtype))
    # The packed row is handed over as a contiguous view (no copy).
    assert fake.x_ptr == x.data_ptr()
    assert fake.cu_seqlens.dtype == torch.int32
    assert fake.cu_seqlens.tolist() == [0, 12, 19, 24]
    # One fresh state block per sample (block 0 stays the kernel's "unassigned" sentinel).
    assert fake.placeholders == ((4, cann._BLOCK_SIZE, 2 * dim), (ratio, dim), torch.float32, torch.float32)
    assert fake.block_table == ((3, 1), torch.int32, [[1], [2], [3]])
    assert fake.upper >= num_groups

    # A non-contiguous packed row is copied into contiguous storage before the call.
    x_t = x.transpose(1, 2).contiguous().transpose(1, 2)
    fake = _FakeOps()
    monkeypatch.setattr(cann, "_ops", lambda: fake)
    cann.wrapper(x_t, wkv, wgate, window_indices, slices)
    assert fake.x_ptr != x_t.data_ptr()


def test_cann_refuses_unsupported_inputs(monkeypatch):
    x, wkv, wgate, window_indices = _packed_batch((12, 7, 5), 4, 32, 16)
    slices = ((0, 12), (12, 19), (19, 24))
    monkeypatch.setattr(cann, "_ops", lambda: _FakeOps())
    with pytest.raises(ValueError, match="context parallel"):
        cann.wrapper(x, wkv, wgate, window_indices, slices, shard=object())
    with pytest.raises(ValueError, match="packed TND"):
        cann.wrapper(x.expand(2, -1, -1), wkv, wgate, window_indices, slices)
    with pytest.raises(ValueError, match="bf16 or fp16"):
        cann.wrapper(x.float(), wkv, wgate, window_indices, slices)


def test_cann_empty_plan(monkeypatch):
    x, wkv, wgate, window_indices = _packed_batch((1, 3), 4, 32, 16)
    monkeypatch.setattr(cann, "_ops", lambda: pytest.fail("empty plan must not reach the kernel"))
    out = cann.wrapper(x, wkv, wgate, window_indices, ((0, 1), (1, 4)))
    assert out.shape == (1, 0, 16) and out.dtype == x.dtype


def test_cann_reports_a_build_without_the_compressor(monkeypatch):
    x, wkv, wgate, window_indices = _packed_batch((12,), 4, 32, 16)
    monkeypatch.setattr(cann, "_ops", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match="no ops.compressor"):
        cann.wrapper(x, wkv, wgate, window_indices, ((0, 12),))


def test_cann_cached_tables_stay_savable_for_backward_after_inference():
    """CANN saves ``cu_seqlens`` for backward, so a table first built under inference mode must not be an inference tensor."""
    cann._cu_seqlens.cache_clear()
    cann._ape.cache_clear()
    device = torch.device("cpu")
    with torch.inference_mode():
        cu_seqlens = cann._cu_seqlens(((0, 12), (12, 19)), device)
        ape = cann._ape(4, 16, device)
    assert not cu_seqlens.is_inference() and not ape.is_inference()
    # The same layout and device reuse the cached table in training.
    assert cann._cu_seqlens(((0, 12), (12, 19)), device) is cu_seqlens

    class _SavesTable(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, table):
            ctx.save_for_backward(table)
            return value * table[1].to(value.dtype)

        @staticmethod
        def backward(ctx, grad):
            return grad, None

    value = torch.randn(3, requires_grad=True)
    _SavesTable.apply(value, cu_seqlens).sum().backward()


def _cann_tracks_grad(x, wkv, wgate, window_indices, slices) -> bool:
    """Whether the installed kernel accepts a grad-enabled call; its backward ships with CANN 9.3.0-beta.2."""
    leaves = tuple(t.detach().requires_grad_(True) for t in (x, wkv, wgate))
    try:
        return cann.wrapper(*leaves, window_indices, slices).requires_grad
    except RuntimeError:
        # The same inputs already ran under no_grad, so a failure here is the older kernel
        # refusing grad_enabled, not a shape or dtype problem.
        return False


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not _CANN_COMPRESSOR,
    reason="requires an Ascend NPU with a cann_ops_transformer compressor build",
)
def test_cann_matches_eager_forward_on_npu():
    # Kernel-legal shapes: H in [1024, 10240] (512-aligned), D in {128, 512}, cmp_ratio in [2, 128].
    # These are the model's (H=5120, D=512, coff=1, ratio 2).
    lengths, ratio, hidden, dim = (12, 7, 5), 2, 5120, 512
    x, wkv, wgate, window_indices = _packed_batch(lengths, ratio, hidden, dim)
    slices = ((0, 12), (12, 19), (19, 24))
    device = torch.device(get_device_type())
    x, wkv, wgate = x.to(device), wkv.to(device), wgate.to(device)
    with torch.no_grad():
        outputs = {
            name: impl(x, wkv, wgate, window_indices.to(device), slices)
            for name, impl in (("eager", eager.wrapper), ("cann", cann.wrapper))
        }
    torch.testing.assert_close(outputs["cann"], outputs["eager"], rtol=1e-2, atol=1e-2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not _CANN_COMPRESSOR,
    reason="requires an Ascend NPU with a cann_ops_transformer compressor build",
)
def test_cann_matches_eager_backward_on_npu():
    lengths, ratio, hidden, dim = (12, 7, 5), 2, 5120, 512
    x, wkv, wgate, window_indices = _packed_batch(lengths, ratio, hidden, dim)
    slices = ((0, 12), (12, 19), (19, 24))
    device = torch.device(get_device_type())
    x, wkv, wgate = x.to(device), wkv.to(device), wgate.to(device)
    window_indices = window_indices.to(device)
    if not _cann_tracks_grad(x, wkv, wgate, window_indices, slices):
        pytest.skip("the installed cann_ops_transformer compressor has no backward")
    cotangent = torch.randn(1, window_indices.shape[0], dim, dtype=torch.bfloat16, device=device)
    outputs, grads = {}, {}
    for name, impl in (("eager", eager.wrapper), ("cann", cann.wrapper)):
        x_i, wkv_i, wgate_i = (t.detach().requires_grad_(True) for t in (x, wkv, wgate))
        out = impl(x_i, wkv_i, wgate_i, window_indices, slices)
        (out * cotangent).sum().backward()
        outputs[name] = out.detach()
        grads[name] = (x_i.grad.clone(), wkv_i.grad.clone(), wgate_i.grad.clone())
    torch.testing.assert_close(outputs["cann"], outputs["eager"], rtol=1e-2, atol=1e-2)
    # The kernel's bf16 backward accumulates in a different order than eager; isolated
    # elements land a few bf16 ulp apart (1 element in 2.6M at 1.6e-2 observed), so the
    # gradient tolerance is one bf16 ulp class wider than the forward's.
    for cann_grad, eager_grad in zip(grads["cann"], grads["eager"]):
        torch.testing.assert_close(cann_grad, eager_grad, rtol=2e-2, atol=2e-2)
