# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Gated delta-rule eager vs HF, and fused impls vs eager."""

from __future__ import annotations

import ast
import os
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNormGated

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_capabilities
from tests.ops.tol import (
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
    GDN_CHUNK_ATOL,
    GDN_CHUNK_GRAD_ATOL,
    GDN_CHUNK_GRAD_RTOL,
    GDN_CHUNK_RTOL,
    GDN_FUSED_ATOL,
    GDN_FUSED_GRAD_ATOL,
    GDN_FUSED_GRAD_RTOL,
    GDN_FUSED_RTOL,
    GDN_NPU_ATOL,
    GDN_NPU_RTOL,
)
from tests.ops.utils import is_nvidia_cuda_available, make_grad_leaves
from tests.tools.gdn_reference import torch_gdn_reference
from veomni.ops import resolve_op
from veomni.ops.registry import OpEntry
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_MLU_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


_FLA_DEVICE_CASES = (
    pytest.param("cuda", marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="FLA needs a CUDA GPU")),
    pytest.param("mlu", marks=pytest.mark.skipif(not IS_MLU_AVAILABLE, reason="FLA needs an MLU")),
)
_TRITON_UTILS_MODULE = "veomni.ops.kernels.gated_delta_rule.vendor.triton.utils"


@pytest.fixture
def _stub_npu_input_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide the only vendored Triton utility used by mocked NPU wrappers."""
    triton_utils = ModuleType(_TRITON_UTILS_MODULE)
    triton_utils.input_guard = lambda fn: fn
    monkeypatch.setitem(sys.modules, _TRITON_UTILS_MODULE, triton_utils)


def _require_npu_gdr_dependencies() -> None:
    """Skip native Triton cases when the optional Ascend runtime is absent."""
    try:
        from triton._C import libtriton

        if not hasattr(libtriton, "ascend"):
            raise ImportError("Triton was built without the Ascend backend")
    except (ImportError, RuntimeError) as error:
        pytest.skip(f"Optional NPU GDN runtime is unavailable: {error}")


def test_rms_norm_gated_eager_matches_hf():
    torch.manual_seed(0)
    hidden = 64
    eps = 1e-6
    x = torch.randn(2, 16, hidden, dtype=torch.float32)
    gate = torch.randn(2, 16, hidden, dtype=torch.float32)
    weight = torch.randn(hidden, dtype=torch.float32)

    module = Qwen3_5RMSNormGated(hidden, eps=eps)
    with torch.no_grad():
        module.weight.copy_(weight)

    x_h, g_h = make_grad_leaves(x, gate)
    out_h = module(x_h, g_h)

    x_e, g_e, w_e = make_grad_leaves(x, gate, weight)
    out_e = resolve_op("rms_norm_gated", "standard", "eager").wrapper(x_e, g_e, w_e, eps=eps)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(g_e.grad, g_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(w_e.grad, module.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_rms_norm_gated_eager_sigmoid_matches_hf():
    """Qwen4-Exp selects a sigmoid output gate through ``output_gate_type``."""
    torch.manual_seed(0)
    hidden = 64
    eps = 1e-6
    x = torch.randn(2, 16, hidden, dtype=torch.float32)
    gate = torch.randn(2, 16, hidden, dtype=torch.float32)
    weight = torch.randn(hidden, dtype=torch.float32)

    module = Qwen4ExpTextRMSNormGated(hidden, eps=eps, activation="sigmoid")
    with torch.no_grad():
        module.weight.copy_(weight)

    x_h, g_h = make_grad_leaves(x, gate)
    out_h = module(x_h, g_h)

    x_e, g_e, w_e = make_grad_leaves(x, gate, weight)
    out_e = resolve_op("rms_norm_gated", "standard", "eager").wrapper(x_e, g_e, w_e, eps=eps, activation="sigmoid")
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(g_e.grad, g_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(w_e.grad, module.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_rms_norm_gated_rejects_an_unknown_activation():
    from veomni.ops.kernels.gated_delta_rule.rms_norm_gated.standard.torch_npu import wrapper as npu_rms

    eager = resolve_op("rms_norm_gated", "standard", "eager").wrapper
    x = torch.randn(2, 4, 8)
    gate = torch.randn_like(x)
    weight = torch.randn(8)
    with pytest.raises(ValueError, match="unsupported rms_norm_gated activation"):
        eager(x, gate, weight, activation="gelu")
    with pytest.raises(ValueError, match="unsupported rms_norm_gated activation"):
        npu_rms(x, gate, weight, activation="gelu")


@pytest.mark.parametrize("device", _FLA_DEVICE_CASES)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_rms_norm_gated_fla_matches_eager(device, activation):
    pytest.importorskip("fla")
    eager = resolve_op("rms_norm_gated", "standard", "eager").wrapper
    other = resolve_op("rms_norm_gated", "standard", "fla").wrapper
    torch.manual_seed(0)
    hidden = 64
    x = torch.randn(2, 16, hidden, device=device, dtype=torch.bfloat16)
    gate = torch.randn(2, 16, hidden, device=device, dtype=torch.bfloat16)
    weight = torch.randn(hidden, device=device, dtype=torch.bfloat16)

    x_e, g_e, w_e = make_grad_leaves(x, gate, weight)
    x_o, g_o, w_o = make_grad_leaves(x, gate, weight)
    out_e = eager(x_e, g_e, w_e, eps=1e-6, activation=activation)
    out_o = other(x_o, g_o, w_o, eps=1e-6, activation=activation)
    assert torch.allclose(out_e, out_o, atol=GDN_FUSED_ATOL, rtol=GDN_FUSED_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL)
    assert torch.allclose(g_e.grad, g_o.grad, atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL)
    assert torch.allclose(w_e.grad, w_o.grad, atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="rms_norm_gated npu needs torch_npu")
@pytest.mark.parametrize("shape", [(2, 16, 128), (1, 8, 64)])
def test_rms_norm_gated_npu_matches_eager(shape):
    eager = resolve_op("rms_norm_gated", "standard", "eager").wrapper
    other = resolve_op("rms_norm_gated", "standard", "torch_npu").wrapper
    torch.manual_seed(0)
    x = torch.randn(*shape, device="npu", dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    weight = torch.randn(shape[-1], device="npu", dtype=torch.bfloat16)

    x_e, g_e, w_e = make_grad_leaves(x, gate, weight)
    x_o, g_o, w_o = make_grad_leaves(x, gate, weight)
    out_e = eager(x_e, g_e, w_e, eps=1e-6)
    out_o = other(x_o, g_o, w_o, eps=1e-6)
    assert out_o.shape == x.shape
    assert out_o.dtype == x.dtype
    assert torch.allclose(out_o.float(), out_e.float(), atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)

    grad_output = torch.randn_like(out_e)
    out_e.backward(grad_output)
    out_o.backward(grad_output)
    for actual, expected in zip((x_o, g_o, w_o), (x_e, g_e, w_e), strict=True):
        torch.testing.assert_close(
            actual.grad.float(),
            expected.grad.float(),
            atol=GDN_FUSED_GRAD_ATOL,
            rtol=GDN_FUSED_GRAD_RTOL,
        )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="rms_norm_gated npu needs torch_npu")
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_rms_norm_gated_npu_bf16_weight_gradient(activation):
    """The gate gradient must reach the RMSNorm weight reduction before BF16 rounding."""
    generator = torch.Generator().manual_seed(0)
    shape = (130 * 32, 128)
    x = torch.randn(shape, generator=generator).bfloat16()
    gate = torch.randn(shape, generator=generator).bfloat16()
    weight = (1 + torch.randn(shape[-1], generator=generator) / 16).bfloat16()
    upstream = torch.randn(shape, generator=generator).bfloat16()

    x_ref, gate_ref, weight_ref = (t.double().requires_grad_() for t in (x, gate, weight))
    normalized = x_ref * torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + 1e-6)
    gate_ref = F.silu(gate_ref) if activation == "silu" else gate_ref.sigmoid()
    reference = torch.autograd.grad(normalized * weight_ref * gate_ref, weight_ref, upstream.double())[0]

    weight_npu = weight.to("npu").requires_grad_()
    npu = resolve_op("rms_norm_gated", "standard", "torch_npu").wrapper
    actual = npu(x.to("npu"), gate.to("npu"), weight_npu, activation=activation)
    gradient = torch.autograd.grad(actual, weight_npu, upstream.to("npu"))[0].cpu()
    assert gradient.dtype == torch.bfloat16
    matched = ((gradient.double() - reference).abs() <= (1 + reference.abs()) / 128).double().mean()
    assert matched >= 0.99, f"BF16 weight-gradient match rate: {matched.item():.2%}"


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="rms_norm_gated npu needs torch_npu")
def test_rms_norm_gated_npu_zero_gate_is_zero():
    other = resolve_op("rms_norm_gated", "standard", "torch_npu").wrapper
    x = torch.randn(1, 4, 32, device="npu", dtype=torch.bfloat16)
    gate = torch.zeros_like(x)
    weight = torch.randn(32, device="npu", dtype=torch.bfloat16)

    output = other(x, gate, weight, eps=1e-6)
    assert torch.count_nonzero(output) == 0


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="rms_norm_gated npu needs torch_npu")
def test_rms_norm_gated_npu_uses_eps():
    eager = resolve_op("rms_norm_gated", "standard", "eager").wrapper
    other = resolve_op("rms_norm_gated", "standard", "torch_npu").wrapper
    x = torch.linspace(-1e-3, 1e-3, 32).to(device="npu", dtype=torch.bfloat16)
    x = x.reshape(1, 1, 32).expand(1, 4, 32).contiguous()
    gate = torch.linspace(-1.0, 1.0, 32).to(device="npu", dtype=torch.bfloat16)
    gate = gate.reshape(1, 1, 32).expand_as(x).contiguous()
    weight = torch.ones(32, device="npu", dtype=torch.bfloat16)

    outputs = []
    for eps in (1e-5, 1e-6, 1e-7):
        out_e = eager(x, gate, weight, eps=eps)
        out_o = other(x, gate, weight, eps=eps)
        assert torch.allclose(out_o.float(), out_e.float(), atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)
        outputs.append(out_o)

    assert all(not torch.equal(left, right) for left, right in zip(outputs[:-1], outputs[1:], strict=True))


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="rms_norm_gated npu needs torch_npu")
def test_rms_norm_gated_npu_sigmoid_matches_eager_bf16():
    """A sigmoid gate must not take the SiLU-only ``npu_swiglu`` path."""
    eager = resolve_op("rms_norm_gated", "standard", "eager").wrapper
    other = resolve_op("rms_norm_gated", "standard", "torch_npu").wrapper
    torch.manual_seed(0)
    x = torch.randn(2, 16, 128, device="npu", dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    weight = torch.randn(128, device="npu", dtype=torch.bfloat16)

    out_e = eager(x, gate, weight, eps=1e-6, activation="sigmoid")
    out_o = other(x, gate, weight, eps=1e-6, activation="sigmoid")
    torch.testing.assert_close(out_o.float(), out_e.float(), atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)


def _hf_qwen3_5_prefill_causal_conv1d(x: Tensor, weight: Tensor, bias: Tensor, *, kernel_size: int) -> Tensor:
    """Qwen3.5 GatedDeltaNet prefill conv when ``causal_conv1d_fn`` is None.

    Adapted from ``Qwen3_5GatedDeltaNet.forward``:
    ``F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])``.
    ``self.conv1d`` is ``nn.Conv1d(..., padding=kernel_size-1, groups=dim)``.

    Source:
    This mirrors the installed Transformers Qwen3.5 implementation.
    """
    mixed = x.transpose(1, 2)
    conv = F.conv1d(
        mixed,
        weight.unsqueeze(1),
        bias,
        padding=kernel_size - 1,
        groups=mixed.shape[1],
    )
    return F.silu(conv[:, :, : mixed.shape[-1]]).transpose(1, 2).contiguous()


def test_causal_conv1d_eager_matches_hf():
    torch.manual_seed(1)
    batch, seq, dim, kernel = 2, 16, 32, 4
    x = torch.randn(batch, seq, dim, dtype=torch.float32)
    weight = torch.randn(dim, kernel, dtype=torch.float32)
    bias = torch.randn(dim, dtype=torch.float32)

    x_e, w_e, b_e = make_grad_leaves(x, weight, bias)
    out_e = resolve_op("causal_conv1d", "standard", "eager").wrapper(x_e, w_e, b_e, activation="silu")

    x_r, w_r, b_r = make_grad_leaves(x, weight, bias)
    out_r = _hf_qwen3_5_prefill_causal_conv1d(x_r, w_r, b_r, kernel_size=kernel)
    assert torch.allclose(out_e, out_r, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_r.backward(go)
    assert torch.allclose(x_e.grad, x_r.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(w_e.grad, w_r.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(b_e.grad, b_r.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize("device", _FLA_DEVICE_CASES)
def test_causal_conv1d_fla_matches_eager(device):
    pytest.importorskip("fla")
    eager = resolve_op("causal_conv1d", "standard", "eager").wrapper
    other = resolve_op("causal_conv1d", "standard", "fla").wrapper
    torch.manual_seed(1)
    batch, seq, dim, kernel = 2, 16, 32, 4
    x = torch.randn(batch, seq, dim, device=device, dtype=torch.bfloat16)
    weight = torch.randn(dim, kernel, device=device, dtype=torch.bfloat16)
    bias = torch.randn(dim, device=device, dtype=torch.bfloat16)

    x_e, w_e, b_e = make_grad_leaves(x, weight, bias)
    x_o, w_o, b_o = make_grad_leaves(x, weight, bias)
    out_e = eager(x_e, w_e, b_e, activation="silu")
    out_o = other(x_o, w_o, b_o, activation="silu")
    assert torch.allclose(out_e, out_o, atol=GDN_FUSED_ATOL, rtol=GDN_FUSED_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL)
    assert torch.allclose(w_e.grad, w_o.grad, atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL)
    assert torch.allclose(b_e.grad, b_o.grad, atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="causal_conv1d npu needs torch_npu")
@pytest.mark.parametrize("dim", (256, 640))
@pytest.mark.parametrize(
    ("lengths", "boundary_device"),
    ((None, "cpu"), ((61, 67), "cpu"), ((61, 67), "npu"), ((1, 127), "cpu"), ((1, 127), "npu")),
)
@pytest.mark.parametrize("checkpointed", (False, True))
def test_causal_conv1d_npu_matches_eager_forward_and_backward(dim, lengths, boundary_device, checkpointed):
    from torch.utils.checkpoint import checkpoint

    _require_npu_gdr_dependencies()
    eager = resolve_op("causal_conv1d", "standard", "eager").wrapper
    other = resolve_op("causal_conv1d", "standard", "triton").wrapper
    torch.manual_seed(13)
    # 640 channels reproduces Qwen4-Exp's real U8CP2 GDN head shard.
    batch, seq, kernel = (1, 128, 4) if lengths else (2, 64, 4)
    x = torch.randn(batch, seq, dim, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(dim, kernel, device="npu", dtype=torch.bfloat16)
    bias = torch.randn(dim, device="npu", dtype=torch.bfloat16)

    # Independent segments must accumulate their shared-parameter gradients in
    # high precision. Separate BF16 conv calls round each partial before adding,
    # which can lose small cancellation residuals and falsely reject a more
    # accurate fused FP32 reduction (notably for the packed 640-channel shard).
    x_e, w_e, b_e = make_grad_leaves(*(tensor.cpu().double() for tensor in (x, weight, bias)))
    x_o, w_o, b_o = make_grad_leaves(x, weight, bias)
    cu = torch.tensor([0, lengths[0], 128], dtype=torch.int32, device=boundary_device) if lengths else None
    if lengths:
        out_e = torch.cat([eager(chunk, w_e, b_e, activation="silu") for chunk in x_e.split(lengths, dim=1)], dim=1)
    else:
        out_e = eager(x_e, w_e, b_e, activation="silu")

    def run(*inputs):
        return other(*inputs, cu_seqlens=cu, activation="silu")

    out_o = checkpoint(run, x_o, w_o, b_o, use_reentrant=False) if checkpointed else run(x_o, w_o, b_o)
    torch.testing.assert_close(out_o.float().cpu(), out_e.float(), atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)

    grad_output = torch.randn_like(out_o)
    out_e.backward(grad_output.cpu().double())
    out_o.backward(grad_output)
    for actual, expected in zip((x_o, w_o, b_o), (x_e, w_e, b_e), strict=True):
        torch.testing.assert_close(
            actual.grad.float().cpu(),
            expected.grad.float(),
            atol=GDN_FUSED_GRAD_ATOL,
            rtol=GDN_FUSED_GRAD_RTOL,
        )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="causal_conv1d npu needs torch_npu")
def test_causal_conv1d_npu_accepts_cpu_cu_seqlens():
    """NPU fusion attention leaves ``cu_seqlens`` on CPU; the Triton adapter moves it."""
    _require_npu_gdr_dependencies()
    fn = resolve_op("causal_conv1d", "standard", "triton").wrapper
    batch, seq, dim, kernel = 1, 64, 256, 4
    x = torch.randn(batch, seq, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(dim, kernel, device="npu", dtype=torch.bfloat16, requires_grad=True)
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.int32)

    out = fn(x, weight, bias=None, activation="silu", cu_seqlens=cu_seqlens)
    assert out.shape == (batch, seq, dim)
    assert cu_seqlens.device.type == "cpu"
    out.sum().backward()
    assert x.grad is not None and weight.grad is not None


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="causal_conv1d npu needs torch_npu")
def test_causal_conv1d_npu_short_segment_packed_matches_unpacked():
    """A packed segment shorter than the window must not leak into ``dw`` or ``dh0``.

    The registry wrapper always passes ``initial_state=None``. This case calls the
    vendored impl, which still accepts ``initial_state`` and expects ``weight`` as ``[W, D]``.
    """
    _require_npu_gdr_dependencies()
    from veomni.ops.kernels.gated_delta_rule.vendor.triton.convolution import (
        causal_conv1d_bwd_impl,
        causal_conv1d_fwd_impl,
    )

    def run(x, weight, initial_state, cu_seqlens=None):
        y, _ = causal_conv1d_fwd_impl(
            x=x,
            weight=weight,
            bias=None,
            residual=None,
            initial_state=initial_state,
            activation=None,
            cu_seqlens=cu_seqlens,
        )
        _, grad_weight, _, _, grad_initial_state = causal_conv1d_bwd_impl(
            x=x,
            dy=torch.ones_like(y),
            dht=None,
            weight=weight,
            bias=None,
            residual=None,
            initial_state=initial_state,
            activation=None,
            cu_seqlens=cu_seqlens,
        )
        return grad_weight, grad_initial_state

    torch.manual_seed(17)
    window, dim = 4, 256
    cu_seqlens = torch.tensor([0, 1, 8], dtype=torch.int32, device="npu")
    x = torch.randn(1, 8, dim, dtype=torch.bfloat16, device="npu")
    weight = torch.randn(window, dim, dtype=torch.bfloat16, device="npu")
    initial_state = torch.randn(2, dim, window, dtype=torch.bfloat16, device="npu")

    packed_dw, packed_dh0 = run(x, weight, initial_state, cu_seqlens)
    dw_0, dh0_0 = run(x[:, :1].contiguous(), weight, initial_state[:1].contiguous())
    dw_1, dh0_1 = run(x[:, 1:].contiguous(), weight, initial_state[1:].contiguous())

    torch.testing.assert_close(packed_dw, dw_0 + dw_1, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(packed_dh0, torch.cat((dh0_0, dh0_1), dim=0), rtol=1e-2, atol=1e-2)


def test_chunk_gated_delta_rule_eager_matches_hf():
    """VeOmni's eager kernel against HF's *pure-torch* reference.

    The decorated `torch_chunk_gated_delta_rule` is whatever the environment
    resolved: with `fla` installed, transformers 5.22+ binds FLA's Triton kernel
    there, and FLA's own rounding (~1e-3 at float32) is two to three orders of
    magnitude above `EAGER_ATOL`. Compare against the `__wrapped__` pure-torch
    implementation instead, which is the math VeOmni reimplements and runs on
    CPU without Triton.
    """
    reference = torch_gdn_reference()

    torch.manual_seed(2)
    batch, seq, heads, dim = 1, 32, 2, 16
    q = torch.randn(batch, seq, heads, dim, dtype=torch.float32)
    k = torch.randn(batch, seq, heads, dim, dtype=torch.float32)
    v = torch.randn(batch, seq, heads, dim, dtype=torch.float32)
    g = -torch.rand(batch, seq, heads, dtype=torch.float32) * 0.5
    beta = torch.rand(batch, seq, heads, dtype=torch.float32)

    q_h, k_h, v_h, g_h, b_h = make_grad_leaves(q, k, v, g, beta)
    out_h, _ = reference(
        q_h,
        k_h,
        v_h,
        g_h,
        b_h,
        chunk_size=16,
        use_qk_l2norm_in_kernel=True,
    )

    q_e, k_e, v_e, g_e, b_e = make_grad_leaves(q, k, v, g, beta)
    out_e, _ = resolve_op("chunk_gated_delta_rule", "standard", "eager").wrapper(
        q_e,
        k_e,
        v_e,
        g_e,
        b_e,
        use_qk_l2norm_in_kernel=True,
        chunk_size=16,
    )
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(q_e.grad, q_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(k_e.grad, k_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(v_e.grad, v_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(g_e.grad, g_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(b_e.grad, b_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_chunk_gated_delta_rule_eager_uses_explicit_scale():
    torch.manual_seed(3)
    batch, seq, heads, dim = 1, 16, 2, 8
    tensors = (
        torch.randn(batch, seq, heads, dim),
        torch.randn(batch, seq, heads, dim),
        torch.randn(batch, seq, heads, dim),
        -torch.rand(batch, seq, heads) * 0.5,
        torch.rand(batch, seq, heads),
    )
    explicit_scale = 0.25
    default_scale = dim**-0.5
    eager = resolve_op("chunk_gated_delta_rule", "standard", "eager").wrapper

    q_e, k_e, v_e, g_e, b_e = make_grad_leaves(*tensors)
    out_e, _ = eager(q_e, k_e, v_e, g_e, b_e, chunk_size=8, scale=explicit_scale)

    q_r, k_r, v_r, g_r, b_r = make_grad_leaves(*tensors)
    out_r, _ = eager(q_r * (explicit_scale / default_scale), k_r, v_r, g_r, b_r, chunk_size=8)
    assert torch.allclose(out_e, out_r, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    grad_output = torch.randn_like(out_e)
    out_e.backward(grad_output)
    out_r.backward(grad_output)
    for actual, expected in zip((q_e, k_e, v_e, g_e, b_e), (q_r, k_r, v_r, g_r, b_r), strict=True):
        assert torch.allclose(actual.grad, expected.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize(
    "impl,vendor_module",
    (
        ("fla", "fla.ops.gated_delta_rule"),
        ("flash_qla", "flash_qla.ops.gated_delta_rule"),
    ),
)
def test_chunk_gated_delta_rule_adapter_forwards_scale(
    impl: str,
    vendor_module: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    fake_vendor = ModuleType(vendor_module)

    def fake_chunk_gated_delta_rule(*args, **kwargs):
        captured.update(kwargs)
        return args[0], None

    fake_vendor.chunk_gated_delta_rule = fake_chunk_gated_delta_rule
    monkeypatch.setitem(sys.modules, vendor_module, fake_vendor)

    shape = (1, 4, 2, 8)
    query = torch.randn(shape)
    key = torch.randn(shape)
    value = torch.randn(shape)
    g = torch.randn(shape[:3])
    beta = torch.randn(shape[:3])
    explicit_scale = 0.375
    module = import_module(f"veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard.{impl}")
    module.wrapper(query, key, value, g, beta, scale=explicit_scale)

    assert captured["scale"] == explicit_scale


@pytest.mark.parametrize("impl", ("triton",))
def test_chunk_gated_delta_rule_npu_l2norm_preserves_grad_chain(
    impl: str,
    monkeypatch: pytest.MonkeyPatch,
    _stub_npu_input_guard: None,
) -> None:
    """Exercise the NPU raw-pair autograd glue without requiring NPU hardware."""
    module = import_module(f"veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard.{impl}")

    explicit_scale = 0.375
    seen_scales: list[tuple[str, float]] = []

    def fake_chunk_fwd(query, key, value, g, beta, scale, *args):
        del beta, args
        seen_scales.append(("forward", scale))
        output = query + 2 * key
        return g, output, query.new_empty(0), None

    def fake_chunk_bwd(query, key, value, g, beta, a, scale, initial_state, grad_output, *args):
        del a, initial_state, args
        seen_scales.append(("backward", scale))
        grads = (
            grad_output,
            2 * grad_output,
            torch.zeros_like(value),
            torch.zeros_like(beta),
            torch.zeros_like(g),
        )
        return (*grads, None)

    monkeypatch.setattr(module, "_chunk_fwd", fake_chunk_fwd)
    monkeypatch.setattr(module, "_chunk_bwd", fake_chunk_bwd)

    torch.manual_seed(6)
    shape = (1, 4, 2, 8)
    query = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        query[0, 0, 0] = query.new_tensor([1, 1, 1, 1, 0, 0, 0, 0])
        query[0, 1, 0] = query.new_tensor([0.03125, 0.03125, 0.03125, 0, 0, 0, 0, 0])
    key = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(shape[:3], dtype=torch.float32, requires_grad=True)
    beta = torch.randn(shape[:3], dtype=torch.bfloat16, requires_grad=True)
    entry = OpEntry(
        "test_chunk_gdr",
        "standard",
        impl,
        module.forward,
        module.backward,
        description="Test chunked gated delta rule",
    )
    output, _final_state = entry.wrapper(
        query,
        key,
        value,
        g,
        beta,
        use_qk_l2norm_in_kernel=True,
        scale=explicit_scale,
    )
    grad_output = torch.randn_like(output)
    # Near cancellation in the backward projection exposes BF16 rounding.
    grad_output[0, 0, 0] = grad_output.new_tensor([1, 1, 1, 1 + 2**-7, 0, 0, 0, 0])
    grad_output[0, 1, 0] = grad_output.new_tensor([0.5, 0.5, 0.5, 0, 0, 0, 0, 0])
    output.backward(grad_output)

    def reference_norm(tensor):
        tensor_fp32 = tensor.float()
        inv_norm = torch.rsqrt(tensor_fp32.square().sum(dim=-1, keepdim=True) + 1e-6)
        return (tensor_fp32 * inv_norm).to(tensor.dtype)

    query_ref = query.detach().requires_grad_(True)
    key_ref = key.detach().requires_grad_(True)
    output_ref = reference_norm(query_ref) + 2 * reference_norm(key_ref)
    torch.testing.assert_close(output, output_ref, atol=0, rtol=0)
    output_ref.backward(grad_output)
    torch.testing.assert_close(query.grad[0, 0, 0], query_ref.grad[0, 0, 0], atol=0, rtol=0)
    torch.testing.assert_close(query.grad[0, 1, 0], query_ref.grad[0, 1, 0], atol=1e-5, rtol=1e-2)

    assert torch.allclose(query.grad, query_ref.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(key.grad, key_ref.grad, atol=2e-2, rtol=2e-2)
    assert seen_scales == [("forward", explicit_scale), ("backward", explicit_scale)]


@pytest.mark.parametrize("device", _FLA_DEVICE_CASES)
def test_chunk_gated_delta_rule_fla_matches_eager(device):
    pytest.importorskip("fla")
    eager = resolve_op("chunk_gated_delta_rule", "standard", "eager").wrapper
    other = resolve_op("chunk_gated_delta_rule", "standard", "fla").wrapper
    torch.manual_seed(2)
    batch, seq, heads, dim = 1, 32, 2, 16
    q = torch.randn(batch, seq, heads, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, seq, heads, dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(batch, seq, heads, dim, device=device, dtype=torch.bfloat16)
    g = -torch.rand(batch, seq, heads, device=device, dtype=torch.float32) * 0.5
    beta = torch.rand(batch, seq, heads, device=device, dtype=torch.bfloat16)

    q_e, k_e, v_e, g_e, b_e = make_grad_leaves(q, k, v, g, beta)
    q_o, k_o, v_o, g_o, b_o = make_grad_leaves(q, k, v, g, beta)
    # FLA ignores ``chunk_size``. Compare at the vendor / eager default (64).
    out_e, _ = eager(
        q_e,
        k_e,
        v_e,
        g_e,
        b_e,
        use_qk_l2norm_in_kernel=True,
    )
    out_o, _ = other(
        q_o,
        k_o,
        v_o,
        g_o,
        b_o,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.allclose(out_e, out_o, atol=GDN_CHUNK_ATOL, rtol=GDN_CHUNK_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    for actual, expected in zip((q_o, k_o, v_o, g_o, b_o), (q_e, k_e, v_e, g_e, b_e), strict=True):
        torch.testing.assert_close(
            actual.grad,
            expected.grad,
            atol=GDN_CHUNK_GRAD_ATOL,
            rtol=GDN_CHUNK_GRAD_RTOL,
        )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="chunk_gated_delta_rule npu needs torch_npu")
@pytest.mark.parametrize(
    ("impl", "seq", "dim", "repeats", "packed"),
    (
        pytest.param("triton", 64, 64, 1, False, id="triton-small-head"),
        pytest.param("triton", 77, 128, 20, False, id="triton-repeated-partial-chunk"),
        pytest.param("triton", 77, 256, 20, False, id="triton-repeated-partial-wide-head"),
        pytest.param("triton", 128, 64, 1, True, id="triton-packed-small-head"),
        pytest.param("triton", 128, 128, 1, True, id="triton-packed"),
    ),
)
def test_chunk_gated_delta_rule_npu_matches_eager_forward_and_backward(impl, seq, dim, repeats, packed):
    """Cover Triton small heads, packed inputs, and repeated backwards."""
    _require_npu_gdr_dependencies()
    eager = resolve_op("chunk_gated_delta_rule", "standard", "eager").wrapper
    other = resolve_op("chunk_gated_delta_rule", "standard", impl).wrapper
    torch.manual_seed(19)
    batch, heads = 1, 4
    q = torch.randn(batch, seq, heads, dim, device="npu", dtype=torch.bfloat16)
    k = torch.randn(batch, seq, heads, dim, device="npu", dtype=torch.bfloat16)
    v = torch.randn(batch, seq, heads, dim, device="npu", dtype=torch.bfloat16)
    g = -torch.rand(batch, seq, heads, device="npu", dtype=torch.float32) * 0.5
    beta = torch.rand(batch, seq, heads, device="npu", dtype=torch.bfloat16)
    lengths = (61, 67) if packed else (seq,)
    cu = torch.tensor([0, 61, 128], device="npu", dtype=torch.int32) if packed else None
    grad_output = torch.randn_like(v)

    for _ in range(repeats):
        q_e, k_e, v_e, g_e, b_e = make_grad_leaves(q, k, v, g, beta)
        q_o, k_o, v_o, g_o, b_o = make_grad_leaves(q, k, v, g, beta)
        # Independent eager calls reset recurrent state at packed boundaries.
        segments = [tensor.split(lengths, dim=1) for tensor in (q_e, k_e, v_e, g_e, b_e)]
        out_e = torch.cat(
            [eager(*inputs, use_qk_l2norm_in_kernel=True)[0] for inputs in zip(*segments, strict=True)], dim=1
        )
        out_o, _ = other(q_o, k_o, v_o, g_o, b_o, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        assert torch.isfinite(out_o).all()
        torch.testing.assert_close(out_o.float(), out_e.float(), atol=GDN_CHUNK_ATOL, rtol=GDN_CHUNK_RTOL)

        out_e.backward(grad_output)
        out_o.backward(grad_output)
        for actual, expected in zip((q_o, k_o, v_o, g_o, b_o), (q_e, k_e, v_e, g_e, b_e), strict=True):
            assert torch.isfinite(actual.grad).all()
            torch.testing.assert_close(
                actual.grad.float(),
                expected.grad.float(),
                atol=GDN_CHUNK_GRAD_ATOL,
                rtol=GDN_CHUNK_GRAD_RTOL,
            )


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="chunk_gated_delta_rule npu needs torch_npu")
def test_chunk_gated_delta_rule_npu_accepts_cpu_cu_seqlens():
    """The Triton chunk adapter must accept a CPU ``cu_seqlens`` without a pointer error."""
    _require_npu_gdr_dependencies()
    fn = resolve_op("chunk_gated_delta_rule", "standard", "triton").wrapper
    batch, seq, heads, dim = 1, 64, 2, 64
    query = torch.randn(batch, seq, heads, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(batch, seq, heads, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn(batch, seq, heads, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
    g = (-torch.rand(batch, seq, heads, device="npu", dtype=torch.float32)).requires_grad_(True)
    beta = torch.rand(batch, seq, heads, device="npu", dtype=torch.bfloat16).sigmoid().requires_grad_(True)
    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.int32)

    out, _final_state = fn(
        query,
        key,
        value,
        g,
        beta,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )
    assert out.shape == (batch, seq, heads, dim)
    assert cu_seqlens.device.type == "cpu"
    out.sum().backward()
    assert query.grad is not None and key.grad is not None and value.grad is not None


@pytest.mark.skipif(
    not is_nvidia_cuda_available(min_cc=90, max_cc=100),
    reason="flash_qla requires an NVIDIA GPU from SM90 through SM100",
)
@pytest.mark.parametrize("group_size", [1, 2, 4])
def test_chunk_gated_delta_rule_flash_qla_matches_eager(group_size: int):
    pytest.importorskip("flash_qla")
    eager = resolve_op("chunk_gated_delta_rule", "standard", "eager").wrapper
    other = resolve_op("chunk_gated_delta_rule", "standard", "flash_qla").wrapper
    torch.manual_seed(0)
    cu_seqlens = torch.tensor([0, 19, 64], device="cuda", dtype=torch.int32)
    num_k_heads = 2
    num_v_heads = num_k_heads * group_size
    head_dim = 128
    q_base = torch.randn(1, 64, num_k_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k_base = torch.randn(1, 64, num_k_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    v_base = torch.randn(1, 64, num_v_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    g_base = -torch.rand(1, 64, num_v_heads, device="cuda", dtype=torch.float32)
    beta_base = torch.sigmoid(torch.randn(1, 64, num_v_heads, device="cuda", dtype=torch.bfloat16))
    h0_base = torch.randn(2, num_v_heads, head_dim, head_dim, device="cuda", dtype=torch.float32) * 0.1
    grad_out = torch.randn(1, 64, num_v_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    grad_state = torch.randn(2, num_v_heads, head_dim, head_dim, device="cuda", dtype=torch.float32)

    def run_eager_reference():
        q, k, v, g, beta, h0 = make_grad_leaves(q_base, k_base, v_base, g_base, beta_base, h0_base)
        q_in = q.repeat_interleave(group_size, dim=2) if group_size > 1 else q
        k_in = k.repeat_interleave(group_size, dim=2) if group_size > 1 else k
        bounds = cu_seqlens.tolist()
        seg_outs = []
        seg_states = []
        for seg_idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            seg_out, seg_state = eager(
                q_in[:, start:end],
                k_in[:, start:end],
                v[:, start:end],
                g[:, start:end],
                beta[:, start:end],
                h0[seg_idx : seg_idx + 1],
                None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            seg_outs.append(seg_out)
            seg_states.append(seg_state)
        out = torch.cat(seg_outs, dim=1)
        final_state = torch.cat(seg_states, dim=0)
        loss = (out * grad_out).sum() + (final_state.float() * grad_state).sum()
        loss.backward()
        return out, final_state, (q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad)

    def run_case(wrapper, *, expand_qk: bool):
        q, k, v, g, beta, h0 = make_grad_leaves(q_base, k_base, v_base, g_base, beta_base, h0_base)
        q_in = q.repeat_interleave(group_size, dim=2) if expand_qk and group_size > 1 else q
        k_in = k.repeat_interleave(group_size, dim=2) if expand_qk and group_size > 1 else k
        out, final_state = wrapper(
            q_in,
            k_in,
            v,
            g,
            beta,
            h0,
            cu_seqlens,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        loss = (out * grad_out).sum() + (final_state.float() * grad_state).sum()
        loss.backward()
        return out, final_state, (q.grad, k.grad, v.grad, g.grad, beta.grad, h0.grad)

    ref_out, ref_state, ref_grads = run_eager_reference()
    grouped_out, grouped_state, grouped_grads = run_case(other, expand_qk=False)

    torch.testing.assert_close(grouped_out, ref_out, atol=GDN_CHUNK_ATOL, rtol=GDN_CHUNK_RTOL)
    torch.testing.assert_close(grouped_state.float(), ref_state.float(), atol=GDN_CHUNK_ATOL, rtol=GDN_CHUNK_RTOL)
    for actual_grad, expected_grad in zip(grouped_grads, ref_grads, strict=True):
        torch.testing.assert_close(
            actual_grad.float(),
            expected_grad.float(),
            atol=GDN_CHUNK_GRAD_ATOL,
            rtol=GDN_CHUNK_GRAD_RTOL,
        )

    if group_size > 1:
        expanded_out, expanded_state, expanded_grads = run_case(other, expand_qk=True)
        torch.testing.assert_close(grouped_out, expanded_out, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(grouped_state, expanded_state, atol=1e-3, rtol=1e-3)
        for actual_grad, expected_grad in zip(grouped_grads, expanded_grads, strict=True):
            torch.testing.assert_close(actual_grad.float(), expected_grad.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "module_path",
    (
        "veomni.ops.kernels.gated_delta_rule.vendor.triton.chunk_scaled_dot_kkt",
        "veomni.ops.kernels.gated_delta_rule.vendor.triton_core.chunk_scaled_dot_kkt",
    ),
)
def test_chunk_scaled_dot_kkt_fwd_requires_g_and_beta(module_path: str) -> None:
    """Pin the vendor signature without importing Triton driver helpers."""
    source_path = Path(__file__).resolve().parents[3].joinpath(*module_path.split(".")).with_suffix(".py")
    source = source_path.read_text(encoding="utf-8")
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "chunk_scaled_dot_kkt_fwd"
    )
    positional = function.args.args
    defaults = [None] * (len(positional) - len(function.args.defaults)) + list(function.args.defaults)
    by_name = {arg.arg: default for arg, default in zip(positional, defaults, strict=True)}
    assert by_name["g"] is None
    assert by_name["beta"] is None
    assert "requires g and beta" in source


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_convolution_boundary_cache_inference_to_training():
    """Inference warmup cannot cache tensors that autograd refuses to save."""
    from veomni.ops.kernels.gated_delta_rule.causal_conv1d.standard.triton import _cached_boundary_tensor

    _cached_boundary_tensor.cache_clear()
    with torch.inference_mode():
        warm = _cached_boundary_tensor((0, 17, 64), torch.int64, "cpu", 0)
    actual = _cached_boundary_tensor((0, 17, 64), torch.int64, "cpu", 0)
    assert actual is warm
    assert not actual.is_inference()

    class SaveBoundaries(torch.autograd.Function):
        """Exercise the integer saved-tensor contract used by the registry."""

        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(actual)
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            assert torch.equal(ctx.saved_tensors[0], actual)
            return grad

    value = torch.ones(1, requires_grad=True)
    SaveBoundaries.apply(value).sum().backward()
    assert value.grad.item() == 1
    _cached_boundary_tensor.cache_clear()


def _native_convolution_launch_plan(context):
    if context.capabilities.backend != "npu":
        # A non-NPU runner needs no accelerator to skip, or to fail explicitly.
        return LaunchSpec(device="cpu")
    return LaunchSpec(nproc=1)


@pytest.mark.launch_plan(provider=_native_convolution_launch_plan)
def test_causal_conv1d_npu_boundary_cache_inference_to_training():
    """A real NPU cache hit after inference must remain usable by backward."""
    explicitly_required = os.environ.get("VEOMNI_REQUIRE_NPU_TESTS") == "1"
    if not os.environ.get("VEOMNI_CI_CAPABILITIES") and get_device_type() == "mlu":
        if explicitly_required:
            pytest.fail("NPU CI or an explicit NPU test requires an available NPU")
        pytest.skip("causal_conv1d npu needs torch_npu")
    backend = runner_capabilities().backend
    require_npu = explicitly_required or (bool(os.environ.get("VEOMNI_CI_CAPABILITIES")) and backend == "npu")
    available = backend == "npu" and IS_NPU_AVAILABLE and torch.npu.is_available()
    if not available:
        if require_npu:
            pytest.fail("NPU CI or an explicit NPU test requires an available NPU")
        pytest.skip("causal_conv1d npu needs torch_npu")
    try:
        _require_npu_gdr_dependencies()
    except pytest.skip.Exception as exc:
        if require_npu:
            pytest.fail(f"NPU causal convolution dependencies are missing: {exc}")
        raise

    from veomni.ops.kernels.gated_delta_rule.causal_conv1d.standard.triton import (
        _cached_boundary_tensor,
        _stage_boundaries,
    )

    eager = resolve_op("causal_conv1d", "standard", "eager").wrapper
    native = resolve_op("causal_conv1d", "standard", "triton").wrapper
    torch.manual_seed(137)
    x = torch.randn(1, 64, 256, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(256, 4, device="npu", dtype=torch.bfloat16)
    bias = torch.randn(256, device="npu", dtype=torch.bfloat16)
    boundaries = torch.tensor([0, 17, 64], dtype=torch.int32)

    _cached_boundary_tensor.cache_clear()
    try:
        with torch.inference_mode():
            native(x, weight, bias, activation="silu", cu_seqlens=boundaries)
        assert _cached_boundary_tensor.cache_info().misses == 1
        staged = _stage_boundaries(boundaries, x.device)
        assert staged.device == x.device and not staged.is_inference()

        x_native, weight_native, bias_native = make_grad_leaves(x, weight, bias)
        actual = native(x_native, weight_native, bias_native, activation="silu", cu_seqlens=boundaries)
        assert _cached_boundary_tensor.cache_info().hits >= 2

        x_ref, weight_ref, bias_ref = make_grad_leaves(*(tensor.cpu().double() for tensor in (x, weight, bias)))
        expected = torch.cat(
            [eager(part, weight_ref, bias_ref, activation="silu") for part in x_ref.split((17, 47), dim=1)], dim=1
        )
        torch.testing.assert_close(actual.float().cpu(), expected.float(), atol=GDN_NPU_ATOL, rtol=GDN_NPU_RTOL)
        grad_output = torch.randn_like(actual)
        actual.backward(grad_output)
        expected.backward(grad_output.cpu().double())
        for got, ref in zip((x_native, weight_native, bias_native), (x_ref, weight_ref, bias_ref), strict=True):
            torch.testing.assert_close(
                got.grad.float().cpu(), ref.grad.float(), atol=GDN_FUSED_GRAD_ATOL, rtol=GDN_FUSED_GRAD_RTOL
            )

        misses = _cached_boundary_tensor.cache_info().misses
        boundaries[1] = 23  # Mutate the same CPU tensor object, not just its identity.
        changed = _stage_boundaries(boundaries, x.device)
        assert _cached_boundary_tensor.cache_info().misses == misses + 1
        assert changed is not staged
        torch.testing.assert_close(changed.cpu(), torch.tensor([0, 23, 64], dtype=boundaries.dtype), rtol=0, atol=0)
        torch.testing.assert_close(staged.cpu(), torch.tensor([0, 17, 64], dtype=boundaries.dtype), rtol=0, atol=0)
    finally:
        _cached_boundary_tensor.cache_clear()


def test_fla_npu_accepts_grouped_value_heads(
    monkeypatch: pytest.MonkeyPatch,
    _stub_npu_input_guard: None,
) -> None:
    """Hk < Hv must reach the AscendC kernel and grads keep the input heads."""
    module = import_module("veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard.fla_npu")
    seen: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def fake_chunk_fwd(query, key, value, g, beta, scale, *args):
        del beta, args
        seen.append(("forward", tuple(query.shape), tuple(key.shape), tuple(value.shape)))
        return g, value.transpose(1, 2).contiguous(), query.new_empty(0), None

    def fake_chunk_bwd(query, key, value, g, beta, a, scale, initial_state, grad_output, *args):
        del a, initial_state, grad_output, args
        seen.append(("backward", tuple(query.shape), tuple(key.shape), tuple(value.shape)))
        return (
            torch.zeros_like(query),
            torch.zeros_like(key),
            torch.zeros_like(value),
            torch.zeros_like(beta),
            torch.zeros_like(g),
        )

    monkeypatch.setattr(module, "_chunk_fwd", fake_chunk_fwd)
    monkeypatch.setattr(module, "_chunk_bwd", fake_chunk_bwd)

    torch.manual_seed(0)
    batch, seq, key_heads, value_heads, head_dim = 1, 4, 2, 6, 128
    query = torch.randn(batch, seq, key_heads, head_dim, dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(batch, seq, key_heads, head_dim, dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn(batch, seq, value_heads, head_dim, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(batch, seq, value_heads, dtype=torch.float32, requires_grad=True)
    beta = torch.randn(batch, seq, value_heads, dtype=torch.bfloat16, requires_grad=True)

    entry = OpEntry(
        "test_fla_npu_grouped_value_heads",
        "standard",
        "fla_npu",
        module.forward,
        module.backward,
        description="Test grouped value heads",
    )
    output, _final_state = entry.wrapper(query, key, value, g, beta, use_qk_l2norm_in_kernel=True)
    assert tuple(output.shape) == (batch, seq, value_heads, head_dim)
    output.float().square().sum().backward()

    assert tuple(query.grad.shape) == (batch, seq, key_heads, head_dim)
    assert tuple(key.grad.shape) == (batch, seq, key_heads, head_dim)
    assert tuple(value.grad.shape) == (batch, seq, value_heads, head_dim)
    assert tuple(g.grad.shape) == (batch, seq, value_heads)
    assert tuple(beta.grad.shape) == (batch, seq, value_heads)
    expected = (
        (batch, key_heads, seq, head_dim),
        (batch, key_heads, seq, head_dim),
        (batch, value_heads, seq, head_dim),
    )
    assert seen == [("forward", *expected), ("backward", *expected)]


def test_fla_npu_rejects_value_head_ratio_above_four(_stub_npu_input_guard: None) -> None:
    """Hv/Hk above the composite backward's [1, 4] domain must be refused."""
    module = import_module("veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard.fla_npu")

    batch, seq, key_heads, value_heads, head_dim = 1, 4, 1, 5, 128
    query = torch.randn(batch, seq, key_heads, head_dim, dtype=torch.bfloat16)
    key = torch.randn(batch, seq, key_heads, head_dim, dtype=torch.bfloat16)
    value = torch.randn(batch, seq, value_heads, head_dim, dtype=torch.bfloat16)
    g = torch.randn(batch, seq, value_heads, dtype=torch.float32)
    beta = torch.randn(batch, seq, value_heads, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="1-4x the q/k head count"):
        module.forward(query, key, value, g, beta)


def test_fla_npu_chunk_table_cache_spans_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The host chunk table is built once per distinct boundary list."""
    module = import_module("veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard.fla_npu")
    module._chunk_indices_table.cache_clear()

    built: list[tuple[int, ...]] = []
    original = module._prepare_chunk_indices_list

    def counting(cu_seqlens, chunk_size):
        built.append(tuple(int(x) for x in cu_seqlens))
        return original(cu_seqlens, chunk_size)

    monkeypatch.setattr(module, "_prepare_chunk_indices_list", counting)

    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    expected = original([0, 3, 6], 64)
    for _ in range(3):
        _, _, _, tables = module._ensure_varlen_metadata(None, cu_seqlens, 64)
        assert tables["64"] == expected

    assert built == [(0, 3, 6)]


def _require_fla_npu() -> None:
    """Skip unless the optional AscendC fla_npu package and an NPU exist."""
    if not IS_NPU_AVAILABLE:
        pytest.skip("fla_npu needs an Ascend NPU")
    try:
        import fla_npu  # noqa: F401
    except Exception as error:  # pragma: no cover - optional dependency
        pytest.skip(f"fla_npu is unavailable: {error}")


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(("key_heads", "value_heads"), [(2, 2), (2, 4), (2, 6), (2, 10)])
def test_fla_npu_grouped_value_heads_match_expanded_reference(packed: bool, key_heads: int, value_heads: int) -> None:
    """Grouped q/k heads must match the explicit-expansion reference kernel.

    ``(2, 4)`` is the ratio-2 layout Qwen3.5 and Qwen4-Exp use by default;
    ``(2, 6)`` keeps a non-power-of-two ratio inside the documented domain.
    ``(2, 10)`` verifies the explicitly expanded fallback above that domain.
    """
    _require_fla_npu()
    grouped_op = resolve_op("chunk_gated_delta_rule", "standard", "fla_npu").wrapper
    eager = resolve_op("chunk_gated_delta_rule", "standard", "eager").wrapper

    torch.manual_seed(0)
    head_dim = 128
    ratio = value_heads // key_heads
    lengths = (128, 96, 160)
    total = sum(lengths)
    device = torch.device("npu")

    base = (
        torch.randn(1, total, key_heads, head_dim, dtype=torch.bfloat16, device=device),
        torch.randn(1, total, key_heads, head_dim, dtype=torch.bfloat16, device=device),
        torch.randn(1, total, value_heads, head_dim, dtype=torch.bfloat16, device=device),
        -torch.rand(1, total, value_heads, dtype=torch.float32, device=device) * 0.5,
        torch.rand(1, total, value_heads, dtype=torch.bfloat16, device=device),
    )
    cu_seqlens = None
    if packed:
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)

    query_g, key_g, value_g, g_g, beta_g = make_grad_leaves(*base)
    query_r, key_r, value_r, g_r, beta_r = make_grad_leaves(*base)

    actual_query = query_g.repeat_interleave(ratio, dim=2) if ratio > 4 else query_g
    actual_key = key_g.repeat_interleave(ratio, dim=2) if ratio > 4 else key_g
    grouped_out, _ = grouped_op(
        actual_query,
        actual_key,
        value_g,
        g_g,
        beta_g,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    # The eager reference rejects varlen inputs. Replay it segment by segment
    # when the input is packed, and as one continuous sequence otherwise, so the
    # recurrent state resets at exactly the same boundaries as the kernel.
    expanded_query = query_r.repeat_interleave(ratio, dim=2)
    expanded_key = key_r.repeat_interleave(ratio, dim=2)
    reference_lengths = lengths if packed else (total,)
    pieces = []
    start = 0
    for length in reference_lengths:
        end = start + length
        piece, _ = eager(
            expanded_query[:, start:end],
            expanded_key[:, start:end],
            value_r[:, start:end],
            g_r[:, start:end],
            beta_r[:, start:end],
            use_qk_l2norm_in_kernel=True,
        )
        pieces.append(piece)
        start = end
    reference_out = torch.cat(pieces, dim=1)

    torch.testing.assert_close(
        grouped_out.float(),
        reference_out.float(),
        atol=GDN_NPU_ATOL,
        rtol=GDN_NPU_RTOL,
        msg="grouped value-head output does not match the expanded reference",
    )

    grad_output = torch.randn_like(grouped_out)
    grouped_out.backward(grad_output)
    reference_out.backward(grad_output)

    for name, actual, expected in (
        ("q", query_g.grad, query_r.grad),
        ("k", key_g.grad, key_r.grad),
        ("v", value_g.grad, value_r.grad),
        ("g", g_g.grad, g_r.grad),
        ("beta", beta_g.grad, beta_r.grad),
    ):
        assert actual is not None, f"{name} has no grouped gradient"
        assert expected is not None, f"{name} has no reference gradient"
        torch.testing.assert_close(
            actual.float(),
            expected.float(),
            atol=GDN_CHUNK_GRAD_ATOL,
            rtol=GDN_CHUNK_GRAD_RTOL,
            msg=f"{name} gradient does not match the expanded reference",
        )


def test_fla_npu_packed_backward_reuses_original_cu_seqlens(
    monkeypatch: pytest.MonkeyPatch,
    _stub_npu_input_guard: None,
) -> None:
    """Backward receives the original host boundaries used by forward."""
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as module

    observed: dict[str, Tensor] = {}

    def fake_chunk_fwd(query, key, value, g, beta, scale, initial_state, output_final_state, cu_seqlens, *args):
        del key, value, beta, scale, initial_state, output_final_state, args
        observed["forward"] = cu_seqlens
        return g, query.transpose(1, 2).contiguous(), query.new_empty(0), None

    def fake_chunk_bwd(query, key, value, g, beta, a, scale, initial_state, grad_output, cu_seqlens, *args):
        del a, scale, initial_state, args
        observed["backward"] = cu_seqlens
        grad_output = grad_output.transpose(1, 2).contiguous()
        return (
            grad_output,
            torch.zeros_like(key),
            torch.zeros_like(value),
            torch.zeros_like(beta),
            torch.zeros_like(g),
        )

    monkeypatch.setattr(module, "_chunk_fwd", fake_chunk_fwd)
    monkeypatch.setattr(module, "_chunk_bwd", fake_chunk_bwd)

    device = torch.device("cuda" if IS_CUDA_AVAILABLE else "cpu")
    shape = (1, 4, 2, 8)
    query = torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(shape, device=device, dtype=torch.bfloat16)
    value = torch.randn(shape, device=device, dtype=torch.bfloat16)
    g = torch.randn(shape[:3], device=device, dtype=torch.float32)
    beta = torch.randn(shape[:3], device=device, dtype=torch.bfloat16)
    original_cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)
    entry = OpEntry(
        "test_chunk_gdr",
        "standard",
        "fla_npu",
        module.forward,
        module.backward,
        description="Test AscendC packed metadata lifetime",
    )

    output, _final_state = entry.wrapper(query, key, value, g, beta, cu_seqlens=original_cu_seqlens)
    output.sum().backward()

    forward_cu_seqlens = observed["forward"]
    backward_cu_seqlens = observed["backward"]
    assert forward_cu_seqlens.device == original_cu_seqlens.device
    assert forward_cu_seqlens.dtype == original_cu_seqlens.dtype
    assert backward_cu_seqlens.device == original_cu_seqlens.device
    assert backward_cu_seqlens.dtype == original_cu_seqlens.dtype
    assert backward_cu_seqlens.data_ptr() == forward_cu_seqlens.data_ptr()
    assert original_cu_seqlens.device.type == "cpu"
    assert original_cu_seqlens.dtype == torch.int32


@pytest.mark.parametrize(
    "lengths,chunk_size,num_heads",
    [
        ([128, 256], 64, 4),
        ([64, 128, 32], 64, 8),
    ],
)
def test_precompute_varlen_metadata_matches_ensure(
    lengths: list[int],
    chunk_size: int,
    num_heads: int,
) -> None:
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as m

    cu_seqlens = torch.cumsum(torch.tensor((0,) + tuple(lengths), dtype=torch.long), dim=0)
    cu_seqlens_list, chunk_indices, chunk_indices_list = m.precompute_varlen_metadata(
        cu_seqlens=cu_seqlens,
        num_heads=num_heads,
        chunk_size=chunk_size,
    )
    g = torch.zeros(1, sum(lengths), num_heads)
    _, ref_list, ref_tensor, ref_list_dict = m._ensure_varlen_metadata(
        g, cu_seqlens, chunk_size, cu_seqlens_list, chunk_indices, chunk_indices_list
    )
    _, default_list, _, default_tables = m._ensure_varlen_metadata(g, cu_seqlens, chunk_size)
    assert default_list == ref_list
    assert default_tables[str(chunk_size)] == chunk_indices_list[str(chunk_size)]

    assert cu_seqlens_list == ref_list
    assert set(chunk_indices) == set(ref_tensor)
    assert set(chunk_indices_list) == set(ref_list_dict)
    for key, pre_t in chunk_indices.items():
        ref_t = ref_tensor[key]
        if pre_t is None:
            assert ref_t is None
        else:
            assert ref_t is not None
            assert pre_t.tolist() == ref_t.tolist()
    for key, pre_l in chunk_indices_list.items():
        assert pre_l == ref_list_dict[key]


def test_ensure_varlen_metadata_reuses_precomputed_tables() -> None:
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as m

    cu_seqlens = torch.cumsum(torch.tensor((0, 64, 192), dtype=torch.long), dim=0)
    num_heads = 4
    g = torch.zeros(1, 192, num_heads)
    cu_seqlens_list, chunk_indices, chunk_indices_list = m.precompute_varlen_metadata(
        cu_seqlens=cu_seqlens,
        num_heads=num_heads,
    )
    _, got_list, got_tensor, got_list_dict = m._ensure_varlen_metadata(
        g,
        cu_seqlens,
        64,
        cu_seqlens_list=cu_seqlens_list,
        chunk_indices=chunk_indices,
        chunk_indices_list=chunk_indices_list,
    )
    assert got_list == cu_seqlens_list
    for key, tensor in chunk_indices.items():
        if tensor is None:
            assert got_tensor[key] is None
        else:
            assert got_tensor[key] is tensor
    for key, values in chunk_indices_list.items():
        assert got_list_dict[key] == values


@pytest.mark.parametrize(
    ("cu_seqlens", "expected"),
    (
        ([0, 0, 64], [[1, 0]]),
        ([0, 64, 64, 128], [[0, 0], [2, 0]]),
        ([0, 0, 0], []),
        ([0, 128], [[0, 0], [0, 1]]),
    ),
)
def test_prepare_chunk_indices_keeps_original_sequence_ids(cu_seqlens: list[int], expected: list[list[int]]) -> None:
    """Empty sequences emit no rows, but later IDs are not compacted."""
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as m

    boundaries = torch.tensor(cu_seqlens, dtype=torch.long)
    tensor_rows = m._prepare_chunk_indices(boundaries, chunk_size=64)
    list_rows = m._prepare_chunk_indices_list(cu_seqlens, chunk_size=64)
    assert tensor_rows.tolist() == expected
    assert list_rows == [item for row in expected for item in row]


def test_fla_npu_rejects_trainable_initial_state(
    monkeypatch: pytest.MonkeyPatch,
    _stub_npu_input_guard: None,
) -> None:
    """Function.forward disables grad, so the check must use requires_grad."""
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as module

    def unexpected_kernel(*args, **kwargs):
        pytest.fail("trainable initial_state reached the AscendC kernel")

    monkeypatch.setattr(module, "_chunk_fwd", unexpected_kernel)
    shape = (1, 4, 2, 8)
    query = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(shape[:3], dtype=torch.float32, requires_grad=True)
    beta = torch.randn(shape[:3], dtype=torch.bfloat16, requires_grad=True)
    initial_state = torch.randn(1, 2, 8, 8, dtype=torch.bfloat16, requires_grad=True)
    entry = OpEntry(
        "test_chunk_gdr_h0",
        "standard",
        "fla_npu",
        module.forward,
        module.backward,
        description="Test trainable initial_state reject",
    )
    with pytest.raises(NotImplementedError, match="cannot differentiate initial_state"):
        entry.wrapper(query, key, value, g, beta, initial_state=initial_state)


def test_fla_npu_rejects_final_state_when_inputs_require_grad(
    monkeypatch: pytest.MonkeyPatch,
    _stub_npu_input_guard: None,
) -> None:
    """A final-state-only loss cannot silently drop dht and keep Q/K/V grads."""
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as module

    def unexpected_kernel(*args, **kwargs):
        pytest.fail("output_final_state reached the AscendC kernel")

    monkeypatch.setattr(module, "_chunk_fwd", unexpected_kernel)
    shape = (1, 4, 2, 8)
    query = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(shape[:3], dtype=torch.float32, requires_grad=True)
    beta = torch.randn(shape[:3], dtype=torch.bfloat16, requires_grad=True)
    entry = OpEntry(
        "test_chunk_gdr_dht",
        "standard",
        "fla_npu",
        module.forward,
        module.backward,
        description="Test trainable final-state reject",
    )
    with pytest.raises(NotImplementedError, match="cannot differentiate the final state"):
        entry.wrapper(query, key, value, g, beta, output_final_state=True)


def test_fla_npu_missing_fla_npu_raises_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu as m

    real_import = builtins.__import__

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "fla_npu" or name.startswith("fla_npu."):
            raise ModuleNotFoundError("No module named 'fla_npu'", name="fla_npu")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _import)

    with pytest.raises(RuntimeError, match="fla_npu"):
        m._get_gdn_ops()


def test_fla_npu_as_int_list_caches_tensor_conversion_across_layers():
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu

    fla_npu._HOST_CU_SEQLENS_LIST_CACHE.clear()

    class _TrackedTensor(torch.Tensor):
        tolist_calls = 0

        def tolist(self):
            type(self).tolist_calls += 1
            return super().tolist()

    cu = torch.tensor([0, 4, 10], dtype=torch.int32).as_subclass(_TrackedTensor)
    first = fla_npu._as_int_list(cu)
    second = fla_npu._as_int_list(cu)
    assert first == [0, 4, 10]
    assert second == [0, 4, 10]
    assert _TrackedTensor.tolist_calls == 1

    # In-place mutation increments tensor._version and forces a refresh.
    cu[1] = 5
    third = fla_npu._as_int_list(cu)
    assert third == [0, 5, 10]
    assert _TrackedTensor.tolist_calls == 2
    fla_npu._HOST_CU_SEQLENS_LIST_CACHE.clear()


def test_fla_npu_as_int_list_accepts_inference_tensors():
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla_npu

    fla_npu._HOST_CU_SEQLENS_LIST_CACHE.clear()
    with torch.inference_mode():
        cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    assert cu.is_inference()
    assert fla_npu._as_int_list(cu) == [0, 4, 10]
    assert fla_npu._as_int_list(cu) == [0, 4, 10]
    fla_npu._HOST_CU_SEQLENS_LIST_CACHE.clear()


@pytest.mark.parametrize("dispatch_enabled", [True, False])
def test_fla_gdn_preserves_native_backend(monkeypatch, dispatch_enabled):
    """Explicit FLA selection must bypass upstream dispatch and keep autograd."""
    from functools import wraps

    fla_gdn = pytest.importorskip("fla.ops.gated_delta_rule")
    from veomni.ops.kernels.gated_delta_rule.chunk_gated_delta_rule.standard import fla as chunk_fla

    def native(
        query, key, value, *, g, beta, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel, cu_seqlens
    ):
        assert not torch.compiler.is_compiling()
        return query.square(), None

    entrypoint = torch.compiler.disable(native)
    if dispatch_enabled:

        @wraps(entrypoint)
        def dispatch(*args, **kwargs):
            raise AssertionError("Explicit FLA selection reached external backend dispatch")

        entrypoint = torch.compiler.disable(dispatch)

    monkeypatch.setattr(fla_gdn, "chunk_gated_delta_rule", entrypoint)

    @torch.compile(backend="eager")
    def run(q):
        out, _ = chunk_fla.wrapper(q, q, q, q, q)
        return out + 1

    q = torch.tensor([2.0, 3.0], requires_grad=True)
    out = run(q)
    torch.testing.assert_close(out, torch.tensor([5.0, 10.0]))
    out.sum().backward()
    torch.testing.assert_close(q.grad, 2 * q.detach())
