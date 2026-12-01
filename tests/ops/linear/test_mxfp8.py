# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Forward and backward numerical contract for the functional MXFP8 projection."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OpsSelection, VeomniOp
from veomni.ops.torchao import torchao_mxfp8_linear
from veomni.utils import device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _rounded(operand):
    # Independent E4M3 round trip. Round the block scale up to a power of two
    # so that its largest magnitude fits in the E4M3 range.
    blocks = operand.float().reshape(-1, 32)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > 0, (peak / 448).log2().ceil().exp2(), 1.0)
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(operand).bfloat16()


def _reference(x, weight, bias, dy):
    x_rows, dy_rows = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
    pad = (-x_rows.shape[0]) % 32
    xp, gp = F.pad(x_rows, (0, 0, 0, pad)), F.pad(dy_rows, (0, 0, 0, pad))
    output = (_rounded(xp) @ _rounded(weight).T)[: x_rows.shape[0]].reshape_as(dy) + bias.bfloat16()
    dx = (_rounded(gp) @ _rounded(weight.T).T)[: x_rows.shape[0]].reshape_as(x).to(x.dtype)
    dw = (_rounded(gp.T) @ _rounded(xp.T).T).to(weight.dtype)
    return output, dx, dw, dy_rows.sum(0).to(bias.dtype)


def _check_projection(tokens, weight_dtype, target_device, *, emulated, autocast_dtype=None):
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(1, tokens, 64, dtype=torch.float32, generator=generator)
    weight = torch.randn(128, 64, dtype=weight_dtype, generator=generator)
    bias = torch.randn(128, generator=generator)
    dy = torch.randn(1, tokens, 128, dtype=torch.bfloat16, generator=generator)
    expected = _reference(x.bfloat16() if autocast_dtype else x, weight, bias, dy)

    layer = torch.nn.Linear(64, 128, device="meta")
    layer.weight = torch.nn.Parameter(weight.to(target_device))
    layer.bias = torch.nn.Parameter(bias.to(target_device))
    x = x.to(target_device).requires_grad_()
    selection = OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": emulated})
    op = VeomniOp("linear", "standard", selection)
    with torch.autocast(x.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        output = op(layer, x)
    assert output.dtype == (autocast_dtype or x.dtype)
    output.backward(dy.to(target_device))
    for actual, reference in zip((output, x.grad, layer.weight.grad, layer.bias.grad), expected, strict=True):
        # Native and CPU emulated reductions may differ by one BF16 spacing.
        torch.testing.assert_close(
            actual.detach().cpu(),
            reference.to(actual.dtype),
            rtol=0 if emulated else torch.finfo(torch.bfloat16).eps,
            atol=0 if emulated else 1e-5,
        )


@pytest.mark.parametrize(
    ("tokens", "weight_dtype", "autocast_dtype"),
    [
        (1, torch.float32, torch.bfloat16),
        (3, torch.float32, torch.float16),
        (32, torch.bfloat16, None),
        (65, torch.float32, None),
    ],
)
def test_emulated_mxfp8_matches_independent_oracle(tokens, weight_dtype, autocast_dtype):
    pytest.importorskip("torchao")
    _check_projection(tokens, weight_dtype, "cpu", emulated=True, autocast_dtype=autocast_dtype)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize(("tokens", "autocast_dtype"), [(1, torch.float16), (33, None)])
def test_native_mxfp8_matches_independent_oracle(tokens, autocast_dtype):
    if not device.IS_CUDA_AVAILABLE or torch.version.hip is not None or device.get_gpu_compute_capability() < 100:
        pytest.skip("Requires native MXFP8 on NVIDIA SM100+.")
    pytest.importorskip("torchao")
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as trace:
        _check_projection(
            tokens, torch.float32, device.get_device_type(), emulated=False, autocast_dtype=autocast_dtype
        )
    token_block = ((tokens + 31) // 32) * 32
    assert [event.input_shapes[:2] for event in trace.events() if event.name == "aten::_scaled_mm"] == [
        [[tokens, 64], [64, 128]],
        [[tokens, 128], [128, 64]],
        [[128, token_block], [token_block, 64]],
    ]


def test_mxfp8_handles_empty_input():
    pytest.importorskip("torchao")
    weight = torch.randn(128, 64, requires_grad=True)
    bias = torch.randn(128, requires_grad=True)
    x = torch.empty(2, 0, 64, requires_grad=True)
    output = torchao_mxfp8_linear(x, weight, bias, emulated=True)
    assert output.dtype == torch.bfloat16 and output.shape == (2, 0, 128)
    output.sum().backward()
    for operand in (x, weight, bias):
        torch.testing.assert_close(operand.grad, torch.zeros_like(operand))


@pytest.mark.parametrize("grad_index", [0, 1], ids=["frozen-weight", "detached-input"])
def test_mxfp8_backward_computes_only_the_requested_gradient(grad_index):
    pytest.importorskip("torchao")
    operands = [
        torch.randn(2, 17, 64, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(128, 64, requires_grad=True),
    ]
    dy = torch.randn(2, 17, 128, dtype=torch.bfloat16)
    full_output = torchao_mxfp8_linear(*operands, emulated=True)
    expected = torch.autograd.grad(full_output, operands, dy)[grad_index]

    operands[1 - grad_index] = operands[1 - grad_index].detach()
    output = torchao_mxfp8_linear(*operands, emulated=True)
    with patch.object(torch, "mm", wraps=torch.mm) as mm:
        output.backward(dy)
    assert mm.call_count == 1
    torch.testing.assert_close(operands[grad_index].grad, expected, rtol=0, atol=0)


def test_mxfp8_aot_autograd_matches_eager(monkeypatch):
    pytest.importorskip("torchao")
    from veomni.ops import torchao as torchao_ops

    # The first compiled call must also pass the package-version check.
    monkeypatch.setattr(torchao_ops, "_CHECKED_MXFP8_DEVICES", set())
    compiled = torch.compile(torchao_mxfp8_linear, backend="aot_eager", fullgraph=True, dynamic=True)
    # Aligned and ragged token counts must reuse the symbolic training graph.
    for tokens, stance in ((65, "default"), (64, "fail_on_recompile")):
        x = torch.randn(tokens, 64, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(128, 64, requires_grad=True)
        dy = torch.randn(tokens, 128, dtype=torch.bfloat16)
        with torch.compiler.set_stance(stance):
            output = compiled(x, weight, emulated=True)
            grads = torch.autograd.grad(output, (x, weight), dy)
        expected = torchao_mxfp8_linear(x, weight, emulated=True)
        expected_grads = torch.autograd.grad(expected, (x, weight), dy)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(grads, expected_grads, rtol=0, atol=0)


def test_mxfp8_rejects_unsupported_shapes_and_device():
    x = torch.zeros(3, 64)
    with pytest.raises(ValueError, match="divisible by 32"):
        torchao_mxfp8_linear(x, torch.zeros(48, 64), emulated=True)
    with pytest.raises(ValueError, match="input features"):
        torchao_mxfp8_linear(x, torch.zeros(32, 32), emulated=True)
    pytest.importorskip("torchao")
    with pytest.raises(RuntimeError, match="SM100"):
        torchao_mxfp8_linear(x, torch.zeros(32, 64))
