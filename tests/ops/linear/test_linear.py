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

"""Tests for the ``linear`` operation family (``standard``)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OP_REGISTRY, OpsSelection, VeomniOp
from veomni.ops.kernels.linear._module import QUANTIZING_IMPLS
from veomni.ops.torchao import torchao_mxfp8_linear
from veomni.utils import device
from veomni.utils.import_utils import is_package_available


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_linear_registry_entries():
    assert OP_REGISTRY.list_registered("linear", "standard") == ["eager", "qat", "torchao", "deepgemm", "deepinfer"]
    assert OP_REGISTRY.list_registered("linear", "grouped") == ["eager", "qat", "deepgemm", "deepinfer"]
    assert OP_REGISTRY.default_impl("linear", "standard", device="cpu") == "eager"
    assert OP_REGISTRY.default_impl("linear", "grouped", device="cpu") == "eager"


def test_linear_eager_matches_f_linear():
    op = VeomniOp("linear", "standard", "eager")
    x = torch.randn(2, 3, 16)
    linear = torch.nn.Linear(16, 8)
    torch.testing.assert_close(op(linear, x), F.linear(x, linear.weight, linear.bias))

    no_bias = torch.nn.Linear(16, 8, bias=False)
    torch.testing.assert_close(op(no_bias, x), F.linear(x, no_bias.weight, None))


def test_linear_eager_backward_matches_f_linear():
    op = VeomniOp("linear", "standard", "eager")
    x = torch.randn(4, 16, requires_grad=True)
    linear = torch.nn.Linear(16, 8)
    w, b = linear.weight, linear.bias
    op(linear, x).sum().backward()

    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()
    F.linear(x_ref, w_ref, b_ref).sum().backward()

    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)
    torch.testing.assert_close(b.grad, b_ref.grad)


def test_linear_eager_handles_empty_input():
    op = VeomniOp("linear", "standard", "eager")
    x = torch.randn(0, 16)
    assert op(torch.nn.Linear(16, 8), x).shape == (0, 8)


def test_linear_qat_rows_use_backend_aware_quantizer_requirement():
    from veomni.ops.platform import GpuKernelRequirement, NpuKernelRequirement
    from veomni.ops.qat._hardware import FP8_QUANTIZER_REQUIREMENT

    for variant in ("standard", "grouped"):
        qat_rows = [row for row in OP_REGISTRY.list_entries("linear", variant) if row.impl == "qat"]
        cuda_entry = next(row for row in qat_rows if isinstance(row.requirement, GpuKernelRequirement))
        assert cuda_entry.requirement is FP8_QUANTIZER_REQUIREMENT
        assert cuda_entry.requires == ()

        npu_entry = next(row for row in qat_rows if isinstance(row.requirement, NpuKernelRequirement))
        assert npu_entry.requires == ("tilelang",)


def test_linear_qat_rows_reject_unsupported_rocm_architecture(monkeypatch):
    from veomni.ops.platform import GpuKernelRequirement
    from veomni.ops.qat import _hardware

    monkeypatch.setattr("veomni.ops.platform.gpu.IS_CUDA_AVAILABLE", True)
    monkeypatch.setattr("veomni.ops.platform.gpu.torch.version.hip", "6.0", raising=False)
    monkeypatch.setattr("veomni.ops.platform.gpu.get_rocm_gcn_arch", lambda: "gfx90a")
    monkeypatch.setattr(_hardware, "quantizer_backend", lambda device=None: "triton")
    monkeypatch.setattr(_hardware, "is_package_available", lambda package: package == "triton")
    entry = next(
        row
        for row in OP_REGISTRY.list_entries("linear", "standard")
        if row.impl == "qat" and isinstance(row.requirement, GpuKernelRequirement)
    )

    assert not entry.requirement.matches()

    monkeypatch.setattr("veomni.ops.platform.gpu.get_rocm_gcn_arch", lambda: "gfx942")
    assert entry.requirement.matches()


def test_a_wrapped_projection_falls_back_to_its_own_forward():
    """A wrapped projection keeps its base layer at ``base_layer`` and owns no ``weight``."""
    from torch import nn

    class Wrapped(nn.Module):
        """Stand-in for ``LoraLinear``: no ``weight`` attribute, own forward."""

        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(8, 4, bias=False)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return self.base_layer(x)

    module = Wrapped()
    x = torch.randn(2, 8)
    op = VeomniOp("linear", "standard", "eager")

    out = op(module, x)

    assert module.calls == 1
    # A real forward, not a reimplementation: the adapter's own math ran.
    torch.testing.assert_close(out, module.base_layer(x))


@pytest.mark.parametrize("quantizing_impl", sorted(QUANTIZING_IMPLS))
def test_a_quantizing_row_refuses_a_wrapped_projection(quantizing_impl):
    """Running the unquantized base layer would leave the config claiming QAT."""
    from torch import nn

    from veomni.ops.kernels.linear._module import resolve_projection

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(8, 4, bias=False)

        def forward(self, x):
            return self.base_layer(x)

    with pytest.raises(ValueError, match="cannot run on .Wrapped."):
        resolve_projection(quantizing_impl, Wrapped(), torch.randn(2, 8))


@pytest.mark.parametrize("quantizing_impl", sorted(QUANTIZING_IMPLS))
def test_a_quantizing_row_refuses_a_linear_subclass_projection(quantizing_impl):
    """An ``nn.Linear`` subclass (e.g. ``FSDPLinear`` from ``basic_modules``) runs extra work in forward."""
    from torch import nn

    from veomni.ops.kernels.linear._module import resolve_projection

    class _SubclassLinear(nn.Linear):
        def __init__(self):
            super().__init__(8, 4, bias=False)

        def forward(self, x):
            return super().forward(x)

    sub = _SubclassLinear()
    x = torch.randn(2, 8)
    with pytest.raises(ValueError, match="nn.Linear subclass"):
        resolve_projection(quantizing_impl, sub, x)

    # Non-quantizing rows still delegate to the subclass's own forward.
    weight, shortcut = resolve_projection("eager", sub, x)
    assert weight is None
    assert shortcut is not None


class _GroupedProjection(torch.nn.Linear):
    """The grouped layout ``DeepseekV4GroupedLinear`` owns: one flat weight, a bmm forward."""

    def __init__(self, in_per_group, out_features, n_groups):
        super().__init__(in_per_group, out_features, bias=False)
        self.n_groups = n_groups
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        input_shape = x.shape[:-2]
        w = self.weight.view(self.n_groups, -1, x.shape[-1]).transpose(1, 2)
        grouped = x.reshape(-1, self.n_groups, x.shape[-1]).transpose(0, 1)
        return torch.bmm(grouped, w).transpose(0, 1).reshape(*input_shape, self.n_groups, -1)


def test_the_grouped_row_calls_the_projection_module():
    """The row delegates to the module, so a per-module FSDP2 hook still runs.

    Driving ``bmm`` from ``linear.weight`` directly would skip the module's
    ``forward``; a projection listed in ``basic_modules`` is ``fully_shard``-wrapped
    on its own and unshards its weight in that hook.
    """
    n_groups, in_per_group, out_per_group = 2, 8, 4
    linear = _GroupedProjection(in_per_group, n_groups * out_per_group, n_groups)
    x = torch.randn(3, n_groups, in_per_group)

    out = VeomniOp("linear", "grouped", "eager")(linear, x)

    assert linear.calls == 1
    expected = torch.bmm(
        x.reshape(-1, n_groups, in_per_group).transpose(0, 1),
        linear.weight.view(n_groups, out_per_group, in_per_group).transpose(1, 2),
    ).transpose(0, 1)
    torch.testing.assert_close(out.reshape(-1, n_groups, out_per_group), expected)


def test_the_standard_eager_row_calls_the_projection_module():
    """Same reason as the grouped row: a ``basic_modules`` wrap unshards in ``forward``.

    Reading ``linear.weight`` here would bypass that hook and hand the row a
    sharded ``DTensor``.
    """
    from torch import nn

    class Probe(nn.Linear):
        def __init__(self):
            super().__init__(16, 8)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x)

    linear = Probe()
    x = torch.randn(2, 16)

    out = VeomniOp("linear", "standard", "eager")(linear, x)

    assert linear.calls == 1
    torch.testing.assert_close(out, F.linear(x, linear.weight, linear.bias))


_requires_torchao = pytest.mark.skipif(not is_package_available("torchao"), reason="torchao row needs torchao")


def _nvfp4_reference(x: torch.Tensor) -> torch.Tensor:
    """torchao's own 16-wide two-level NVFP4 round trip, computed without the row."""
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor, per_tensor_amax_to_scale

    x_2d = x.detach().reshape(-1, x.shape[-1])
    quantized = NVFP4Tensor.to_nvfp4(
        x_2d,
        block_size=16,
        per_tensor_scale=per_tensor_amax_to_scale(torch.max(torch.abs(x_2d))),
        is_swizzled_scales=False,
        use_triton_kernel=False,
    )
    return quantized.dequantize(x.dtype).reshape_as(x)


def test_linear_torchao_row_is_declared_with_torchao():
    """The row needs no specific hardware, only the optional package."""
    entries = {(entry.impl, entry.requires) for entry in OP_REGISTRY.list_entries("linear", "standard")}
    assert ("torchao", ("torchao",)) in entries
    assert "torchao" in QUANTIZING_IMPLS
    # ``standard`` only: a model that also binds ``grouped`` cannot select it.
    assert "torchao" not in OP_REGISTRY.list_registered("linear", "grouped")


@_requires_torchao
def test_linear_torchao_nvfp4_forward_and_backward_round_trip():
    """The row equals F.linear over torchao's NVFP4 round trip, with straight-through gradients."""
    from veomni.ops.torchao import NVFP4_BLOCK_SIZE, nvfp4_fake_quant

    assert NVFP4_BLOCK_SIZE == 16
    op = VeomniOp("linear", "standard", "torchao")
    torch.manual_seed(0)
    # 48 is a whole number of 16-wide groups: NVFP4 needs nothing wider.
    linear = torch.nn.Linear(48, 32).to(torch.bfloat16)
    x = torch.randn(2, 5, 48, dtype=torch.bfloat16, requires_grad=True)

    ref_x = _nvfp4_reference(x)
    torch.testing.assert_close(nvfp4_fake_quant(x.detach()), ref_x, rtol=0, atol=0)

    out = op(linear, x)
    expected = F.linear(ref_x, _nvfp4_reference(linear.weight), linear.bias.detach())
    torch.testing.assert_close(out, expected)
    assert not torch.equal(out, linear(x))

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert linear.weight.grad is not None and torch.isfinite(linear.weight.grad).all()
    torch.testing.assert_close(linear.bias.grad, torch.full_like(linear.bias.grad, 10.0))


@_requires_torchao
def test_linear_torchao_nvfp4_validates_its_operands():
    """16-wide groups only, BF16/FP32 only, and no partial group."""
    from veomni.ops.torchao import nvfp4_fake_quant

    op = VeomniOp("linear", "standard", "torchao")
    with pytest.raises(ValueError, match="divisible by block_size 16"):
        op(torch.nn.Linear(24, 16, bias=False).to(torch.bfloat16), torch.randn(2, 24, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="requires block_size=16"):
        nvfp4_fake_quant(torch.randn(2, 32, dtype=torch.bfloat16), block_size=32)
    with pytest.raises(TypeError, match="bfloat16 or float32"):
        op(torch.nn.Linear(16, 16, bias=False).to(torch.float16), torch.randn(2, 16, dtype=torch.float16))
    # An all-zero operand dequantizes to zeros instead of 0/0 NaNs.
    zeros = torch.zeros(3, 32, dtype=torch.bfloat16)
    torch.testing.assert_close(nvfp4_fake_quant(zeros), zeros, rtol=0, atol=0)


@_requires_torchao
def test_linear_torchao_nvfp4_handles_empty_input():
    """A zero-token micro-batch keeps its shape and yields zero weight gradients."""
    op = VeomniOp("linear", "standard", "torchao")
    linear = torch.nn.Linear(16, 8).to(torch.bfloat16)
    x = torch.randn(0, 16, dtype=torch.bfloat16, requires_grad=True)

    out = op(linear, x)
    assert out.shape == (0, 8)
    out.sum().backward()
    torch.testing.assert_close(linear.weight.grad, torch.zeros_like(linear.weight))


def test_linear_torchao_fp8_validates_arguments_and_dispatches(monkeypatch):
    """``torchao`` with ``dtype='fp8'`` validates recipe/block_size and forwards to ``torchao_fp8_linear``."""
    from veomni.ops.kernels.linear.standard import torchao as linear_torchao

    linear = torch.nn.Linear(32, 16)
    x = torch.randn(2, 32)

    with pytest.raises(ValueError, match="does not accept block_size"):
        linear_torchao.wrapper(linear, x, dtype="fp8", block_size=16)
    with pytest.raises(ValueError, match="block_size=32"):
        linear_torchao.wrapper(linear, x, dtype="mxfp8", block_size=16)
    with pytest.raises(ValueError, match="recipe is only valid"):
        linear_torchao.wrapper(linear, x, dtype="mxfp8", recipe="rowwise")
    with pytest.raises(ValueError, match="float8 recipe"):
        linear_torchao.wrapper(linear, x, dtype="fp8", recipe="invalid")
    with pytest.raises(ValueError, match="recipe is only valid for dtype='fp8'"):
        linear_torchao.wrapper(linear, x, dtype="nvfp4", recipe="rowwise")
    with pytest.raises(NotImplementedError, match="native FP4"):
        linear_torchao.wrapper(linear, x, dtype="nvfp4", emulated=False)

    seen = []

    def fake_fp8(inp, weight, bias=None, *, recipe, emulated):
        seen.append((inp.shape, weight.shape, bias is not None, recipe, emulated))
        return F.linear(inp, weight, bias)

    monkeypatch.setattr(linear_torchao, "torchao_fp8_linear", fake_fp8)
    out = linear_torchao.wrapper(linear, x, dtype="fp8", recipe="rowwise")
    torch.testing.assert_close(out, linear(x))
    assert seen == [((2, 32), (16, 32), True, "rowwise", False)]

    out_emulated = linear_torchao.wrapper(linear, x, dtype="fp8", emulated=True)
    torch.testing.assert_close(out_emulated, linear(x))
    assert seen[-1] == ((2, 32), (16, 32), True, "tensorwise", True)


@_requires_torchao
@pytest.mark.parametrize(
    ("activation_dtype", "autocast"),
    [(torch.bfloat16, False), (torch.float32, False), (torch.float32, True)],
)
def test_linear_torchao_mxfp8_uses_plain_parameters(activation_dtype, autocast):
    """The selected row computes MXFP8 with the original FP32 weight and bias."""
    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 32)
    weight, bias = linear.weight, linear.bias
    x = torch.randn(2, 5, 64, dtype=activation_dtype, requires_grad=True)
    native = VeomniOp("linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8"}))
    with pytest.raises(RuntimeError, match="SM100"):
        native(linear, x)

    op = VeomniOp("linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": True}))
    output_dtype = torch.bfloat16 if autocast else activation_dtype
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = op(linear, x)
        primitive = torchao_mxfp8_linear(x, weight, bias, emulated=True)
    assert primitive.dtype == torch.bfloat16
    expected = primitive.to(output_dtype)
    assert linear.weight is weight and linear.bias is bias
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    for actual, reference in zip(
        torch.autograd.grad(out.sum(), (x, weight, bias)),
        torch.autograd.grad(expected.sum(), (x, weight, bias)),
        strict=True,
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def _mxfp8_roundtrip(operand):
    # Independent E4M3 round trip. Round the block scale up to a power of two
    # so that its largest magnitude fits in the E4M3 range.
    blocks = operand.float().reshape(-1, 32)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > 0, (peak / 448).log2().ceil().exp2(), 1.0)
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(operand).bfloat16()


def _mxfp8_reference(x, weight, bias, dy):
    x_rows, dy_rows = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
    pad = (-x_rows.shape[0]) % 32
    xp, gp = F.pad(x_rows, (0, 0, 0, pad)), F.pad(dy_rows, (0, 0, 0, pad))
    output = (_mxfp8_roundtrip(xp) @ _mxfp8_roundtrip(weight).T)[: x_rows.shape[0]].reshape_as(dy) + bias.bfloat16()
    dx = (_mxfp8_roundtrip(gp) @ _mxfp8_roundtrip(weight.T).T)[: x_rows.shape[0]].reshape_as(x).to(x.dtype)
    dw = (_mxfp8_roundtrip(gp.T) @ _mxfp8_roundtrip(xp.T).T).to(weight.dtype)
    return output, dx, dw, dy_rows.sum(0).to(bias.dtype)


def _check_mxfp8_projection(tokens, weight_dtype, target_device, *, emulated, autocast_dtype=None):
    generator = torch.Generator().manual_seed(31)
    x = torch.randn(1, tokens, 64, dtype=torch.float32, generator=generator)
    weight = torch.randn(128, 64, dtype=weight_dtype, generator=generator)
    bias = torch.randn(128, generator=generator)
    dy = torch.randn(1, tokens, 128, dtype=torch.bfloat16, generator=generator)
    expected = _mxfp8_reference(x.bfloat16() if autocast_dtype else x, weight, bias, dy)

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
    _check_mxfp8_projection(tokens, weight_dtype, "cpu", emulated=True, autocast_dtype=autocast_dtype)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize(("tokens", "autocast_dtype"), [(1, torch.float16), (33, None)])
def test_native_mxfp8_matches_independent_oracle(tokens, autocast_dtype):
    if not device.IS_CUDA_AVAILABLE or torch.version.hip is not None or device.get_gpu_compute_capability() < 100:
        pytest.skip("Requires native MXFP8 on NVIDIA SM100+.")
    pytest.importorskip("torchao")
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as trace:
        _check_mxfp8_projection(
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


@_requires_torchao
def test_linear_torchao_mxfp4_forward_and_backward_round_trip():
    """The ``torchao`` row with ``dtype='mxfp4'`` runs MXFP4 forward and STE backward on BF16 and FP32."""
    op = VeomniOp("linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp4"}))
    torch.manual_seed(0)
    for tensor_dtype in (torch.bfloat16, torch.float32):
        # 64 is a whole number of 32-wide MXFP4 groups.
        linear = torch.nn.Linear(64, 32).to(tensor_dtype)
        x = torch.randn(2, 5, 64, dtype=tensor_dtype, requires_grad=True)

        out = op(linear, x)
        assert out.shape == (2, 5, 32)
        assert out.dtype == tensor_dtype
        assert torch.isfinite(out).all()
        assert not torch.equal(out, linear(x))

        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert linear.weight.grad is not None and torch.isfinite(linear.weight.grad).all()
        torch.testing.assert_close(linear.bias.grad, torch.full_like(linear.bias.grad, 10.0))


def test_the_deepgemm_rows_declare_deep_gemm_on_sm90_or_sm100():
    """Read the registered metadata rather than resolving the handle.

    Whether resolution *fails* depends on the host this runs on, and this file also
    runs on GPU CI workers where the row legitimately resolves.
    """
    for variant in ("standard", "grouped"):
        entries = {entry.impl: entry for entry in OP_REGISTRY.list_entries("linear", variant)}
        assert "deepgemm" in entries, variant
        entry = entries["deepgemm"]
        assert entry.requires == ("deep_gemm", "triton"), variant
        # SM90 and SM100 named explicitly: SM89 has an E4M3 type but no DeepGEMM
        # kernel, so it must not satisfy this requirement.
        platforms = entry.requirement.platforms
        assert {(p.min_cc, p.max_cc) for p in platforms} == {(90, 90), (100, 100)}, variant


def test_the_deepgemm_row_refuses_a_linear_subclass_projection():
    """``resolve_projection`` refuses a subclass for a quantizing row, unchanged by this row.

    ``FSDPLinear`` from ``basic_modules`` unshards its weight inside ``forward``; a
    row that reads ``module.weight`` would get one rank's shard. The check lives in
    the shared resolver, so this asserts the new row inherits it rather than
    reimplementing it.
    """
    from torch import nn

    from veomni.ops.kernels.linear._module import resolve_projection

    class _Subclass(nn.Linear):
        pass

    with pytest.raises(ValueError, match="nn.Linear subclass"):
        resolve_projection("deepgemm", _Subclass(8, 4, bias=False), torch.randn(2, 8))


@pytest.mark.parametrize("block_size", [64, 256])
def test_the_deepgemm_rows_refuse_a_block_size_they_cannot_honor(block_size: int):
    """``deepgemm`` supports block_size in (32, 128) only."""
    from veomni.ops.kernels.linear import standard as linear_standard

    linear = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"block_size in \(32, 128\)"):
        linear_standard.deepgemm.wrapper(linear, torch.randn(2, 256, dtype=torch.bfloat16), block_size=block_size)


def test_linear_deepinfer_fail_fast_contracts():
    """``deepinfer`` requires pre-quantized FP8 weights and refuses autograd."""
    from torch import nn

    from veomni.ops.kernels.linear.grouped import deepinfer as grouped_deepinfer
    from veomni.ops.kernels.linear.standard import deepinfer as standard_deepinfer

    plain = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires a pre-quantized projection"):
        standard_deepinfer.wrapper(plain, x)
    with pytest.raises(ValueError, match="supports dtype=.* only"):
        standard_deepinfer.wrapper(plain, x, dtype="fp4")
    with pytest.raises(ValueError, match="only block_size=32"):
        standard_deepinfer.wrapper(plain, x, block_size=128)
    with pytest.raises(ValueError, match="requires a pre-quantized projection"):
        grouped_deepinfer.wrapper(plain, x)

    quant = nn.Linear(64, 32, bias=False)
    quant.weight = nn.Parameter(torch.empty(32, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
    quant.weight_scale = nn.Parameter(torch.empty(1, 2, dtype=torch.float8_e8m0fnu), requires_grad=False)

    with pytest.raises(ValueError, match="n_groups"):
        grouped_deepinfer.wrapper(quant, x)
    with pytest.raises(RuntimeError, match="inference-only"):
        standard_deepinfer.wrapper(quant, x.detach().clone().requires_grad_(True))
    quant_with_grad_bias = nn.Linear(64, 32, bias=True)
    quant_with_grad_bias.weight = nn.Parameter(torch.empty(32, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
    quant_with_grad_bias.weight_scale = nn.Parameter(
        torch.empty(1, 2, dtype=torch.float8_e8m0fnu), requires_grad=False
    )
    with pytest.raises(RuntimeError, match="inference-only"):
        standard_deepinfer.wrapper(quant_with_grad_bias, x)

    class _LoraDelegatingWrapper(nn.Module):
        def __init__(self, base: nn.Linear) -> None:
            super().__init__()
            self.base_layer = base

        def __getattr__(self, name: str):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.base_layer, name)

    wrapped = _LoraDelegatingWrapper(quant)
    with pytest.raises(ValueError, match="wrapped projection"):
        standard_deepinfer.wrapper(wrapped, x)
    with pytest.raises(ValueError, match="wrapped projection"):
        standard_deepinfer.paired_wrapper(wrapped, quant, x)
    with pytest.raises(ValueError, match="wrapped projection"):
        grouped_deepinfer.wrapper(wrapped, x)


def _deepinfer_gemm_requires_sm90() -> None:
    from veomni.utils.device import IS_CUDA_AVAILABLE, get_gpu_compute_capability
    from veomni.utils.import_utils import is_package_available

    if (
        not IS_CUDA_AVAILABLE
        or torch.version.hip is not None
        or get_gpu_compute_capability() < 90
        or not is_package_available("tilelang")
    ):
        pytest.skip("DeepInfer TileLang GEMMs require tilelang on an SM90+ NVIDIA GPU")


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual.float() - expected.float()).norm().item() / expected.float().norm().item()


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.parametrize("block_size", [32, 128])
def test_deepinfer_fp8_and_fp4_gemm_match_dequantized_operands(block_size: int):
    """TileLang ``fp8_gemm`` and ``fp4_gemm`` match dequantized float32 operands and respect ``out_dtype``."""
    _deepinfer_gemm_requires_sm90()
    from veomni.ops.kernels.linear.shared.deepinfer import SCALE_DTYPE, fp4_gemm, fp8_gemm
    from veomni.ops.qat import act_quant, fp4_act_quant, fp8_weight_quant
    from veomni.utils.device import get_device_type

    device = get_device_type()
    torch.manual_seed(0)
    x = torch.randn(64, 512, dtype=torch.bfloat16, device=device)
    w = torch.randn(256, 512, dtype=torch.bfloat16, device=device) * 0.1

    a, a_s = act_quant(x, block_size, "ue8m0", SCALE_DTYPE)
    a_ref = act_quant(x, block_size, "ue8m0", SCALE_DTYPE, dequant=True).float()

    b8, b8_s = fp8_weight_quant(w, block_size, "ue8m0", SCALE_DTYPE)
    b8_ref = fp8_weight_quant(w, block_size, "ue8m0", SCALE_DTYPE, dequant=True).float()
    expected8 = a_ref @ b8_ref.T
    exact8 = fp8_gemm(a, a_s, b8, b8_s, scale_dtype=SCALE_DTYPE, block_size=block_size, out_dtype=torch.float32)
    rounded8 = fp8_gemm(a, a_s, b8, b8_s, scale_dtype=SCALE_DTYPE, block_size=block_size)
    assert exact8.dtype == torch.float32 and rounded8.dtype == torch.bfloat16
    assert _rel_err(exact8, expected8) < 1e-6
    assert _rel_err(rounded8, expected8) <= _rel_err(expected8.bfloat16(), expected8) * 1.05

    b4, b4_s = fp4_act_quant(w, 32)
    b4_ref = fp4_act_quant(w, 32, dequant=True).float()
    expected4 = a_ref @ b4_ref.T
    exact4 = fp4_gemm(a, a_s, b4, b4_s, scale_dtype=SCALE_DTYPE, act_block_size=block_size, out_dtype=torch.float32)
    rounded4 = fp4_gemm(a, a_s, b4, b4_s, scale_dtype=SCALE_DTYPE, act_block_size=block_size)
    assert exact4.dtype == torch.float32 and rounded4.dtype == torch.bfloat16
    assert _rel_err(exact4, expected4) < 1e-6
    assert _rel_err(rounded4, expected4) <= _rel_err(expected4.bfloat16(), expected4) * 1.05

    if block_size == 128:
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            assert fp8_gemm(a, a_s, b8, b8_s, scale_dtype=SCALE_DTYPE, block_size=128).dtype == torch.bfloat16
        finally:
            torch.set_default_dtype(prev_dtype)
        with pytest.raises(ValueError, match="out_dtype"):
            fp8_gemm(a, a_s, b8, b8_s, scale_dtype=SCALE_DTYPE, block_size=128, out_dtype=torch.float16)
