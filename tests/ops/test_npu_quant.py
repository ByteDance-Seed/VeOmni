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

"""Native Ascend training projections, with CPU contract tests and 950 numerical checks."""

from __future__ import annotations

import builtins
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.offloading import OffloadPolicy, custom_save_on_cpu
from veomni.ops import VeomniOp, npu_quant
from veomni.ops.kernels.gated_mlp.standard import torch_npu as gated
from veomni.ops.kernels.linear.standard import torch_npu as linear
from veomni.ops.platform import Ascend950Requirement
from veomni.ops.registry import OpsSelection


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_native = pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
_E4 = torch.float8_e4m3fn
_E5 = torch.float8_e5m2
_RECIPES = [
    {"dtype": "mxfp8"},
    {"dtype": "mxfp8", "recipe": "hybrid", "block_size": 32},
    {"dtype": "hifp8"},
    {"dtype": "fp8"},
    {"dtype": "fp8", "recipe": "rowwise"},
    {"dtype": "fp8", "recipe": "rowwise_with_gw_hp"},
    {"dtype": "fp8", "recipe": "blockwise", "block_size": 128},
]


def _block(device):
    block = nn.Module()
    block.gate_proj = nn.Linear(32, 96, dtype=torch.bfloat16, device=device)
    block.up_proj = nn.Linear(32, 96, bias=False, dtype=torch.bfloat16, device=device)
    block.down_proj = nn.Linear(96, 32, dtype=torch.bfloat16, device=device)
    return block


@pytest.fixture
def casts(monkeypatch):
    # Keep BF16 payloads to isolate autograd, axis and packed-scale layout errors from rounding.
    calls = []

    def single(x, *, axis, dst_type, block_size, scale_alg):
        assert (block_size, scale_alg) == (32, 1)
        calls.append((axis, dst_type))
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        m, n = x.shape
        assert x.shape[axis] % 32 == 0
        shape = (m, (n + 63) // 64, 2) if axis == -1 else ((m + 63) // 64, n, 2)
        return x.clone(), x.new_ones(shape)

    def dynamic(x, *, dst_type, quant_mode, dst_type_max=None):
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        if dst_type == "hi":
            assert quant_mode == "pertensor"
            calls.append(dst_type_max)
        else:
            assert dst_type_max is None
            calls.append((quant_mode, dst_type))
        assert quant_mode == "pertensor"
        return x.clone(), x.new_ones(1)

    def quantize(x, scale, zero_points, dtype, axis, div_mode):
        assert x.is_contiguous() and x.dtype == scale.dtype == torch.float32
        assert dtype == _E4 and zero_points is None and not div_mode
        if scale.ndim == 1:
            assert scale.shape == (1,) and axis == -1
            mode, peak = "pertensor", x.abs().max().reshape(1)
        else:
            assert axis in (-2, -1)
            mode = "pertoken" if axis == -2 else "perchannel"
            peak = x.abs().amax(dim=-1 if axis == -2 else 0, keepdim=True)
        calls.append((mode, dtype))
        target = 448.0 / peak.double().clamp_min(1e-12)
        torch.testing.assert_close(scale, target.float().log2().floor().exp2(), atol=0, rtol=0)
        return x * scale

    def block(x, *, dst_type, row_block_size, col_block_size):
        assert x.is_contiguous() and dst_type == _E4 and col_block_size == 128
        calls.append(row_block_size)
        return x.clone(), x.new_ones((x.shape[0] + row_block_size - 1) // row_block_size, (x.shape[1] + 127) // 128)

    def mm(a, b, scale, *, pertoken_scale, output_dtype, **kwargs):
        assert output_dtype == torch.bfloat16
        if kwargs.get("group_sizes") == [1, 128, 128]:
            blocks = (a.shape[1] + 127) // 128
            assert pertoken_scale.shape == (a.shape[0], blocks)
            assert scale.shape == (blocks, (b.shape[1] + 127) // 128)
        elif "group_sizes" in kwargs:
            assert kwargs == dict(group_sizes=[1, 1, 32], scale_dtype="mx", pertoken_scale_dtype="mx")
            blocks = (a.shape[1] + 63) // 64
            assert pertoken_scale.shape == (a.shape[0], blocks, 2)
            assert scale.shape == (blocks, b.shape[1], 2)
        elif kwargs:
            assert kwargs == dict(x1_dtype="hi", x2_dtype="hi")
            assert scale.numel() == pertoken_scale.numel() == 1
        else:
            assert pertoken_scale.shape in ((1,), (a.shape[0],))
            assert scale.shape in ((1,), (b.shape[1],))
            if a.dtype == torch.float32:
                a = (a * pertoken_scale[:, None]).bfloat16()
                b = (b * scale).bfloat16()
        return a @ b

    vendor = SimpleNamespace(
        float8_e8m0fnu="mx",
        hifloat8="hi",
        npu_dynamic_mx_quant=single,
        npu_dynamic_quant=dynamic,
        npu_quantize=quantize,
        npu_dynamic_block_quant=block,
        npu_quant_matmul=mm,
    )
    # Only intercept imports from the projection module during this CPU test.
    real_import = builtins.__import__

    def import_vendor(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch_npu" and globals is vars(npu_quant):
            return vendor
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_vendor)
    monkeypatch.setattr(npu_quant, "_check_device", lambda _: None)
    return calls


def _reference(block, x, *, mlp):
    def project(t, layer):
        out = F.linear(t, layer.weight)
        return out if layer.bias is None else out + layer.bias

    gate = project(x, block.gate_proj)
    if not mlp:
        return gate
    up = project(x, block.up_proj)
    hidden = F.silu(gate.float().clamp(max=1.0)) * up.float().clamp(-1.0, 1.0)
    return project(hidden.bfloat16(), block.down_proj)


def _values(y, x, block, grad, mlp):
    params = tuple((block if mlp else block.gate_proj).parameters())
    return (y, *torch.autograd.grad(y, (x, *params), grad))


@pytest.mark.parametrize("recipe", _RECIPES)
@pytest.mark.parametrize("mlp", [False, True])
def test_projection_gradients_and_casts(casts, recipe, mlp):
    torch.manual_seed(17)
    block = _block("cpu")
    x = torch.randn(37, 2, 32, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    y = (
        gated.wrapper(block, x, swiglu_limit=1.0, clamp_dtype="fp32", **recipe)
        if mlp
        else linear.wrapper(block.gate_proj, x, **recipe)
    )
    forward_calls = list(casts)
    casts.clear()
    grad = torch.randn_like(y)
    ref = _reference(block, x, mlp=mlp)
    actual = _values(y, x, block, grad, mlp)
    expected = _values(ref, x, block, grad, mlp)
    torch.testing.assert_close(actual[:2], expected[:2], atol=0, rtol=0)
    for got, want in zip(actual[2:], expected[2:], strict=True):
        # Materializing dY.T for row/block scaling changes the CPU BF16 reduction order for dW.
        if got.ndim == 2 and recipe.get("recipe") in ("rowwise", "blockwise"):
            torch.testing.assert_close(got, want)
        else:
            torch.testing.assert_close(got, want, atol=0, rtol=0)
    # Gate and up share X for forward and dW. Each projection still has its own W and dY.
    count, inputs = (3, 2) if mlp else (1, 1)
    name = recipe.get("recipe")
    if recipe["dtype"] == "mxfp8":
        dy = _E5 if name == "hybrid" else _E4
        assert forward_calls == [(-1, _E4)] * (inputs + count)
        # Each input is cast once for dW. Each projection needs W for dX and dY along both reductions.
        assert Counter(casts) == Counter([(-2, _E4)] * (inputs + count) + [(-1, dy), (-2, dy)] * count)
    elif recipe["dtype"] == "hifp8":
        assert forward_calls == [15.0] * (inputs + count)
        assert casts == [224.0, 15.0] * count
    elif name == "blockwise":
        assert Counter(forward_calls) == {1: inputs, 128: count}
        assert Counter(casts) == {1: 2 * count, 128: count + inputs}
    elif name in ("rowwise", "rowwise_with_gw_hp"):
        token = ("pertoken", _E4)
        assert forward_calls == [token] * (inputs + count)
        if name == "rowwise":
            assert Counter(casts) == {token: 2 * count, ("perchannel", _E4): count + inputs}
        else:
            assert casts == [token, ("pertensor", _E4)] * count
    else:
        assert forward_calls == [("pertensor", _E4)] * (inputs + count)
        assert casts == [("pertensor", _E5), ("pertensor", _E4)] * count


@pytest.mark.parametrize("recipe", _RECIPES)
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_shared_input_checkpoint_and_frozen_gate(casts, recipe, use_reentrant):
    torch.manual_seed(42)
    model = _block("cpu").float()
    model.gate_proj.requires_grad_(False)
    reference = deepcopy(model)
    x = torch.randn(37, 32, requires_grad=True)
    x_ref = x.detach().requires_grad_()

    def independent(t):
        gate = linear.wrapper(reference.gate_proj, t, **recipe)
        up = linear.wrapper(reference.up_proj, t, **recipe)
        return linear.wrapper(reference.down_proj, F.silu(gate) * up, **recipe)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = checkpoint(lambda t: gated.wrapper(model, t, **recipe), x, use_reentrant=use_reentrant)
        expected = independent(x_ref)
    grad = torch.randn_like(y)
    y.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=0, rtol=0)
    for p, ref in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref.grad, atol=0, rtol=0)


@pytest.mark.parametrize("recipe", _RECIPES)
def test_empty_and_frozen_operands(casts, recipe):
    block = _block("cpu")
    layer = block.gate_proj
    x = torch.empty(2, 0, 32, dtype=torch.bfloat16, requires_grad=True)
    empty = linear.wrapper(layer, x, **recipe)
    assert empty.shape == (2, 0, 96)
    empty.sum().backward()
    assert not casts and x.grad.shape == x.shape and not layer.weight.grad.any() and not layer.bias.grad.any()

    saved = []

    def pack(tensor):
        if tensor.shape == layer.weight.shape:
            saved.append(tensor.data_ptr())
        return tensor.detach()

    for dx in (True, False):
        casts.clear()
        x = torch.randn(7, 32, dtype=torch.bfloat16, requires_grad=dx)
        layer.weight.requires_grad_(not dx)
        target = x if dx else layer.weight
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            actual = linear.wrapper(layer, x, **recipe)
        assert saved == ([layer.weight.data_ptr()] if dx else [])
        ref = _reference(block, x, mlp=False)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), target), torch.autograd.grad(ref.sum(), target))
        if recipe["dtype"] == "mxfp8":
            dy = _E5 if recipe.get("recipe") == "hybrid" else _E4
            if dx:
                assert casts == [(-1, _E4), (-1, _E4), (-1, dy), (-2, _E4)]
            else:
                assert casts == [(-1, _E4), (-1, _E4), (-2, _E4), (-2, dy)]
        elif recipe["dtype"] == "hifp8" or (recipe["dtype"] == "fp8" and recipe.get("recipe") in (None, "tensorwise")):
            # dW reuses the saved input. Only dX needs another weight cast.
            value, grad = (15.0, 224.0) if recipe["dtype"] == "hifp8" else (("pertensor", _E4), ("pertensor", _E5))
            assert casts == [value, value, grad] + ([value] if dx else [])
    with torch.no_grad():
        assert not linear.wrapper(layer, x, **recipe).requires_grad


@pytest.mark.parametrize("recipe", _RECIPES)
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_autocast_and_checkpoint(casts, recipe, use_reentrant):
    # Non-square scale grids catch a missing transpose even for 128-wide blocks.
    layer = nn.Linear(160, 288)
    x = torch.randn(64, 160, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = checkpoint(lambda t: linear.wrapper(layer, t, **recipe), x, use_reentrant=use_reentrant)
    assert out.dtype == torch.bfloat16
    out.sum().backward()
    for operand in (x, layer.weight, layer.bias):
        assert operand.grad.dtype == torch.float32 and torch.isfinite(operand.grad).all()


@pytest.mark.parametrize("recipe", _RECIPES)
@pytest.mark.parametrize("mlp", [False, True])
def test_reshard_releases_weight_storage(casts, tmp_path, recipe, mlp):
    if not dist.is_gloo_available():
        pytest.skip("CPU FSDP test requires Gloo.")

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            block = _block("cpu")
            self.proj = block if mlp else block.gate_proj

        def forward(self, x):
            op = gated if mlp else linear
            return op.wrapper(self.proj, x, **recipe)

    model = Block()
    if not mlp:
        model.float()  # Casting the parameter before save_for_backward would keep an unsharded copy.
    reference = deepcopy(model)
    offload = custom_save_on_cpu(gpu_limit_in_gb=0)
    saved = []
    input_policies = []

    def pack(tensor):
        packed = offload.pack_hook(tensor)
        if tensor.shape in ((96, 32), (32, 96)):
            assert packed[0] is OffloadPolicy.IGNORE
            assert packed[2] is tensor
            saved.append(tensor.untyped_storage())
        elif tensor.ndim == 2 and tensor.size(1) == x.size(1):
            # The saved input can be padded (MXFP8) or quantized (tensorwise).
            input_policies.append(packed[0])
        return packed

    dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)
    try:
        fully_shard(model, mesh=init_device_mesh("cpu", (1,)), reshard_after_forward=True)
        x = torch.randn(37, 32, dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=not mlp):
            with torch.autograd.graph.saved_tensors_hooks(pack, offload.unpack_hook):
                y = model(x)
            assert input_policies == [OffloadPolicy.OFFLOAD]
            assert len(saved) == (3 if mlp else 1)
            assert all(storage.nbytes() == 0 for storage in saved)
            expected = reference(x_ref)
        grad = torch.randn_like(y)
        y.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=0, rtol=0)
        for p, ref in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad.full_tensor(), ref.grad, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_mx_casts_during_checkpoint(casts, use_reentrant):
    layer = _block("cpu").gate_proj
    x = torch.randn(37, 32, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        linear.wrapper(layer, x)
    assert casts == [(-1, _E4)] * 2
    casts.clear()
    out = checkpoint(lambda t: linear.wrapper(layer, t), x, use_reentrant=use_reentrant)
    assert casts == [(-1, _E4)] * 2
    out.sum().backward()
    # Replay X and W, then prepare X for dW, dY and W for dX, and dY for dW.
    assert casts[2:] == [(-1, _E4)] * 2 + [(-2, _E4), (-1, _E4), (-2, _E4), (-2, _E4)]


@pytest.mark.parametrize("row", [linear.wrapper, gated.wrapper])
def test_bad_selection_before_dispatch(row):
    block = _block("cpu")
    layer = block if row is gated.wrapper else block.gate_proj
    x = torch.zeros(32, 32, dtype=torch.bfloat16)
    for kwargs, error in [
        (dict(dtype="mxfp4", recipe="w4a8"), "dtype"),
        (dict(dtype="fp8", recipe="hybrid"), "recipe"),
        (dict(dtype="mxfp8", recipe="rowwise"), "recipe"),
        (dict(dtype="hifp8", recipe="tensorwise"), "recipe"),
        (dict(dtype="fp8", block_size=128), "block_size"),
        (dict(dtype="fp8", recipe="blockwise", block_size=32), "block_size"),
        (dict(recipe=""), "recipe"),
        (dict(block_size=32.0), "block_size"),
        (dict(dtype="hifp8", block_size=32), "block_size"),
        (dict(block_size=64), "block_size"),
        ({}, "Ascend 950"),
    ]:
        with pytest.raises(ValueError, match=error):
            row(layer, x, **kwargs)


@pytest.mark.parametrize("dtype,default", [("mxfp8", "default"), ("hifp8", "default"), ("fp8", "tensorwise")])
def test_explicit_default_recipe(casts, dtype, default):
    layer = _block("cpu").gate_proj
    x = torch.randn(37, 32, dtype=torch.bfloat16)
    first = linear.wrapper(layer, x, dtype=dtype)
    expected = list(casts)
    casts.clear()
    second = linear.wrapper(layer, x, dtype=dtype, recipe=default)
    assert casts == expected
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_recipe_override(casts):
    selection = OpsSelection.from_config_value(
        {
            "name": "torch_npu",
            "kwargs": {"dtype": "mxfp8", "recipe": "hybrid", "block_size": 32},
            "overrides": [
                {"site": "k_proj", "kwargs": {"dtype": "fp8"}},
                {"site": "v_proj", "kwargs": {"dtype": "fp8", "recipe": None, "block_size": None}},
            ],
        }
    )
    layer = _block("cpu").gate_proj
    x = torch.randn(32, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="hybrid"):
        linear.wrapper(layer, x, **selection.resolve("k_proj")[1])
    assert not casts
    linear.wrapper(layer, x, **selection.resolve("v_proj")[1])
    assert casts == [("pertensor", _E4)] * 2


def test_guard_projection_contract(casts):
    block = _block("cpu")
    x = torch.ones(2, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiples of 32"):
        linear.wrapper(nn.Linear(32, 17), x)
    with pytest.raises(ValueError, match="BF16"):
        linear.wrapper(block.gate_proj, x.float())
    with pytest.raises(ValueError, match="clamp_dtype"):
        gated.wrapper(block, x, clamp_dtype="fp16")
    with pytest.raises(ValueError, match="activation"):
        gated.wrapper(block, x, activation="invalid")
    block.gate_proj = nn.Sequential(block.gate_proj)
    with pytest.raises(ValueError, match="wrapped"):
        gated.wrapper(block, x)
    assert not casts


def _require_950():
    if not Ascend950Requirement().matches():
        pytest.skip("Requires Ascend 950.")


@_native
@pytest.mark.parametrize("recipe", ["default", "hybrid"])
def test_native_rceil_in_all_three_gemms(recipe):
    _require_950()
    # FLOOR clips 1.875 to 1.75, giving 196 instead of 225.
    x = torch.full((64, 64), 1.875, dtype=torch.bfloat16, device="npu", requires_grad=True)
    w = x.detach().clone().requires_grad_()
    y = npu_quant.quant_linear(x, w, dtype="mxfp8", recipe=recipe)
    torch.testing.assert_close(y, torch.full_like(y, 225), atol=0, rtol=0)
    # Hybrid rounds the output gradient 1.875 to 2.0 in E5M2.
    expected_grad = 240 if recipe == "hybrid" else 225
    for grad in torch.autograd.grad(y, (x, w), x.detach()):
        torch.testing.assert_close(grad, torch.full_like(grad, expected_grad), atol=0, rtol=0)


@_native
@pytest.mark.parametrize("recipe", _RECIPES)
@pytest.mark.parametrize("mlp", [False, True])
def test_native_projection_against_bf16(recipe, mlp):
    _require_950()
    torch.manual_seed(17)
    block = _block("npu")
    x = torch.randn(37, 2, 32, device="npu", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    op = VeomniOp("gated_mlp" if mlp else "linear", "standard", OpsSelection(name="torch_npu", kwargs=recipe))
    y = op(block, x, swiglu_limit=1.0, clamp_dtype="fp32") if mlp else op(block.gate_proj, x)
    ref = _reference(block, x, mlp=mlp)
    grad = torch.randn_like(y)
    for actual, expected in zip(_values(y, x, block, grad, mlp), _values(ref, x, block, grad, mlp), strict=True):
        assert actual.dtype == expected.dtype == torch.bfloat16 and actual.shape == expected.shape
        assert torch.isfinite(actual).all()
        # Compare each gradient separately. Small bias reductions are sensitive to cancellation.
        a, b = actual.float().flatten(), expected.float().flatten()
        assert (a - b).norm() / b.norm() < (0.25 if mlp else 0.12)
