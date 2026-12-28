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

"""FP8 fake-quantization and QAT linear contract tests."""

import sys
from types import ModuleType

import pytest
import torch
from torch.distributed.tensor import Partial, Shard

import veomni.ops.qat as qat
from tests.ops.qat.reference import reference_act_quant, reference_fp4_act_quant, reference_fp8_weight_quant
from veomni.ops.qat import (
    fp4_blockwise,
    fp4_fake_quant_weight,
    fp8_blockwise,
    fp8_fake_quant_act,
    fp8_fake_quant_act_prefix,
    fp8_fake_quant_stacked_weight,
    fp8_fake_quant_weight,
)
from veomni.utils.device import get_device_type


DEVICE = get_device_type()


def _qat_entry_calls():
    activation = torch.zeros(1, 256, dtype=torch.bfloat16)
    fp4_weight = torch.zeros(2, 32, dtype=torch.bfloat16)
    fp8_weight = torch.zeros(128, 128, dtype=torch.bfloat16)
    stacked_weight = torch.zeros(1, 128, 128, dtype=torch.bfloat16)
    return (
        ("act_quant", lambda: qat.act_quant(activation)),
        ("fp4_act_quant", lambda: qat.fp4_act_quant(fp4_weight)),
        ("fp8_weight_quant", lambda: qat.fp8_weight_quant(fp8_weight)),
        ("fp4_fake_quant_weight", lambda: qat.fp4_fake_quant_weight(fp4_weight)),
        ("fp8_fake_quant_act", lambda: qat.fp8_fake_quant_act(activation)),
        ("fp8_fake_quant_act_prefix", lambda: qat.fp8_fake_quant_act_prefix(activation, 128)),
        ("fp8_fake_quant_weight", lambda: qat.fp8_fake_quant_weight(fp8_weight)),
        ("fp8_fake_quant_stacked_weight", lambda: qat.fp8_fake_quant_stacked_weight(stacked_weight)),
    )


def _install_fake_quant_backend(monkeypatch, calls: list[str], module: str = "veomni.ops.qat.quant") -> None:
    backend = ModuleType(module)

    def record(name):
        def fake_quant(tensor, *args, **kwargs):
            calls.append(name)
            return tensor.clone()

        return fake_quant

    backend.act_quant = record("act_quant")
    backend.fp4_act_quant = record("fp4_act_quant")
    backend.fp8_weight_quant = record("fp8_weight_quant")
    monkeypatch.setitem(sys.modules, module, backend)


def test_qat_entry_points_reject_pre_sm90_before_vendor_import(monkeypatch):
    """Every quantizing QAT path checks hardware before entering a vendor backend."""
    vendor_calls = []
    _install_fake_quant_backend(monkeypatch, vendor_calls)
    _install_fake_quant_backend(monkeypatch, vendor_calls, "veomni.ops.qat.triton_quant")
    error = RuntimeError("QAT quantizers require a supported GPU")
    monkeypatch.setattr(fp8_blockwise, "fp8_quantizer_backend", lambda device=None: (_ for _ in ()).throw(error))
    monkeypatch.setattr(qat, "require_tilelang_sm90", lambda device=None: (_ for _ in ()).throw(error))
    monkeypatch.setattr(fp4_blockwise, "require_tilelang_sm90", lambda device=None: (_ for _ in ()).throw(error))

    for name, call in _qat_entry_calls():
        with pytest.raises(RuntimeError, match="supported GPU"):
            call()
        assert vendor_calls == [], f"{name} entered the vendor backend before the hardware check"


def test_qat_entry_points_reach_vendor_backend_after_sm90_check(monkeypatch):
    """The hardware gate does not intercept supported QAT calls."""
    vendor_calls = []
    _install_fake_quant_backend(monkeypatch, vendor_calls)
    monkeypatch.setattr(fp8_blockwise, "fp8_quantizer_backend", lambda device=None: "tilelang")
    monkeypatch.setattr(qat, "require_tilelang_sm90", lambda device=None: None)
    monkeypatch.setattr(fp4_blockwise, "require_tilelang_sm90", lambda device=None: None)

    for name, call in _qat_entry_calls():
        vendor_calls.clear()
        call()
        assert vendor_calls, f"{name} did not reach the vendor backend after the hardware check"


def test_qat_fp8_entry_points_run_triton_on_amd_and_fp4_stays_nvidia_only(monkeypatch):
    tilelang_calls, triton_calls = [], []
    _install_fake_quant_backend(monkeypatch, tilelang_calls)
    _install_fake_quant_backend(monkeypatch, triton_calls, "veomni.ops.qat.triton_quant")
    monkeypatch.setattr(fp8_blockwise, "fp8_quantizer_backend", lambda device=None: "triton")
    error = RuntimeError("QAT TileLang quantizers require an SM90 or later NVIDIA CUDA GPU")
    monkeypatch.setattr(qat, "require_tilelang_sm90", lambda device=None: (_ for _ in ()).throw(error))
    monkeypatch.setattr(fp4_blockwise, "require_tilelang_sm90", lambda device=None: (_ for _ in ()).throw(error))

    for name, call in _qat_entry_calls():
        triton_calls.clear()
        if "fp4" in name:
            with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU"):
                call()
            assert triton_calls == []
        else:
            call()
            assert triton_calls, f"{name} did not reach the Triton backend"
    assert tilelang_calls == []


@pytest.fixture
def reference_quantizers(monkeypatch):
    """Replace hardware-backed FP8 quantizers with independent torch oracles.

    This keeps facade behavior CPU-testable while preserving reference
    quantize-dequantize numerics for layout, prefix, straight-through gradients,
    and temporary parameter substitution assertions.
    """

    def act_quant_impl(x, block_size, scale_fmt, scale_dtype=torch.float32, dequant=False, backend=None):
        return reference_act_quant(x, block_size, scale_fmt, scale_dtype, dequant)

    def weight_quant_impl(
        x, block_size, scale_fmt, scale_dtype=torch.float32, dequant=False, backend=None, scale_divisor=None
    ):
        del backend, scale_divisor
        return reference_fp8_weight_quant(x, block_size, scale_fmt, scale_dtype, dequant)

    monkeypatch.setattr(fp8_blockwise, "_act_quant_impl", act_quant_impl)
    monkeypatch.setattr(fp8_blockwise, "_weight_quant_impl", weight_quant_impl)
    monkeypatch.setattr(fp8_blockwise, "fp8_quantizer_backend", lambda device=None: "reference")


@pytest.fixture
def reference_fp4_quantizer(monkeypatch):
    """Route the FP4 facade through the independent Torch reference on CPU."""
    backend = ModuleType("veomni.ops.qat.quant")
    backend.fp4_act_quant = reference_fp4_act_quant
    monkeypatch.setitem(sys.modules, "veomni.ops.qat.quant", backend)
    monkeypatch.setattr(fp4_blockwise, "require_tilelang_sm90", lambda: None)


def _act_qdq(x, block_size=128, round_scale=True):
    return reference_act_quant(x, block_size, "ue8m0" if round_scale else None, dequant=True)


def _weight_qdq(weight, block_size=128, round_scale=True):
    quantized, scales = reference_fp8_weight_quant(weight, block_size, "ue8m0" if round_scale else None)
    rows, cols = weight.shape
    tiles = quantized.float().view(rows // block_size, block_size, cols // block_size, block_size)
    return (tiles * scales[:, None, :, None]).view(rows, cols).to(weight.dtype)


def test_fp8_weight_quant_preserves_x_keyword(reference_quantizers):
    weight = torch.randn(128, 128, dtype=torch.bfloat16)

    actual = qat.fp8_weight_quant(x=weight, dequant=True)

    torch.testing.assert_close(actual, reference_fp8_weight_quant(weight, dequant=True))


@pytest.mark.parametrize("block_size", [0, 3])
def test_public_fp8_quantizers_reject_invalid_block_size_before_dispatch(block_size):
    activation = torch.empty(1, 128, dtype=torch.bfloat16)
    weight = torch.empty(128, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="positive power of two"):
        qat.act_quant(activation, block_size=block_size)
    with pytest.raises(ValueError, match="positive power of two"):
        qat.fp8_weight_quant(weight, block_size=block_size)


def test_public_fp8_quantizers_reject_invalid_shapes_before_dispatch():
    with pytest.raises(ValueError, match="nonzero last dimension"):
        qat.act_quant(torch.tensor(0, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="2D weight"):
        qat.fp8_weight_quant(torch.empty(1, 1, 128, dtype=torch.bfloat16))


def test_fp8_weight_quant_rejects_sharded_dtensor_before_reading_local_weight(monkeypatch):
    class ShardedWeight:
        placements = (Shard(0),)

        def to_local(self):
            raise AssertionError("the sharded local weight must not be read")

    monkeypatch.setattr(fp8_blockwise, "DTensor", ShardedWeight)
    weight = ShardedWeight()

    for quantize in (qat.fp8_weight_quant, fp8_fake_quant_weight):
        with pytest.raises(ValueError, match="FSDP unshard hook"):
            quantize(weight)


def test_activation_dtensor_rejects_partial_and_last_dimension_shards(monkeypatch):
    class ShardedActivation:
        ndim = 3

        def __init__(self, placement):
            self.placements = (placement,)

        def to_local(self):
            raise AssertionError("an invalid activation shard must not be read")

    monkeypatch.setattr(fp8_blockwise, "DTensor", ShardedActivation)

    for placement in (Partial(), Shard(2), Shard(-1)):
        with pytest.raises(ValueError, match="last dimension"):
            fp8_blockwise._local_activation_operand(ShardedActivation(placement))


def test_activation_dtensor_allows_non_quantized_dimension_shards(monkeypatch):
    local = torch.randn(2, 3, 128, dtype=torch.bfloat16)

    class ShardedActivation:
        ndim = 3
        placements = (Shard(0),)

        def to_local(self):
            return local

    monkeypatch.setattr(fp8_blockwise, "DTensor", ShardedActivation)

    assert fp8_blockwise._local_activation_operand(ShardedActivation()) is local


def test_stacked_weight_dtensor_allows_only_expert_dimension_shards(monkeypatch, reference_quantizers):
    local = torch.randn(2, 128, 128, dtype=torch.bfloat16)

    class ShardedExperts:
        ndim = 3

        def __init__(self, placement):
            self.placements = (placement,)

        def to_local(self):
            return local

    monkeypatch.setattr(fp8_blockwise, "DTensor", ShardedExperts)

    for placement in (Partial(), Shard(1), Shard(2)):
        with pytest.raises(ValueError, match=r"Replicate or Shard\(0\)"):
            fp8_fake_quant_stacked_weight(ShardedExperts(placement))

    actual = fp8_fake_quant_stacked_weight(ShardedExperts(Shard(0)))
    assert actual.shape == local.shape


def _fake_quant(kind, tensor):
    return fp8_fake_quant_act(tensor) if kind == "activation" else fp8_fake_quant_weight(tensor)


def _fake_quant_reference(kind, tensor):
    return _act_qdq(tensor) if kind == "activation" else _weight_qdq(tensor)


def _fake_quant_input(kind, *, non_contiguous=False, requires_grad=False):
    if kind == "activation":
        tensor = (
            torch.randn(4, 8, 128, dtype=torch.bfloat16).transpose(0, 1)
            if non_contiguous
            else torch.randn(4, 256, dtype=torch.bfloat16)
        )
    else:
        tensor = (
            torch.randn(256, 128, dtype=torch.bfloat16).t()
            if non_contiguous
            else torch.randn(128, 256, dtype=torch.bfloat16)
        )
    return tensor.requires_grad_(requires_grad)


def test_fake_quant_rejects_non_bfloat16_operands():
    # The TileLang kernels hard-code a BF16 operand, so a FP32 tensor would be
    # reinterpreted rather than converted.
    with pytest.raises(TypeError, match="bfloat16 activation"):
        fp8_fake_quant_act(torch.zeros(2, 128))
    with pytest.raises(TypeError, match="bfloat16 or float32 weight"):
        fp8_fake_quant_weight(torch.zeros(128, 128, dtype=torch.float16))
    with pytest.raises(TypeError, match="bfloat16 activation"):
        fp8_fake_quant_act_prefix(torch.zeros(2, 512), 128)


def test_fake_quant_rejects_an_unknown_scale_fmt():
    # The kernels only test `scale_fmt is not None`, so a typo would silently
    # select power-of-two scales rather than fail.
    for call in (
        lambda fmt: fp8_fake_quant_act(torch.zeros(2, 128, dtype=torch.bfloat16), scale_fmt=fmt),
        lambda fmt: fp8_fake_quant_weight(torch.zeros(128, 128, dtype=torch.bfloat16), scale_fmt=fmt),
        lambda fmt: fp8_fake_quant_act_prefix(torch.zeros(2, 512, dtype=torch.bfloat16), 128, scale_fmt=fmt),
    ):
        with pytest.raises(ValueError, match="scale_fmt must be None or 'ue8m0'"):
            call("ue8m1")
        with pytest.raises(ValueError, match="scale_fmt must be None or 'ue8m0'"):
            call("UE8M0")


def test_fake_quant_weight_rejects_unsupported_shapes():
    with pytest.raises(ValueError, match="2D weight"):
        fp8_fake_quant_weight(torch.zeros(2, 128, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="divisible by block_size"):
        fp8_fake_quant_weight(torch.zeros(128, 200, dtype=torch.bfloat16))


def test_fake_quant_act_rejects_a_ragged_block_split():
    with pytest.raises(ValueError, match="activation of 200 channels is not divisible by block_size 128"):
        fp8_fake_quant_act(torch.zeros(2, 200, dtype=torch.bfloat16))
    # The prefix form names the argument the caller actually passed rather than
    # letting the inner call complain about a channel count it never saw.
    with pytest.raises(ValueError, match="quant_features 100 is not divisible by block_size 64"):
        fp8_fake_quant_act_prefix(torch.zeros(2, 512, dtype=torch.bfloat16), 100, block_size=64)


def test_fake_quant_act_prefix_rejects_out_of_range_split():
    x = torch.zeros(2, 512, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=r"\(0, 512\]"):
        fp8_fake_quant_act_prefix(x, 0)
    with pytest.raises(ValueError, match=r"\(0, 512\]"):
        fp8_fake_quant_act_prefix(x, 576)


def test_fake_quant_act_dequantizes_in_place_of_its_input(reference_quantizers):
    torch.manual_seed(3)
    x = torch.randn(5, 3, 256, dtype=torch.bfloat16)

    torch.testing.assert_close(fp8_fake_quant_act(x), _act_qdq(x), rtol=0, atol=0)
    torch.testing.assert_close(
        fp8_fake_quant_act(x, block_size=64, scale_fmt=None),
        _act_qdq(x, block_size=64, round_scale=False),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("kind", ("activation", "weight"))
def test_fake_quant_leaves_its_input_untouched(reference_quantizers, kind):
    torch.manual_seed(4)
    tensor = _fake_quant_input(kind, requires_grad=True)
    original = tensor.detach().clone()

    quantized = _fake_quant(kind, tensor)

    assert torch.equal(tensor.detach(), original)
    assert quantized.data_ptr() != tensor.data_ptr()
    assert not torch.equal(quantized.detach(), original)


@pytest.mark.parametrize("kind", ("activation", "weight"))
def test_fake_quant_accepts_a_non_contiguous_operand(reference_quantizers, kind):
    torch.manual_seed(5)
    tensor = _fake_quant_input(kind, non_contiguous=True)
    assert not tensor.is_contiguous()

    torch.testing.assert_close(_fake_quant(kind, tensor), _fake_quant_reference(kind, tensor), rtol=0, atol=0)


@pytest.mark.parametrize("kind", ("activation", "weight"))
def test_fake_quant_passes_the_gradient_straight_through(reference_quantizers, kind):
    torch.manual_seed(6)
    tensor = _fake_quant_input(kind, requires_grad=True)
    grad = torch.randn_like(tensor)

    _fake_quant(kind, tensor).backward(grad)

    assert torch.equal(tensor.grad, grad)


def test_fake_quant_act_prefix_quantizes_only_the_leading_slice(reference_quantizers):
    # DeepSeek-V4 stores the NoPE half of a KV entry in FP8 and keeps the
    # trailing RoPE channels in BF16.
    torch.manual_seed(7)
    x = torch.randn(2, 7, 512, dtype=torch.bfloat16)

    actual = fp8_fake_quant_act_prefix(x, quant_features=448, block_size=64)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual[..., :448], _act_qdq(x[..., :448], block_size=64), rtol=0, atol=0)
    assert torch.equal(actual[..., 448:], x[..., 448:])
    assert not torch.equal(actual[..., :448], x[..., :448])


def test_fake_quant_act_prefix_covering_every_channel_is_the_plain_quantizer(reference_quantizers):
    torch.manual_seed(8)
    x = torch.randn(3, 128, dtype=torch.bfloat16)

    actual = fp8_fake_quant_act_prefix(x, quant_features=128, block_size=128)

    torch.testing.assert_close(actual, fp8_fake_quant_act(x, block_size=128), rtol=0, atol=0)


def test_fake_quant_act_prefix_keeps_the_gradient_of_both_halves(reference_quantizers):
    torch.manual_seed(9)
    x = torch.randn(2, 512, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(2, 512, dtype=torch.bfloat16)

    fp8_fake_quant_act_prefix(x, quant_features=448, block_size=64).backward(grad)

    assert torch.equal(x.grad, grad)


def test_fake_quant_weight_dequantizes_each_tile_with_its_own_scale(reference_quantizers):
    torch.manual_seed(10)
    # A non-square tile grid catches a swapped block index or transposed scales.
    weight = torch.randn(256, 384, dtype=torch.bfloat16)

    actual = fp8_fake_quant_weight(weight)

    assert actual.shape == weight.shape
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, _weight_qdq(weight), rtol=0, atol=0)


def test_fake_quant_weight_round_trips_within_one_e4m3_ulp(reference_quantizers):
    torch.manual_seed(12)
    weight = torch.randn(128, 128, dtype=torch.bfloat16)

    dequantized = fp8_fake_quant_weight(weight).float()

    # Rounding the scale up to a power of two spends one of E4M3's 3 mantissa
    # bits, so the budget is twice the ~2^-4 of an exact scale.
    tolerance = weight.float().abs().amax() / 8.0
    assert ((dequantized - weight.float()).abs() <= tolerance).all()


def test_fake_quant_weight_scales_each_tile_independently(reference_quantizers):
    # One tile carrying a huge outlier must not drag the other tiles' scales
    # down, which is the whole reason the weight quantizer is 2D-blocked. Keep
    # the two magnitudes off the diagonal: a diagonal layout is invariant under
    # transposition, so it would not catch swapped tile indices.
    weight = torch.zeros(256, 256, dtype=torch.bfloat16)
    weight[:128, 128:] = 1e4
    weight[128:, :128] = 1e-2

    dequantized = fp8_fake_quant_weight(weight).float()

    # A single scale spanning both tiles would flush the 1e-2 tile to zero.
    assert (dequantized[128:, :128] > 0).all()
    # E4M3 keeps 3 mantissa bits and the scale is rounded up to a power of two,
    # so each tile survives to within about one binade's worth of ulp.
    torch.testing.assert_close(dequantized[:128, 128:], weight[:128, 128:].float(), rtol=0.1, atol=0)
    torch.testing.assert_close(dequantized[128:, :128], weight[128:, :128].float(), rtol=0.1, atol=0)
    assert (dequantized[:128, :128] == 0).all()


def test_fp4_fake_quant_matches_independent_reference_and_passes_gradient(reference_fp4_quantizer):
    torch.manual_seed(13)
    weight = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    weight[0].mul_(1e-3)
    weight[1, 0, 7] = 500.0
    actual_weight = weight.detach().clone().requires_grad_(True)
    grad_output = torch.randn_like(actual_weight)

    actual = fp4_fake_quant_weight(actual_weight)
    expected = reference_fp4_act_quant(weight, dequant=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, weight)

    actual.backward(grad_output)
    assert torch.equal(actual_weight.grad, grad_output)


def test_stacked_fp8_weight_matches_per_expert_reference_and_passes_gradient(reference_quantizers):
    torch.manual_seed(14)
    weight = torch.randn(3, 128, 256, dtype=torch.bfloat16)
    weight[0].mul_(1e-3)
    weight[1].mul_(1e3)
    actual_weight = weight.detach().clone().requires_grad_(True)
    grad_output = torch.randn_like(actual_weight)

    actual = fp8_fake_quant_stacked_weight(actual_weight)
    expected = torch.stack([reference_fp8_weight_quant(expert, scale_fmt="ue8m0", dequant=True) for expert in weight])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    actual.backward(grad_output)
    assert torch.equal(actual_weight.grad, grad_output)
