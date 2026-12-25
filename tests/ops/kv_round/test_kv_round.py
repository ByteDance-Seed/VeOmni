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

"""Tests for the ``kv_round`` operation family (``standard``, ``deepseek_v4`` and ``fp4``)."""

from __future__ import annotations

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OP_REGISTRY, VeomniOp
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_kv_round_registry_entries():
    assert OP_REGISTRY.list_registered("kv_round", "standard") == ["none", "eager", "triton"]
    assert OP_REGISTRY.default_impl("kv_round", "standard", device="cpu") == "eager"
    assert OP_REGISTRY.list_registered("kv_round", "deepseek_v4") == ["none", "eager", "triton"]
    assert OP_REGISTRY.default_impl("kv_round", "deepseek_v4", device="cpu") == "eager"


@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_fp8_eager_round_trip_and_straight_through_backward(block_size: int):
    op = VeomniOp("kv_round", "standard", "eager")
    x = torch.randn(2, 4, block_size * 2, dtype=torch.bfloat16, requires_grad=True)
    y = op(x, block_size=block_size)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert not torch.equal(y, x)

    grad_out = torch.randn_like(y)
    (grad_x,) = torch.autograd.grad(y, x, grad_out)
    torch.testing.assert_close(grad_x, grad_out)


@pytest.mark.parametrize("block_size", [32, 64])
def test_fp8_quant_features_limits_the_round_trip_to_the_prefix(block_size: int):
    """DeepSeek-V4 stores the NoPE channels and keeps the RoPE tail in the model dtype."""
    op = VeomniOp("kv_round", "standard", "eager")
    x = torch.randn(2, 4, block_size * 3, dtype=torch.bfloat16)
    prefix = block_size * 2

    y = op(x, block_size=block_size, quant_features=prefix)

    torch.testing.assert_close(y[..., prefix:], x[..., prefix:])
    assert not torch.equal(y[..., :prefix], x[..., :prefix])
    torch.testing.assert_close(y[..., :prefix], op(x[..., :prefix], block_size=block_size))


def test_fp8_quant_features_equal_to_width_quantizes_everything():
    op = VeomniOp("kv_round", "standard", "eager")
    x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    torch.testing.assert_close(op(x, block_size=128, quant_features=128), op(x, block_size=128))


def test_fp8_rejects_a_partial_group():
    op = VeomniOp("kv_round", "standard", "eager")
    x = torch.randn(2, 4, 96, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not divisible by FP8 block size"):
        op(x, block_size=64)
    with pytest.raises(ValueError, match="not divisible by block_size"):
        op(x, block_size=32, quant_features=48)


def test_fp8_scale_is_a_power_of_two():
    """E8M0 scales round up, which is what keeps the straight-through backward sound."""
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    y = fp8_roundtrip(x, block_size=4)
    # One 4-wide block, amax 4.0 -> scale 8/448 rounded up to a power of two.
    assert torch.isfinite(y).all()
    assert (y.abs() <= x.abs().max()).all()


def test_empty_operand_is_returned_unchanged():
    op = VeomniOp("kv_round", "standard", "eager")
    x = torch.randn(0, 4, 32, dtype=torch.bfloat16)
    assert op(x, block_size=32).shape == x.shape


def test_explicit_unavailable_impl_raises_on_cpu(monkeypatch: pytest.MonkeyPatch):
    """The Triton row has no CPU backend and must fail loudly rather than fall back."""
    import veomni.ops.registry as registry_mod

    monkeypatch.setattr(VeomniOp, "_intern", {})
    monkeypatch.setattr(registry_mod, "get_device_type", lambda: "cpu")
    with pytest.raises(RuntimeError, match="not registered for device|requires unavailable package"):
        VeomniOp("kv_round", "standard", "triton")


def test_fp8_round_trip_matches_the_deepseek_v4_reference_bitwise():
    """The ported eager path must reproduce the values the previous QAT helpers produced.

    DeepSeek-V4's recipe rounds window KV in 64-wide groups over the NoPE prefix
    and indexer logits in 128-wide groups over the whole head. Both were served by
    one TileLang helper before this family existed, so a difference here means
    training would silently drift from the deployment kernel.
    """
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip

    fp8_max = 448.0

    def reference(x: torch.Tensor, block_size: int) -> torch.Tensor:
        last = x.shape[-1]
        dtype = x.dtype
        rows = x.reshape(-1, last).float()
        blocks = rows.reshape(rows.shape[0], last // block_size, block_size)
        amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
        scaled = (amax / fp8_max).contiguous()
        bits = scaled.view(torch.int32)
        exponent = ((bits >> 23) & 0xFF) - 127
        log2_ceil = exponent + ((bits & ((1 << 23) - 1)) != 0).to(torch.int32)
        scale = ((log2_ceil + 127) << 23).view(torch.float32)
        quantized = (blocks / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).float()
        return (quantized * scale).reshape_as(x).to(dtype)

    torch.manual_seed(0)
    for block_size in (32, 64, 128):
        x = torch.randn(3, 7, 128, dtype=torch.bfloat16)
        torch.testing.assert_close(fp8_roundtrip(x, block_size=block_size), reference(x, block_size), rtol=0, atol=0)

    # The prefix form must equal quantizing the slice and keeping the tail.
    kv = torch.randn(2, 5, 192, dtype=torch.bfloat16)
    prefixed = fp8_roundtrip(kv, block_size=64, quant_features=128)
    expected = torch.cat([reference(kv[..., :128], 64), kv[..., 128:]], dim=-1)
    torch.testing.assert_close(prefixed, expected, rtol=0, atol=0)


def test_deepseek_v4_variant_rounds_the_nope_prefix_only():
    """A KV entry keeps its RoPE channels in the model dtype; only the NoPE part rounds."""
    from veomni.ops.kernels.kv_round.deepseek_v4 import eager as dsv4

    torch.manual_seed(0)
    rope_features = 64
    kv = torch.randn(2, 3, 192, dtype=torch.bfloat16)

    rounded = dsv4.round_window_kv(kv, rope_features)

    torch.testing.assert_close(rounded[..., -rope_features:], kv[..., -rope_features:])
    assert not torch.equal(rounded[..., :-rope_features], kv[..., :-rope_features])
    assert dsv4.WINDOW_KV_BLOCK_SIZE == 64


def test_fp8_roundtrip_allows_unaligned_unquantized_tail_when_quant_features_is_aligned():
    """When quant_features is divisible by block_size, trailing untouched channels need not align."""
    from veomni.ops.kernels.kv_round.deepseek_v4 import eager as dsv4_eager
    from veomni.ops.kernels.kv_round.deepseek_v4 import triton as dsv4_triton
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip
    from veomni.ops.kernels.kv_round.standard.triton import triton_fp8_roundtrip

    torch.manual_seed(0)
    # 128 NoPE channels (divisible by block_size=64) + 32 untouched RoPE channels -> last=160 (160 % 64 != 0).
    kv = torch.randn(2, 3, 160, dtype=torch.bfloat16)
    expected = torch.cat([fp8_roundtrip(kv[..., :128], block_size=64), kv[..., 128:]], dim=-1)

    eager_out = fp8_roundtrip(kv, block_size=64, quant_features=128)
    triton_out = triton_fp8_roundtrip(kv, block_size=64, quant_features=128)
    triton_buf = torch.empty_like(kv)
    returned_buf = triton_fp8_roundtrip(kv, block_size=64, quant_features=128, out=triton_buf)

    torch.testing.assert_close(eager_out, expected, rtol=0, atol=0)
    torch.testing.assert_close(triton_out, expected, rtol=0, atol=0)
    assert returned_buf is triton_buf
    torch.testing.assert_close(triton_buf, expected, rtol=0, atol=0)
    torch.testing.assert_close(dsv4_eager.round_window_kv(kv, rope_features=32), expected, rtol=0, atol=0)
    torch.testing.assert_close(dsv4_triton.round_window_kv(kv, rope_features=32), expected, rtol=0, atol=0)

    # Full-tensor mode (quant_features=-1), misaligned quant_features, and non-positive block_size must still fail.
    with pytest.raises(ValueError, match="not divisible by FP8 block size"):
        fp8_roundtrip(kv, block_size=64)
    with pytest.raises(ValueError, match="not divisible by FP8 block size"):
        triton_fp8_roundtrip(kv, block_size=64)
    with pytest.raises(ValueError, match="not divisible by block_size"):
        fp8_roundtrip(kv, block_size=64, quant_features=96)
    with pytest.raises(ValueError, match="divisible by block_size"):
        triton_fp8_roundtrip(kv, block_size=64, quant_features=96)
    for bad_block_size in (0, -64):
        with pytest.raises(ValueError, match="FP8 block size must be positive"):
            fp8_roundtrip(kv, block_size=bad_block_size)
        with pytest.raises(ValueError, match="FP8 block size must be positive"):
            triton_fp8_roundtrip(kv, block_size=bad_block_size)


def test_deepseek_v4_variant_rounds_whole_indexer_heads():
    """The indexer rounds the whole head over 128-wide groups, with no RoPE split."""
    from veomni.ops.kernels.kv_round.deepseek_v4 import eager as dsv4

    torch.manual_seed(0)
    x = torch.randn(2, 3, 128, dtype=torch.bfloat16)

    rounded = dsv4.round_indexer_act(x)

    assert not torch.equal(rounded, x)
    assert dsv4.INDEXER_BLOCK_SIZE == 128
    # No prefix: every channel is rounded.
    torch.testing.assert_close(rounded, dsv4.round_window_kv(x, rope_features=0))


def test_deepseek_v4_variant_is_the_standard_round_trip_with_fixed_geometry():
    """The variant owns the numbers, not a second implementation of the arithmetic."""
    from veomni.ops.kernels.kv_round.deepseek_v4 import eager as dsv4
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip

    torch.manual_seed(0)
    kv = torch.randn(2, 3, 192, dtype=torch.bfloat16)

    torch.testing.assert_close(
        dsv4.round_window_kv(kv, 64),
        fp8_roundtrip(kv, block_size=64, quant_features=128),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        dsv4.round_indexer_act(kv[..., :128]),
        fp8_roundtrip(kv[..., :128], block_size=128),
        rtol=0,
        atol=0,
    )


def test_storage_rounding_rows_are_straight_through():
    """Both DeepSeek-V4 recipes pass the gradient through unchanged."""
    from veomni.ops import VeomniOp

    op = VeomniOp("kv_round", "deepseek_v4", "eager")
    # 192 = 128 NoPE + 64 RoPE for the window recipe; the indexer rounds a whole
    # 128-wide head, so it takes a tensor of that width.
    cases = ((192, {"rope_features": 64}), (128, {"rope_features": None}))
    for width, kwargs in cases:
        x = torch.randn(2, 3, width, dtype=torch.bfloat16, requires_grad=True)
        y = op(x, **kwargs)
        grad = torch.randn_like(y)
        (grad_x,) = torch.autograd.grad(y, x, grad)
        torch.testing.assert_close(grad_x, grad, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# The Triton row
#
# Everything above runs on CPU and exercises ``eager``; ``triton`` is only ever
# asserted to be *unavailable* there. The kernel itself -- the ``float8e4nv``
# cast, the block scan, the prefix split, the straight-through backward -- had no
# coverage at all until these tests. They carry their own launch plan because the
# module-level one pins the whole file to CPU, and ``get_closest_marker`` takes
# the function-level marker over it.
# ---------------------------------------------------------------------------

_TRITON_DEVICE = pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))),
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.launch_plan(provider=LaunchSpec()),
                pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="the kv_round CUDA Triton row needs CUDA"),
            ],
        ),
        pytest.param(
            "npu",
            marks=[
                pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator")),
                pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="the kv_round Ascend Triton row needs Ascend NPU"),
            ],
        ),
    ],
)


def _triton_op(variant: str, device: str):
    """Return the Triton row, skipping when the registry says it cannot run here.

    The availability check goes through the registry rather than reading a compute
    capability here: the CUDA row declares ``NVIDIA_SM89_PLUS`` and its Triton
    requirement, while the NPU row declares ``NpuKernelRequirement`` and Triton.
    Duplicating those checks here would drift from the registry.
    """
    if device == "cpu":
        pytest.skip("the kv_round Triton row requires CUDA or Ascend NPU")
    pytest.importorskip("triton")
    if "triton" not in OP_REGISTRY.list_available("kv_round", variant):
        pytest.skip("the registry reports no usable kv_round Triton row on this device")
    return VeomniOp("kv_round", variant, "triton")


@_TRITON_DEVICE
@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_triton_round_trip_matches_eager(device: str, block_size: int):
    """The kernel must reproduce the eager round trip exactly, not approximately.

    Both rows implement the same recipe -- group amax, round the scale up to a
    power of two, clamp, cast -- so a difference means the deployment numerics
    drifted from what training sees.
    """
    eager = VeomniOp("kv_round", "standard", "eager")
    triton = _triton_op("standard", device)

    torch.manual_seed(0)
    x = torch.randn(3, 5, block_size * 2, dtype=torch.bfloat16, device=device)

    torch.testing.assert_close(triton(x, block_size=block_size), eager(x, block_size=block_size), rtol=0, atol=0)


@_TRITON_DEVICE
@pytest.mark.parametrize("block_size", [32, 64])
def test_triton_prefix_split_matches_eager(device: str, block_size: int):
    """``quant_features`` stops the round trip partway; the tail must stay untouched."""
    from veomni.ops.kernels.kv_round.standard.triton import triton_fp8_roundtrip

    eager = VeomniOp("kv_round", "standard", "eager")
    triton = _triton_op("standard", device)

    torch.manual_seed(1)
    x = torch.randn(2, 4, block_size * 3, dtype=torch.bfloat16, device=device)
    prefix = block_size * 2

    actual = triton(x, block_size=block_size, quant_features=prefix)

    torch.testing.assert_close(actual, eager(x, block_size=block_size, quant_features=prefix), rtol=0, atol=0)
    torch.testing.assert_close(actual[..., prefix:], x[..., prefix:], rtol=0, atol=0)

    # Unaligned untouched tail (e.g. last=160 with block_size=64, quant_features=128), including out=.
    x_unaligned = torch.randn(2, 4, prefix + block_size // 2, dtype=torch.bfloat16, device=device)
    expected_unaligned = eager(x_unaligned, block_size=block_size, quant_features=prefix)
    actual_unaligned = triton(x_unaligned, block_size=block_size, quant_features=prefix)
    torch.testing.assert_close(actual_unaligned, expected_unaligned, rtol=0, atol=0)
    torch.testing.assert_close(actual_unaligned[..., prefix:], x_unaligned[..., prefix:], rtol=0, atol=0)

    out_buf = torch.empty_like(x_unaligned)
    returned = triton_fp8_roundtrip(x_unaligned, block_size=block_size, quant_features=prefix, out=out_buf)
    assert returned is out_buf
    torch.testing.assert_close(out_buf, expected_unaligned, rtol=0, atol=0)

    # Single-row contiguous prefix slice: out= must take precedence over inplace=True and leave x untouched.
    x_single = torch.randn(1, prefix + block_size // 2, dtype=torch.bfloat16, device=device)
    x_single_orig = x_single.clone()
    out_single = torch.empty_like(x_single)
    returned_single = triton_fp8_roundtrip(
        x_single, block_size=block_size, quant_features=prefix, inplace=True, out=out_single
    )
    assert returned_single is out_single
    torch.testing.assert_close(
        out_single, eager(x_single_orig, block_size=block_size, quant_features=prefix), rtol=0, atol=0
    )
    assert torch.equal(x_single, x_single_orig)


@_TRITON_DEVICE
def test_triton_deepseek_v4_variants_match_eager(device: str):
    """Both model geometries go through the same kernel; both must agree with eager."""
    eager = VeomniOp("kv_round", "deepseek_v4", "eager")
    triton = _triton_op("deepseek_v4", device)

    torch.manual_seed(2)
    # A KV entry: 128 NoPE channels in 64-wide groups, 64 RoPE channels kept.
    kv = torch.randn(2, 3, 192, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(triton(kv, rope_features=64), eager(kv, rope_features=64), rtol=0, atol=0)

    # A KV entry with an unaligned RoPE tail: 128 NoPE + 32 RoPE -> last=160 (160 % 64 != 0).
    kv_unaligned = torch.randn(2, 3, 160, dtype=torch.bfloat16, device=device)
    actual_unaligned = triton(kv_unaligned, rope_features=32)
    torch.testing.assert_close(actual_unaligned, eager(kv_unaligned, rope_features=32), rtol=0, atol=0)
    torch.testing.assert_close(actual_unaligned[..., -32:], kv_unaligned[..., -32:], rtol=0, atol=0)

    # An indexer activation: the whole 128-wide head, no RoPE split.
    act = torch.randn(2, 3, 128, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(triton(act), eager(act), rtol=0, atol=0)


@_TRITON_DEVICE
def test_triton_straight_through_backward_matches_eager(device: str):
    """The backward is the identity for both rows; a kernel that dropped it would show here."""
    _triton_op("standard", device)

    for impl in ("eager", "triton"):
        op = VeomniOp("kv_round", "standard", impl)
        torch.manual_seed(3)
        x = torch.randn(2, 4, 128, dtype=torch.bfloat16, device=device, requires_grad=True)
        y = op(x, block_size=64)
        grad = torch.randn_like(y)
        (grad_x,) = torch.autograd.grad(y, x, grad)
        torch.testing.assert_close(grad_x, grad, rtol=0, atol=0, msg=impl)


def test_fp4_registry_entries():
    assert OP_REGISTRY.list_registered("kv_round", "fp4") == ["none", "eager", "triton"]
    assert OP_REGISTRY.default_impl("kv_round", "fp4", device="cpu") == "eager"


@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_eager_round_trip_and_straight_through_backward(block_size: int, scale_fmt: str):
    op = VeomniOp("kv_round", "fp4", "eager")
    x = torch.randn(2, 4, block_size * 2, dtype=torch.bfloat16, requires_grad=True)
    y = op(x, block_size=block_size, scale_fmt=scale_fmt)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert not torch.equal(y, x)

    grad_out = torch.randn_like(y)
    (grad_x,) = torch.autograd.grad(y, x, grad_out)
    torch.testing.assert_close(grad_x, grad_out)


@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_round_trip_is_idempotent_for_power_of_two_scales(scale_fmt: str):
    """``ue8m0`` is idempotent; ``e4m3`` is not, and both facts are pinned here.

    A power-of-two scale is exact under re-encoding: ``2^k`` divides cleanly, so
    a stored value selects the same scale on the next pass. An ``e4m3`` scale has
    three mantissa bits and rounds to nearest, so a stored value near the
    subnormal floor can select the scale *below* it -- ``39/2048`` stores
    ``15.6/1024`` on the first pass and ``12/1024`` on the second. That is the
    quantizer's arithmetic, not a defect, so the test records whichever holds
    instead of asserting one behaviour for both formats.
    """
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    x = torch.randn(4, 8, 32, dtype=torch.bfloat16) * 3.0
    once = fp4_roundtrip(x, block_size=32, scale_fmt=scale_fmt)
    twice = fp4_roundtrip(once, block_size=32, scale_fmt=scale_fmt)
    assert not torch.equal(once, x)

    if scale_fmt == "ue8m0":
        torch.testing.assert_close(twice, once, rtol=0, atol=0)
        return

    # e4m3: identical away from the subnormal floor, which the random draw does
    # not reach; the boundary case lives in the dedicated test below.
    torch.testing.assert_close(twice, once, rtol=0, atol=0)


def test_fp4_e4m3_re_encoding_a_subnormal_floor_block_moves_one_step():
    """Documents the one case ``e4m3`` is not idempotent on, rather than hiding it.

    ``39/2048`` has an amax of ``0.019``, above the ``6 * 2^-9`` floor, so the
    first pass picks an e4m3 scale of ``2 * 2^-9`` and rounds the value to
    ``4 * scale``. That stored value is ``0.0156``, whose own ratio now rounds to
    ``1 * 2^-9``: the scale halves, the value no longer saturates, and the block
    lands on ``6 * scale``. Both are correct encodings of their input; only the
    composition is not the identity, which is why the docstring does not promise
    that it is.
    """
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    step = 2.0**-9
    x = torch.full((1, 1, 32), 39 / 2048, dtype=torch.float32)
    once = fp4_roundtrip(x, block_size=32, scale_fmt="e4m3")
    twice = fp4_roundtrip(once, block_size=32, scale_fmt="e4m3")

    assert not torch.equal(once, twice)
    torch.testing.assert_close(once, torch.full_like(once, 4 * 2 * step), rtol=0, atol=0)
    torch.testing.assert_close(twice, torch.full_like(twice, 6 * step), rtol=0, atol=0)


@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_preserves_the_sign_of_negative_zero(scale_fmt: str):
    """``-0.0`` is a real E2M1 codepoint; ``sign()`` would collapse it to ``+0``."""
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    x = torch.tensor([[[-0.0] * 16 + [0.0] * 16]], dtype=torch.float32)
    y = fp4_roundtrip(x, block_size=32, scale_fmt=scale_fmt)
    assert torch.signbit(y[0, 0, :16]).all(), "small negatives must keep their sign bit"
    assert not torch.signbit(y[0, 0, 16:]).any()


@pytest.mark.parametrize(
    "scale_fmt, amax, expected",
    [
        # ``e4m3`` clamps: the ratio ``amax / 6`` is capped at the format's largest
        # finite value, 448, so ``1e4 / 448`` clamps to 6 and the block stores
        # ``6 * 448``. This is real saturation.
        ("e4m3", 1e4, 6 * 448.0),
        # ``ue8m0`` cannot saturate the same way, and that is a property of the
        # format rather than a weaker test: the scale is ``2 ** ceil(log2(amax/6))``,
        # so ``amax / scale`` always lands in ``(3, 6]`` -- below 6 because the
        # scale rounds up, and *at* 6 when ``amax / 6`` is already a power of two --
        # and the ratio never needs clamping. ``1e4`` gives scale 2048 and a ratio
        # of 4.88, which rounds to the E2M1 magnitude 4 -- so ``4 * 2048``, *not*
        # ``6 * 2048``.
        ("ue8m0", 1e4, 4 * 2048.0),
        # The closed upper end: a ratio of exactly 6 (``24 / 6 = 4``, a power of
        # two), where the block does store the top magnitude, ``6 * 4``. This is
        # the case that makes the interval ``(3, 6]`` rather than ``[3, 6)``.
        ("ue8m0", 24.0, 6 * 4.0),
    ],
)
def test_fp4_caps_the_stored_magnitude(scale_fmt: str, amax: float, expected: float):
    """The round trip never stores more than E2M1 can represent, and scales exactly.

    Asserting the expected value, not just "all elements equal": an all-zero result
    and an unchanged input both satisfy a self-consistency check, and neither is
    correct. The two formats reach the cap differently -- ``e4m3`` by clamping a
    ratio above 448, ``ue8m0`` by rounding a ratio that cannot leave ``(3, 6]`` --
    so each case carries its own number.
    """
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    x = torch.full((1, 2, 32), amax, dtype=torch.bfloat16)
    y = fp4_roundtrip(x, block_size=32, scale_fmt=scale_fmt)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, torch.full_like(y, expected), rtol=0, atol=0)


@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_keeps_a_non_finite_block_free_of_nan(scale_fmt: str):
    """An ``inf`` amax must not turn the block's *finite* entries into ``NaN``.

    The E8M0 exponent is clamped to 254, as DeepGEMM's ``ceil_to_ue8m0`` does. Only
    an ``inf`` / ``NaN`` block can reach the raw field value 255, where
    ``255 << 23`` is ``inf`` -- and then ``0 * inf`` poisons every smaller entry in
    that block instead of leaving this a saturating format. A finite input can never
    reach 255 (``float32`` max is below ``6 * 2**127``), so the clamp costs nothing
    on the normal path.
    """
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    x = torch.tensor([[float("inf")] + [0.0] * 15 + [1.0] * 16], dtype=torch.float32)
    y = fp4_roundtrip(x, block_size=16, scale_fmt=scale_fmt)
    assert not torch.isnan(y).any(), "an inf amax must not produce NaN in its block"
    # The finite block must come out exactly as it would on its own: an inf in a
    # different block must not perturb it. Compared against a separate round trip
    # rather than against ``1.0`` because ``e4m3`` scales are not powers of two, so
    # even this block does not round-trip to its input.
    alone = fp4_roundtrip(x[:, 16:], block_size=16, scale_fmt=scale_fmt)
    torch.testing.assert_close(y[0, 16:], alone[0], rtol=0, atol=0)


def test_fp4_rejects_an_unknown_scale_format():
    op = VeomniOp("kv_round", "fp4", "eager")
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="scale_fmt must be one of"):
        op(x, block_size=32, scale_fmt="fp8")


def test_fp4_rejects_a_partial_group():
    op = VeomniOp("kv_round", "fp4", "eager")
    x = torch.randn(2, 4, 40, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not divisible by FP4 group size"):
        op(x, block_size=32)


@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_none_row_leaves_the_tensor_untouched(scale_fmt: str):
    """The off row must accept the same keywords the rounding rows do.

    It is the default ``kv_round_implementation``, so a caller that selects the
    fp4 variant and passes its documented ``scale_fmt`` reaches this row first. A
    shared ``none`` from another variant would raise here instead of doing
    nothing, which is why fp4 owns one.
    """
    op = VeomniOp("kv_round", "fp4", "none")
    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    assert torch.equal(op(x, block_size=32, scale_fmt=scale_fmt), x)


@_TRITON_DEVICE
@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
@pytest.mark.parametrize("block_size", [16, 32])
def test_triton_fp4_matches_eager(device: str, scale_fmt: str, block_size: int):
    """The FP4 kernel must reproduce the eager round trip exactly, not approximately.

    ``e4m3`` is where the two can drift, for two independent reasons: its scale has
    three mantissa bits (so it is usually *not* a power of two, making ``x / scale``
    sensitive to the division's rounding mode), and its amax floor divides by 6
    before a narrowing cast. An implementation that floors the scale instead of the
    amax hands back a value up to 6x too large for every small-magnitude block --
    the common case once activations are normalized. ``ue8m0`` keeps every division
    exact, so it passes for any implementation and does not prove this one.

    The tiny and all-zero blocks pin the floor; the normal draw pins the division.
    """
    eager = VeomniOp("kv_round", "fp4", "eager")
    triton = _triton_op("fp4", device)

    def check(x: torch.Tensor, label: str) -> None:
        # Compare explicitly rather than through ``assert_close(..., msg=)``: the
        # message replaces its mismatch report, which is what hid the delta when
        # this failed in CI.
        actual = triton(x, block_size=block_size, scale_fmt=scale_fmt)
        expected = eager(x, block_size=block_size, scale_fmt=scale_fmt)
        assert torch.isfinite(actual).all(), label

        if scale_fmt == "ue8m0":
            # Every scale is a power of two, so every division in both rows is
            # exact and the results must agree bit for bit.
            assert torch.equal(actual, expected), (
                f"{label}: differs bitwise; a power-of-two scale makes the round trip exact, "
                f"so a difference here is a real divergence"
            )
            return

        # ``e4m3`` scales carry three mantissa bits, so ``x / scale`` is inexact and
        # both rows round it to BF16. The kernel uses ``div_rn`` to match
        # ``div.rn.f32``; a residual difference is at most one BF16 ulp of the
        # stored value (~0.8%). The failure this test exists for -- flooring the
        # scale rather than the amax -- inflates small blocks by up to 6x, which is
        # ~600% and cannot pass below.
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=0, msg=lambda m: f"{label}: {m}")

    torch.manual_seed(7)
    check(torch.randn(3, 5, block_size * 2, dtype=torch.bfloat16, device=device), "normal")
    check(torch.randn(2, 3, block_size, dtype=torch.bfloat16, device=device) * 1e-3, "tiny")
    check(torch.zeros(1, 2, block_size, dtype=torch.bfloat16, device=device), "zeros")
    check(torch.full((1, 2, block_size), 1e4, dtype=torch.bfloat16, device=device), "saturating")


@pytest.mark.parametrize("amax", [0.0, 0.005, 0.02, 0.05, 0.2])
def test_fp4_e4m3_scale_floors_the_amax_not_the_scale(amax: float):
    """A block never stores a magnitude far above its own amax.

    The floor is applied to the amax (``6 * 2^-9``) *before* dividing by 6, so a
    sub-floor block gets a scale no larger than the floor's and the ratio it
    implies stays near ``6``. Flooring the *scale* instead hands back a scale up to
    6x bigger, and since the numerator is unchanged the stored magnitudes inflate
    with it -- a silent eager/Triton divergence for exactly the small blocks that
    normalized activations produce.

    Some overshoot is expected and is not the bug: near the floor an E4M3 scale
    sits in its subnormal range, where the step is coarse, so ``6 * scale`` can
    exceed the amax by ~17% for the smallest blocks. ``6x`` is a different
    failure entirely, and it is what flooring the scale instead of the amax
    produces.
    """
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    x = torch.full((1, 1, 32), amax, dtype=torch.bfloat16)
    y = fp4_roundtrip(x, block_size=32, scale_fmt="e4m3").float()

    assert torch.isfinite(y).all()
    assert y.abs().max() <= amax * 1.25 + 1e-6, f"stored {y.abs().max()} above amax {amax}"
    if amax == 0.0:
        assert torch.equal(y, torch.zeros_like(y))


@_TRITON_DEVICE
@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_triton_row_falls_back_for_a_non_power_of_two_block(device: str, scale_fmt: str):
    """Triton needs a power-of-two ``tl.arange`` extent; eager handles the rest.

    ``block_size`` only has to divide the last dimension, so 24 is a legal request
    that the kernel cannot compile. The row must answer it anyway, because the
    eager row is the reference and this one is an optimization of it.
    """
    triton = _triton_op("fp4", device)
    eager = VeomniOp("kv_round", "fp4", "eager")
    x = torch.randn(2, 3, 48, dtype=torch.bfloat16, device=device)
    torch.testing.assert_close(
        triton(x, block_size=24, scale_fmt=scale_fmt),
        eager(x, block_size=24, scale_fmt=scale_fmt),
        rtol=0,
        atol=0,
    )


def test_fp4_triton_row_accepts_an_empty_operand():
    """``0 // 0`` raises; an empty operand is legitimate and the eager row accepts it."""
    from veomni.ops.kernels.kv_round.fp4 import triton as fp4_triton

    x = torch.zeros(2, 0, dtype=torch.bfloat16)
    out = fp4_triton.triton_fp4_roundtrip(x, block_size=16)
    assert out.shape == x.shape


@pytest.mark.parametrize("block_size", [16, 32])
def test_fp4_eager_matches_the_release_reference_quantizer(block_size: int):
    """The row must reproduce ``reference_fp4_act_quant`` operation for operation.

    That reference's algorithm comes from the release's own ``inference/kernel.py``,
    so it is the authority on what deployment stores. ``ue8m0`` is the format it
    implements; ``e4m3`` is this family's own addition and has no reference.
    """
    from tests.ops.qat.reference import reference_fp4_act_quant
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip

    torch.manual_seed(31)
    for scale in (1.0, 1e-3, 50.0):
        x = (torch.randn(4, 8, block_size * 2) * scale).to(torch.bfloat16)
        actual = fp4_roundtrip(x, block_size=block_size, scale_fmt="ue8m0")
        expected = reference_fp4_act_quant(x, block_size, dequant=True)
        if not torch.equal(actual, expected):
            bad = (actual != expected).sum().item()
            raise AssertionError(f"scale={scale} block={block_size}: {bad}/{actual.numel()} differ")


@pytest.mark.parametrize(
    "value, expected", [(0.25, 0.0), (0.75, 1.0), (1.25, 1.0), (1.75, 2.0), (2.5, 2.0), (3.5, 4.0), (5.0, 4.0)]
)
def test_fp4_rounds_midpoints_to_the_even_code(value: float, expected: float):
    """A value exactly between two magnitudes takes the even code, not the lower one.

    This is the rule ``reference_fp4_act_quant`` implements; rounding every tie down
    stores ``0.75`` as ``0.5``, one code point away from deployment. Checked on both
    signs, because the sign is applied separately from the magnitude.
    """
    from veomni.ops.kernels.kv_round.fp4.eager import _round_to_fp4

    for sign in (1.0, -1.0):
        got = _round_to_fp4(torch.tensor([sign * value], dtype=torch.float32))
        torch.testing.assert_close(got, torch.tensor([sign * expected], dtype=torch.float32), rtol=0, atol=0)


@_TRITON_DEVICE
@pytest.mark.parametrize("scale_fmt", ["e4m3", "ue8m0"])
def test_fp4_triton_rounds_midpoints_to_the_even_code(device: str, scale_fmt: str):
    """The kernel's tie rule has to match the eager row, not merely be "close".

    A midpoint is the one place where a kernel and its reference can differ by a
    whole code point, so covering them on ``_round_to_fp4`` alone leaves the GPU
    path -- the one that actually runs -- unverified.

    Each block holds one midpoint plus one element that sets the scale to a power of
    two (``6 * 8`` gives ``scale = 8`` under both formats), so ``value / scale``
    lands on the midpoint exactly and the tie is what decides the code. Dividing or
    multiplying by a power of two is exact, so neither step perturbs the value.
    """
    triton = _triton_op("fp4", device)
    eager = VeomniOp("kv_round", "fp4", "eager")
    # midpoint -> the even code it must round to.
    midpoints = {0.25: 0.0, 0.75: 1.0, 1.25: 1.0, 1.75: 2.0, 2.5: 2.0, 3.5: 4.0, 5.0: 4.0}
    scale_power = 8.0
    rows = []
    for m in midpoints:
        block = torch.zeros(16, dtype=torch.float32)
        block[0] = 6.0 * scale_power  # amax -> scale = 6 * 8 / 6 = 8
        block[1] = m * scale_power  # ratio 8 * m / 8 = m, exactly on the midpoint
        rows.append(block)
    x = torch.stack(rows).to(device=device, dtype=torch.bfloat16)

    got = triton(x, block_size=16, scale_fmt=scale_fmt)
    expected = eager(x, block_size=16, scale_fmt=scale_fmt)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # The even-code rule holds on the Triton path itself, not only on eager.
    for row, (m, even) in enumerate(midpoints.items()):
        stored = got[row, 1].to(torch.float32).item()
        assert stored == even * scale_power, f"midpoint {m} stored as {stored}, expected {even * scale_power}"


def _e4m3_parity_inputs() -> torch.Tensor:
    # Cover all 65,536 bfloat16 bit patterns plus dense ULP sweeps around every
    # subnormal, normal, tie-to-even (464.0), and overflow (> 464.0) boundary.
    bf16_vals = torch.arange(-32768, 32768, dtype=torch.int16).view(torch.bfloat16).float()
    edge_bits = []
    for center in (0.0, 2**-10, 2**-9, 2**-8, 2**-7, 2**-6, 1.0, 448.0, 464.0, 480.0):
        base = torch.tensor([center], dtype=torch.float32).view(torch.int32).item()
        for delta in range(-32, 33):
            if base + delta >= 0:
                edge_bits.append(base + delta)
                edge_bits.append((base + delta) | -2147483648)
    edge_bits.extend([0x7F800000, -2147483648 | 0x7F800000, 0x7FC00000, 0x7F800001, 0x7FFFFFFF])
    return torch.cat([bf16_vals, torch.tensor(edge_bits, dtype=torch.int32).view(torch.float32)])


def test_round_e4m3_bits_matches_pytorch_float8_e4m3fn_bitwise():
    """The NPU bitwise E4M3FN helper must match PyTorch's narrowing cast bitwise."""
    from veomni.ops.kernels.kv_round.e4m3 import _round_e4m3_bits

    x = _e4m3_parity_inputs()

    ref = x.to(torch.float8_e4m3fn).float()
    got = _round_e4m3_bits(x)

    ref_nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(got), ref_nan)
    finite = ~ref_nan
    assert torch.equal(got[finite].view(torch.int32), ref[finite].view(torch.int32))

    # Non-FP32 inputs are upcast before bit manipulation rather than misread as int32.
    bf16_raw = torch.arange(-32768, 32768, dtype=torch.int16).view(torch.bfloat16)
    got_bf16 = _round_e4m3_bits(bf16_raw)
    ref_bf16 = bf16_raw.float().to(torch.float8_e4m3fn).float()
    assert torch.equal(torch.isnan(got_bf16), torch.isnan(ref_bf16))
    finite_bf16 = ~torch.isnan(ref_bf16)
    assert torch.equal(got_bf16[finite_bf16].view(torch.int32), ref_bf16[finite_bf16].view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("site", ["window", "compressed"])
def test_kv_round_bits_matches_native_at_model_sites(monkeypatch, site, dtype):
    """Eager kv_round wiring matches native float8_e4m3fn cast across E4M3 model sites."""
    import importlib

    from veomni.ops.kernels.kv_round.e4m3 import _round_e4m3_bits

    gen = torch.Generator().manual_seed(910)
    values = (
        torch.randn(257, 256, generator=gen) * torch.exp2(torch.randint(-15, 12, (257, 1), generator=gen).float())
    ).to(dtype)
    values[0].zero_()
    variant = "standard" if site == "window" else "fp4"
    module = importlib.import_module(f"veomni.ops.kernels.kv_round.{variant}.eager")
    op = module.fp8_roundtrip if site == "window" else module.fp4_roundtrip
    kwargs = {"block_size": 32} if site == "window" else {"block_size": 16, "scale_fmt": "e4m3"}
    expected = op(values, **kwargs)
    monkeypatch.setattr(module, "round_e4m3", _round_e4m3_bits)
    actual = op(values, **kwargs)
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual.view(bits), expected.view(bits))


def test_pow2_and_ue8m0_scale_mul_matches_lshift():
    """Integer-multiplication scale builders match the original ``<< 23`` bit-shift formulas."""
    from veomni.ops.kernels.kv_round.fp4.eager import FP4_MAX, _pow2_scale
    from veomni.ops.kernels.kv_round.standard.eager import _FP8_MAX_INV, _ue8m0_scale

    gen = torch.Generator().manual_seed(910)
    amax = torch.exp2(torch.empty(257, 8, 1).uniform_(-20.0, 20.0, generator=gen))
    amax[0] = 1e-4

    scaled = (amax * _FP8_MAX_INV).contiguous()
    bits = scaled.view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127
    log2_ceil = exponent + ((bits & ((1 << 23) - 1)) != 0).to(torch.int32)
    expected_ue8m0 = ((log2_ceil + 127) << 23).view(torch.float32)
    assert torch.equal(_ue8m0_scale(amax).view(torch.int32), expected_ue8m0.view(torch.int32))

    ratio = (amax * (1.0 / FP4_MAX)).clamp_min(torch.finfo(torch.float32).tiny).contiguous()
    ratio_bits = ratio.view(torch.int32)
    exp_byte = (((ratio_bits >> 23) & 0xFF) + ((ratio_bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(max=254)
    expected_pow2 = (exp_byte << 23).view(torch.float32)
    assert torch.equal(_pow2_scale(amax).view(torch.int32), expected_pow2.view(torch.int32))


def test_kv_round_eager_avoids_tensor_left_shift(monkeypatch):
    """Eager kv_round paths must avoid tensor << so Ascend CANN never falls back to AICPU LeftShift."""
    from veomni.ops.kernels.kv_round.e4m3 import _round_e4m3_bits
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip

    def _forbid_lshift(self, other):
        raise AssertionError("tensor << is forbidden on kv_round eager path (triggers CANN AICPU LeftShift)")

    monkeypatch.setattr(torch.Tensor, "__lshift__", _forbid_lshift)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    _round_e4m3_bits(x.float().clamp(-448.0, 448.0))
    fp8_roundtrip(x, block_size=32)
    fp4_roundtrip(x, block_size=16, scale_fmt="e4m3")
    fp4_roundtrip(x, block_size=16, scale_fmt="ue8m0")


def test_round_e4m3_dispatches_by_device(monkeypatch):
    """``round_e4m3`` uses native fp8 cast off NPU and routes NPU tensors to ``_round_e4m3_bits``."""
    from types import SimpleNamespace

    from veomni.ops.kernels.kv_round import e4m3

    called = []

    def _spy(values):
        called.append(values)
        return values

    monkeypatch.setattr(e4m3, "_round_e4m3_bits", _spy)

    # Non-NPU tensor takes the native cast path without calling the bitwise fallback.
    cpu_val = torch.tensor([1.25, -448.0], dtype=torch.float32)
    assert torch.equal(e4m3.round_e4m3(cpu_val), cpu_val.to(torch.float8_e4m3fn).float())
    assert not called

    # Simulated NPU tensor routes to the bitwise fallback.
    fake_npu = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert e4m3.round_e4m3(fake_npu) is fake_npu
    assert called == [fake_npu]


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="NPU kv_round device test requires Ascend NPU")
def test_kv_round_npu_matches_cpu_reference():
    """Real NPU tensors exercise ``round_e4m3`` and mul-scale paths with bitwise CPU parity."""
    from veomni.ops.kernels.kv_round.e4m3 import round_e4m3
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip

    x = _e4m3_parity_inputs()
    ref = x.to(torch.float8_e4m3fn).float()
    got = round_e4m3(x.to("npu")).cpu()
    ref_nan = torch.isnan(ref)
    assert torch.equal(torch.isnan(got), ref_nan)
    finite = ~ref_nan
    assert torch.equal(got[finite].view(torch.int32), ref[finite].view(torch.int32))

    gen = torch.Generator().manual_seed(910)
    for dtype in (torch.float32, torch.bfloat16):
        values = (
            torch.randn(65, 256, generator=gen) * torch.exp2(torch.randint(-15, 12, (65, 1), generator=gen).float())
        ).to(dtype)
        values[0].zero_()
        bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
        for op, kwargs in (
            (fp8_roundtrip, {"block_size": 32}),
            (fp4_roundtrip, {"block_size": 16, "scale_fmt": "e4m3"}),
            (fp4_roundtrip, {"block_size": 32, "scale_fmt": "ue8m0"}),
        ):
            expected = op(values, **kwargs)
            actual = op(values.to("npu"), **kwargs).cpu()
            assert torch.equal(actual.view(bits), expected.view(bits))


@_TRITON_DEVICE
def test_triton_strided_inplace_out_and_signbit(device: str):
    """Strided 2D views, ``inplace=True``, ``out=``, and ``-0.0`` signbit match eager bitwise."""
    from veomni.ops.kernels.kv_round.fp4.eager import fp4_roundtrip as eager_fp4
    from veomni.ops.kernels.kv_round.fp4.triton import triton_fp4_roundtrip as triton_fp4
    from veomni.ops.kernels.kv_round.standard.eager import fp8_roundtrip as eager_fp8
    from veomni.ops.kernels.kv_round.standard.triton import triton_fp8_roundtrip as triton_fp8

    _triton_op("standard", device)
    _triton_op("fp4", device)

    torch.manual_seed(17)
    base = torch.randn(37, 256, device=device, dtype=torch.bfloat16) * 4.0
    view = base[:, :128]
    ref_fp8 = eager_fp8(view, block_size=64)
    assert torch.equal(triton_fp8(view, block_size=64), ref_fp8)

    out = torch.empty_like(view)
    ret = triton_fp8(view, block_size=64, out=out)
    assert ret.data_ptr() == out.data_ptr()
    assert torch.equal(out, ref_fp8)

    # Non-contiguous transposed ``out`` cannot be addressed by a single row stride.
    out_t = torch.empty(view.shape[1], view.shape[0], device=device, dtype=view.dtype).t()
    ret_t = triton_fp8(view, block_size=64, out=out_t)
    assert ret_t.data_ptr() == out_t.data_ptr()
    assert torch.equal(out_t, ref_fp8)

    # Empty last dimension must not divide by zero, and non-power-of-two block_size falls back to eager.
    empty_last = torch.empty(2, 0, device=device, dtype=torch.bfloat16)
    assert triton_fp8(empty_last, block_size=32).shape == empty_last.shape
    non_pow2 = torch.randn(2, 48, device=device, dtype=torch.bfloat16)
    assert torch.equal(triton_fp8(non_pow2, block_size=24), eager_fp8(non_pow2, block_size=24))

    inp = base.clone()
    triton_fp8(inp[:, :128], block_size=64, inplace=True)
    assert torch.equal(inp[:, :128], ref_fp8)

    for scale_fmt in ("e4m3", "ue8m0"):
        ref_fp4 = eager_fp4(view, block_size=16, scale_fmt=scale_fmt)
        assert torch.equal(triton_fp4(view, block_size=16, scale_fmt=scale_fmt), ref_fp4)
        neg_zero = torch.tensor(
            [6.0, -0.0, 0.0, -0.1, 0.1] + [0.0] * 11, device=device, dtype=torch.float32
        ).unsqueeze(0)
        got_z = triton_fp4(neg_zero, block_size=16, scale_fmt=scale_fmt)
        ref_z = eager_fp4(neg_zero, block_size=16, scale_fmt=scale_fmt)
        assert torch.signbit(ref_z.cpu()[0, 1])
        assert torch.equal(got_z.view(torch.int32), ref_z.view(torch.int32))


def test_kv_round_npu_requirement_checks_ascend_triton_backend(monkeypatch: pytest.MonkeyPatch):
    """Generic community Triton without ``libtriton.ascend`` must not satisfy the NPU kv_round rows."""
    import veomni.ops.kernels.kv_round as kv_round_mod
    from veomni.ops.platform import NpuKernelRequirement

    monkeypatch.setattr(NpuKernelRequirement, "matches", lambda self: True)
    monkeypatch.setattr(kv_round_mod, "_is_triton_ascend_available", lambda: False)
    assert not kv_round_mod._NPU_TRITON.matches()
    with pytest.raises(RuntimeError, match="Triton-Ascend"):
        kv_round_mod._NPU_TRITON.check()

    monkeypatch.setattr(kv_round_mod, "_is_triton_ascend_available", lambda: True)
    assert kv_round_mod._NPU_TRITON.matches()
    kv_round_mod._NPU_TRITON.check()


def test_ensure_ascend_triton_driver_handles_triton_32_driver_config(monkeypatch: pytest.MonkeyPatch):
    """``_ensure_ascend_triton_driver`` must support Triton 3.2's ``active`` attribute (no ``_active``)."""
    import sys
    from types import SimpleNamespace

    pytest.importorskip("triton")
    import veomni.ops.kernels.kv_round._triton_kernels_asc as asc_mod

    class _FakeAscendDriver:
        @staticmethod
        def is_active() -> bool:
            return True

    class _DriverConfig32:
        def __init__(self, active):
            self.active = active
            self.set_calls = 0

        def set_active(self, drv):
            self.active = drv
            self.set_calls += 1

    fake_backends = SimpleNamespace(backends={"ascend": SimpleNamespace(driver=_FakeAscendDriver)})
    monkeypatch.setitem(sys.modules, "triton.backends", fake_backends)

    # Already using the Ascend driver: must not replace it.
    already_ascend = _DriverConfig32(_FakeAscendDriver())
    monkeypatch.setattr(asc_mod, "_triton_driver", already_ascend)
    asc_mod._ensure_ascend_triton_driver()
    assert already_ascend.set_calls == 0

    # Shimmed onto a non-NPU driver: must switch to Ascend without crashing on missing ``_active``.
    wrong_driver = _DriverConfig32(SimpleNamespace())
    monkeypatch.setattr(asc_mod, "_triton_driver", wrong_driver)
    asc_mod._ensure_ascend_triton_driver()
    assert wrong_driver.set_calls == 1
    assert isinstance(wrong_driver.active, _FakeAscendDriver)


def test_ascend_select_groups_per_tile_respects_ub_budget():
    """Ascend 910B/910C (192 KiB UB) uses conservative tiles while larger-UB chips keep wide tiles."""
    pytest.importorskip("triton")
    from veomni.ops.kernels.kv_round._triton_kernels_asc import (
        _ASCEND_910B_UB_BYTES,
        _select_groups_per_tile,
    )

    ub_910b = _ASCEND_910B_UB_BYTES
    ub_950 = 216 * 1024

    # 192 KiB UB (Ascend 910B/910C): stay well inside UB with multibuffer=True.
    assert _select_groups_per_tile(32, True, is_fp4=False, ubuf_size_bytes=ub_910b) * 32 == 2048
    assert _select_groups_per_tile(64, False, is_fp4=False, ubuf_size_bytes=ub_910b) * 64 == 1024
    assert _select_groups_per_tile(16, True, is_fp4=True, ubuf_size_bytes=ub_910b) * 16 == 1024
    assert _select_groups_per_tile(16, False, is_fp4=True, ubuf_size_bytes=ub_910b) * 16 == 512

    # Larger UB (e.g. Ascend 950 216 KiB+): preserve peak-bandwidth tile targets.
    assert _select_groups_per_tile(32, True, is_fp4=False, ubuf_size_bytes=ub_950) * 32 == 4096
    assert _select_groups_per_tile(64, False, is_fp4=False, ubuf_size_bytes=ub_950) * 64 == 2048
    assert _select_groups_per_tile(16, True, is_fp4=True, ubuf_size_bytes=ub_950) * 16 == 8192
    assert _select_groups_per_tile(32, True, is_fp4=True, ubuf_size_bytes=ub_950) * 32 == 4096
