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

import importlib.util
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import OP_REGISTRY, VeomniOp
from veomni.ops.kernels.rope.deepseek_v4 import cann as dsv4_rope_cann
from veomni.ops.kernels.rope.deepseek_v4 import eager as dsv4_rope_eager
from veomni.ops.platform import NpuKernelRequirement
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_name, get_device_type, get_torch_device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def test_cann_rope_falls_back_cleanly_on_cpu_and_trainable_tables():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(2, 16, 16, dtype=torch.float32, requires_grad=True)
    sin = torch.randn(2, 16, 16, dtype=torch.float32, requires_grad=True)

    out_c, saved_c = dsv4_rope_cann.forward(x, cos, sin, unsqueeze_dim=1)
    out_e, saved_e = dsv4_rope_eager.forward(x, cos, sin, unsqueeze_dim=1)
    assert torch.equal(out_c, out_e)

    grad_out = torch.randn_like(out_c)
    gx_c, gc_c, gs_c = dsv4_rope_cann.backward(grad_out, saved_c)
    gx_e, gc_e, gs_e = dsv4_rope_eager.backward(grad_out, saved_e)
    assert torch.equal(gx_c, gx_e)
    assert torch.equal(gc_c, gc_e)
    assert torch.equal(gs_c, gs_e)


def test_missing_cann_package_is_an_explicit_error():
    with (
        patch("veomni.ops.registry.get_device_type", return_value="npu"),
        patch.object(dsv4_rope_cann.AscendCannRopeRequirement, "matches", return_value=True),
        patch("veomni.ops.registry.is_package_available", return_value=False),
        pytest.raises(RuntimeError, match="cann_ops_transformer"),
    ):
        OP_REGISTRY.resolve("rope", "deepseek_v4", "cann")


@pytest.mark.parametrize("other", ["cpu", "npu:1"])
@pytest.mark.parametrize("side", ["cos", "sin", "both"])
def test_cross_device_tables_never_reach_vendor(other, side):
    # Device labels only. Never submit an invalid pointer to a real accelerator.
    x = SimpleNamespace(device="npu:0")
    cos = SimpleNamespace(device=other if side != "sin" else x.device)
    sin = SimpleNamespace(device=other if side != "cos" else x.device)
    with patch.object(dsv4_rope_cann, "_ops") as vendor, pytest.raises(ValueError, match="must share a device"):
        dsv4_rope_cann.forward(x, cos, sin)
    vendor.assert_not_called()


@pytest.mark.parametrize(
    "soc", [None, "Ascend950PR", "Ascend950DT_9582", "Ascend910_9500", "Ascend910B4", "Ascend910_9382", "Ascend910C"]
)
def test_cann_rope_soc_resolution(soc):
    dsv4_rope_cann._is_supported_soc.cache_clear()
    try:
        with (
            patch("veomni.ops.registry.get_device_type", return_value="npu"),
            patch("veomni.ops.registry.is_package_available", return_value=True),
            patch.object(NpuKernelRequirement, "matches", return_value=True),
            patch.object(dsv4_rope_cann, "get_torch_device") as device,
        ):
            device.return_value.is_available.return_value = soc is not None
            device.return_value.current_device.return_value = 0
            device.return_value.get_device_name.return_value = soc
            if soc in ("Ascend910_9382", "Ascend910C", "Ascend950PR", "Ascend950DT_9582", "Ascend910_9500"):
                assert OP_REGISTRY.resolve("rope", "deepseek_v4", "cann").forward is dsv4_rope_cann.forward
            else:
                with pytest.raises(RuntimeError, match="requires Ascend 910C"):
                    OP_REGISTRY.resolve("rope", "deepseek_v4", "cann")
            if soc is None:
                assert not dsv4_rope_cann.AscendCannRopeRequirement().matches()
                assert "cann" not in OP_REGISTRY.list_available("rope", "deepseek_v4")
                device.return_value.current_device.assert_not_called()
    finally:
        dsv4_rope_cann._is_supported_soc.cache_clear()


@pytest.mark.parametrize("dim", [5, 6, -6, -7])
def test_cann_rope_rejects_out_of_range_dims(dim):
    x = torch.randn(1, 8, 8, 64, dtype=torch.bfloat16)
    cos, sin = torch.randn(2, 1, 8, 16)
    with (
        patch.object(dsv4_rope_cann, "_ops") as vendor,
        patch.object(dsv4_rope_cann, "_is_npu_tensor", return_value=True),
        patch.object(dsv4_rope_cann, "_is_supported_soc", return_value=True),
        pytest.raises(IndexError),
    ):
        dsv4_rope_cann.forward(x, cos, sin, unsqueeze_dim=dim)
    vendor.assert_not_called()


def test_cann_rope_compact_tables():
    from veomni.models.transformers.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryTables

    x = torch.randn(2, 8, 16, 64, dtype=torch.bfloat16)
    cos, sin = torch.randn(2, 1, 16, 16, dtype=x.dtype)
    tables = DeepseekV4RotaryTables((cos, sin))
    with (
        patch.object(dsv4_rope_cann, "_ops") as vendor,
        patch.object(dsv4_rope_cann, "_is_npu_tensor", return_value=True),
        patch.object(dsv4_rope_cann, "_is_supported_soc", return_value=True),
    ):
        # Q, KV and the output rotation share three compact buffers across layers.
        states = [
            dsv4_rope_cann.forward(x, tables[0], coeff)[1]
            for _ in range(2)
            for coeff in (tables[1], tables[1], tables.inverse_sin)
        ]
        saved = [t for state in states for t in state.tensors]
        assert all(t.shape == (1, 16, 16) and t.dtype == torch.float32 for t in saved)
        assert len({t.untyped_storage().data_ptr() for t in saved}) == 3
        assert torch.equal(states[0].tensors[1], sin.float())
        assert torch.equal(states[-1].tensors[1], -sin.float())
        dsv4_rope_cann.backward(x, states[0])
        calls = vendor.return_value.inplace_partial_rotary_mul.call_args_list
        fwd, bwd = calls[0], calls[-1]
        assert fwd.args[1].shape == (2, 16, 1, 32)
        assert torch.equal(fwd.args[1][0, :, 0, ::2], cos[0])
        assert torch.equal(bwd.args[1], fwd.args[1])
        assert torch.equal(bwd.args[2], -fwd.args[2])


def test_cann_rope_accepts_inplace_and_conjugate():
    """CANN RoPE honors the shared ``inplace`` and ``conjugate`` contract of ``rope/deepseek_v4``."""
    x = torch.randn(2, 8, 16, 64, dtype=torch.bfloat16)
    cos, sin = torch.randn(2, 1, 16, 16, dtype=x.dtype)
    with (
        patch.object(dsv4_rope_cann, "_ops") as vendor,
        patch.object(dsv4_rope_cann, "_is_npu_tensor", return_value=True),
        patch.object(dsv4_rope_cann, "_is_supported_soc", return_value=True),
    ):
        _, saved = dsv4_rope_cann.forward(x, cos, sin, unsqueeze_dim=1, inplace=True, conjugate=True)
        dsv4_rope_cann.backward(x, saved)
        fwd, bwd = vendor.return_value.inplace_partial_rotary_mul.call_args_list
        assert torch.equal(fwd.args[2][0, :, 0, ::2], -sin[0].float())
        assert torch.equal(bwd.args[2], -fwd.args[2])

    # Unsupported dtype falls back to eager while preserving conjugate semantics.
    x_fp32 = torch.randn(2, 8, 16, 64, dtype=torch.float32)
    cos_fp32, sin_fp32 = torch.randn(2, 1, 16, 16, dtype=torch.float32)
    out_cann, _ = dsv4_rope_cann.forward(x_fp32, cos_fp32, sin_fp32, unsqueeze_dim=1, inplace=True, conjugate=True)
    out_eager, _ = dsv4_rope_eager.forward(x_fp32, cos_fp32, sin_fp32, unsqueeze_dim=1, conjugate=True)
    torch.testing.assert_close(out_cann, out_eager)


@pytest.fixture
def cann_910c():
    if (
        not IS_NPU_AVAILABLE
        or not get_torch_device().is_available()
        or importlib.util.find_spec("cann_ops_transformer") is None
    ):
        pytest.skip("requires Ascend NPU with cann_ops_transformer")
    if not get_device_name().startswith(dsv4_rope_cann._SUPPORTED_SOC_PREFIXES):
        pytest.skip("requires Ascend 910C or Ascend 950")


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.usefixtures("cann_910c")
@pytest.mark.parametrize(
    "unsqueeze_dim,dtype,table_batch",
    [(1, torch.bfloat16, 2), (2, torch.bfloat16, 2), (-3, torch.float16, 1), (-2, torch.float16, 1)],
)
@pytest.mark.parametrize("head_dim,rope_dim", [(512, 64), (128, 128), (64, 32)])
def test_cann_rope_real_npu_forward_backward_parity(
    unsqueeze_dim: int, head_dim: int, rope_dim: int, dtype, table_batch
):
    """Real-NPU parity: forward, backward, input immutability, and dtype/shape contracts."""
    device = torch.device(get_device_type())
    B, H, S = 2, 8, 128
    shape = (B, H, S, head_dim) if unsqueeze_dim % 4 == 1 else (B, S, H, head_dim)

    torch.manual_seed(42)
    x_base = torch.randn(shape, device=device, dtype=dtype)
    angles = torch.randn(table_batch, S, rope_dim // 2, device=device, dtype=torch.float32)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    grad_out = torch.randn(shape, device=device, dtype=dtype)

    op_cann = VeomniOp("rope", "deepseek_v4", "cann")
    op_eager = VeomniOp("rope", "deepseek_v4", "eager")

    x_c = x_base.clone().requires_grad_(True)
    x_c_orig = x_c.detach().clone()
    ops = dsv4_rope_cann._ops()
    grad_orig = grad_out.clone()
    with patch.object(ops, "inplace_partial_rotary_mul", wraps=ops.inplace_partial_rotary_mul) as kernel:
        out_c = op_cann(x_c, cos, sin, unsqueeze_dim=unsqueeze_dim)
        assert kernel.call_count == 1
        out_c.backward(grad_out)
    assert kernel.call_count == 2
    assert torch.equal(grad_out, grad_orig)

    x_e = x_base.clone().requires_grad_(True)
    out_e = op_eager(x_e, cos, sin, unsqueeze_dim=unsqueeze_dim)
    out_e.backward(grad_out)

    # Caller input must never be mutated in-place
    assert torch.equal(x_c.detach(), x_c_orig)
    assert out_c.shape == out_e.shape and out_c.dtype == out_e.dtype
    assert x_c.grad.shape == x_e.grad.shape and x_c.grad.dtype == x_e.grad.dtype

    assert torch.equal(out_c, out_e)
    assert torch.equal(x_c.grad, x_e.grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.usefixtures("cann_910c")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cann_rope_real_npu_checkpoint_parity_with_mixed_table_dtypes(dtype):
    """Checkpointed gradients match non-checkpointed even when first forward sees BF16 and recompute sees FP32."""
    device = torch.device(get_device_type())
    B, H, S, head_dim, rope_dim = 2, 8, 128, 512, 64
    torch.manual_seed(7)
    x_base = torch.randn(B, H, S, head_dim, device=device, dtype=dtype)
    angles = torch.randn(1, S, rope_dim // 2, device=device, dtype=torch.float32)
    cos_fp32 = torch.cos(angles)
    sin_fp32 = torch.sin(angles)
    grad_out = torch.randn_like(x_base)
    op_cann = VeomniOp("rope", "deepseek_v4", "cann")

    # Match the actual first pass, which received low-precision inputs.
    x_ref = x_base.clone().requires_grad_(True)
    out_ref = op_cann(x_ref, cos_fp32.to(dtype), sin_fp32.to(dtype), unsqueeze_dim=1)
    out_ref.backward(grad_out)

    # Non-reentrant checkpoint simulating FSDP2 casting cos/sin to BF16 on pass 1 and keeping FP32 on recompute
    pass_count = 0

    def _block(x_in: torch.Tensor) -> torch.Tensor:
        nonlocal pass_count
        pass_count += 1
        c = cos_fp32.to(x_in.dtype) if pass_count == 1 else cos_fp32
        s = sin_fp32.to(x_in.dtype) if pass_count == 1 else sin_fp32
        return op_cann(x_in, c, s, unsqueeze_dim=1)

    x_ckpt = x_base.clone().requires_grad_(True)
    out_ckpt = checkpoint(_block, x_ckpt, use_reentrant=False)
    out_ckpt.backward(grad_out)

    assert pass_count == 2
    assert torch.equal(out_ckpt.detach(), out_ref.detach())
    assert torch.equal(x_ckpt.grad, x_ref.grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.usefixtures("cann_910c")
@pytest.mark.parametrize(
    "dtype,width", [(torch.bfloat16, 128), (torch.float16, 128), (torch.float32, 128), (torch.float32, 129)]
)
def test_inference_cache_and_cancellation_against_original_tables(dtype, width):
    device = torch.device(get_device_type())
    with torch.inference_mode():
        angles = torch.linspace(0.76, 0.81, 64, device=device).view(1, 64, 1).expand(1, 64, 32)
        cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    x = torch.full((1, 2, 64, width), 4.0, dtype=torch.bfloat16, device=device, requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    y = VeomniOp("rope", "deepseek_v4", "cann")(x, cos, sin)
    expected = VeomniOp("rope", "deepseek_v4", "eager")(ref, cos.clone(), sin.clone())
    y.backward(x.detach())
    expected.backward(x.detach())
    assert torch.equal(y, expected)
    assert torch.equal(x.grad, ref.grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.usefixtures("cann_910c")
@pytest.mark.parametrize("cos_grad,sin_grad", [(True, True), (True, False), (False, True)])
def test_cann_rope_real_npu_trainable_tables_fallback(cos_grad: bool, sin_grad: bool):
    """Verify NPU fallback matches eager gradients when cos and/or sin require gradients."""
    device = torch.device(get_device_type())
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(2, 16, 16, device=device, dtype=torch.float32, requires_grad=cos_grad)
    sin = torch.randn(2, 16, 16, device=device, dtype=torch.float32, requires_grad=sin_grad)

    out_c, saved_c = dsv4_rope_cann.forward(x, cos, sin, unsqueeze_dim=1)
    out_e, saved_e = dsv4_rope_eager.forward(x, cos, sin, unsqueeze_dim=1)
    assert torch.equal(out_c, out_e)

    grad_out = torch.randn_like(out_c)
    gx_c, gc_c, gs_c = dsv4_rope_cann.backward(grad_out, saved_c)
    gx_e, gc_e, gs_e = dsv4_rope_eager.backward(grad_out, saved_e)
    assert torch.equal(gx_c, gx_e)
    assert (gc_c is None) == (gc_e is None)
    assert (gs_c is None) == (gs_e is None)
    if gc_c is not None:
        assert torch.equal(gc_c, gc_e)
    if gs_c is not None:
        assert torch.equal(gs_c, gs_e)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.usefixtures("cann_910c")
@pytest.mark.parametrize("head_dim,rope_dim", [(65, 32), (1026, 64)])
def test_cann_rope_real_npu_unsupported_head_dim_fallback(head_dim: int, rope_dim: int):
    """Verify odd or >1024 head widths fall back cleanly to eager on NPU."""
    device = torch.device(get_device_type())
    torch.manual_seed(1)
    x = torch.randn(1, 2, 8, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.ones(1, 8, rope_dim // 2, device=device, dtype=torch.float32)
    sin = torch.zeros(1, 8, rope_dim // 2, device=device, dtype=torch.float32)

    out_c, saved_c = dsv4_rope_cann.forward(x, cos, sin, unsqueeze_dim=1)
    out_e, saved_e = dsv4_rope_eager.forward(x, cos, sin, unsqueeze_dim=1)
    assert torch.equal(out_c, out_e)

    grad_out = torch.randn_like(out_c)
    gx_c, _, _ = dsv4_rope_cann.backward(grad_out, saved_c)
    gx_e, _, _ = dsv4_rope_eager.backward(grad_out, saved_e)
    assert torch.equal(gx_c, gx_e)


@pytest.mark.parametrize("text_impl", ["cann", "triton"])
def test_v41_vision_attention_requires_override_for_unsupported_root_rope(text_impl):
    from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionAttention

    ops = {"rotary_pos_emb_implementation": text_impl, "attn_implementation": "sdpa"}
    config = SimpleNamespace(num_attention_heads=2, head_dim=16, hidden_size=32, ops_implementation=ops)
    with pytest.raises(KeyError, match=rf"'rope' variant='full' impl='{text_impl}'"):
        DeepseekV41VisionAttention(config)

    ops["rotary_pos_emb_vision_implementation"] = "eager"
    assert DeepseekV41VisionAttention(config).veomni_rope.impl == "eager"
