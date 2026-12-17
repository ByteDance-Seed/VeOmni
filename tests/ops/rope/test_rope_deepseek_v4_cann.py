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

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import VeomniOp
from veomni.ops.kernels.rope.deepseek_v4 import cann as dsv4_rope_cann
from veomni.ops.kernels.rope.deepseek_v4 import eager as dsv4_rope_eager
from veomni.utils.device import IS_NPU_AVAILABLE, get_device_type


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


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
@pytest.mark.parametrize("unsqueeze_dim", [1, 2])
@pytest.mark.parametrize("head_dim,rope_dim", [(512, 64), (128, 128), (64, 32)])
def test_cann_rope_real_npu_forward_backward_parity(unsqueeze_dim: int, head_dim: int, rope_dim: int):
    """Real-NPU parity: forward, backward, input immutability, and dtype/shape contracts."""
    device = torch.device(get_device_type())
    B, H, S = 2, 8, 128
    shape = (B, H, S, head_dim) if unsqueeze_dim == 1 else (B, S, H, head_dim)

    torch.manual_seed(42)
    x_base = torch.randn(shape, device=device, dtype=torch.bfloat16)
    angles = torch.randn(B, S, rope_dim // 2, device=device, dtype=torch.float32)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    grad_out = torch.randn(shape, device=device, dtype=torch.bfloat16)

    op_cann = VeomniOp("rope", "deepseek_v4", "cann")
    op_eager = VeomniOp("rope", "deepseek_v4", "eager")

    x_c = x_base.clone().requires_grad_(True)
    x_c_orig = x_c.detach().clone()
    out_c = op_cann(x_c, cos, sin, unsqueeze_dim=unsqueeze_dim)
    out_c.backward(grad_out)

    x_e = x_base.clone().requires_grad_(True)
    out_e = op_eager(x_e, cos, sin, unsqueeze_dim=unsqueeze_dim)
    out_e.backward(grad_out)

    # Caller input must never be mutated in-place
    assert torch.equal(x_c.detach(), x_c_orig)
    assert out_c.shape == out_e.shape and out_c.dtype == out_e.dtype
    assert x_c.grad.shape == x_e.grad.shape and x_c.grad.dtype == x_e.grad.dtype

    # Forward & backward parity against eager (BF16 1-ULP tolerance)
    torch.testing.assert_close(out_c.detach(), out_e.detach(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(x_c.grad, x_e.grad, atol=1e-2, rtol=1e-2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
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
@pytest.mark.skipif(
    not IS_NPU_AVAILABLE or importlib.util.find_spec("cann_ops_transformer") is None,
    reason="requires Ascend NPU with cann_ops_transformer",
)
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


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
def test_v41_vision_attention_ignores_root_cann_rope_and_honors_vision_override():
    """Root rotary_pos_emb_implementation='cann' must not break V4.1 vision's ('rope', 'full') op."""
    from types import SimpleNamespace

    from veomni.models.seed_omni.modules.deepseek_v41.vision.modeling import DeepseekV41VisionAttention

    cfg_root_cann = SimpleNamespace(
        num_attention_heads=2,
        head_dim=16,
        hidden_size=32,
        ops_implementation={"rotary_pos_emb_implementation": "cann", "attn_implementation": "sdpa"},
    )
    attn = DeepseekV41VisionAttention(cfg_root_cann)
    assert attn.veomni_rope.impl == VeomniOp("rope", "full").impl

    cfg_vision_override = SimpleNamespace(
        num_attention_heads=2,
        head_dim=16,
        hidden_size=32,
        ops_implementation={
            "rotary_pos_emb_implementation": "cann",
            "rotary_pos_emb_vision_implementation": "eager",
            "attn_implementation": "sdpa",
        },
    )
    attn_override = DeepseekV41VisionAttention(cfg_vision_override)
    assert attn_override.veomni_rope.impl == "eager"
