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

"""Gated MLP eager vs HF, and fused impls vs eager.

Every row takes the MLP module and returns the block's output, so the calls below
pass ``(mlp, x)`` -- the same shape a model's patched forward uses.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import DeepseekV4Config, Gemma3TextConfig, Qwen3Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts
from transformers.models.gemma3.modeling_gemma3 import Gemma3MLP
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.ops.tol import (
    EAGER_ATOL,
    EAGER_GRAD_ATOL,
    EAGER_GRAD_RTOL,
    EAGER_RTOL,
    SWIGLU_FUSED_ATOL,
    SWIGLU_FUSED_GRAD_ATOL,
    SWIGLU_FUSED_GRAD_RTOL,
    SWIGLU_FUSED_RTOL,
)
from veomni.ops import resolve_op
from veomni.ops.activation import supported_activations
from veomni.ops.kernels.gated_mlp.geglu import liger_kernel as geglu_liger
from veomni.ops.kernels.gated_mlp.geglu.eager import gelu_tanh_mul_backward
from veomni.ops.kernels.gated_mlp.standard import liger_kernel as standard_liger
from veomni.utils.device import IS_CUDA_AVAILABLE
from veomni.utils.import_utils import is_package_available


#: Nothing in this file launches a worker, so a case that never asks for a GPU
#: should not be charged one. ``default_plan`` assumes ``accelerator``, so an
#: unmarked case books a card it would leave idle.
_cpu = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _empty_bias(weight: Tensor) -> Tensor:
    return weight.new_empty(0)


def _bias(linear: nn.Linear) -> Tensor:
    return linear.bias if linear.bias is not None else _empty_bias(linear.weight)


def _mlp_args(mlp: nn.Module, x: Tensor) -> tuple[nn.Module, Tensor]:
    return mlp, x


def _mlp_of(gate: nn.Linear, up: nn.Linear, down: nn.Linear) -> nn.Module:
    """A stand-in MLP block around three projections."""
    mlp = nn.Module()
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = gate, up, down
    return mlp


def _mlp_from_tensors(
    gate_w: Tensor,
    gate_b: Tensor,
    up_w: Tensor,
    up_b: Tensor,
    down_w: Tensor,
    down_b: Tensor,
) -> nn.Module:
    """A stand-in MLP block whose projections are the given tensors.

    An empty bias means the projection has none, which is exactly how the rows read
    it: ``nn.Linear(bias=False)``, so ``.grad`` stays ``None`` for a bias the model
    does not have.
    """
    layers = []
    for weight, bias in ((gate_w, gate_b), (up_w, up_b), (down_w, down_b)):
        layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias.numel() > 0)
        layer.weight = nn.Parameter(weight.detach().clone())
        layer.bias = nn.Parameter(bias.detach().clone()) if bias.numel() > 0 else None
        layers.append(layer)
    return _mlp_of(*layers)


def _reference(
    mlp: nn.Module,
    x: Tensor,
    *,
    tanh_gelu: bool = False,
    swiglu_limit: float | None = None,
    clamp_dtype: str = "fp32",
):
    """The plain-PyTorch MLP the rows are compared against."""
    gate, up = mlp.gate_proj(x), mlp.up_proj(x)
    if swiglu_limit is not None:
        if clamp_dtype == "fp32":
            gate = gate.float().clamp(max=swiglu_limit)
            up = up.float().clamp(min=-swiglu_limit, max=swiglu_limit)
        elif clamp_dtype == "input":
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        else:
            raise ValueError(f"unknown clamp_dtype={clamp_dtype!r}")
    activation = F.gelu(gate, approximate="tanh") if tanh_gelu else F.silu(gate)
    hidden_state = activation * up
    if hidden_state.dtype != x.dtype:
        hidden_state = hidden_state.to(dtype=x.dtype)
    return mlp.down_proj(hidden_state)


def _tiny_qwen3_mlp(hidden_size: int = 64, intermediate_size: int = 128) -> Qwen3MLP:
    config = Qwen3Config(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_act="silu",
    )
    return Qwen3MLP(config)


def _copy_linear(src: nn.Linear) -> nn.Linear:
    dst = nn.Linear(src.in_features, src.out_features, bias=src.bias is not None)
    dst.load_state_dict(src.state_dict())
    return dst


def test_eager_matches_hf():
    torch.manual_seed(0)
    mlp_h = _tiny_qwen3_mlp()
    mlp_e = _tiny_qwen3_mlp()
    mlp_e.load_state_dict(mlp_h.state_dict())
    x = torch.randn(2, 16, mlp_h.hidden_size, dtype=torch.float32)

    x_h = x.detach().requires_grad_(True)
    out_h = mlp_h(x_h)

    x_e = x.detach().requires_grad_(True)
    wrapper = resolve_op("gated_mlp", "standard", "eager").wrapper
    out_e = wrapper(*_mlp_args(mlp_e, x_e))
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    for param_e, param_h in zip(mlp_e.parameters(), mlp_h.parameters(), strict=True):
        assert torch.allclose(param_e.grad, param_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_eager_matches_biased_linears():
    torch.manual_seed(1)
    hidden, intermediate = 64, 128
    gate_h = nn.Linear(hidden, intermediate, bias=True)
    up_h = nn.Linear(hidden, intermediate, bias=True)
    down_h = nn.Linear(intermediate, hidden, bias=True)
    gate_e = _copy_linear(gate_h)
    up_e = _copy_linear(up_h)
    down_e = _copy_linear(down_h)
    x = torch.randn(2, 16, hidden, dtype=torch.float32)

    x_h = x.detach().requires_grad_(True)
    out_h = down_h(F.silu(gate_h(x_h)) * up_h(x_h))

    x_e = x.detach().requires_grad_(True)
    wrapper = resolve_op("gated_mlp", "standard", "eager").wrapper
    out_e = wrapper(_mlp_of(gate_e, up_e, down_e), x_e)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(gate_e.weight.grad, gate_h.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(gate_e.bias.grad, gate_h.bias.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(up_e.weight.grad, up_h.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(up_e.bias.grad, up_h.bias.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(down_e.weight.grad, down_h.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(down_e.bias.grad, down_h.bias.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize(
    ("impl", "device"),
    (
        ("eager", "cpu"),
        pytest.param("eager", "cuda", marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="needs CUDA")),
        pytest.param(
            "liger_kernel",
            "cuda",
            marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="Liger SwiGLU needs CUDA"),
        ),
    ),
)
@pytest.mark.parametrize("swiglu_limit", (None, 1.0), ids=("plain", "clamped"))
def test_autocast_forward_backward_matches_pytorch(impl: str, device: str, swiglu_limit: float | None):
    if impl == "liger_kernel":
        pytest.importorskip("liger_kernel")

    torch.manual_seed(12)
    hidden, intermediate = 64, 128
    weights = (
        torch.randn(intermediate, hidden, device=device) * 0.1,
        torch.randn(intermediate, device=device) * 0.1,
        torch.randn(intermediate, hidden, device=device) * 0.1,
        torch.randn(intermediate, device=device) * 0.1,
        torch.randn(hidden, intermediate, device=device) * 0.1,
        torch.randn(hidden, device=device) * 0.1,
    )
    reference_mlp = _mlp_from_tensors(*weights)
    actual_mlp = _mlp_from_tensors(*weights)
    x = torch.randn(2, 8, hidden, device=device) * 0.1
    x_ref = x.detach().requires_grad_(True)
    x_act = x.detach().requires_grad_(True)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        expected = _reference(reference_mlp, x_ref, swiglu_limit=swiglu_limit)
        actual = resolve_op("gated_mlp", "standard", impl).wrapper(
            actual_mlp,
            x_act,
            swiglu_limit=swiglu_limit,
        )

    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)
    actual.backward(grad_output)

    torch.testing.assert_close(actual, expected, atol=SWIGLU_FUSED_ATOL, rtol=SWIGLU_FUSED_RTOL)
    for actual_arg, reference_arg in zip(
        (x_act, *actual_mlp.parameters()), (x_ref, *reference_mlp.parameters()), strict=True
    ):
        torch.testing.assert_close(
            actual_arg.grad,
            reference_arg.grad,
            atol=SWIGLU_FUSED_GRAD_ATOL,
            rtol=SWIGLU_FUSED_GRAD_RTOL,
        )


@_cpu
def test_eager_clamp_dtype_input_matches_projection_dtype_math():
    """``clamp_dtype='input'`` stays in bf16; default ``fp32`` widens and diverges."""
    torch.manual_seed(3)
    hidden, intermediate, limit = 32, 64, 0.5
    mlp = _mlp_of(
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(intermediate, hidden, bias=False),
    ).to(dtype=torch.bfloat16)
    x = torch.randn(2, 8, hidden, dtype=torch.bfloat16)
    # Force values past the clamp so the dtype choice is observable.
    with torch.no_grad():
        mlp.gate_proj.weight.mul_(4)
        mlp.up_proj.weight.mul_(4)

    wrapper = resolve_op("gated_mlp", "standard", "eager").wrapper
    out_input = wrapper(mlp, x, swiglu_limit=limit, clamp_dtype="input")
    out_fp32 = wrapper(mlp, x, swiglu_limit=limit, clamp_dtype="fp32")
    expected_input = _reference(mlp, x, swiglu_limit=limit, clamp_dtype="input")
    expected_fp32 = _reference(mlp, x, swiglu_limit=limit, clamp_dtype="fp32")
    assert torch.equal(out_input, expected_input)
    assert torch.equal(out_fp32, expected_fp32)
    assert not torch.equal(out_input, out_fp32)


def test_eager_matches_swiglu_limit():
    """``swiglu_limit`` matches HF ``DeepseekV4Experts._apply_gate``.

    Installed class: ``transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4Experts``.

    One expert, every token routed to it with weight 1, so the expert MLP
    is the same as ``gated_mlp`` with the DSV4 clamp.
    """
    torch.manual_seed(2)
    hidden, intermediate, limit = 64, 128, 7.0
    tokens = 2 * 16
    config = DeepseekV4Config(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_local_experts=1,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        swiglu_limit=limit,
    )
    config._experts_implementation = "eager"
    experts = DeepseekV4Experts(config)
    nn.init.normal_(experts.gate_up_proj, std=0.5)
    nn.init.normal_(experts.down_proj, std=0.1)
    x = torch.randn(2, 16, hidden, dtype=torch.float32)
    selected = torch.zeros(tokens, 1, dtype=torch.long)
    routing = torch.ones(tokens, 1, dtype=torch.float32)

    gate_w, up_w = experts.gate_up_proj[0].detach().chunk(2, dim=0)
    gate = F.linear(x, gate_w)
    up = F.linear(x, up_w)
    assert torch.any(gate > limit)
    assert torch.any(up.abs() > limit)

    x_h = x.detach().requires_grad_(True)
    out_h = experts(x_h.reshape(tokens, hidden), selected, routing).reshape_as(x)

    x_e = x.detach().requires_grad_(True)
    mlp_e = _mlp_from_tensors(
        gate_w,
        gate_w.new_empty(0),
        up_w,
        up_w.new_empty(0),
        experts.down_proj[0].detach(),
        gate_w.new_empty(0),
    )
    wrapper = resolve_op("gated_mlp", "standard", "eager").wrapper
    out_e = wrapper(mlp_e, x_e, swiglu_limit=limit)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    gate_h_grad, up_h_grad = experts.gate_up_proj.grad[0].chunk(2, dim=0)
    assert torch.allclose(mlp_e.gate_proj.weight.grad, gate_h_grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(mlp_e.up_proj.weight.grad, up_h_grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(
        mlp_e.down_proj.weight.grad, experts.down_proj.grad[0], atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL
    )


@pytest.mark.parametrize("with_bias", (False, True), ids=("no-bias", "bias"))
def test_liger_empty_input_falls_back_to_eager_backward(with_bias: bool):
    hidden, intermediate = 4, 8
    x = torch.empty(2, 0, hidden, requires_grad=True)
    gate_w = torch.randn(intermediate, hidden, requires_grad=True)
    up_w = torch.randn(intermediate, hidden, requires_grad=True)
    down_w = torch.randn(hidden, intermediate, requires_grad=True)
    if with_bias:
        gate_b = torch.randn(intermediate, requires_grad=True)
        up_b = torch.randn(intermediate, requires_grad=True)
        down_b = torch.randn(hidden, requires_grad=True)
    else:
        gate_b = torch.empty(0, requires_grad=True)
        up_b = torch.empty(0, requires_grad=True)
        down_b = torch.empty(0, requires_grad=True)

    mlp = _mlp_from_tensors(gate_w, gate_b, up_w, up_b, down_w, down_b)
    output = standard_liger.wrapper(mlp, x, swiglu_limit=1.0)

    assert output.shape == x.shape
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    for projection in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        torch.testing.assert_close(projection.weight.grad, torch.zeros_like(projection.weight))
        if with_bias:
            torch.testing.assert_close(projection.bias.grad, torch.zeros_like(projection.bias))
        else:
            assert projection.bias is None


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger SwiGLU needs a GPU")
@pytest.mark.parametrize("hidden, intermediate", [(64, 128), (128, 256)])
@pytest.mark.parametrize("swiglu_limit", [None, 1.0])
def test_liger_matches_eager(hidden: int, intermediate: int, swiglu_limit: float | None):
    pytest.importorskip("liger_kernel")
    eager = resolve_op("gated_mlp", "standard", "eager").wrapper
    other = resolve_op("gated_mlp", "standard", "liger_kernel").wrapper
    torch.manual_seed(0)
    mlp = _tiny_qwen3_mlp(hidden, intermediate).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 16, mlp.hidden_size, device="cuda", dtype=torch.bfloat16)

    x_e = x.detach().requires_grad_(True)
    x_o = x.detach().requires_grad_(True)
    mlp_e = _tiny_qwen3_mlp(hidden, intermediate).to(device="cuda", dtype=torch.bfloat16)
    mlp_o = _tiny_qwen3_mlp(hidden, intermediate).to(device="cuda", dtype=torch.bfloat16)
    mlp_e.load_state_dict(mlp.state_dict())
    mlp_o.load_state_dict(mlp.state_dict())
    out_e = eager(*_mlp_args(mlp_e, x_e), swiglu_limit=swiglu_limit)
    out_o = other(*_mlp_args(mlp_o, x_o), swiglu_limit=swiglu_limit)
    assert torch.allclose(out_e, out_o, atol=SWIGLU_FUSED_ATOL, rtol=SWIGLU_FUSED_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=SWIGLU_FUSED_GRAD_ATOL, rtol=SWIGLU_FUSED_GRAD_RTOL)
    for param_e, param_o in zip(mlp_e.parameters(), mlp_o.parameters(), strict=True):
        assert torch.allclose(param_e.grad, param_o.grad, atol=SWIGLU_FUSED_GRAD_ATOL, rtol=SWIGLU_FUSED_GRAD_RTOL)


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger SwiGLU needs a GPU")
def test_liger_swiglu_limit_matches_fp32_activation_contract():
    """Catch BF16 rounding between the clamp and fused SiLU multiplication."""
    pytest.importorskip("liger_kernel")
    hidden, intermediate = 64, 128
    x = torch.zeros(2, 16, hidden, device="cuda", dtype=torch.bfloat16)
    x[..., 0] = 1
    gate_w = torch.zeros(intermediate, hidden, device="cuda", dtype=torch.bfloat16)
    up_w = torch.zeros_like(gate_w)
    gate_w[:, 0] = -0.5
    up_w[:, 0] = 0.9921875
    down_w = torch.zeros(hidden, intermediate, device="cuda", dtype=torch.bfloat16)
    down_w[:, :hidden] = torch.eye(hidden, device="cuda", dtype=torch.bfloat16)
    empty = x.new_empty(0)
    eager = resolve_op("gated_mlp", "standard", "eager").wrapper
    liger = resolve_op("gated_mlp", "standard", "liger_kernel").wrapper
    # Fresh copies per row: the two backward passes must not share parameters.
    mlp_eager = _mlp_from_tensors(gate_w, empty, up_w, empty, down_w, empty)
    mlp_liger = _mlp_from_tensors(gate_w, empty, up_w, empty, down_w, empty)
    x_eager = x.detach().clone().requires_grad_(True)
    x_liger = x.detach().clone().requires_grad_(True)

    output_eager = eager(mlp_eager, x_eager, swiglu_limit=1.0)
    output_liger = liger(mlp_liger, x_liger, swiglu_limit=1.0)

    torch.testing.assert_close(output_liger, output_eager, rtol=0, atol=5e-4)
    grad_output = torch.randn_like(output_eager)
    output_eager.backward(grad_output)
    output_liger.backward(grad_output)
    for actual, expected in zip((x_liger, *mlp_liger.parameters()), (x_eager, *mlp_eager.parameters()), strict=True):
        torch.testing.assert_close(
            actual.grad,
            expected.grad,
            atol=SWIGLU_FUSED_GRAD_ATOL,
            rtol=SWIGLU_FUSED_GRAD_RTOL,
        )


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger SwiGLU needs a GPU")
def test_liger_honors_clamp_dtype_input():
    """``clamp_dtype='input'`` keeps the liger unclamp masks in the projection dtype."""
    pytest.importorskip("liger_kernel")
    torch.manual_seed(5)
    hidden, intermediate, limit = 64, 128, 0.5
    mlp = _mlp_of(
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(intermediate, hidden, bias=False),
    ).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        mlp.gate_proj.weight.mul_(4)
        mlp.up_proj.weight.mul_(4)
    mlp_liger = _mlp_of(
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(intermediate, hidden, bias=False),
    ).to(device="cuda", dtype=torch.bfloat16)
    mlp_ref = _mlp_of(
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(hidden, intermediate, bias=False),
        nn.Linear(intermediate, hidden, bias=False),
    ).to(device="cuda", dtype=torch.bfloat16)
    mlp_liger.load_state_dict(mlp.state_dict())
    mlp_ref.load_state_dict(mlp.state_dict())

    x = torch.randn(2, 16, hidden, device="cuda", dtype=torch.bfloat16)
    x_liger = x.detach().clone().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)

    liger = resolve_op("gated_mlp", "standard", "liger_kernel").wrapper
    out = liger(mlp_liger, x_liger, swiglu_limit=limit, clamp_dtype="input")
    expected = _reference(mlp_ref, x_ref, swiglu_limit=limit, clamp_dtype="input")
    torch.testing.assert_close(out, expected, atol=SWIGLU_FUSED_ATOL, rtol=SWIGLU_FUSED_RTOL)

    go = torch.randn_like(out)
    out.backward(go)
    expected.backward(go)
    leaves = (x_liger, *mlp_liger.parameters())
    ref_leaves = (x_ref, *mlp_ref.parameters())
    for actual, reference in zip(leaves, ref_leaves, strict=True):
        torch.testing.assert_close(
            actual.grad, reference.grad, atol=SWIGLU_FUSED_GRAD_ATOL, rtol=SWIGLU_FUSED_GRAD_RTOL
        )


def _tiny_gemma3_mlp(hidden_size: int = 64, intermediate_size: int = 128) -> Gemma3MLP:
    config = Gemma3TextConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_activation="gelu_pytorch_tanh",
    )
    return Gemma3MLP(config)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))),
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.launch_plan(provider=LaunchSpec()),
                pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="GeGLU CUDA rounding needs a GPU"),
            ],
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transposed", [False, True])
def test_geglu_backward_matches_autograd_rounding(dtype, transposed, device):
    """Preserve autograd's multiply-then-GELU-backward rounding, including views."""
    torch.manual_seed(31)
    gate = (torch.randn(32, 64, device=device) * 2).to(dtype)
    up = torch.randn_like(gate)
    grad_output = torch.randn_like(gate)
    if transposed:
        gate, up, grad_output = (value.transpose(0, 1) for value in (gate, up, grad_output))
    gate.requires_grad_(True)
    up.requires_grad_(True)
    expected = torch.autograd.grad(F.gelu(gate, approximate="tanh") * up, (gate, up), grad_output)
    actual = gelu_tanh_mul_backward(grad_output, gate, up)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_geglu_eager_matches_hf():
    torch.manual_seed(0)
    mlp_h = _tiny_gemma3_mlp()
    mlp_e = _tiny_gemma3_mlp()
    mlp_e.load_state_dict(mlp_h.state_dict())
    x = torch.randn(2, 16, mlp_h.hidden_size, dtype=torch.float32)

    x_h = x.detach().requires_grad_(True)
    out_h = mlp_h(x_h)

    x_e = x.detach().requires_grad_(True)
    wrapper = resolve_op("gated_mlp", "geglu", "eager").wrapper
    out_e = wrapper(*_mlp_args(mlp_e, x_e))
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    for param_e, param_h in zip(mlp_e.parameters(), mlp_h.parameters(), strict=True):
        assert torch.allclose(param_e.grad, param_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


def test_geglu_eager_matches_biased_linears():
    torch.manual_seed(1)
    hidden, intermediate = 64, 128
    gate_h = nn.Linear(hidden, intermediate, bias=True)
    up_h = nn.Linear(hidden, intermediate, bias=True)
    down_h = nn.Linear(intermediate, hidden, bias=True)
    gate_e = _copy_linear(gate_h)
    up_e = _copy_linear(up_h)
    down_e = _copy_linear(down_h)
    x = torch.randn(2, 16, hidden, dtype=torch.float32)

    x_h = x.detach().requires_grad_(True)
    out_h = down_h(F.gelu(gate_h(x_h), approximate="tanh") * up_h(x_h))

    x_e = x.detach().requires_grad_(True)
    wrapper = resolve_op("gated_mlp", "geglu", "eager").wrapper
    out_e = wrapper(_mlp_of(gate_e, up_e, down_e), x_e)
    assert torch.allclose(out_e, out_h, atol=EAGER_ATOL, rtol=EAGER_RTOL)

    go = torch.randn_like(out_e)
    out_h.backward(go)
    out_e.backward(go)
    assert torch.allclose(x_e.grad, x_h.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(gate_e.weight.grad, gate_h.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(gate_e.bias.grad, gate_h.bias.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(up_e.weight.grad, up_h.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(up_e.bias.grad, up_h.bias.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(down_e.weight.grad, down_h.weight.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)
    assert torch.allclose(down_e.bias.grad, down_h.bias.grad, atol=EAGER_GRAD_ATOL, rtol=EAGER_GRAD_RTOL)


@pytest.mark.parametrize(
    ("impl", "device"),
    (
        ("eager", "cpu"),
        pytest.param("eager", "cuda", marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="needs CUDA")),
        pytest.param(
            "liger_kernel",
            "cuda",
            marks=pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="Liger GeGLU needs CUDA"),
        ),
    ),
)
def test_geglu_autocast_forward_backward_matches_pytorch(impl: str, device: str):
    if impl == "liger_kernel":
        pytest.importorskip("liger_kernel")

    torch.manual_seed(12)
    hidden, intermediate = 64, 128
    weights = (
        torch.randn(intermediate, hidden, device=device) * 0.1,
        torch.randn(intermediate, device=device) * 0.1,
        torch.randn(intermediate, hidden, device=device) * 0.1,
        torch.randn(intermediate, device=device) * 0.1,
        torch.randn(hidden, intermediate, device=device) * 0.1,
        torch.randn(hidden, device=device) * 0.1,
    )
    reference_mlp = _mlp_from_tensors(*weights)
    actual_mlp = _mlp_from_tensors(*weights)
    x = torch.randn(2, 8, hidden, device=device) * 0.1
    x_ref = x.detach().requires_grad_(True)
    x_act = x.detach().requires_grad_(True)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        expected = _reference(reference_mlp, x_ref, tanh_gelu=True)
        actual = resolve_op("gated_mlp", "geglu", impl).wrapper(actual_mlp, x_act)

    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)
    actual.backward(grad_output)

    torch.testing.assert_close(actual, expected, atol=SWIGLU_FUSED_ATOL, rtol=SWIGLU_FUSED_RTOL)
    for actual_arg, reference_arg in zip(
        (x_act, *actual_mlp.parameters()), (x_ref, *reference_mlp.parameters()), strict=True
    ):
        torch.testing.assert_close(
            actual_arg.grad,
            reference_arg.grad,
            atol=SWIGLU_FUSED_GRAD_ATOL,
            rtol=SWIGLU_FUSED_GRAD_RTOL,
        )


@pytest.mark.parametrize("with_bias", (False, True), ids=("no-bias", "bias"))
def test_geglu_liger_empty_input_falls_back_to_eager_backward(with_bias: bool):
    hidden, intermediate = 4, 8
    x = torch.empty(2, 0, hidden, requires_grad=True)
    gate_w = torch.randn(intermediate, hidden, requires_grad=True)
    up_w = torch.randn(intermediate, hidden, requires_grad=True)
    down_w = torch.randn(hidden, intermediate, requires_grad=True)
    if with_bias:
        gate_b = torch.randn(intermediate, requires_grad=True)
        up_b = torch.randn(intermediate, requires_grad=True)
        down_b = torch.randn(hidden, requires_grad=True)
    else:
        gate_b = torch.empty(0, requires_grad=True)
        up_b = torch.empty(0, requires_grad=True)
        down_b = torch.empty(0, requires_grad=True)

    mlp = _mlp_from_tensors(gate_w, gate_b, up_w, up_b, down_w, down_b)
    output = geglu_liger.wrapper(mlp, x)

    assert output.shape == x.shape
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    for projection in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
        torch.testing.assert_close(projection.weight.grad, torch.zeros_like(projection.weight))
        if with_bias:
            torch.testing.assert_close(projection.bias.grad, torch.zeros_like(projection.bias))
        else:
            assert projection.bias is None


@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="liger GeGLU needs a GPU")
@pytest.mark.parametrize("hidden, intermediate", [(64, 128), (128, 256)])
def test_geglu_liger_matches_eager(hidden: int, intermediate: int):
    pytest.importorskip("liger_kernel")
    eager = resolve_op("gated_mlp", "geglu", "eager").wrapper
    other = resolve_op("gated_mlp", "geglu", "liger_kernel").wrapper
    torch.manual_seed(0)
    mlp = _tiny_gemma3_mlp(hidden, intermediate).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 16, mlp.hidden_size, device="cuda", dtype=torch.bfloat16)

    x_e = x.detach().requires_grad_(True)
    x_o = x.detach().requires_grad_(True)
    mlp_e = _tiny_gemma3_mlp(hidden, intermediate).to(device="cuda", dtype=torch.bfloat16)
    mlp_o = _tiny_gemma3_mlp(hidden, intermediate).to(device="cuda", dtype=torch.bfloat16)
    mlp_e.load_state_dict(mlp.state_dict())
    mlp_o.load_state_dict(mlp.state_dict())
    out_e = eager(*_mlp_args(mlp_e, x_e))
    out_o = other(*_mlp_args(mlp_o, x_o))
    assert torch.allclose(out_e, out_o, atol=SWIGLU_FUSED_ATOL, rtol=SWIGLU_FUSED_RTOL)

    go = torch.randn_like(out_e)
    out_e.backward(go)
    out_o.backward(go)
    assert torch.allclose(x_e.grad, x_o.grad, atol=SWIGLU_FUSED_GRAD_ATOL, rtol=SWIGLU_FUSED_GRAD_RTOL)
    for param_e, param_o in zip(mlp_e.parameters(), mlp_o.parameters(), strict=True):
        assert torch.allclose(param_e.grad, param_o.grad, atol=SWIGLU_FUSED_GRAD_ATOL, rtol=SWIGLU_FUSED_GRAD_RTOL)


def test_qat_row_keeps_the_clamp_in_the_model_dtype(monkeypatch):
    """A deployment fused kernel clamps BF16 projection outputs, not FP32 ones.

    Widening the clamp to FP32 (what ``eager`` does) changes the trained function
    for values around ``swiglu_limit``, so the QAT row must not inherit that. The
    quantizers are stubbed to identity here so the assertion isolates the clamp;
    the real ones need an SM90 GPU.
    """
    import veomni.ops.kernels.gated_mlp.standard.qat as qat_impl

    monkeypatch.setattr(qat_impl, "fp8_fake_quant_act", lambda t, block_size=128: t)
    monkeypatch.setattr(qat_impl, "fp8_fake_quant_weight", lambda t, block_size=128: t)

    limit = 10.0
    torch.manual_seed(0)
    # Identity gate/up weights make the projection a known, invertible passthrough
    # of the input, so the expected value is computable without the op.
    hidden_dim = 64
    eye = torch.eye(hidden_dim, dtype=torch.bfloat16)
    down = torch.eye(hidden_dim, dtype=torch.bfloat16)
    x = torch.randn(1, hidden_dim, dtype=torch.bfloat16) * 40

    mlp = _mlp_from_tensors(eye, eye.new_empty(0), eye, eye.new_empty(0), down, down.new_empty(0))
    actual = qat_impl.wrapper(mlp, x, swiglu_limit=limit)

    clamped = x.clamp(max=limit)
    expected = F.silu(clamped) * x.clamp(min=-limit, max=limit)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # The FP32 clamp disagrees, so the assertion above is not vacuous.
    widened = (F.silu(x.float().clamp(max=limit)) * x.float().clamp(min=-limit, max=limit)).bfloat16()
    assert not torch.equal(expected, widened)

    # Explicit clamp_dtype="fp32" widens the clamp before casting back to x.dtype.
    actual_fp32 = qat_impl.wrapper(mlp, x, swiglu_limit=limit, clamp_dtype="fp32")
    torch.testing.assert_close(actual_fp32, widened, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("activation", sorted(supported_activations()))
def test_the_eager_row_evaluates_every_activation_it_claims(activation, dtype):
    """The row takes the activation as an argument, so a non-SiLU model can quantize.

    The oracle is ``ACT2FN[activation]``, not a formula restated here. That is the
    point: ``gelu`` is the exact-erf form and ``gelu_pytorch_tanh`` the tanh
    approximation, so a single restated formula would silently accept the wrong one.

    Parametrized over ``supported_activations()`` rather than a list here, so the
    test and the implementation cannot disagree about what is supported.

    Goes through the row's ``wrapper`` -- the only entry point a model can reach --
    rather than the raw ``forward`` it uses internally.
    """
    import torch.nn.functional as F
    from transformers.activations import ACT2FN

    from veomni.ops.kernels.gated_mlp.standard import eager

    torch.manual_seed(0)
    x = torch.randn(3, 16, dtype=dtype)
    mlp = _mlp_from_tensors(
        torch.randn(32, 16, dtype=dtype) * 0.2,
        torch.empty(0),
        torch.randn(32, 16, dtype=dtype) * 0.2,
        torch.empty(0),
        torch.randn(16, 32, dtype=dtype) * 0.2,
        torch.empty(0),
    )

    out = eager.wrapper(mlp, x, activation=activation)

    expected = F.linear(
        ACT2FN[activation](F.linear(x, mlp.gate_proj.weight)) * F.linear(x, mlp.up_proj.weight),
        mlp.down_proj.weight,
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("activation", sorted(supported_activations()))
def test_the_eager_row_backward_matches_autograd_for_every_activation(activation):
    """The derivative comes from autograd inside the custom Function, and must match.

    A wrong derivative leaves the forward bit-exact while every gradient is off --
    the shape of bug a forward-only test cannot see. It happened once here: an
    early draft dropped the ``up`` factor from ``d/dgate``, and the forward matched
    perfectly.

    Differentiates the row's ``wrapper`` output, which is the graph a model trains.
    """
    import torch.nn.functional as F
    from transformers.activations import ACT2FN

    from veomni.ops.kernels.gated_mlp.standard import eager

    torch.manual_seed(0)
    x = torch.randn(3, 16, dtype=torch.float32, requires_grad=True)
    mlp = _mlp_from_tensors(
        torch.randn(32, 16, dtype=torch.float32) * 0.2,
        torch.empty(0),
        torch.randn(32, 16, dtype=torch.float32) * 0.2,
        torch.empty(0),
        torch.randn(16, 32, dtype=torch.float32) * 0.2,
        torch.empty(0),
    )
    weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)

    out = eager.wrapper(mlp, x, activation=activation)
    grad_out = torch.randn_like(out)
    grad_x, *grad_weights = torch.autograd.grad(out, (x, *weights), grad_out)

    reference = F.linear(ACT2FN[activation](F.linear(x, weights[0])) * F.linear(x, weights[1]), weights[2])
    expected = torch.autograd.grad(reference, (x, *weights), grad_out)

    torch.testing.assert_close(grad_x, expected[0], rtol=1e-5, atol=1e-6)
    for got, want in zip(grad_weights, expected[1:], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


@_cpu
@pytest.mark.parametrize(("variant", "impl"), [("standard", "liger_kernel"), ("geglu", "liger_kernel")])
def test_every_row_reaches_the_projection_gradients(variant, impl):
    """A row's output must be differentiable w.r.t. the projections it read by weight.

    This is the check a ``forward``-only test cannot make, and its absence hid a real
    bug: these rows call a bare Triton kernel (``swiglu_forward`` / ``geglu_forward``)
    inside a raw ``forward`` that returns ``(output, SavedState)``. ``SavedState`` is
    what ``_make_autograd_fn`` turns into an ``autograd.Function``'s saved tensors, so
    a wrapper that called ``forward`` directly and dropped it returned a tensor with
    **no** gradient path back to ``gate_proj`` / ``up_proj`` -- and to ``x``. The GPU
    default row silently trained only the down projection.

    Liger's kernels are replaced by differentiable stand-ins with the same contract,
    so this runs on CPU and tests the wiring rather than the kernel.
    """
    import sys
    import types

    import torch.nn.functional as F

    # The stand-in forward runs under ``no_grad``, which is what makes a Triton
    # kernel's output carry no ``grad_fn``. A differentiable stand-in would let a
    # gradient leak through the math itself and hide exactly the bug under test.
    def swiglu_forward(a, b):
        with torch.no_grad():
            return a, b, F.silu(a) * b

    def geglu_forward(a, b):
        with torch.no_grad():
            return a, b, F.gelu(a, approximate="tanh") * b

    module = types.ModuleType("liger_kernel.ops.swiglu")
    module.swiglu_forward = swiglu_forward
    module.swiglu_backward = lambda a, b, g: (torch.ops.aten.silu_backward(g * b, a), g * F.silu(a))
    geglu = types.ModuleType("liger_kernel.ops.geglu")
    geglu.geglu_forward = geglu_forward
    geglu.geglu_backward = lambda a, b, g: (
        torch.ops.aten.gelu_backward(g * b, a, approximate="tanh"),
        g * F.gelu(a, approximate="tanh"),
    )
    monkeypatched = {
        "liger_kernel.ops.swiglu": module,
        "liger_kernel.ops.geglu": geglu,
    }
    saved = {name: sys.modules.get(name) for name in monkeypatched}
    sys.modules.update(monkeypatched)
    try:
        from veomni.ops.kernels.gated_mlp.geglu import liger_kernel as geglu_liger
        from veomni.ops.kernels.gated_mlp.standard import liger_kernel as standard_liger

        row = standard_liger if variant == "standard" else geglu_liger
        if row is standard_liger:
            # The row imports the kernel lazily, by name, on each call.
            row.forward.__globals__.pop("swiglu_forward", None)

        mlp = _tiny_qwen3_mlp(16, 32) if variant == "standard" else _tiny_gemma3_mlp(16, 32)
        x = torch.randn(2, 4, 16, requires_grad=True)
        row.wrapper(mlp, x).sum().backward()
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    assert x.grad is not None and torch.any(x.grad != 0), "input gradient is missing"
    for name in ("gate_proj", "up_proj", "down_proj"):
        weight = getattr(mlp, name).weight
        assert weight.grad is not None and torch.any(weight.grad != 0), f"{name} got no gradient"


@_cpu
def test_the_supported_set_is_the_bounded_whitelist():
    """Five names, chosen for what the repository runs plus the ones worth pinning.

    The set is explicit rather than derived from ``ACT2FN`` on purpose: deriving
    means every activation transformers ships becomes a capability claimed here,
    including ones whose backward cannot be reproduced (``mish``). See
    ``veomni/ops/activation.py`` for the reasoning.

    Everything outside it takes the model's projection fallback, which calls its own
    ``act_fn`` and is exact -- so this test also pins that the *fallback* is what a
    narrower set buys, not a loss of correctness.
    """
    from veomni.ops.activation import SUPPORTED_ACTIVATIONS, normalize_activation, supports

    assert set(SUPPORTED_ACTIVATIONS) == {"silu", "swish", "gelu", "gelu_pytorch_tanh"}

    for name in SUPPORTED_ACTIVATIONS:
        assert supports(name)
        assert normalize_activation(name)

    # Names transformers has but this repository does not claim to run through a row.
    for name in ("relu", "mish", "laplace", "gelu_10", "quick_gelu", "sigmoid"):
        assert not supports(name)
        with pytest.raises(ValueError, match="Unsupported MLP activation"):
            normalize_activation(name)


@_cpu
def test_a_linear_subclass_projection_runs_its_own_forward():
    """Only an exact ``nn.Linear`` may be read by weight; a subclass runs its own forward.

    An ``nn.Linear`` subclass (such as ``FSDPLinear`` from ``basic_modules``) does
    extra work in ``forward``. An ``isinstance`` check would let the fused row read
    its weight and bypass that work, so the check must be on the exact type. A
    quantizing row on such a projection is refused instead of falling back.
    """
    from veomni.ops.kernels.gated_mlp._module import render

    class _SubclassLinear(nn.Linear):
        calls = 0

        def forward(self, x):
            type(self).calls += 1
            return super().forward(x)

    mlp = _tiny_qwen3_mlp()
    assert render(mlp, impl="eager", activation="silu").projections is None

    mlp.up_proj = _SubclassLinear(mlp.hidden_size, mlp.intermediate_size, bias=False)
    assert render(mlp, impl="eager", activation="silu").projections is not None

    # The row routes through the projection modules, so the subclass sees the call.
    _SubclassLinear.calls = 0
    resolve_op("gated_mlp", "standard", "eager").wrapper(mlp, torch.randn(2, 4, mlp.hidden_size))
    assert _SubclassLinear.calls == 1

    # A quantizing row would have to fake-quantize a weight this projection does not
    # compute with, so it refuses rather than silently training at full precision.
    with pytest.raises(ValueError, match="nn.Linear subclass"):
        render(mlp, impl="qat", activation="silu")
    with pytest.raises(ValueError, match="nn.Linear subclass"):
        render(mlp, impl="torchao", activation="silu")


@_cpu
def test_render_routes_each_row_by_shape_and_activation():
    """Every row decides weights-or-projections the same way, and only that once.

    The decision lives in ``gated_mlp._module.render`` rather than in modeling, so a
    model's MLP forward is one handle call with no branch. What it decides has to
    hold for each row: ``swish`` is HF's alias of the SiLU a row implements (so it
    takes the weights path, not the fallback), and any activation a row does not
    implement -- or any projection it cannot read -- takes the projection modules.
    """
    from veomni.ops.kernels.gated_mlp._module import render

    mlp = _tiny_qwen3_mlp()

    for impl in ("eager", "qat", "torchao", "liger_kernel"):
        for activation in ("silu", "swish"):
            assert render(mlp, impl=impl, activation=activation).projections is None, (impl, activation)

    # Liger's swiglu kernels are SiLU only, and ``render`` is the only place that
    # knows it: a ``gelu`` model never enters the row, so there is no second guard
    # inside ``liger_kernel.forward`` to keep in sync (or to test separately).
    assert render(mlp, impl="liger_kernel", activation="gelu").projections is not None
    for impl in ("eager", "qat", "torchao"):
        assert render(mlp, impl=impl, activation="gelu").projections is None

    # An activation outside the set is never served by a row.
    for impl in ("eager", "liger_kernel"):
        assert render(mlp, impl=impl, activation="mish").projections is not None


@_cpu
def test_every_supported_activation_has_a_backward_and_nothing_else_does():
    """The derivative covers exactly the served names, and refuses the rest.

    ``apply_activation_backward`` is called from ``moe_experts``' hand-written
    ``autograd.Function``s, where the derivative must be supplied explicitly. It is
    a chain of explicit branches with no fallback, so a name it does not know raises
    rather than differentiating as whichever branch came last -- and a name added to
    :data:`SUPPORTED_ACTIVATIONS` without a branch here fails this test rather than
    reaching a training run.
    """
    import torch

    from veomni.ops.activation import SUPPORTED_ACTIVATIONS, apply_activation_backward

    grad = torch.randn(8)
    hidden = torch.randn(8)
    for name in SUPPORTED_ACTIVATIONS:
        assert apply_activation_backward(grad, hidden, name).shape == hidden.shape

    for name in ("relu", "mish", "quick_gelu", "gelu_10"):
        with pytest.raises(ValueError, match="No activation backward"):
            apply_activation_backward(grad, hidden, name)


@_cpu
@pytest.mark.parametrize("activation", ["relu", "mish", "quick_gelu", "gelu_10"])
def test_the_eager_row_runs_an_activation_outside_the_whitelist_exactly(activation):
    """The reference row keeps every config that worked before this family existed.

    ``veomni/ops/activation.py`` serves five names, and a config outside them cannot
    be evaluated by a row. The *reference* row must still run it: the block owns an
    ``act_fn``, which is exactly what the model called before these rows existed and
    is correct for any activation. Before this test the row called
    ``apply_activation`` there and raised, so a ``relu`` model that trained on
    ``main`` stopped loading -- the fallback the docs promised did not exist.

    A quantizing row still raises for those names, because falling back would train
    at full precision under a config that said otherwise.
    """
    from torch import nn
    from transformers.activations import ACT2FN

    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(16, 32, bias=False)
            self.up_proj = nn.Linear(16, 32, bias=False)
            self.down_proj = nn.Linear(32, 16, bias=False)
            self.act_fn = ACT2FN[activation]

    mlp = _MLP()
    x = torch.randn(2, 4, 16)

    out = resolve_op("gated_mlp", "standard", "eager").wrapper(mlp, x, activation=activation)
    expected = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@_cpu
def test_render_refuses_a_quantizing_row_it_cannot_serve():
    """A quantizing row raises rather than fall back, and says which knob to turn.

    Falling back would train at full precision under a config that claimed
    quantization -- a silent correctness bug, not a graceful degradation.
    """
    from veomni.ops.kernels.gated_mlp._module import render

    mlp = _tiny_qwen3_mlp()

    with pytest.raises(ValueError, match="no quantizing row evaluates that activation"):
        render(mlp, impl="qat", activation="mish")

    class _SubclassLinear(nn.Linear):
        pass

    mlp.up_proj = _SubclassLinear(mlp.hidden_size, mlp.intermediate_size, bias=False)
    with pytest.raises(ValueError, match="nn.Linear subclass"):
        render(mlp, impl="qat", activation="silu")

    # Both messages name `eager` as the way to keep the projection path.
    for impl, activation in (("qat", "mish"), ("torchao", "mish")):
        with pytest.raises(ValueError, match="gated_mlp_implementation='eager'"):
            render(mlp, impl=impl, activation=activation)


@_cpu
@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_pytorch_tanh"])
def test_the_eager_row_compiles_fullgraph(activation):
    """A compiled forward must not regress against the plain projection path.

    A model whose ``hidden_act`` is not SiLU compiled and trained before these rows
    existed, so failing to compile afterwards would regress exactly the models this
    change serves. ``fullgraph=True`` is the strict form: it rejects any graph break,
    including the ones a hand-written backward used to cause -- rebuilding a
    derivative with ``requires_grad_(True)`` fails with
    ``Unsupported: Unsupported Tensor.requires_grad_() call``, and ``torch.func.vjp``
    refuses to run inside ``saved_tensors_hooks``, which is how activation offload
    works. The row is an opaque wrapper now, so autograd builds the backward and
    Dynamo traces it; this pins that.

    ``backend="eager"`` keeps it to the graph capture itself.
    """
    import torch

    from veomni.ops.kernels.gated_mlp.standard import eager

    torch.manual_seed(0)
    mlp = _tiny_qwen3_mlp(16, 32)
    x = torch.randn(2, 4, 16, requires_grad=True)

    def step(module, inp):
        return eager.wrapper(module, inp, activation=activation)

    expected = step(mlp, x)
    actual = torch.compile(step, fullgraph=True, backend="eager")(mlp, x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_pytorch_tanh"])
def test_the_eager_row_backward_survives_activation_offload(activation):
    """The row must run inside ``saved_tensors_hooks``, which is how offload works.

    ``BaseTrainer``/``OmniTrainer`` build a ``custom_save_on_cpu`` context from
    ``veomni/distributed/offloading.py`` and run backward inside it. The eager row
    used to be a raw ``forward``/``backward`` pair, and its backward called
    ``torch.func.vjp`` for a non-SiLU activation -- which refuses to run there:

        RuntimeError: torch.func.{grad, vjp, jacrev, hessian} don't yet support
        saved tensor hooks

    So a ``gelu`` model raised under offload, where it trained fine before this
    work. The row is an opaque wrapper now; autograd builds the backward, so the
    hooks see individual ops.
    """
    import torch
    from torch.autograd.graph import saved_tensors_hooks

    from veomni.ops import VeomniOp

    op = VeomniOp("gated_mlp", "standard", "eager")

    # Fixed inputs: the comparison is between two backward passes over the same
    # graph, so both must see the same tensors.
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    weight = torch.randn(32, 16, dtype=torch.bfloat16) * 0.1
    down = torch.randn(16, 32, dtype=torch.bfloat16) * 0.1
    empty = weight.new_empty(0)

    def step():
        mlp = _mlp_from_tensors(weight, empty, weight, empty, down, empty)
        leaf = x.detach().requires_grad_(True)
        out = op(mlp, leaf, activation=activation)
        return torch.autograd.grad(out.sum(), leaf)[0]

    plain = step()
    # Identity pack/unpack: the point is that the context is entered at all.
    with saved_tensors_hooks(lambda t: t, lambda t: t):
        offloaded = step()

    torch.testing.assert_close(offloaded, plain, rtol=0, atol=0)


_requires_torchao = pytest.mark.skipif(not is_package_available("torchao"), reason="torchao row needs torchao")


@_cpu
@_requires_torchao
@pytest.mark.parametrize("swiglu_limit", [None, 1.0])
def test_torchao_nvfp4_matches_manual_round_trip(swiglu_limit: float | None):
    """The fused row equals the same math with operands quantized by hand, clamp in the model dtype."""
    from veomni.ops.torchao import nvfp4_fake_quant

    impl = resolve_op("gated_mlp", "standard", "torchao").wrapper
    torch.manual_seed(0)
    mlp = _tiny_qwen3_mlp(64, 128).to(dtype=torch.bfloat16)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)

    out = impl(*_mlp_args(mlp, x), swiglu_limit=swiglu_limit)

    x_q = nvfp4_fake_quant(x)
    gate = F.linear(x_q, nvfp4_fake_quant(mlp.gate_proj.weight), None)
    up = F.linear(x_q, nvfp4_fake_quant(mlp.up_proj.weight), None)
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    hidden_states = F.silu(gate) * up
    expected = F.linear(nvfp4_fake_quant(hidden_states), nvfp4_fake_quant(mlp.down_proj.weight), None)

    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert not torch.equal(out, mlp(x))


@_cpu
@_requires_torchao
def test_torchao_nvfp4_backward_produces_finite_gradients():
    """Straight-through gradients reach the input and every projection weight."""
    impl = resolve_op("gated_mlp", "standard", "torchao").wrapper
    torch.manual_seed(0)
    mlp = _tiny_qwen3_mlp().to(dtype=torch.bfloat16)
    x = torch.randn(2, 16, mlp.hidden_size, dtype=torch.bfloat16, requires_grad=True)

    impl(*_mlp_args(mlp, x)).float().pow(2).sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in mlp.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@_cpu
@_requires_torchao
def test_torchao_nvfp4_handles_empty_input():
    """Zero-token inputs keep their shape and propagate zero gradients to the MLP weights."""
    impl = resolve_op("gated_mlp", "standard", "torchao").wrapper
    mlp = _tiny_qwen3_mlp().to(dtype=torch.bfloat16)
    x = torch.randn(0, 8, mlp.hidden_size, dtype=torch.bfloat16, requires_grad=True)

    out = impl(*_mlp_args(mlp, x))
    assert out.shape == (0, 8, mlp.hidden_size)
    out.sum().backward()
    for parameter in mlp.parameters():
        torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))


@_cpu
def test_torchao_fp8_validates_and_dispatches_three_projections(monkeypatch):
    """``gated_mlp`` ``torchao`` with ``dtype='fp8'`` runs gate, up, and down via ``torchao_fp8_linear``."""
    from veomni.ops.kernels.gated_mlp.standard import torchao as gated_torchao

    mlp = _tiny_qwen3_mlp()
    x = torch.randn(2, 4, mlp.hidden_size)

    with pytest.raises(ValueError, match="does not accept block_size"):
        gated_torchao.wrapper(mlp, x, dtype="fp8", block_size=16)
    with pytest.raises(ValueError, match="block_size=32"):
        gated_torchao.wrapper(mlp, x, dtype="mxfp8", block_size=16)
    with pytest.raises(ValueError, match="recipe is only valid"):
        gated_torchao.wrapper(mlp, x, dtype="mxfp8", recipe="rowwise")
    with pytest.raises(ValueError, match="float8 recipe"):
        gated_torchao.wrapper(mlp, x, dtype="fp8", recipe="invalid")
    with pytest.raises(ValueError, match="recipe is only valid for dtype='fp8'"):
        gated_torchao.wrapper(mlp, x, dtype="nvfp4", recipe="rowwise")
    with pytest.raises(NotImplementedError, match="native FP4"):
        gated_torchao.wrapper(mlp, x, dtype="nvfp4", emulated=False)

    seen = []

    def fake_fp8(inp, weight, bias=None, *, recipe, emulated):
        seen.append((weight.shape, recipe, emulated))
        return F.linear(inp, weight, bias)

    monkeypatch.setattr(gated_torchao, "torchao_fp8_linear", fake_fp8)
    out = gated_torchao.wrapper(mlp, x, dtype="fp8", recipe="rowwise_with_gw_hp")
    expected = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    torch.testing.assert_close(out, expected)
    assert seen == [
        (mlp.gate_proj.weight.shape, "rowwise_with_gw_hp", False),
        (mlp.up_proj.weight.shape, "rowwise_with_gw_hp", False),
        (mlp.down_proj.weight.shape, "rowwise_with_gw_hp", False),
    ]


@_cpu
def test_torchao_fp8_honors_explicit_fp32_clamp(monkeypatch):
    """The TorchAO row widens an explicit FP32 clamp and preserves its gradients."""
    from veomni.ops.kernels.gated_mlp.standard import torchao as gated_torchao

    def fake_fp8(inp, weight, bias=None, *, recipe, emulated):
        return F.linear(inp, weight, bias)

    monkeypatch.setattr(gated_torchao, "torchao_fp8_linear", fake_fp8)
    hidden_dim = 64
    limit = 10.0
    eye = torch.eye(hidden_dim, dtype=torch.bfloat16)
    empty = eye.new_empty(0)
    mlp = _mlp_from_tensors(eye, empty, eye, empty, eye, empty)
    torch.manual_seed(0)
    x = (torch.randn(1, hidden_dim, dtype=torch.bfloat16) * 40).requires_grad_(True)

    actual = gated_torchao.wrapper(
        mlp,
        x,
        dtype="fp8",
        recipe="rowwise",
        emulated=True,
        swiglu_limit=limit,
        clamp_dtype="fp32",
    )
    expected = _reference(mlp, x, swiglu_limit=limit, clamp_dtype="fp32")
    default_width = _reference(mlp, x, swiglu_limit=limit, clamp_dtype="input")

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(expected, default_width)

    leaves = (x, *mlp.parameters())
    actual_grads = torch.autograd.grad(actual.sum(), leaves, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), leaves)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@_cpu
def test_torchao_mxfp8_honors_explicit_fp32_clamp(monkeypatch):
    """MXFP8 path casts the FP32-widened activation back to gate.dtype before down-proj."""
    from veomni.ops.kernels.gated_mlp.standard import torchao as gated_torchao

    def fake_mxfp8(inp, weight, bias=None, *, emulated):
        return F.linear(inp, weight, bias)

    monkeypatch.setattr(gated_torchao, "_mxfp8_model_projection", fake_mxfp8)
    hidden_dim = 64
    limit = 10.0
    eye = torch.eye(hidden_dim, dtype=torch.bfloat16)
    empty = eye.new_empty(0)
    mlp = _mlp_from_tensors(eye, empty, eye, empty, eye, empty)
    torch.manual_seed(1)
    x = (torch.randn(1, hidden_dim, dtype=torch.bfloat16) * 40).requires_grad_(True)

    actual = gated_torchao.wrapper(
        mlp,
        x,
        dtype="mxfp8",
        emulated=True,
        swiglu_limit=limit,
        clamp_dtype="fp32",
    )
    expected = _reference(mlp, x, swiglu_limit=limit, clamp_dtype="fp32")
    default_width = _reference(mlp, x, swiglu_limit=limit, clamp_dtype="input")

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(expected, default_width)

    leaves = (x, *mlp.parameters())
    actual_grads = torch.autograd.grad(actual.sum(), leaves, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), leaves)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@_requires_torchao
@pytest.mark.parametrize(
    ("activation_dtype", "autocast", "emulated"),
    [
        pytest.param(torch.bfloat16, False, True, marks=_cpu),
        pytest.param(torch.float32, False, True, marks=_cpu),
        pytest.param(torch.float32, True, True, marks=_cpu),
        pytest.param(torch.bfloat16, False, False, id="native"),
    ],
)
def test_torchao_mxfp8_projects_gate_up_and_down(activation_dtype, autocast, emulated):
    """The selected row applies MXFP8 to all projections around the requested clamp and GELU."""
    from veomni.ops import OpsSelection, VeomniOp
    from veomni.ops.torchao import torchao_mxfp8_linear
    from veomni.utils.device import get_device_type, get_gpu_compute_capability

    if not emulated and (not IS_CUDA_AVAILABLE or torch.version.hip is not None or get_gpu_compute_capability() < 100):
        pytest.skip("Native MXFP8 requires NVIDIA SM100+.")
    target = "cpu" if emulated else get_device_type()
    torch.manual_seed(0)
    mlp = _mlp_of(nn.Linear(32, 64), nn.Linear(32, 64, bias=False), nn.Linear(64, 32)).to(
        device=target, dtype=activation_dtype
    )
    x = torch.randn(3, 32, dtype=activation_dtype, device=target, requires_grad=True)
    native = VeomniOp("gated_mlp", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8"}))
    if emulated:
        with pytest.raises(RuntimeError, match="SM100"):
            native(mlp, x)

    selection = OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": emulated, "block_size": 32})
    output_dtype = torch.bfloat16 if autocast else activation_dtype
    with torch.autocast(target, dtype=torch.bfloat16, enabled=autocast):
        out = VeomniOp("gated_mlp", "standard", selection)(mlp, x, swiglu_limit=0.5, activation="gelu")
        gate = torchao_mxfp8_linear(x, mlp.gate_proj.weight, mlp.gate_proj.bias, emulated=emulated).to(output_dtype)
        up = torchao_mxfp8_linear(x, mlp.up_proj.weight, emulated=emulated).to(output_dtype)
        hidden = F.gelu(gate.clamp(max=0.5)) * up.clamp(min=-0.5, max=0.5)
        expected = torchao_mxfp8_linear(hidden, mlp.down_proj.weight, mlp.down_proj.bias, emulated=emulated).to(
            output_dtype
        )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    leaves = (x, *mlp.parameters())
    for actual, reference in zip(
        torch.autograd.grad(out.sum(), leaves), torch.autograd.grad(expected.sum(), leaves), strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_the_deepgemm_row_is_registered_on_sm90_or_sm100():
    from veomni.ops import OP_REGISTRY

    assert "deepgemm" in OP_REGISTRY.list_registered("gated_mlp", "standard")
    entry = {e.impl: e for e in OP_REGISTRY.list_entries("gated_mlp", "standard")}["deepgemm"]
    assert entry.requires == ("deep_gemm", "triton")
    assert {(p.min_cc, p.max_cc) for p in entry.requirement.platforms} == {(90, 90), (100, 100)}


def test_the_deepgemm_row_declares_the_activations_its_kernel_fuses():
    """``RecomputedSwiGLU`` fuses ``aten.silu``, so the row cannot serve another activation.

    ``render`` consults ``ROW_ACTIVATIONS`` before the call, so a ``gelu`` model is
    routed to its projection fallback. Declaring the set here is what makes that
    routing right rather than accidental -- an entry missing from the map falls back
    to ``eager``'s behaviour, which would claim the row can compute anything.
    """
    from veomni.ops.kernels.gated_mlp._module import ROW_ACTIVATIONS

    assert ROW_ACTIVATIONS["deepgemm"] == frozenset({"silu", "swish"})


def test_the_deepgemm_row_refuses_a_block_size_it_cannot_honor():
    from veomni.ops.kernels.gated_mlp.standard import deepgemm

    mlp = torch.nn.Module()
    mlp.gate_proj = torch.nn.Linear(256, 384, bias=False, dtype=torch.bfloat16)
    mlp.up_proj = torch.nn.Linear(256, 384, bias=False, dtype=torch.bfloat16)
    mlp.down_proj = torch.nn.Linear(384, 256, bias=False, dtype=torch.bfloat16)
    x = torch.randn(2, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="only block_size=128"):
        deepgemm.wrapper(mlp, x, block_size=64)


@_cpu
def test_the_deepgemm_row_refuses_explicit_fp32_clamp():
    """``RecomputedSwiGLU`` only clamps in model dtype; refuse a silent fp32 request."""
    from veomni.ops.kernels.gated_mlp.standard import deepgemm

    mlp = torch.nn.Module()
    mlp.gate_proj = torch.nn.Linear(256, 384, bias=False, dtype=torch.bfloat16)
    mlp.up_proj = torch.nn.Linear(256, 384, bias=False, dtype=torch.bfloat16)
    mlp.down_proj = torch.nn.Linear(384, 256, bias=False, dtype=torch.bfloat16)
    x = torch.randn(2, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="only supports clamp_dtype='input'"):
        deepgemm.wrapper(mlp, x, swiglu_limit=1.0, clamp_dtype="fp32")


def test_the_deepgemm_row_refuses_a_wrapped_projection():
    """It quantizes the weight it multiplies, so a LoRA wrapper has to be refused.

    ``render`` raises instead of falling back to the projection modules, because a
    fallback would train at full precision under a config that said otherwise.
    """
    from torch import nn

    from veomni.ops.kernels.gated_mlp.standard import deepgemm

    class _Wrapped(nn.Module):
        """Stand-in for ``LoraLinear``: no ``weight``, keeps the base at ``base_layer``."""

        def __init__(self):
            super().__init__()
            self.base_layer = nn.Linear(256, 384, bias=False)

        def forward(self, x):
            return self.base_layer(x)

    mlp = nn.Module()
    mlp.gate_proj = _Wrapped()
    mlp.up_proj = nn.Linear(256, 384, bias=False)
    mlp.down_proj = nn.Linear(384, 256, bias=False)
    with pytest.raises(ValueError, match="quantizes the projection weights"):
        deepgemm.wrapper(mlp, torch.randn(2, 256), activation="silu")


def test_the_deepgemm_row_refuses_an_activation_its_kernel_cannot_fuse():
    """``render`` keeps a non-SiLU model off this row; a direct call must also refuse.

    ``render`` raises first here, before the row's own check runs -- which is the
    right order, because it has the wider message (it names the config field to
    change). The row's ``_FUSED_ACTIVATIONS`` check is the second line of defence
    for a caller that reaches the kernel some other way.
    """
    from torch import nn

    from veomni.ops.kernels.gated_mlp.standard import deepgemm

    mlp = nn.Module()
    mlp.gate_proj = nn.Linear(256, 384, bias=False)
    mlp.up_proj = nn.Linear(256, 384, bias=False)
    mlp.down_proj = nn.Linear(384, 256, bias=False)
    with pytest.raises(ValueError, match="no quantizing row evaluates that activation"):
        deepgemm.wrapper(mlp, torch.randn(2, 256), activation="gelu")


def test_the_row_states_which_activations_it_serves():
    """The served set is declared once and is what both the router and the row use.

    This replaces a test that asserted substrings of `deepgemm_moe.md`. That test
    passed while the prose was wrong — it required "SiLU-only" and an `eager`
    mention, and the wrong sentence contained both, since it said every non-SiLU
    activation was rejected and `swish` is SiLU under its other name. So it pinned
    wording rather than behaviour, and would fail on any equivalent rephrasing.

    What is worth pinning is the set: `render` routes on `ROW_ACTIVATIONS` and the
    row re-checks the same names, so a row that serves a name it does not declare (or
    declares one it cannot compute) is the bug this catches.
    """
    from veomni.ops.kernels.gated_mlp._module import ROW_ACTIVATIONS
    from veomni.ops.kernels.gated_mlp.standard.deepgemm import _FUSED_ACTIVATIONS

    declared = ROW_ACTIVATIONS["deepgemm"]
    assert declared == _FUSED_ACTIVATIONS
    # ``swish`` is ``ACT2FN``'s alias for SiLU, so a SiLU kernel serves it; a set
    # without it would send those models down the unquantized path for nothing.
    assert declared == frozenset({"silu", "swish"})


def test_the_deepgemm_row_accepts_a_str_enum_activation():
    """The row's membership check accepts ``ActivationType`` without unwrapping it.

    ``render`` canonicalizes through ``normalize_activation``, which unwraps
    ``Enum.value``; a raw ``activation in _FUSED_ACTIVATIONS`` then still has to
    agree with it. It does, and only because ``ActivationType`` is a ``str`` enum:
    ``__hash__`` is ``str.__hash__``, so the set lookup matches ``"silu"``. Pinning
    that keeps a future non-``str`` enum (which *would* need ``is_silu``'s ``.value``
    unwrapping) from silently diverging from ``render``.
    """
    from torch import nn

    from veomni.ops.kernels.gated_mlp.standard import deepgemm
    from veomni.ops.kernels.moe_experts.shared.group_gemm import ActivationType

    assert issubclass(ActivationType, str), "premise: a str enum hashes like its value"
    assert ActivationType.SILU in deepgemm._FUSED_ACTIVATIONS
    assert ActivationType.GELU not in deepgemm._FUSED_ACTIVATIONS

    mlp = nn.Module()
    mlp.gate_proj = nn.Linear(128, 128, bias=False)
    mlp.up_proj = nn.Linear(128, 128, bias=False)
    mlp.down_proj = nn.Linear(128, 128, bias=False)

    # ``SILU`` gets past the activation check and stops at the hardware guard: on a
    # host without SM90/SM100 that is a ``RuntimeError``, which is how this proves
    # the activation check let it through. ``GELU`` is refused by ``render`` first.
    with pytest.raises(RuntimeError, match="deepgemm requires NVIDIA"):
        deepgemm.wrapper(mlp, torch.randn(2, 128), activation=ActivationType.SILU)
    with pytest.raises(ValueError, match="no quantizing row evaluates that activation"):
        deepgemm.wrapper(mlp, torch.randn(2, 128), activation=ActivationType.GELU)


def test_the_routed_expert_row_has_the_same_activation_restriction():
    """`moe_experts` rows take `activation=` too, so `linear` is the only row without one.

    The doc claimed the routed experts "take no activation", which would imply no
    restriction on them. They do take it, and `deepgemm` refuses anything outside
    `{silu, swish}` because its grouped GEMM fuses the activation as well.
    """
    import inspect

    from veomni.ops.kernels.moe_experts.shared.activation import is_silu
    from veomni.ops.kernels.moe_experts.standard import deepgemm as moe_deepgemm

    assert "activation" in inspect.signature(moe_deepgemm.wrapper).parameters
    assert is_silu("silu") and is_silu("swish")
    assert not is_silu("gelu")

    # `linear` is the one row with no activation argument.
    from veomni.ops.kernels.linear.standard import deepgemm as linear_deepgemm

    assert "activation" not in inspect.signature(linear_deepgemm.wrapper).parameters


@_cpu
def test_gated_mlp_deepinfer_and_non_deepinfer_fail_fast_contracts():
    """``gated_mlp/standard/deepinfer`` requires quantized FP8 projections; other rows refuse them."""
    from torch import nn

    from veomni.ops.kernels.gated_mlp._module import QUANTIZING_IMPLS, render
    from veomni.ops.kernels.gated_mlp.standard import deepinfer as gated_deepinfer

    plain_mlp = _mlp_of(
        nn.Linear(64, 32, bias=False, dtype=torch.bfloat16),
        nn.Linear(64, 32, bias=False, dtype=torch.bfloat16),
        nn.Linear(32, 64, bias=False, dtype=torch.bfloat16),
    )
    x = torch.randn(2, 64, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires a pre-quantized projection"):
        gated_deepinfer.wrapper(plain_mlp, x)
    with pytest.raises(ValueError, match="supports dtype=.* only"):
        gated_deepinfer.wrapper(plain_mlp, x, dtype="fp4")
    with pytest.raises(ValueError, match="only block_size=32"):
        gated_deepinfer.wrapper(plain_mlp, x, block_size=128)

    def _quant_linear(in_f: int, out_f: int) -> nn.Linear:
        proj = nn.Linear(in_f, out_f, bias=False)
        proj.weight = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.float8_e4m3fn), requires_grad=False)
        proj.weight_scale = nn.Parameter(
            torch.empty(out_f // 32, in_f // 32, dtype=torch.float8_e8m0fnu), requires_grad=False
        )
        return proj

    quant_mlp = _mlp_of(_quant_linear(64, 32), _quant_linear(64, 32), _quant_linear(32, 64))
    with pytest.raises(RuntimeError, match="inference-only"):
        gated_deepinfer.wrapper(quant_mlp, x.detach().clone().requires_grad_(True))
    quant_mlp.down_proj.bias = nn.Parameter(torch.zeros(64, dtype=torch.bfloat16), requires_grad=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        gated_deepinfer.wrapper(quant_mlp, x)
    quant_mlp.down_proj.bias = None
    for impl in ("eager", "liger_kernel", *sorted(QUANTIZING_IMPLS)):
        with pytest.raises(ValueError, match="gated_mlp_implementation='deepinfer'"):
            render(quant_mlp, impl=impl, activation="silu")


@_cpu
def test_gated_mlp_deepinfer_inference_mode_does_not_poison_paired_cache():
    """``get_cat_weight_and_scale`` stays version-tracked under ``inference_mode``."""
    from veomni.ops.kernels.linear.shared import deepinfer as linear_deepinfer

    def _quant_linear(in_f: int, out_f: int) -> nn.Linear:
        proj = nn.Linear(in_f, out_f, bias=False)
        proj.weight = nn.Parameter(torch.zeros(out_f, in_f, dtype=torch.float8_e4m3fn), requires_grad=False)
        proj.weight_scale = nn.Parameter(
            torch.ones(out_f // 32, in_f // 32, dtype=torch.float8_e8m0fnu), requires_grad=False
        )
        return proj

    gate = _quant_linear(64, 32)
    up = _quant_linear(64, 32)

    with torch.inference_mode():
        w_cat, s_cat = linear_deepinfer.get_cat_weight_and_scale(gate, up)
        assert not w_cat.is_inference()
        assert not s_cat.is_inference()

    # Subsequent no_grad call reuses the cached tensors cleanly.
    with torch.no_grad():
        w_cat2, s_cat2 = linear_deepinfer.get_cat_weight_and_scale(gate, up)
        assert w_cat2 is w_cat and s_cat2 is s_cat

    # Direct inference-tensor weights/scales also stay version-tracked without raising.
    with torch.inference_mode():
        gate_inf = nn.Linear(64, 32, bias=False)
        up_inf = nn.Linear(64, 32, bias=False)
        gate_inf.weight = nn.Parameter(torch.zeros(32, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
        up_inf.weight = nn.Parameter(torch.zeros(32, 64, dtype=torch.float8_e4m3fn), requires_grad=False)
        gate_inf.weight_scale = nn.Parameter(torch.ones(1, 2, dtype=torch.float8_e8m0fnu), requires_grad=False)
        up_inf.weight_scale = nn.Parameter(torch.ones(1, 2, dtype=torch.float8_e8m0fnu), requires_grad=False)
        assert gate_inf.weight.is_inference() and gate_inf.weight_scale.is_inference()
        w_inf, s_inf = linear_deepinfer.get_cat_weight_and_scale(gate_inf, up_inf)
        assert not w_inf.is_inference()
        assert not s_inf.is_inference()


def test_gated_mlp_deepinfer_sm100_packed_sfb_inference_mode():
    """Real SM100 ``get_sm100_packed_sfb`` stays version-tracked under ``inference_mode``."""
    from veomni.ops.kernels.linear.shared import deepinfer as linear_deepinfer
    from veomni.utils.device import get_device_type, get_gpu_compute_capability

    if (
        not IS_CUDA_AVAILABLE
        or torch.version.hip is not None
        or get_gpu_compute_capability() != 100
        or not is_package_available("deep_gemm")
    ):
        pytest.skip("SM100 CUDA + deep_gemm required")

    device = torch.device(get_device_type())
    w = torch.zeros(128, 128, dtype=torch.float8_e4m3fn, device=device)
    s = torch.ones(4, 4, dtype=torch.float8_e8m0fnu, device=device)

    with torch.inference_mode():
        sfb1 = linear_deepinfer.get_sm100_packed_sfb(w, s)
        assert not sfb1.is_inference()

    with torch.no_grad():
        sfb2 = linear_deepinfer.get_sm100_packed_sfb(w, s)
        assert sfb2 is sfb1

    with torch.inference_mode():
        inf_w = torch.zeros(128, 128, dtype=torch.float8_e4m3fn, device=device)
        inf_s = torch.ones(4, 4, dtype=torch.float8_e8m0fnu, device=device)
        assert inf_s.is_inference()
        sfb_inf = linear_deepinfer.get_sm100_packed_sfb(inf_w, inf_s)
        assert not sfb_inf.is_inference()


def test_gated_mlp_plain_linear_subclass_preserves_non_eager_projection_op():
    """Opt-in ``_veomni_plain_linear`` subclasses bypass ``forward`` only when ``veomni_linear.impl == 'eager'``."""
    from types import SimpleNamespace

    from torch import nn

    from veomni.ops.kernels.gated_mlp._module import plain_projections, render

    class _DelegatingLinear(nn.Linear):
        _veomni_plain_linear = True

        def __init__(self, in_f: int, out_f: int, impl: str):
            super().__init__(in_f, out_f, bias=False)
            self.veomni_linear = SimpleNamespace(impl=impl)

    class _TinyMLP(nn.Module):
        def __init__(self, impl: str):
            super().__init__()
            self.gate_proj = _DelegatingLinear(8, 16, impl)
            self.up_proj = _DelegatingLinear(8, 16, impl)
            self.down_proj = _DelegatingLinear(16, 8, impl)

    eager_mlp = _TinyMLP("eager")
    assert plain_projections(eager_mlp) is True
    rendered_eager = render(eager_mlp, impl="eager", activation="gelu_pytorch_tanh")
    assert rendered_eager.weights is not None and rendered_eager.projections is None

    qat_mlp = _TinyMLP("qat")
    assert plain_projections(qat_mlp) is False
    rendered_qat = render(qat_mlp, impl="eager", activation="gelu_pytorch_tanh")
    assert rendered_qat.weights is None and rendered_qat.projections is not None
    rendered_liger = render(qat_mlp, impl="liger_kernel", activation="silu")
    assert rendered_liger.weights is None and rendered_liger.projections is not None
