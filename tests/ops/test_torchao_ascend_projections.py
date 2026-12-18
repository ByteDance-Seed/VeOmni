# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd.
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


"""Contract and accelerator checks for VeOmni's torchao_ascend quantized projections."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from veomni.ops import torchao_ascend
from veomni.utils.import_utils import is_package_available


def _install_fake_torchao(monkeypatch, matmul):
    monkeypatch.setitem(sys.modules, "torchao", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchao.prototype", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchao.prototype.moe_training", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "torchao.prototype.moe_training.mxfp8_linear",
        SimpleNamespace(mx_mm=SimpleNamespace(apply=matmul)),
    )
    monkeypatch.setitem(sys.modules, "torchao.prototype.mx_formats", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "torchao.prototype.mx_formats.config",
        SimpleNamespace(ScaleCalculationMode=SimpleNamespace(FLOOR="floor")),
    )
    monkeypatch.setitem(sys.modules, "torchao.quantization", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchao.quantization.quantize_", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "torchao.quantization.quantize_.common",
        SimpleNamespace(KernelPreference=SimpleNamespace(AUTO="auto")),
    )


@pytest.mark.parametrize(
    ("weight", "act", "grad", "block", "error"),
    [
        (None, "bf16", None, 32, ValueError),
        ("mxfp8", None, None, 32, ValueError),
        ("hifp4", "hifp8", None, 32, NotImplementedError),
        ("mxfp4", "mxfp4", None, 32, NotImplementedError),
        ("hifp8", "bf16", None, 32, ValueError),
        ("mxfp8", "bf16", "mxfp8", 32, ValueError),
        ("mxfp4", "bf16", "bf16", 32, ValueError),
        ("mxfp8", "mxfp8", "", 32, ValueError),
        ("hifp8", "hifp8", "mxfp8_e5m2", 32, ValueError),
        ("mxfp4", "mxfp8", "mxfp8_e5m2", 32, ValueError),
        ("mxfp8", "mxfp8", None, 16, ValueError),
    ],
)
def test_invalid_recipe_before_device_dispatch(weight, act, grad, block, error):
    with pytest.raises(error):
        torchao_ascend.linear_projection(weight, act, grad, block)


def test_load_mx_mm_imports_torchao_ascend_before_torchao(monkeypatch):
    events = []
    marker = object()

    def load_backend():
        events.append("torchao_ascend")
        _install_fake_torchao(monkeypatch, marker)
        return SimpleNamespace()

    monkeypatch.setattr(torchao_ascend, "_load_backend", load_backend)
    mx_mm, kernel_pref, scale_mode = torchao_ascend._load_mx_mm()
    assert events == ["torchao_ascend"]
    assert mx_mm.apply is marker
    assert kernel_pref.AUTO == "auto"
    assert scale_mode.FLOOR == "floor"


@pytest.mark.parametrize(
    ("weight", "act", "grad", "quant_format"),
    [
        ("mxfp8", "mxfp8", None, "E4M3"),
        ("mxfp8", "mxfp8", "mxfp8", "E4M3"),
        ("mxfp8", "mxfp8", "mxfp8_e5m2", "HYBRID"),
        ("mxfp4", "mxfp8", None, "W4A8"),
    ],
)
def test_mx_linear_uses_selected_backend_format(monkeypatch, weight, act, grad, quant_format):
    class BackendConfig:
        block_size = 32

        def __init__(self, quant_format, enable_fsdp_low_precision_all_gather):
            self.quant_format = quant_format

        def get_key_dtype(self, key):
            return self.quant_format, key

    def matmul(x, w, inputs, weights, grads, *args):
        assert inputs == (quant_format, "inputs")
        assert weights == (quant_format, "weight")
        assert grads == (quant_format, "grads")
        return x

    backend = SimpleNamespace(mxfp8=SimpleNamespace(MXFP8LinearConfig=BackendConfig))
    monkeypatch.setitem(sys.modules, "torchao_ascend", backend)
    _install_fake_torchao(monkeypatch, matmul)
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_mx_config", torchao_ascend._mx_config.__wrapped__)
    x = torch.empty(2, 32, dtype=torch.bfloat16)
    assert torchao_ascend.linear_projection(weight, act, grad, 32)(x, x.new_empty(32, 32)) is x


@pytest.mark.parametrize("grad", [None, "hifp8"])
def test_hifp8_linear_and_grouped_dispatch(monkeypatch, grad):
    x = torch.empty(3, 32, dtype=torch.bfloat16)
    w_lin = x.new_empty(64, 32)
    bias = x.new_empty(64)
    w_grp = x.new_empty(2, 64, 32).transpose(1, 2)
    ends = torch.tensor([0, 3])
    lin_out = x.new_empty(3, 64)
    grp_out = x.new_empty(3, 64)

    def hif8_linear(tokens, weight, b):
        assert tokens is x and weight is w_lin and b is bias
        return lin_out

    def hif8_gmm(tokens, weight, group_list):
        assert tokens is x and group_list is ends
        assert weight.is_contiguous() and weight.shape == w_grp.shape
        return grp_out

    backend = SimpleNamespace(hifloat8=SimpleNamespace(hifloat8_linear=hif8_linear, hifloat8_gmm=hif8_gmm))
    monkeypatch.setitem(sys.modules, "torchao_ascend", backend)
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    assert torchao_ascend.linear_projection("hifp8", "hifp8", grad, 32)(x, w_lin, bias) is lin_out
    assert torchao_ascend.grouped_projection("hifp8", "hifp8", grad, 32)(x, w_grp, ends) is grp_out


def test_w8a16_grouped_calls_backend_with_out_first_weights_and_counts(monkeypatch):
    x = torch.randn(5, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 32, 64, dtype=x.dtype, requires_grad=True)
    ends = torch.tensor([2, 2, 5])

    def fake_quant(weight, block_size):
        assert block_size == 32
        torch.testing.assert_close(weight, w.transpose(1, 2))
        return weight

    def grouped_mm(tokens, weights, counts):
        torch.testing.assert_close(counts, torch.tensor([2, 0, 3]))
        return torch.cat(
            [F.linear(chunk, expert) for chunk, expert in zip(tokens.split(counts.tolist()), weights, strict=True)]
        )

    qat = SimpleNamespace(MXFP8FakeQuantization=SimpleNamespace(apply=fake_quant), w8a16_grouped_matmul=grouped_mm)
    monkeypatch.setitem(sys.modules, "torchao_ascend", SimpleNamespace(mxfp8_qat=qat))
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    result = torchao_ascend.grouped_projection("mxfp8", "bf16", None, 32)(x, w, ends)
    torch.testing.assert_close(result, torch.cat((x[:2] @ w[0], x[2:] @ w[2])))
    result.sum().backward()
    torch.testing.assert_close(w.grad[1], torch.zeros_like(w[1]))


def test_cpu_is_rejected_even_for_empty_input():
    with pytest.raises(RuntimeError, match="Ascend 950"):
        torchao_ascend.linear_projection("mxfp8", "mxfp8", None, 32)(torch.empty(0, 32), torch.empty(32, 32))


@pytest.mark.parametrize(
    ("weight_dtype", "recipe", "needs_dual_axis"), [("mxfp4", "W4A8", True), ("mxfp8", "E4M3", False)]
)
def test_mx_grouped_forward_only_dispatch(monkeypatch, weight_dtype, recipe, needs_dual_axis):
    x = torch.empty(3, 32, dtype=torch.bfloat16)
    w = x.new_empty(2, 64, 32).transpose(1, 2)
    ends = torch.tensor([0, 3])
    result = x.new_empty(3, 64)

    def mx_grouped(tokens, weights, group_list, config, *, grad_enabled, group_list_type):
        assert tokens is x and group_list is ends
        assert weights.is_contiguous() and weights.shape == w.shape
        assert config == recipe
        assert grad_enabled is needs_dual_axis and group_list_type == 0
        return result

    backend = SimpleNamespace(mxfp8=SimpleNamespace(mx_quant_group_gemm=mx_grouped))
    monkeypatch.setitem(sys.modules, "torchao_ascend", backend)
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    monkeypatch.setattr(torchao_ascend, "_mx_config", lambda quant_format: quant_format)
    with torch.no_grad():
        assert torchao_ascend.grouped_projection(weight_dtype, "mxfp8", None, 32)(x, w, ends) is result


def test_invalid_projection_shapes_and_group_metadata(monkeypatch):
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    linear = torchao_ascend.linear_projection("mxfp8", "mxfp8", None, 32)
    grouped = torchao_ascend.grouped_projection("mxfp8", "mxfp8", None, 32)
    x = torch.empty(0, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by 32"):
        linear(x, x.new_empty(33, 32))
    with pytest.raises(ValueError, match="bias"):
        linear(x, x.new_empty(64, 32), x.new_empty(32))
    for ends in (torch.zeros(2, dtype=torch.int32), torch.zeros(3, dtype=torch.int64)):
        with pytest.raises(ValueError, match="int64 cumulative count per expert"):
            grouped(x, x.new_empty(2, 32, 64), ends)


def test_empty_projections_keep_both_weight_gradients(monkeypatch):
    monkeypatch.setattr(torchao_ascend, "_check_device", lambda device: None)
    linear = torchao_ascend.linear_projection("mxfp8", "mxfp8", None, 32)
    grouped = torchao_ascend.grouped_projection("mxfp8", "mxfp8", None, 32)
    x = torch.empty(0, 32, dtype=torch.bfloat16, requires_grad=True)
    dense = torch.randn(64, 32, dtype=x.dtype, requires_grad=True)
    experts = torch.randn(3, 64, 32, dtype=x.dtype, requires_grad=True)
    y = linear(x, dense)
    z = grouped(y, experts, torch.zeros(3, dtype=torch.int64))
    z.sum().backward()
    assert z.shape == x.shape and x.grad is not None
    for weight in (dense, experts):
        torch.testing.assert_close(weight.grad, torch.zeros_like(weight))


@pytest.mark.parametrize(
    ("weight_dtype", "act_dtype", "grad_dtype"),
    [
        ("mxfp8", "mxfp8", None),
        ("hifp8", "hifp8", None),
        ("mxfp4", "bf16", None),
        ("mxfp4", "mxfp8", None),
        ("mxfp8", "bf16", None),
        ("mxfp8", "mxfp8", "mxfp8_e5m2"),
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_ascend_projection_and_gradients(weight_dtype, act_dtype, grad_dtype, grouped):
    pytest.importorskip("torch_npu")
    if not all(is_package_available(pkg) for pkg in ("torchao_ascend", "torchao")):
        pytest.skip("Requires torchao and torchao-ascend")
    device = torch.get_device_module("npu")
    if not device.is_available() or not any(s in device.get_device_name() for s in ("Ascend950", "Ascend910_95")):
        pytest.skip("Requires an Ascend 950 NPU")
    torch.manual_seed(17)
    recipe = (weight_dtype, act_dtype, grad_dtype, 32)
    x = torch.randn(64, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    shape = (3, 64, 128) if grouped else (128, 64)
    w = torch.randn(shape, device=x.device, dtype=x.dtype, requires_grad=True)
    if grouped:
        ends = torch.tensor([32, 32, 64], device=x.device, dtype=torch.int64)
        expected = torch.cat([x[:32] @ w[0], x[32:] @ w[2]])
        actual = torchao_ascend.grouped_projection(*recipe)(x, w, ends)
        params = (x, w)
    else:
        bias = torch.randn(128, device=x.device, dtype=x.dtype, requires_grad=True)
        expected = F.linear(x.reshape(2, 32, 64), w, bias)
        actual = torchao_ascend.linear_projection(*recipe)(x.reshape(2, 32, 64), w, bias)
        params = (x, w, bias)
    dy = torch.randn_like(expected)
    gradients = torch.autograd.grad(actual, params, dy)
    references = torch.autograd.grad(expected, params, dy)
    tolerance = 0.20 if weight_dtype == "mxfp4" else 0.16 if weight_dtype == "hifp8" else 0.12
    for result, reference in zip((actual, *gradients), (expected, *references)):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        relative_error = (result.float() - reference.float()).norm() / reference.float().norm()
        assert relative_error.item() < tolerance


def _simulate_npu_registry(monkeypatch):
    from veomni.ops import registry as registry_mod
    from veomni.ops.platform import requirement as requirement_mod
    from veomni.utils import device as device_mod

    monkeypatch.setattr(registry_mod.VeomniOp, "_intern", {})
    monkeypatch.setattr(device_mod, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(requirement_mod, "IS_NPU_AVAILABLE", True)
    monkeypatch.setattr(registry_mod, "get_device_type", lambda: "npu")
    monkeypatch.setattr(registry_mod, "is_package_available", lambda _pkg: True)


def test_torchao_ascend_site_overrides_across_all_families(monkeypatch):
    from torch import nn

    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.ops import OpsSelection, SiteOverride, VeomniOp
    from veomni.ops.kernels.gated_mlp.standard import torchao_ascend as gated_mlp_ta
    from veomni.ops.kernels.linear.standard import torchao_ascend as linear_ta

    _simulate_npu_registry(monkeypatch)
    ops_cfg = OpsImplementationConfig(
        linear_implementation=OpsSelection(
            name="torchao_ascend",
            kwargs={"weight_dtype": "mxfp8", "act_dtype": "mxfp8"},
            overrides=[
                SiteOverride(site=r"layers\.0\..*", name="eager"),
                SiteOverride(site=r"layers\.1\.o_proj", kwargs={"act_dtype": "bf16"}),
            ],
        ),
        gated_mlp_implementation=OpsSelection(
            name="torchao_ascend",
            kwargs={"weight_dtype": "mxfp8", "act_dtype": "mxfp8"},
            overrides=[SiteOverride(site=r"layers\.0\.mlp", name="eager")],
        ),
        moe_implementation=OpsSelection(
            name="torchao_ascend",
            kwargs={"weight_dtype": "mxfp8", "act_dtype": "mxfp8"},
            overrides=[
                SiteOverride(site=r"layers\.0\.experts", name="fused_npu"),
                SiteOverride(site=r"layers\.1\.experts", kwargs={"weight_dtype": "mxfp4", "act_dtype": "bf16"}),
            ],
        ),
    )

    class _Block(nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.o_proj = nn.Linear(32, 32, bias=False)
            self.gate_proj = nn.Linear(32, 64, bias=False)
            self.up_proj = nn.Linear(32, 64, bias=False)
            self.down_proj = nn.Linear(64, 32, bias=False)
            self.act_fn = F.silu
            self.veomni_q_proj = VeomniOp(
                "linear", "standard", ops_cfg.linear_implementation, site=f"layers.{layer_idx}.q_proj"
            )
            self.veomni_o_proj = VeomniOp(
                "linear", "standard", ops_cfg.linear_implementation, site=f"layers.{layer_idx}.o_proj"
            )
            self.veomni_mlp = VeomniOp(
                "gated_mlp", "standard", ops_cfg.gated_mlp_implementation, site=f"layers.{layer_idx}.mlp"
            )
            self.veomni_experts = VeomniOp(
                "moe_experts", "standard", ops_cfg.moe_implementation, site=f"layers.{layer_idx}.experts"
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.veomni_o_proj(self.o_proj, self.veomni_q_proj(self.q_proj, x))
            return self.veomni_mlp(self, h, activation="silu")

    layers = [_Block(0), _Block(1), _Block(2)]
    assert (layers[0].veomni_q_proj.impl, layers[0].veomni_q_proj.kwargs) == ("eager", {})
    assert (layers[0].veomni_o_proj.impl, layers[0].veomni_o_proj.kwargs) == ("eager", {})
    assert (layers[0].veomni_mlp.impl, layers[0].veomni_mlp.kwargs) == ("eager", {})
    assert (layers[0].veomni_experts.impl, layers[0].veomni_experts.kwargs) == ("fused_npu", {})

    assert (layers[1].veomni_q_proj.impl, layers[1].veomni_q_proj.kwargs) == (
        "torchao_ascend",
        {"weight_dtype": "mxfp8", "act_dtype": "mxfp8"},
    )
    assert (layers[1].veomni_o_proj.impl, layers[1].veomni_o_proj.kwargs) == (
        "torchao_ascend",
        {"weight_dtype": "mxfp8", "act_dtype": "bf16"},
    )
    assert (layers[1].veomni_mlp.impl, layers[1].veomni_mlp.kwargs) == (
        "torchao_ascend",
        {"weight_dtype": "mxfp8", "act_dtype": "mxfp8"},
    )
    assert (layers[1].veomni_experts.impl, layers[1].veomni_experts.kwargs) == (
        "torchao_ascend",
        {"weight_dtype": "mxfp4", "act_dtype": "bf16"},
    )
    assert (layers[2].veomni_experts.impl, layers[2].veomni_experts.kwargs) == (
        "torchao_ascend",
        {"weight_dtype": "mxfp8", "act_dtype": "mxfp8"},
    )

    recorded: list[tuple[str, tuple[str | None, str | None, str | None, int]]] = []

    def _mock_linear_projection(tag: str):
        def bind(weight_dtype, act_dtype, grad_dtype, block_size):
            recorded.append((tag, (weight_dtype, act_dtype, grad_dtype, block_size)))
            return F.linear

        return bind

    monkeypatch.setattr(linear_ta, "linear_projection", _mock_linear_projection("linear"))
    monkeypatch.setattr(gated_mlp_ta, "linear_projection", _mock_linear_projection("gated_mlp"))

    x = torch.randn(2, 32)
    out = layers[1](layers[0](x))
    assert out.shape == (2, 32)
    assert recorded == [
        ("linear", ("mxfp8", "mxfp8", None, 32)),
        ("linear", ("mxfp8", "bf16", None, 32)),
        ("gated_mlp", ("mxfp8", "mxfp8", None, 32)),
    ]
