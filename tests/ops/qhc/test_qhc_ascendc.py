"""Dispatch, precision and gradient tests for the CANN QHC operator."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops import VeomniOp
from veomni.ops.kernels.qhc import ascendc, ascendc_wrapper
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.import_utils import is_package_available


cpu = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@cpu
@pytest.mark.parametrize("builtin,custom", [(True, True), (True, False), (False, True), (False, False)])
def test_package_selection(monkeypatch, builtin, custom):
    available = {ascendc._BUILTIN: builtin, ascendc._CUSTOM: custom}
    monkeypatch.setattr(ascendc, "is_package_available", available.get)
    selected = ascendc._select_module()
    assert selected == (ascendc._CUSTOM if custom and not builtin else ascendc._BUILTIN)
    assert available[selected] == (builtin or custom)


@cpu
@pytest.mark.parametrize("with_builder", [False, True])
def test_custom_registration_order(monkeypatch, with_builder):
    imported = []

    def load(name):
        imported.append(name)
        return SimpleNamespace(text_gated_residual=object())

    monkeypatch.setattr(ascendc, "ASCENDC_MODULE", ascendc._CUSTOM)
    monkeypatch.setattr(ascendc, "is_package_available", lambda name: with_builder)
    monkeypatch.setattr(ascendc, "import_module", load)
    ascendc._load_operator.__wrapped__()
    expected = ["cann_ops_transformer.op_builder.builder"] if with_builder else []
    assert imported == [*expected, ascendc._CUSTOM]


@cpu
@pytest.mark.parametrize("lead", [(5,), (2, 3), (2, 1, 3)])
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_native_autograd_and_raw_gamma(monkeypatch, lead, combine, norm_dtype):
    def fused(x, wd, wu, *, w_gate, gamma, channels, eps):
        assert x.ndim == 3 and x.is_contiguous()
        assert channels == 2 and eps == 1e-5
        assert wd.dtype == wu.dtype == x.dtype == torch.bfloat16
        assert gamma.dtype == torch.float32 and gamma.is_contiguous()
        torch.testing.assert_close(gamma, weight.float())
        assert (w_gate is not None) == combine
        mixed = (x.float() * (1 + gamma)).unflatten(-1, (2, 4)).mean(-2).to(x.dtype)
        return (mixed, x[..., :2]) if combine else mixed

    monkeypatch.setattr(ascendc, "_load_operator", lambda: fused)
    x = torch.ones(*lead, 16, dtype=torch.bfloat16)[..., ::2].requires_grad_()
    weight = torch.full((8,), 0.25, dtype=norm_dtype, requires_grad=True)
    wd = x.new_ones(3, 8)
    wg = x.new_ones(2, 8) if combine else None
    result = ascendc_wrapper(x, weight, wd, wd.T, wg, groups=2, hidden_size=4, eps=1e-5)
    if combine:
        result, inject = result
        assert inject.shape == (*lead, 2)
    assert result.shape == (*lead, 4)
    dx, dw = torch.autograd.grad(result.float().sum(), (x, weight))
    torch.testing.assert_close(dx, torch.full_like(x, 0.625))
    torch.testing.assert_close(dw, torch.full_like(weight, x.numel() / 16))


@cpu
def test_dtype_guards():
    x = torch.ones(2, 8)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        ascendc_wrapper(x, x[0], x, x.T, groups=2, hidden_size=4, eps=1e-6)
    y = x.bfloat16()
    with pytest.raises(ValueError, match="same device and dtype"):
        ascendc_wrapper(y, y[0], x, y.T, groups=2, hidden_size=4, eps=1e-6)
    with pytest.raises(ValueError, match="norm weight"):
        ascendc_wrapper(y, x[0].double(), y, y.T, groups=2, hidden_size=4, eps=1e-6)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast target dtype"):
        ascendc_wrapper(x, x[0], x, x.T, groups=2, hidden_size=4, eps=1e-6)


@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires Ascend NPU")
@pytest.mark.parametrize("case", ["mixed", "injection", "both", "final"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ascendc_model_parity(case, dtype):
    """Exercise the actual CANN gradients and both Qwen4-Exp mixer signatures."""
    if not is_package_available(ascendc.ASCENDC_MODULE):
        with pytest.raises(RuntimeError, match="text_gated_residual"):
            VeomniOp("qhc", "standard", "ascendc")
        pytest.skip("QHC requires CANN TextGatedResidual and TextGatedResidualGrad")

    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

    torch.manual_seed(19)
    config = SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        hc_lowrank=320,
        rms_norm_eps=1e-6,
        ops_config=SimpleNamespace(qhc_implementation="ascendc", rms_norm_implementation="eager"),
    )
    layer = Qwen4ExpTextGatedResidual(config, use_combine=case != "final").to(device="npu", dtype=dtype)
    config.ops_config.qhc_implementation = "eager"
    ref = Qwen4ExpTextGatedResidual(config, use_combine=case != "final").to(device="npu", dtype=dtype)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(std=0.01)
    ref.load_state_dict(layer.state_dict())
    x = torch.randn(1, 32, 10240, device="npu", dtype=dtype, requires_grad=True)
    if case == "both":
        actual = checkpoint(layer, x, use_reentrant=False)
    elif case == "mixed":
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (t.device, t.cpu()), lambda saved: saved[1].to(saved[0])
        ):
            actual = layer(x)
    else:
        actual = layer(x)
    expected = ref(x)
    if case == "final":
        with torch.no_grad():
            inference = layer(x)
        assert not inference.requires_grad
        torch.testing.assert_close(inference, expected, rtol=0.03, atol=0.02)
        actual, expected = (actual,), (expected,)
    else:
        assert actual[1] is x
        actual, expected = (actual[0], actual[2]), (expected[0], expected[2])
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0.03, atol=0.02)
    if case in ("mixed", "injection"):
        idx = 0 if case == "mixed" else 1
        actual, expected = (actual[idx],), (expected[idx],)
    grad = tuple(torch.randn_like(t) for t in actual)
    ga = torch.autograd.grad(actual, (x, *layer.parameters()), grad, allow_unused=True)
    gb = torch.autograd.grad(expected, (x, *ref.parameters()), grad, allow_unused=True)
    for a, b in zip(ga, gb, strict=True):
        if b is None:
            assert a is None or torch.count_nonzero(a) == 0
        else:
            torch.testing.assert_close(a, b, atol=0.03, rtol=0.03)
