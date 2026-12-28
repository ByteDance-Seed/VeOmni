"""QHC eager and AscendC dispatch, forward and gradient checks."""

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import OpsImplementationConfig
from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual
from veomni.ops import OP_REGISTRY, VeomniOp
from veomni.ops.kernels.qhc import ascendc, ascendc_wrapper
from veomni.utils.device import IS_NPU_AVAILABLE
from veomni.utils.import_utils import is_package_available


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _qhc_layer(impl="eager", *, combine=True, groups=2, hidden=13, lowrank=5):
    config = Qwen4ExpTextConfig(hc_count=groups, hidden_size=hidden, hc_lowrank=lowrank, rms_norm_eps=1e-6)
    config.ops_config = OpsImplementationConfig(qhc_implementation=impl, rms_norm_implementation="eager")
    return Qwen4ExpTextGatedResidual(config, use_combine=combine)


def reference(x, gamma, wd, wu, wg, groups, hidden):
    """Independent grouped normalization and gated residual reference."""
    chunks = x.split(hidden, dim=-1)
    normalized = torch.cat(
        [v.float() * torch.rsqrt(v.float().square().mean(-1, keepdim=True) + 1e-6) for v in chunks], dim=-1
    )
    normalized = (normalized * (1 + gamma.float())).to(x.dtype)
    down = F.silu(F.linear(normalized, wd) / groups)
    gates = torch.sigmoid(F.linear(down, wu))
    mixed = sum(a * b for a, b in zip(gates.split(hidden, -1), normalized.split(hidden, -1))) / groups
    return (mixed,) if wg is None else (mixed, 2 * torch.sigmoid(F.linear(normalized, wg) / groups))


@pytest.mark.parametrize("combine", [True, False])
@pytest.mark.parametrize("rows", [0, 3])
def test_eager_parity_and_checkpoint_keys(combine, rows):
    torch.manual_seed(17)
    model = _qhc_layer(combine=combine)
    with torch.no_grad():
        model.hc_norm.weight.normal_(std=0.1)
    x = torch.randn(2, rows, 26, requires_grad=True)
    result = model(x)
    if combine:
        out, residual, inject = result
        assert residual is x
        actual = (out, inject)
    else:
        actual = (result,)
    expected = reference(
        x,
        model.hc_norm.weight,
        model.input_mix_weight_down.weight,
        model.input_mix_weight_up.weight,
        model.block_inject_weight.weight if combine else None,
        2,
        13,
    )
    for output, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(output, ref)
    tensors = (x, *model.parameters())
    grads = torch.autograd.grad(sum(t.sum() for t in actual), tensors)
    ref_grads = torch.autograd.grad(sum(t.sum() for t in expected), tensors)
    for grad, ref_grad in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(grad, ref_grad)
    keys = {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"}
    if combine:
        keys.add("block_inject_weight.weight")
    assert set(model.state_dict()) == keys


def test_ascendc_rejects_adapters():
    layer = _qhc_layer()
    layer.input_mix_weight_down = torch.nn.Sequential(layer.input_mix_weight_down)
    fused = next(entry for entry in OP_REGISTRY.list_entries("qhc", "standard") if entry.impl == "ascendc")
    with pytest.raises(ValueError, match="use eager for adapters"):
        fused.wrapper(layer, torch.randn(1, 3, 26))


@pytest.mark.parametrize("builtin,custom", [(True, True), (True, False), (False, True), (False, False)])
def test_package_selection(monkeypatch, builtin, custom):
    available = {ascendc._BUILTIN: builtin, ascendc._CUSTOM: custom}
    monkeypatch.setattr(ascendc, "is_package_available", available.get)
    selected = ascendc._select_module()
    assert selected == (ascendc._CUSTOM if custom and not builtin else ascendc._BUILTIN)
    assert available[selected] == (builtin or custom)


@pytest.mark.parametrize("with_builder", [False, True])
def test_custom_registration_order(monkeypatch, with_builder):
    imported = []

    def load(name):
        imported.append(name)
        if name == ascendc._CUSTOM:
            raise ModuleNotFoundError(name)

    monkeypatch.setattr(ascendc, "ASCENDC_MODULE", ascendc._CUSTOM)
    monkeypatch.setattr(ascendc, "is_package_available", lambda name: with_builder)
    monkeypatch.setattr(ascendc, "import_module", load)
    with pytest.raises(ModuleNotFoundError, match="cann_ops_transformer_custom"):
        ascendc._load_operator.__wrapped__()
    expected = ["cann_ops_transformer.op_builder.builder"] if with_builder else []
    assert imported == [*expected, ascendc._CUSTOM]


@pytest.mark.parametrize("lead,combine", [((5,), False), ((2, 1, 3), True)])
def test_ascendc_input_layout_and_raw_gamma(monkeypatch, lead, combine):
    """Record the input contract at the CANN boundary without launching the kernel."""
    x = torch.ones(*lead, 16, dtype=torch.bfloat16)[..., ::2]
    weight = torch.full((8,), 0.25, dtype=x.dtype)
    wd = x.new_ones(3, 8)
    wg = x.new_ones(2, 8) if combine else None

    def record(inputs, down, up, *, w_gate, gamma, channels, eps):
        assert inputs.ndim == 3 and inputs.is_contiguous()
        assert channels == 2 and eps == 1e-5
        assert down.is_contiguous() and up.is_contiguous()
        assert gamma.is_contiguous() and (w_gate is not None) == combine
        torch.testing.assert_close(gamma, weight.float())
        mixed = inputs[..., :4]
        return (mixed, inputs[..., :2]) if combine else mixed

    monkeypatch.setattr(ascendc, "_load_operator", lambda: record)
    result = ascendc_wrapper(x, weight, wd, wd.T, wg, groups=2, hidden_size=4, eps=1e-5)
    if combine:
        result, inject = result
        assert inject.shape == (*lead, 2)
    assert result.shape == (*lead, 4)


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


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires Ascend NPU")
@pytest.mark.parametrize("case", ["mixed", "injection", "both", "final"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ascendc_model_parity(case, dtype):
    """Exercise the actual CANN gradients and both Qwen4-Exp mixer signatures."""
    if not is_package_available(ascendc.ASCENDC_MODULE):
        with pytest.raises(RuntimeError, match="text_gated_residual"):
            VeomniOp("qhc", "standard", "ascendc")
        pytest.skip("QHC requires CANN TextGatedResidual and TextGatedResidualGrad")

    torch.manual_seed(19)
    options = dict(combine=case != "final", groups=4, hidden=2560, lowrank=320)
    layer = _qhc_layer("ascendc", **options).to(device="npu", dtype=dtype)
    ref = _qhc_layer(**options).to(device="npu", dtype=dtype)
    assert layer.veomni_qhc is not ref.veomni_qhc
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
