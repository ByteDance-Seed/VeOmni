"""QHC eager forward, backward and model wiring tests."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.ops.kernels.qhc import eager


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


def inputs(device="cpu", dtype=torch.float32, combine=True, rows=3):
    """Build small non-power-of-two test operands."""
    torch.manual_seed(17)
    return [
        t.requires_grad_()
        for t in (
            torch.randn(2, rows, 26, device=device, dtype=dtype),
            torch.randn(26, device=device, dtype=dtype) * 0.1,
            torch.randn(5, 26, device=device, dtype=dtype) * 0.1,
            torch.randn(26, 5, device=device, dtype=dtype) * 0.1,
        )
    ] + [torch.randn(2, 26, device=device, dtype=dtype).requires_grad_() if combine else None]


@pytest.mark.parametrize("combine", [True, False])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_eager_parity(combine, rows):
    args = inputs(combine=combine, rows=rows)
    actual = eager(*args, groups=2, hidden_size=13, eps=1e-6)
    actual = actual if isinstance(actual, tuple) else (actual,)
    expected = reference(*args, 2, 13)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    tensors = [t for t in args if t is not None]
    ga = torch.autograd.grad(sum(t.sum() for t in actual), tensors, retain_graph=True)
    gb = torch.autograd.grad(sum(t.sum() for t in expected), tensors)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("combine", [True, False])
def test_model_wiring_and_checkpoint_keys(combine):
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

    config = SimpleNamespace(
        hc_count=2,
        hidden_size=13,
        hc_lowrank=5,
        rms_norm_eps=1e-6,
        ops_config=SimpleNamespace(qhc_implementation="eager", rms_norm_implementation="eager"),
    )
    model = Qwen4ExpTextGatedResidual(config, use_combine=combine)
    x = inputs()[0]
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
    for output, ref in zip(actual, expected):
        torch.testing.assert_close(output, ref)
    keys = {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"}
    if combine:
        keys.add("block_inject_weight.weight")
    assert set(model.state_dict()) == keys
    config.ops_config.qhc_implementation = "invalid"
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        Qwen4ExpTextGatedResidual(config, use_combine=combine)
