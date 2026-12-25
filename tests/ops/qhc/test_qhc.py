"""QHC eager forward, backward and model wiring tests."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts.ci.accelerator.launch_plan import LaunchSpec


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


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("combine", [True, False])
@pytest.mark.parametrize("rows", [0, 3])
def test_eager_parity_and_checkpoint_keys(combine, rows):
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

    config = SimpleNamespace(
        hc_count=2,
        hidden_size=13,
        hc_lowrank=5,
        rms_norm_eps=1e-6,
        ops_config=SimpleNamespace(qhc_implementation="eager", rms_norm_implementation="eager"),
    )
    torch.manual_seed(17)
    model = Qwen4ExpTextGatedResidual(config, use_combine=combine)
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
    config.ops_config.qhc_implementation = "invalid"
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        Qwen4ExpTextGatedResidual(config, use_combine=combine)
