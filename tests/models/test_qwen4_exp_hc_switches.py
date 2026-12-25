"""CPU checks for Qwen4-Exp hyper-connection implementation selection."""

import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.arguments.parser import parse_args
from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling
from veomni.ops import VeomniOp


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize("implementation", ["eager", "ascendc"])
def test_qhc_implementation_round_trip(implementation, tmp_path, monkeypatch):
    assert OpsImplementationConfig().qhc_implementation == "eager"
    path = tmp_path / "ops.yaml"
    path.write_text(yaml.safe_dump({"qhc_implementation": implementation}))
    monkeypatch.setattr(sys, "argv", ["train", str(path)])
    parsed = parse_args(OpsImplementationConfig)
    assert parsed.qhc_implementation == implementation
    assert parsed.to_dict()["qhc_implementation"] == implementation


@pytest.mark.parametrize("value", ["triton", "triton_tuned", False, None, {"name": "ascendc"}])
def test_qhc_rejects_invalid_implementation(value):
    with pytest.raises(ValueError, match="qhc_implementation"):
        OpsImplementationConfig(qhc_implementation=value)


def test_qhc_model_instances_keep_independent_dispatch(monkeypatch):
    """Exercise real model handles and wrapper dispatch with CPU kernel doubles."""
    from dataclasses import replace

    from veomni.ops import registry
    from veomni.ops.kernels import qhc

    original_resolve = registry.resolve_op
    entries = {entry.impl: entry for entry in registry.OP_REGISTRY.list_entries("qhc", "standard")}
    calls = []

    def eager(module, x):
        calls.append("eager")
        return entries["eager"].wrapper(module, x)

    def resolve(op, variant, impl=None):
        if op == "qhc" and variant == "standard":
            return replace(entries["eager"], wrapper=eager) if impl == "eager" else entries[impl]
        return original_resolve(op, variant, impl)

    monkeypatch.setattr(registry, "resolve_op", resolve)
    monkeypatch.setattr(VeomniOp, "_intern", {})

    def fused(x, wd, wu, *, w_gate, gamma, channels, eps):
        calls.append("ascendc")
        assert wd is fused_layer.input_mix_weight_down.weight and wu is fused_layer.input_mix_weight_up.weight
        assert w_gate is fused_layer.block_inject_weight.weight and gamma is fused_layer.hc_norm.weight
        assert channels == fused_layer.hc_count and eps == fused_layer.hc_norm.eps
        return qhc.eager(fused_layer, x)

    monkeypatch.setattr(qhc, "qhc_ascendc", fused)
    config = SimpleNamespace(hc_count=2, hidden_size=13, hc_lowrank=5, rms_norm_eps=1e-6)
    config.ops_config = OpsImplementationConfig(qhc_implementation="ascendc", rms_norm_implementation="eager")
    fused_layer = modeling.Qwen4ExpTextGatedResidual(config)
    config.ops_config.qhc_implementation = "eager"
    eager_layer = modeling.Qwen4ExpTextGatedResidual(config)
    eager_layer.input_mix_weight_down = torch.nn.Sequential(
        eager_layer.input_mix_weight_down, torch.nn.Linear(config.hc_lowrank, config.hc_lowrank, bias=False)
    )
    assert fused_layer.veomni_qhc is not eager_layer.veomni_qhc
    x = torch.randn(1, 3, 26, requires_grad=True)
    outputs = (fused_layer(x), eager_layer(x), fused_layer(x))
    assert calls == ["ascendc", "eager", "ascendc"]
    loss = sum(result[0].square().sum() + result[2].square().sum() for result in outputs)
    grads = torch.autograd.grad(loss, (x, *fused_layer.parameters(), *eager_layer.parameters()))
    assert all(torch.isfinite(grad).all() for grad in grads)

    fused_layer.input_mix_weight_down = torch.nn.Sequential(fused_layer.input_mix_weight_down)
    with pytest.raises(ValueError, match="use eager for adapters"):
        fused_layer(x)
