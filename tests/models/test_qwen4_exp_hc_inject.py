"""CPU checks for Qwen4-Exp residual injection and its configuration."""

import sys
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.arguments.parser import parse_args
from veomni.models.transformers.qwen4_exp import modeling_qwen4_exp as modeling
from veomni.ops import VeomniOp


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class ScaleSublayer(nn.Module):
    """Replace attention/MoE with local arithmetic to isolate HC model wiring."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, hidden_states, **kwargs):
        """Return a deterministic, differentiable sublayer output."""
        return hidden_states * 0.5


@pytest.mark.parametrize("implementation", ["eager", "triton"])
def test_hc_inject_round_trip(implementation, tmp_path, monkeypatch):
    assert OpsImplementationConfig().hc_inject_implementation == "eager"
    path = tmp_path / "ops.yaml"
    path.write_text(yaml.safe_dump({"hc_inject_implementation": implementation}))
    monkeypatch.setattr(sys, "argv", ["train", str(path)])
    parsed = parse_args(OpsImplementationConfig)
    assert parsed.hc_inject_implementation == implementation
    assert parsed.to_dict()["hc_inject_implementation"] == implementation


@pytest.mark.parametrize("value", ["triton_tuned", True, None, {"name": "triton"}])
def test_hc_inject_rejects_invalid_implementation(value):
    with pytest.raises(ValueError, match="hc_inject_implementation"):
        OpsImplementationConfig(hc_inject_implementation=value)


@pytest.mark.parametrize("inject_impl", ["eager", "triton"])
def test_decoder_injects_after_both_sublayers(monkeypatch, inject_impl):
    bound = []
    inject_calls = []

    def bind(op, variant, impl):
        if op != "hc_inject":
            return VeomniOp(op, variant, impl)
        bound.append((op, variant, impl))
        eager = VeomniOp(op, variant, "eager")

        def inject(*args, **kwargs):
            inject_calls.append(args)
            return eager(*args, **kwargs)

        inject.impl = impl
        return inject

    monkeypatch.setattr(modeling, "VeomniOp", bind)
    monkeypatch.setattr(modeling, "Qwen4ExpTextGatedDeltaNet", ScaleSublayer)
    monkeypatch.setattr(modeling, "Qwen4ExpTextSparseMoeBlock", ScaleSublayer)
    config = SimpleNamespace(
        layer_types=["linear_attention"],
        ple_layer_ids=[],
        hc_count=2,
        hidden_size=13,
        hc_lowrank=5,
        rms_norm_eps=1e-6,
        ops_config=OpsImplementationConfig(
            hc_inject_implementation=inject_impl,
            rms_norm_implementation="eager",
        ),
    )
    torch.manual_seed(7)
    layer = modeling.Qwen4ExpTextDecoderLayer(config, 0)
    assert bound == [("hc_inject", "standard", inject_impl)]
    x = torch.randn(1, 3, 26, requires_grad=True)
    actual = layer(x, position_embeddings=(torch.empty(0), torch.empty(0)))
    assert len(inject_calls) == 2
    expected = x
    for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
        mixed, residual, weights = hc(expected)
        expected = residual + ((mixed * 0.5).unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    params = (x, *layer.parameters())
    actual_grads = torch.autograd.grad(actual.square().sum(), params)
    expected_grads = torch.autograd.grad(expected.square().sum(), params)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
