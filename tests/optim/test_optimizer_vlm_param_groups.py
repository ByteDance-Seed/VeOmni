"""Regression tests for VLM-style optimizer param groups + DCP resume."""

import os
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.tensor import Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.tools.launch_utils import musa_launch_plan, require_musa
from veomni.distributed.parallel_plan import SpecInfo
from veomni.optim.optimizer import (
    build_optimizer,
    filter_empty_param_groups,
)
from veomni.utils.device import get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.backbone(x)


def test_filter_empty_param_groups_drops_frozen_vit_group():
    p = torch.nn.Parameter(torch.randn(2, 2))
    groups = [
        {"params": [], "lr": 1e-6},
        {"params": [p], "lr": 2e-5},
    ]
    filtered = filter_empty_param_groups(groups)
    assert len(filtered) == 1
    assert filtered[0]["params"] == [p]


def test_filter_empty_param_groups_drops_frozen_only_group():
    """A group whose params are all requires_grad=False has no optimizer state
    and must be dropped (otherwise the same KeyError surfaces on resume)."""
    frozen = torch.nn.Parameter(torch.randn(2, 2), requires_grad=False)
    trainable = torch.nn.Parameter(torch.randn(2, 2))
    groups = [
        {"params": [frozen], "lr": 1e-6},
        {"params": [frozen, trainable], "lr": 2e-5},
    ]
    filtered = filter_empty_param_groups(groups)
    assert len(filtered) == 1
    assert filtered[0]["params"] == [trainable]  # frozen dropped, trainable kept


def test_build_optimizer_skips_empty_vlm_param_groups():
    model = _TinyModel()
    opt = build_optimizer(
        model,
        lr=2e-5,
        param_groups=[
            {"params": [], "lr": 1e-6},
            {"params": list(model.parameters()), "lr": 2e-5},
        ],
    )
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["lr"] == 2e-5


class _TinyVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(4, 4)
        self.norm = torch.nn.LayerNorm(4)
        self.lm_head = torch.nn.Linear(4, 4)


def _vlm_param_groups(model):
    return [
        {"params": list(model.visual.parameters()), "lr": 1e-6},
        {"params": list(model.norm.parameters()) + list(model.lm_head.parameters()), "lr": 2e-5},
    ]


def _lr_and_weight_decay_by_name(model, opt):
    name_by_param = {p: n for n, p in model.named_parameters()}
    return {
        name_by_param[p]: (group["lr"], group["weight_decay"]) for group in opt.param_groups for p in group["params"]
    }


def test_build_optimizer_vlm_param_groups_honor_no_decay():
    """VLM param groups must still exclude no_decay_* params from weight decay."""
    model = _TinyVLM()
    opt = build_optimizer(
        model,
        lr=2e-5,
        weight_decay=0.1,
        param_groups=_vlm_param_groups(model),
        no_decay_modules=["LayerNorm"],
        no_decay_params=["bias"],
    )
    assert _lr_and_weight_decay_by_name(model, opt) == {
        "visual.weight": (1e-6, 0.1),
        "visual.bias": (1e-6, 0.0),
        "norm.weight": (2e-5, 0.0),
        "norm.bias": (2e-5, 0.0),
        "lm_head.weight": (2e-5, 0.1),
        "lm_head.bias": (2e-5, 0.0),
    }


def test_build_optimizer_param_groups_keep_their_weight_decay():
    """A caller group's own weight_decay still applies to its decayed params."""
    model = _TinyVLM()
    param_groups = _vlm_param_groups(model)
    param_groups[0]["weight_decay"] = 0.7
    opt = build_optimizer(
        model,
        lr=2e-5,
        weight_decay=0.1,
        param_groups=param_groups,
        no_decay_modules=["LayerNorm"],
        no_decay_params=["bias"],
    )
    weight_decay_by_name = {name: wd for name, (_, wd) in _lr_and_weight_decay_by_name(model, opt).items()}
    assert weight_decay_by_name["visual.weight"] == 0.7
    assert weight_decay_by_name["visual.bias"] == 0.0
    assert weight_decay_by_name["lm_head.weight"] == 0.1


@pytest.mark.parametrize("group_decay", [0.0, 0.4])
def test_extra_parallel_optimizer_preserves_group_weight_decay(monkeypatch, group_decay):
    ps = SimpleNamespace(dp_mode="fsdp2", any_extra_parallel_enabled=True, extra_parallel_names=("ep",))
    monkeypatch.setattr("veomni.optim.optimizer.get_parallel_state", lambda: ps)
    model = torch.nn.Module()
    model.experts = torch.nn.Parameter(torch.ones(2, 4, 4))
    model.experts.spec_info = SpecInfo(para_name="ep", placement=Shard(0), fqn="experts", para_fsdp_mesh=None)
    model.dense = torch.nn.Parameter(torch.ones(4, 4))
    model.bias = torch.nn.Parameter(torch.ones(4))
    opt = build_optimizer(
        model,
        lr=0.1,
        weight_decay=0.1,
        param_groups=[{"params": list(model.parameters()), "weight_decay": group_decay}],
        no_decay_params=["bias"],
    )

    # With zero gradients, only decoupled weight decay can change the parameters.
    for param in model.parameters():
        param.grad = torch.zeros_like(param)
    opt.step()

    for weight in (model.experts, model.dense):
        torch.testing.assert_close(weight, torch.full_like(weight, 1 - 0.1 * group_decay))
    torch.testing.assert_close(model.bias, torch.ones_like(model.bias))


def test_build_optimizer_vlm_param_groups_without_no_decay_keep_groups():
    """Without no_decay_* the caller groups are kept one-to-one, so existing checkpoints resume."""
    model = _TinyVLM()
    opt = build_optimizer(model, lr=2e-5, weight_decay=0.1, param_groups=_vlm_param_groups(model))
    assert [len(group["params"]) for group in opt.param_groups] == [2, 4]
    assert [(group["lr"], group["weight_decay"]) for group in opt.param_groups] == [(1e-6, 0.1), (2e-5, 0.1)]


def test_vlm_style_optimizer_dcp_roundtrip_step_succeeds():
    """Reproduces production freeze_vit resume: save/load must keep betas."""
    model = _TinyModel()
    opt = build_optimizer(
        model,
        lr=2e-5,
        param_groups=[
            {"params": [], "lr": 1e-6},
            {"params": list(model.parameters()), "lr": 2e-5},
        ],
    )

    loss = model(torch.randn(2, 4)).sum()
    loss.backward()
    opt.step()

    optim_sd = get_optimizer_state_dict(
        model=model,
        optimizers=opt,
        options=StateDictOptions(flatten_optimizer_state_dict=True),
    )

    model2 = _TinyModel()
    opt2 = build_optimizer(
        model2,
        lr=2e-5,
        param_groups=[
            {"params": [], "lr": 1e-6},
            {"params": list(model2.parameters()), "lr": 2e-5},
        ],
    )
    set_optimizer_state_dict(
        model=model2,
        optimizers=opt2,
        optim_state_dict=optim_sd,
        options=StateDictOptions(flatten_optimizer_state_dict=True),
    )

    for group in opt2.param_groups:
        assert "betas" in group

    loss2 = model2(torch.randn(2, 4)).sum()
    loss2.backward()
    opt2.step()


@pytest.mark.parametrize("layout", ["same_group", "different_groups", "mixed_flags"])
def test_incompatible_legacy_groups_fail_before_step(monkeypatch, layout):
    from veomni.optim.optimizer import _build_adamw

    monkeypatch.setenv("VEOMNI_MUSA_LEGACY_ADAMW", "1")
    musa = SimpleNamespace(device=SimpleNamespace(type="musa"))
    cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    groups = [{"params": [musa]}, {"params": [cpu]}]
    if layout == "same_group":
        groups = [{"params": [musa, cpu]}]
    if layout == "mixed_flags":
        groups[1] = dict(params=[musa], fused=False, foreach=True)
    with pytest.raises(ValueError, match="VEOMNI_MUSA_LEGACY_ADAMW"):
        _build_adamw(groups, fused=True, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)


@pytest.mark.launch_plan(provider=musa_launch_plan)
def test_musa_adamw_updates_parameters():
    """Some torch_musa builds construct fused AdamW but reject its first step."""
    require_musa()
    model = torch.nn.Linear(4, 2, bias=False, device=get_device_type(), dtype=torch.float32)
    reference = torch.nn.Parameter(model.weight.detach().clone())
    options = dict(lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
    optimizer = build_optimizer(model, fused=True, **options)
    if os.getenv("VEOMNI_MUSA_LEGACY_ADAMW") == "1":
        from torch_musa.optim import FusedAdamW

        assert isinstance(optimizer, FusedAdamW)
    else:
        assert isinstance(optimizer, torch.optim.AdamW)
    assert all(group["fused"] for group in optimizer.param_groups)
    baseline = torch.optim.AdamW([reference], fused=False, foreach=True, **options)
    for step, scale in enumerate((1.0, -0.25, 0.5), start=1):
        model.weight.grad = torch.full_like(model.weight, scale)
        reference.grad = model.weight.grad.clone()
        optimizer.step()
        baseline.step()
        assert optimizer.state[model.weight]["step"].item() == step
        torch.testing.assert_close(model.weight, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.launch_plan(provider=musa_launch_plan)
def test_musa_explicit_foreach_groups(monkeypatch):
    """A CPU group after a MUSA group must not cause a partial legacy update."""
    require_musa()
    monkeypatch.setenv("VEOMNI_MUSA_LEGACY_ADAMW", "1")
    model = torch.nn.ParameterList(
        [torch.nn.Parameter(torch.full((2, 2), 0.5, device=d)) for d in (get_device_type(), "cpu")]
    )
    groups = [dict(params=[p], fused=False, foreach=True) for p in model]
    optimizer = build_optimizer(model, fused=True, param_groups=groups)
    reference = torch.nn.Parameter(model[0].detach().cpu().clone())
    baseline = torch.optim.AdamW([reference], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=True)
    for p in (*model, reference):
        p.grad = torch.ones_like(p)
    baseline.step()
    optimizer.step()
    for p in model:
        torch.testing.assert_close(p.cpu(), reference, atol=1e-6, rtol=1e-5)
