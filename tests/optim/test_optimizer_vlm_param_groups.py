"""Regression tests for VLM-style optimizer param groups + DCP resume."""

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
from veomni.distributed.parallel_plan import SpecInfo
from veomni.optim.optimizer import (
    build_optimizer,
    filter_empty_param_groups,
)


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


def test_optimizer_config_offload_options_remain_keyword_compatible():
    from veomni.arguments.arguments_types import OptimizerConfig

    config = OptimizerConfig(
        type="cpu_offload_adamw",
        lr=0.02,
        cpu_offload_param_patterns=["backbone.weight"],
        cpu_offload_resident_moment_dtype="bfloat16",
        cpu_offload_cpu_moment_dtype="float32",
    )
    assert config.lr == 0.02
    assert config.cpu_offload_param_patterns == ["backbone.weight"]
    assert config.cpu_offload_resident_moment_dtype == "bfloat16"
    assert config.cpu_offload_cpu_moment_dtype == "float32"


@pytest.mark.parametrize("optimizer_type", ["cpu_offload_adamw", "full_fp32_adamw", "master_fp32_adamw"])
def test_precision_optimizer_exposes_live_groups_to_omni(optimizer_type):
    from veomni.models.seed_omni.omni_model_runtime import MultiOptimizer as OmniMultiOptimizer
    from veomni.optim.lr_scheduler import build_lr_scheduler

    model = _TinyModel()
    optimizer = build_optimizer(
        model,
        lr=0.02,
        weight_decay=0,
        optimizer_type=optimizer_type,
        cpu_offload_param_patterns=["backbone.weight"] if optimizer_type == "cpu_offload_adamw" else None,
    )
    other = torch.nn.Linear(4, 4, bias=False)
    other_optimizer = torch.optim.AdamW(other.parameters(), lr=0.03, foreach=False)
    combined = OmniMultiOptimizer({"precision": optimizer, "other": other_optimizer})
    leaf_group = optimizer.param_groups[0]
    assert combined.param_groups[0] is leaf_group
    combined.param_groups[0]["lr"] = 0.01
    assert leaf_group["lr"] == 0.01

    schedule = build_lr_scheduler(optimizer, train_steps=4, lr=0.01, lr_decay_style="linear")
    before = model.backbone.weight.detach().clone()
    for param in (*model.parameters(), *other.parameters()):
        param.grad = torch.ones_like(param)
    combined.step()
    schedule.step()
    assert not torch.equal(model.backbone.weight, before)
    assert combined.param_groups[0]["lr"] == schedule.get_last_lr()[0]
