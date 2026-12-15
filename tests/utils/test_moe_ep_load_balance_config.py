"""Behavioral tests for Qwen3.5-MoE EP load-balance configuration."""

import sys

import numpy as np
import pytest
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import (
    AcceleratorConfig,
    CheckpointConfig,
    DataArguments,
    FSDPConfig,
    GradientCheckpointingConfig,
    ModelArguments,
    OffloadConfig,
    OpsImplementationConfig,
    TrainingArguments,
    VeOmniArguments,
    parse_args,
)
from veomni.arguments.arguments_types import MoEEPBalanceConfig
from veomni.utils import device


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(autouse=True)
def _without_mlu(monkeypatch):
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)


def _arguments(
    *,
    enabled=True,
    slots=1,
    memory=False,
    moe=None,
    lora=None,
    fsdp=None,
    offload=None,
    checkpoint=None,
    ac=False,
    ep_size=2,
    **parallel,
):
    return VeOmniArguments(
        model=ModelArguments(
            config_path="test-config",
            lora_config=lora or {},
            ops_implementation=OpsImplementationConfig(
                moe_implementation=moe or ("fused_npu" if device.IS_NPU_AVAILABLE else "fused_triton"),
                load_balancing_loss_implementation="eager",
            ),
            accelerator=AcceleratorConfig(
                ep_size=ep_size,
                init_device="meta",
                **parallel,
                fsdp_config=FSDPConfig(**(fsdp or {})),
                offload_config=OffloadConfig(**(offload or {})),
                gradient_checkpointing=GradientCheckpointingConfig(enable=ac),
            ),
        ),
        data=DataArguments(train_path="test-data"),
        train=TrainingArguments(
            checkpoint=CheckpointConfig(**(checkpoint or {})),
            moe_ep_load_balance=MoEEPBalanceConfig(
                enabled=enabled, max_replicas_per_rank=slots, optimize_memory=memory
            ),
        ),
    )


def test_balancing_and_memory_are_opt_in():
    default = VeOmniArguments(
        model=ModelArguments(config_path="test-config"), data=DataArguments(train_path="test-data")
    )
    assert default.train._singleton_grad_scaling_groups == ()
    assert default.train.moe_ep_load_balance == MoEEPBalanceConfig(
        enabled=False, max_replicas_per_rank=1, optimize_memory=False
    )
    enabled = _arguments(slots=np.int64(2), ac=True, checkpoint={"save_steps": 50, "save_hf_weights": False})
    assert enabled.train._singleton_grad_scaling_groups == ("ep",)
    assert not enabled.train.moe_ep_load_balance.optimize_memory
    assert type(enabled.train.moe_ep_load_balance.max_replicas_per_rank) is int
    assert enabled.train.moe_ep_load_balance.max_replicas_per_rank == 2
    assert enabled.train.checkpoint.save_steps == 50
    assert enabled.model.accelerator.gradient_checkpointing.enable


def _parse(tmp_path, monkeypatch, balance, *overrides):
    path = tmp_path / "config.yaml"
    config = {
        "model": {
            "config_path": "test-config",
            "accelerator": {"ep_size": 2},
            "ops_implementation": {
                "moe_implementation": "fused_npu" if device.IS_NPU_AVAILABLE else "fused_triton",
                "load_balancing_loss_implementation": "eager",
            },
        },
        "data": {"train_path": "test-data"},
        "train": {"moe_ep_load_balance": balance},
    }
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["veomni", str(path), *overrides])
    return parse_args(VeOmniArguments)


def test_nested_yaml_and_cli_override(tmp_path, monkeypatch):
    args = _parse(
        tmp_path,
        monkeypatch,
        {"enabled": False, "max_replicas_per_rank": 3},
        "--train.moe_ep_load_balance.enabled=true",
        "--train.moe_ep_load_balance.optimize_memory=true",
    )
    assert args.train.moe_ep_load_balance == MoEEPBalanceConfig(
        enabled=True, max_replicas_per_rank=3, optimize_memory=True
    )


@pytest.mark.parametrize("flag", ["enabled", "optimize_memory"])
def test_quoted_yaml_booleans_do_not_enable_balancing(tmp_path, monkeypatch, flag):
    with pytest.raises(ValueError, match=rf"{flag} must be a boolean"):
        _parse(tmp_path, monkeypatch, {"enabled": True, flag: "false"})


def _explicit_ep(size, inner):
    return dict(extra_parallel_names=["ep"], extra_parallel_sizes=[size], extra_parallel_placement_innermost=[inner])


def test_explicit_topology_takes_precedence():
    args = _arguments(ep_size=1, ep_outside=True, **_explicit_ep(2, False))
    assert args.model.accelerator.resolved_extra_parallel == (["ep"], [2], [False])


@pytest.mark.parametrize(
    "options,message",
    [
        (dict(enabled=False, memory=True), "optimize_memory.*requires.*enabled"),
        *((dict(slots=n), "positive integer") for n in (0, -1, True, 1.5, "2")),
        (dict(ep_size=1), "ep_size > 1"),
        (_explicit_ep(1, False), "ep_size > 1"),
        (_explicit_ep(2, True), "ep_outside=False"),
        (dict(moe="eager"), "fused_npu.*fused_triton"),
        (dict(moe="fused_quack"), "not supported on Ascend NPU|fused_npu.*fused_triton"),
        (dict(lora={"r": 8}), "full.*non-LoRA"),
        (dict(fsdp={"fsdp_mode": "ddp"}), "fsdp_mode='fsdp2'"),
        (dict(dp_replicate_size=2), "dp_replicate_size == 1"),
        (dict(ep_outside=True), "ep_outside=False"),
        (dict(fsdp={"offload": True}), "fsdp_config.offload=False"),
        (dict(offload={"enable_activation": True}), "offload_config.enable_activation=False"),
        (dict(offload={"enable_async_activation": True}), "offload_config.enable_async_activation=False"),
        (dict(checkpoint={"load_path": "resume/global_step_10"}), "checkpoint.load_path=None"),
    ],
)
def test_unsupported_combinations(monkeypatch, options, message):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    with pytest.raises(ValueError, match=message):
        _arguments(**options)


def test_standalone_runtime_rejects_ep_resume_before_setup(monkeypatch):
    from veomni.models.model_runtime import VeOmniModelRuntime

    args = _arguments(enabled=False)
    args.train.checkpoint.load_path = "resume/global_step_10"
    args.train.moe_ep_load_balance.enabled = True
    monkeypatch.setattr(VeOmniModelRuntime, "setup", lambda self: pytest.fail("setup started before validation"))
    with pytest.raises(ValueError, match=r"checkpoint\.load_path=None"):
        VeOmniModelRuntime(args.model, train=args.train)


def test_balancing_requires_wrapped_experts():
    args = _arguments(enabled=False)
    args.model.accelerator.fsdp_config.extra_parallel_only = True
    args.model.accelerator.fsdp_config.mixed_precision.enable = False
    args.__post_init__()
    args.train.moe_ep_load_balance.enabled = True
    with pytest.raises(ValueError, match="extra_parallel_only=False"):
        args.__post_init__()


def test_disabled_preserves_existing_training_modes(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    args = _arguments(
        enabled=False,
        slots=0,
        ep_size=1,
        dp_replicate_size=2,
        ep_outside=True,
        fsdp={"fsdp_mode": "ddp", "offload": True},
        offload={"enable_activation": True},
        checkpoint={"load_path": "resume/global_step_10"},
        moe="eager",
        lora={"r": 8},
    )
    assert not args.train.moe_ep_load_balance.enabled
    assert args.model.accelerator.dp_replicate_size == 2
    assert args.model.accelerator.fsdp_config.fsdp_mode == "ddp"
    assert args.train.checkpoint.load_path == "resume/global_step_10"


def test_mlu_only_rejects_enabled_balancing(monkeypatch):
    args = _arguments(enabled=False)
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: True)
    args.__post_init__()
    args.train.moe_ep_load_balance.enabled = True
    with pytest.raises(ValueError, match="MLU"):
        args.__post_init__()
