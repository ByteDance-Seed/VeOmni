"""Behavioral tests for Qwen3.5-MoE EP load-balance configuration."""

import sys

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


def _supported_moe_implementation():
    return "fused_npu" if device.IS_NPU_AVAILABLE else "fused_triton"


def _arguments(
    *,
    enabled=False,
    max_replicas_per_rank=1,
    optimize_memory=False,
    ep_size=2,
    dp_replicate_size=-1,
    dp_shard_size=-1,
    fsdp_mode="fsdp2",
    ep_outside=False,
    fsdp_offload=False,
    activation_offload=False,
    async_activation_offload=False,
    load_path=None,
    save_steps=0,
    save_hf_weights=True,
    gradient_checkpointing_enable=False,
    moe_implementation=None,
    lora_config=None,
    **extra_parallel,
):
    return VeOmniArguments(
        model=ModelArguments(
            config_path="test-config",
            lora_config={} if lora_config is None else lora_config,
            ops_implementation=OpsImplementationConfig(
                moe_implementation=_supported_moe_implementation()
                if moe_implementation is None
                else moe_implementation,
                load_balancing_loss_implementation="eager",
            ),
            accelerator=AcceleratorConfig(
                ep_size=ep_size,
                dp_replicate_size=dp_replicate_size,
                dp_shard_size=dp_shard_size,
                ep_outside=ep_outside,
                init_device="meta",
                fsdp_config=FSDPConfig(fsdp_mode=fsdp_mode, offload=fsdp_offload),
                offload_config=OffloadConfig(
                    enable_activation=activation_offload, enable_async_activation=async_activation_offload
                ),
                gradient_checkpointing=GradientCheckpointingConfig(enable=gradient_checkpointing_enable),
                **extra_parallel,
            ),
        ),
        data=DataArguments(train_path="test-data"),
        train=TrainingArguments(
            checkpoint=CheckpointConfig(load_path=load_path, save_steps=save_steps, save_hf_weights=save_hf_weights),
            moe_ep_load_balance=MoEEPBalanceConfig(
                enabled=enabled,
                max_replicas_per_rank=max_replicas_per_rank,
                optimize_memory=optimize_memory,
            ),
        ),
    )


def test_moe_ep_load_balance_defaults_are_disabled():
    args = VeOmniArguments(
        model=ModelArguments(config_path="test-config"),
        data=DataArguments(train_path="test-data"),
    )

    assert args.train._singleton_grad_scaling_groups == ()
    assert args.train.moe_ep_load_balance == MoEEPBalanceConfig(
        enabled=False, max_replicas_per_rank=1, optimize_memory=False
    )


def test_memory_optimization_requires_enabled_replica_balancing():
    with pytest.raises(ValueError, match="optimize_memory.*requires.*enabled"):
        _arguments(optimize_memory=True)


def test_memory_optimization_is_opt_in_for_supported_balancing():
    assert _arguments(enabled=True).train._singleton_grad_scaling_groups == ("ep",)
    assert not _arguments(enabled=True).train.moe_ep_load_balance.optimize_memory
    assert _arguments(enabled=True, optimize_memory=True).train.moe_ep_load_balance.optimize_memory


def test_moe_ep_load_balance_parses_nested_yaml_and_cli_override(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "config_path": "test-config",
                    "accelerator": {"ep_size": 2},
                    "ops_implementation": {
                        "moe_implementation": _supported_moe_implementation(),
                        "load_balancing_loss_implementation": "eager",
                    },
                },
                "data": {"train_path": "test-data"},
                "train": {
                    "moe_ep_load_balance": {"enabled": False, "max_replicas_per_rank": 3},
                },
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "veomni",
            str(config_path),
            "--train.moe_ep_load_balance.enabled=true",
            "--train.moe_ep_load_balance.optimize_memory=true",
        ],
    )

    args = parse_args(VeOmniArguments)

    assert args.train.moe_ep_load_balance == MoEEPBalanceConfig(
        enabled=True, max_replicas_per_rank=3, optimize_memory=True
    )


@pytest.mark.parametrize("flag", ["enabled", "optimize_memory"])
def test_quoted_yaml_booleans_do_not_enable_balancing(tmp_path, monkeypatch, flag):
    config_path = tmp_path / "config.yaml"
    balance = {"enabled": True, flag: "false"}
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "config_path": "test-config",
                    "accelerator": {"ep_size": 2},
                    "ops_implementation": {
                        "moe_implementation": _supported_moe_implementation(),
                        "load_balancing_loss_implementation": "eager",
                    },
                },
                "data": {"train_path": "test-data"},
                "train": {"moe_ep_load_balance": balance},
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["veomni", str(config_path)])
    with pytest.raises(ValueError, match=rf"{flag} must be a boolean"):
        parse_args(VeOmniArguments)


def test_standalone_runtime_rejects_ep_resume_before_setup(monkeypatch):
    from veomni.models.model_runtime import VeOmniModelRuntime

    def unexpected_setup(self):
        pytest.fail("Runtime setup should not start for unsupported EP configuration.")

    monkeypatch.setattr(VeOmniModelRuntime, "setup", unexpected_setup)
    args = _arguments()
    args.train.checkpoint.load_path = "resume/global_step_10"
    args.train.moe_ep_load_balance.enabled = True
    with pytest.raises(ValueError, match=r"checkpoint\.load_path=None"):
        VeOmniModelRuntime(args.model, train=args.train)


@pytest.mark.parametrize("max_replicas_per_rank", [0, -1, True, False, 1.5, "2"])
def test_moe_ep_load_balance_requires_positive_integer_replica_count(max_replicas_per_rank):
    with pytest.raises(ValueError, match="max_replicas_per_rank must be a positive integer"):
        _arguments(enabled=True, max_replicas_per_rank=max_replicas_per_rank)


def test_moe_ep_load_balance_normalizes_integer_like_replica_count():
    class ReplicaCount:
        def __index__(self):
            return 2

    args = _arguments(enabled=True, max_replicas_per_rank=ReplicaCount())
    assert type(args.train.moe_ep_load_balance.max_replicas_per_rank) is int
    assert args.train.moe_ep_load_balance.max_replicas_per_rank == 2


def test_moe_ep_load_balance_requires_expert_parallelism():
    with pytest.raises(ValueError, match="ep_size > 1"):
        _arguments(enabled=True, ep_size=1)


def test_moe_ep_load_balance_accepts_explicit_ep_topology():
    args = _arguments(
        enabled=True,
        ep_size=1,
        ep_outside=True,
        extra_parallel_names=["ep"],
        extra_parallel_sizes=[2],
        extra_parallel_placement_innermost=[False],
    )
    assert args.model.accelerator.resolved_extra_parallel == (["ep"], [2], [False])


@pytest.mark.parametrize(
    ("size", "placement", "message"),
    [(1, False, "ep_size > 1"), (2, True, "ep_outside=False")],
)
def test_moe_ep_load_balance_rejects_unsupported_explicit_ep_topology(size, placement, message):
    with pytest.raises(ValueError, match=message):
        _arguments(
            enabled=True,
            ep_size=2,
            ep_outside=False,
            extra_parallel_names=["ep"],
            extra_parallel_sizes=[size],
            extra_parallel_placement_innermost=[placement],
        )


@pytest.mark.parametrize(
    ("on_npu", "moe_implementation", "message"),
    [
        (False, "eager", "fused_npu.*fused_triton"),
        (False, "fused_quack", "fused_npu.*fused_triton"),
        (True, "eager", "fused_npu.*fused_triton"),
        (True, "fused_quack", "not supported on Ascend NPU"),
    ],
)
def test_moe_ep_load_balance_requires_supported_backend(monkeypatch, on_npu, moe_implementation, message):
    monkeypatch.setattr(device, "IS_NPU_AVAILABLE", on_npu)
    with pytest.raises(ValueError, match=message):
        _arguments(enabled=True, moe_implementation=moe_implementation)


def test_moe_ep_load_balance_requires_full_training():
    with pytest.raises(ValueError, match="full.*non-LoRA"):
        _arguments(enabled=True, lora_config={"r": 8})


def test_moe_ep_load_balance_requires_fsdp2():
    with pytest.raises(ValueError, match="fsdp_mode='fsdp2'"):
        _arguments(enabled=True, fsdp_mode="ddp")


def test_moe_ep_load_balance_requires_wrapping_in_fsdp2_mode():
    args = _arguments(enabled=False)
    args.model.accelerator.fsdp_config.extra_parallel_only = True
    args.model.accelerator.fsdp_config.mixed_precision.enable = False
    args.__post_init__()

    args.train.moe_ep_load_balance.enabled = True
    with pytest.raises(ValueError, match="extra_parallel_only=False"):
        args.__post_init__()


def test_moe_ep_load_balance_rejects_hsdp(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    with pytest.raises(ValueError, match="dp_replicate_size == 1"):
        _arguments(enabled=True, dp_replicate_size=2)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"ep_outside": True}, "ep_outside=False"),
        ({"fsdp_offload": True}, "fsdp_config.offload=False"),
        ({"activation_offload": True}, "offload_config.enable_activation=False"),
        ({"async_activation_offload": True}, "offload_config.enable_async_activation=False"),
        ({"load_path": "resume/global_step_10"}, "checkpoint.load_path=None"),
    ],
)
def test_moe_ep_load_balance_rejects_unsupported_enabled_combinations(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _arguments(enabled=True, **kwargs)


def test_moe_ep_load_balance_allows_checkpoint_saving_and_gradient_checkpointing():
    args = _arguments(
        enabled=True,
        save_steps=50,
        save_hf_weights=False,
        gradient_checkpointing_enable=True,
    )

    assert args.train.checkpoint.save_steps == 50
    assert args.train.checkpoint.save_hf_weights is False
    assert args.model.accelerator.gradient_checkpointing.enable is True


def test_moe_ep_load_balance_disabled_preserves_legacy_combinations(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    args = _arguments(
        enabled=False,
        max_replicas_per_rank=0,
        ep_size=1,
        dp_replicate_size=2,
        fsdp_mode="ddp",
        ep_outside=True,
        fsdp_offload=True,
        activation_offload=True,
        load_path="resume/global_step_10",
        moe_implementation="eager",
        lora_config={"r": 8},
    )

    assert args.train.moe_ep_load_balance.enabled is False
    assert args.train.moe_ep_load_balance.max_replicas_per_rank == 0
    assert args.model.accelerator.dp_replicate_size == 2
    assert args.model.accelerator.fsdp_config.fsdp_mode == "ddp"
    assert args.model.accelerator.ep_outside is True
    assert args.model.accelerator.fsdp_config.offload is True
    assert args.model.accelerator.offload_config.enable_activation is True
    assert args.train.checkpoint.load_path == "resume/global_step_10"


def test_moe_ep_load_balance_rejects_mlu_without_changing_disabled_mode(monkeypatch):
    args = _arguments(enabled=False)
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: True)
    args.__post_init__()
    args.train.moe_ep_load_balance.enabled = True
    with pytest.raises(ValueError, match="MLU"):
        args.__post_init__()
