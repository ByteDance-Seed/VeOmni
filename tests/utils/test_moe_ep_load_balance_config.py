"""Check the opt-in EP policy through actual job configuration."""

import sys

import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import VeOmniArguments, parse_args
from veomni.arguments.arguments_types import MoEEPBalanceConfig
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture
def parse(tmp_path, monkeypatch):
    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")

    def load(balance, *overrides, **accelerator):
        config = {
            "model": {
                "config_path": "test-config",
                "accelerator": {"ep_size": 2, **accelerator},
                "ops_implementation": {
                    "moe_implementation": "fused_npu" if IS_NPU_AVAILABLE else "fused_triton",
                    "load_balancing_loss_implementation": "eager",
                },
            },
            "data": {"train_path": "test-data"},
            "train": {"moe_ep_load_balance": balance},
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        monkeypatch.setattr(sys, "argv", ["veomni", str(path), *overrides])
        return parse_args(VeOmniArguments)

    return load


def test_opt_in_and_cli_override(parse):
    args = parse({})
    assert args.train.moe_ep_load_balance == MoEEPBalanceConfig() and not args.train._singleton_grad_scaling_groups
    args = parse({"enabled": True}, "--train.moe_ep_load_balance.optimize_memory=true")
    assert args.train.moe_ep_load_balance.optimize_memory and args.train._singleton_grad_scaling_groups == ("ep",)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"ep_size": 1}, "ep_size > 1"),
        ({"ep_outside": True}, "ep_outside=False"),
        ({"fsdp_config": {"fsdp_mode": "ddp"}}, "fsdp_mode='fsdp2'"),
        ({"fsdp_config": {"extra_parallel_only": True}}, "extra_parallel_only"),
        ({"fsdp_config": {"offload": True}}, "fsdp_config.offload=False"),
        ({"offload_config": {"enable_activation": True}}, "enable_activation=False"),
        ({"dp_replicate_size": 2}, "dp_replicate_size == 1"),
    ],
)
def test_parallel_guards(parse, options, message):
    with pytest.raises(ValueError, match=message):
        parse({"enabled": True}, **options)


@pytest.mark.parametrize(
    "flags,message",
    [
        ({"enabled": "false"}, "boolean"),
        ({"optimize_memory": "false"}, "boolean"),
        ({"optimize_memory": True}, "requires.*enabled"),
        *(({"enabled": True, "max_replicas_per_rank": n}, "positive integer") for n in (0, -1, True, 1.5, "2")),
    ],
)
def test_invalid_flags(parse, flags, message):
    with pytest.raises(ValueError, match=message):
        parse(flags)


@pytest.mark.parametrize("backend", ["MLU", "ROCm"])
def test_unsupported_backend_only_rejects_enabled_balancing(parse, monkeypatch, backend):
    args = parse({})
    if backend == "MLU":
        monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: True)
    else:
        monkeypatch.setattr(torch.version, "hip", "6.4")
    args.__post_init__()
    args.train.moe_ep_load_balance.enabled = True
    with pytest.raises(ValueError, match=backend):
        args.__post_init__()
