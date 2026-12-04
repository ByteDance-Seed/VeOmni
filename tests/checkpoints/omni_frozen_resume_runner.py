"""Two-rank runner for frozen SeedOmni module resume weight loading."""

from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from veomni.arguments.omni_arguments_types import OmniArguments, build_omni_module_runtime_args
from veomni.arguments.omni_parser import parse_omni_args
from veomni.distributed import torch_parallelize
from veomni.distributed.parallel_state import clear_parallel_state
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modules.fake_model.fake_module_a.modeling import FakeModuleA
from veomni.models.seed_omni.modules.module_modeling_base import PretrainedOmniModule
from veomni.trainer.omni import OmniTrainer


MODULE_NAME = "frozen_module"
WEIGHT_SENTINEL = 0.125


def _freeze_if_configured(model: FakeModuleA) -> None:
    """Freeze all parameters when config.freeze is set."""
    if getattr(model.config, "freeze", False):
        model.requires_grad_(False)


def _assert_all_parameters_equal_sentinel(model: torch.nn.Module) -> None:
    """Assert every parameter shard in ``model`` equals WEIGHT_SENTINEL."""
    parameter_count = 0
    for name, parameter in model.named_parameters():
        parameter_count += 1
        local_parameter = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        expected = torch.full_like(local_parameter, WEIGHT_SENTINEL)
        torch.testing.assert_close(
            local_parameter.detach(),
            expected,
            rtol=0,
            atol=0,
            msg=lambda message, parameter_name=name: (
                f"{parameter_name} was not restored from the frozen module's HF snapshot: {message}"
            ),
        )
    assert parameter_count > 0


def main() -> None:
    """Build a frozen PretrainedOmniModule under DCP resume and verify HF weights are loaded."""
    args = parse_omni_args(OmniArguments)
    fsdp_config = args.model.accelerator.fsdp_config
    assert fsdp_config.fsdp_mode == "fsdp2"
    assert fsdp_config.forward_prefetch is False

    # PretrainedOmniModule.build assumes the orchestrator has already initialized distributed
    # state. Only that setup half is needed for this focused runner — the graphs,
    # data pipeline and train loop are irrelevant to weight loading.
    OmniTrainer._setup(args, save_launch_args=False)
    try:
        # Bypass `build_omni_model_runtime_args` (which would demand training/generation graph
        # YAML) and build just this one module's args off the split-checkpoint root.
        module_args = build_omni_module_runtime_args(
            args._to_module_global_args(),
            args.model.model_path,
            {MODULE_NAME: {"model_path": MODULE_NAME}},
        )[MODULE_NAME]

        # A module config is only ever loaded through the composed OmniConfig.
        omni_config = OmniConfig(
            _module_entries={MODULE_NAME: {"model_path": MODULE_NAME}}, training_graphs={}, generation_graphs={}
        )
        omni_config.load_checkpoint_sidecars(args.model.model_path)

        module_dcp_path = Path(args.train.checkpoint.load_path) / MODULE_NAME
        assert not module_dcp_path.exists(), (
            "The frozen module must not have a DCP payload in this regression scenario."
        )

        original_load_model_weights = torch_parallelize.load_model_weights
        with (
            patch.object(FakeModuleA, "freeze_model", _freeze_if_configured, create=True),
            patch.object(
                torch_parallelize,
                "load_model_weights",
                wraps=original_load_model_weights,
            ) as load_model_weights,
        ):
            module = PretrainedOmniModule.build(
                module_args,
                module_name=MODULE_NAME,
                module_config=omni_config._module_configs[MODULE_NAME],
                global_accelerator=args.model.accelerator,
                train_args=args.train,
            )

        assert module.has_trainable_parameters is False
        assert load_model_weights.call_count == 1, "A frozen module with persistent state must load its HF snapshot."
        _assert_all_parameters_equal_sentinel(module.runtime_model)

        # Frozen modules get no checkpoint manager, so a resume must neither read the
        # missing module subdirectory nor alter the HF-loaded weights.
        module.load()
        _assert_all_parameters_equal_sentinel(module.runtime_model)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        clear_parallel_state()


if __name__ == "__main__":
    main()
