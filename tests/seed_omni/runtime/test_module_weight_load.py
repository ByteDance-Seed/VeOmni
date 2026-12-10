"""``OmniModuleRuntime.skip_hf_weight_load`` — the frozen-module resume carve-out.

A full non-LoRA resume normally skips the initial HF weight materialization to
avoid a second memory peak. A fully-frozen OmniModule gets no checkpoint manager
(``OmniModuleRuntime.build_checkpoint``), so nothing would ever restore its weights —
it has to veto the skip and load the released HF ones.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import GradientCheckpointingConfig, MixedPrecisionConfig
from veomni.arguments.arguments_types import DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES
from veomni.distributed.torch_compile import CompileConfig
from veomni.models.seed_omni.omni_module_runtime import OmniModuleRuntime


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


_RESUME_PATH = "/tmp/checkpoint/global_step_10"


def _build_module_runtime(model: nn.Module, *, load_path: str | None = _RESUME_PATH) -> OmniModuleRuntime:
    runtime = OmniModuleRuntime.__new__(OmniModuleRuntime)
    runtime.model = model
    runtime.model_name = "test_module"
    runtime.args = SimpleNamespace(model_path="/tmp/hf-model", lora_config=None)
    runtime._global_accelerator = SimpleNamespace(fsdp_config=SimpleNamespace(fsdp_scope="module", fsdp_mode="fsdp2"))
    runtime.train_args = SimpleNamespace(checkpoint=SimpleNamespace(load_path=load_path))
    runtime._has_trainable_parameters = None
    return runtime


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (nn.Linear(2, 2), True),
        (nn.Module(), True),
    ],
)
def test_module_allows_skip_hf_weight_load(model: nn.Module, expected: bool) -> None:
    assert _build_module_runtime(model).skip_hf_weight_load is expected


def test_frozen_module_with_persistent_state_must_load_hf_weights() -> None:
    model = nn.Linear(2, 2)
    model.requires_grad_(False)

    assert _build_module_runtime(model).skip_hf_weight_load is False


def test_buffer_only_module_with_persistent_state_must_load_hf_weights() -> None:
    model = nn.Module()
    model.register_buffer("running_scale", torch.ones(1))

    assert _build_module_runtime(model).skip_hf_weight_load is False


def test_without_resume_path_hf_weights_are_always_loaded() -> None:
    """No checkpoint to restore from ⇒ the HF pass is the only weight source."""
    assert _build_module_runtime(nn.Linear(2, 2), load_path=None).skip_hf_weight_load is False


@pytest.mark.parametrize("expert_weight_fp8_all_gather", [False, True])
def test_parallelize_forwards_module_skip_decision(
    monkeypatch: pytest.MonkeyPatch, expert_weight_fp8_all_gather: bool
) -> None:
    parallelize = MagicMock(side_effect=lambda model, **kwargs: model)
    # ``VeOmniModelRuntime._build_parallelized_model`` imports the builder inside
    # the call, so the patch has to land on the defining module.
    monkeypatch.setattr(
        "veomni.distributed.torch_parallelize.build_parallelize_model",
        parallelize,
    )

    model = nn.Linear(2, 2)
    model.requires_grad_(False)
    runtime = _build_module_runtime(model)
    runtime.args = SimpleNamespace(
        model_path="/tmp/hf-model",
        lora_config=None,
        fqn_to_index_mapping=None,
        basic_modules=[],
        optimizer=SimpleNamespace(type="adamw", muon_expert_zero_comm=False),
        broadcast_model_weights_from_rank0=False,
        extra_parallel_stream_load=False,
        accelerator=SimpleNamespace(
            init_device="meta",
            torch_compile=CompileConfig(),
            gradient_checkpointing=GradientCheckpointingConfig(enable=False),
            fsdp_config=SimpleNamespace(
                fsdp_mode="fsdp2",
                fsdp_scope="module",
                reshard_after_forward=True,
                mixed_precision=MixedPrecisionConfig(enable=False),
                forward_prefetch=False,
                offload=False,
                offload_pin_memory=False,
                cpu_offload_extra_parallel_names=[],
                cpu_offload_exclude_module_patterns=[],
                low_precision_reduce_scatter_comm=False,
                low_precision_reduce_scatter_min_bytes=DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES,
                expert_weight_fp8_all_gather=expert_weight_fp8_all_gather,
                expert_fsdp_shard_dim=0,
                max_load_broadcast_size=20.0,
                extra_parallel_only=False,
            ),
            offload_config=SimpleNamespace(enable_activation=False, enable_async_activation=False),
        ),
    )

    runtime._build_parallelized_model()

    assert parallelize.call_args.kwargs["should_skip_hf_weight_load"] is False
    assert parallelize.call_args.kwargs["expert_weight_fp8_all_gather"] is expert_weight_fp8_all_gather
    assert parallelize.call_args.kwargs["expert_fsdp_shard_dim"] == 0
    assert (
        parallelize.call_args.kwargs["low_precision_reduce_scatter_min_bytes"] == DEFAULT_HCCL_REDUCE_SCATTER_MIN_BYTES
    )
