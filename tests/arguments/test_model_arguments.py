# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Every unit answers ``config_path``, so the loader never asks what it holds."""

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments import AcceleratorConfig, FSDPConfig, MixedPrecisionConfig, ModelArguments, OptimizerConfig
from veomni.distributed.torch_compile import CompileConfig


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class TestWhereTheLoaderReadsTheConfigFrom:
    def test_a_module_falls_back_to_its_weights_folder(self):
        # A module inside a composed checkpoint is addressed by its own subfolder,
        # so it never configures a config path separately.
        assert ModelArguments(model_path="somewhere").config_path == "somewhere"

    def test_a_whole_model_honours_a_separate_config_path(self):
        # Toy-config runs rely on this: architecture from a local json, weights
        # (and tokenizer) from somewhere else entirely.
        assert ModelArguments(model_path="weights", config_path="cfg").config_path == "cfg"

    def test_a_whole_model_falls_back_to_its_weights_path(self):
        assert ModelArguments(model_path="weights").config_path == "weights"

    def test_the_tokenizer_follows_the_config_the_base_settled(self):
        assert ModelArguments(model_path="weights", config_path="cfg").tokenizer_path == "cfg"


def test_state_offload_device_memory_fraction_is_coerced_and_ranged():
    # YAML resolves an exponent literal without a decimal point to a string; it
    # must be coerced before the range check instead of raising TypeError.
    assert (
        OptimizerConfig(
            state_offload="cpu", state_offload_device_memory_fraction="8e-1"
        ).state_offload_device_memory_fraction
        == 0.8
    )
    with pytest.raises(ValueError, match="state_offload_device_memory_fraction"):
        OptimizerConfig(state_offload="cpu", state_offload_device_memory_fraction=1.5)


def test_state_offload_rejects_unsupported_types_and_unknown_values():
    # The literal is not enforced for YAML values, so the constructor validates
    # it; otherwise a typo would silently fall back to the stock AdamW path.
    with pytest.raises(ValueError, match="must be 'none' or 'cpu'"):
        OptimizerConfig(state_offload="gpu")
    assert OptimizerConfig(type="muon", state_offload="cpu").state_offload == "cpu"
    assert (
        OptimizerConfig(
            type="muon", state_offload="cpu", state_offload_device_memory_fraction="8e-1"
        ).state_offload_device_memory_fraction
        == 0.8
    )
    with pytest.raises(ValueError, match="only supported for type='adamw' or 'muon'"):
        OptimizerConfig(type="anyprecision_adamw", state_offload="cpu")
    with pytest.raises(ValueError, match="only supported for type='adamw' or 'muon'"):
        OptimizerConfig(type="hyper_muon", state_offload="cpu")


def test_state_offload_rejects_fsdp_cpu_offload():
    with pytest.raises(ValueError, match="cannot be combined"):
        ModelArguments(
            model_path="weights",
            optimizer=OptimizerConfig(state_offload="cpu"),
            accelerator=AcceleratorConfig(fsdp_config=FSDPConfig(offload=True)),
        )


def test_optimizer_selection_is_validated_before_model_loading():
    with pytest.raises(ValueError, match="Unknown model.optimizer.type"):
        OptimizerConfig(type="admaw")
    with pytest.raises(ValueError, match="Hyper FSDP does not support"):
        ModelArguments(
            model_path="weights",
            optimizer=OptimizerConfig(type="anyprecision_adamw"),
            accelerator=AcceleratorConfig(fsdp_config=FSDPConfig(fsdp_mode="hyper_fsdp2")),
        )
    assert ModelArguments(model_path="weights", optimizer=OptimizerConfig(type="anyprecision_adamw"))


def _allow_cuda_ops(monkeypatch):
    """Allow resolving CUDA-only OpEntries (e.g. deepgemm/torchao) on any host."""
    from veomni.ops import VeomniOp
    from veomni.ops import registry as ops_registry
    from veomni.ops.platform.requirement import GpuKernelRequirement

    monkeypatch.setattr(ops_registry, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(ops_registry, "is_package_available", lambda package: True)
    monkeypatch.setattr(GpuKernelRequirement, "matches", lambda self: True)
    monkeypatch.setattr(VeomniOp, "_intern", {})


def _make_deepgemm_moe_op(monkeypatch, *, dtype: str | None = None):
    """Build a real ``VeomniOp('moe_experts', 'standard', 'deepgemm')`` on any host."""
    from veomni.ops import OpsSelection, VeomniOp

    _allow_cuda_ops(monkeypatch)
    selection = OpsSelection(name="deepgemm", kwargs={"dtype": dtype} if dtype is not None else {})
    return VeomniOp("moe_experts", "standard", selection)


@pytest.mark.parametrize(
    "kwargs,compile_enabled",
    [
        ({"fsdp_mode": "ddp"}, False),
        ({"fsdp_mode": "eager"}, False),
        ({"offload": True}, False),
        ({"mixed_precision": {"enable": False}}, False),
        ({"mixed_precision": {"param_dtype": "float16"}}, False),
        ({}, True),
    ],
)
@pytest.mark.parametrize("has_experts", [False, True])
def test_fp8_all_gather_validates_policies_only_for_matching_experts(
    monkeypatch, kwargs, compile_enabled, has_experts
):
    from types import SimpleNamespace

    from torch import nn

    from veomni.arguments.arguments_types import FSDPConfig
    from veomni.arguments.parser import _instantiate_recursive
    from veomni.distributed import torch_parallelize
    from veomni.distributed.torch_compile import CompileConfig

    config = _instantiate_recursive(FSDPConfig, {"low_precision_all_gather": ["fp8"], **kwargs})
    assert config.low_precision_all_gather == ["fp8"]
    model = nn.Sequential(nn.Linear(2, 2))
    if has_experts:
        model[0].veomni_moe = _make_deepgemm_moe_op(monkeypatch)
    calls = []
    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=config.fsdp_mode != "eager", tp_enabled=False, dp_mode=config.fsdp_mode),
    )
    for builder in ("parallelize_model_fsdp2", "parallelize_model_ddp"):
        monkeypatch.setattr(torch_parallelize, builder, lambda **kw: calls.append(kw) or kw["model"])
    options = dict(
        low_precision_all_gather=["fp8"],
        mixed_precision=config.mixed_precision,
        enable_fsdp_offload=config.offload,
        init_device="cuda",
        enable_gradient_checkpointing=False,
        compile_config=CompileConfig(enable=compile_enabled),
    )
    if has_experts:
        error = "does not support torch.compile" if compile_enabled else "low_precision_all_gather .* requires"
        with pytest.raises(ValueError, match=error):
            torch_parallelize.build_parallelize_model(model, **options)
        assert not calls
    else:
        assert torch_parallelize.build_parallelize_model(model, **options) is model
        if config.fsdp_mode == "fsdp2":
            assert calls[0]["low_precision_all_gather"] == ()
            assert calls[0]["mixed_precision"] is config.mixed_precision
            assert calls[0]["enable_fsdp_offload"] is config.offload
            assert calls[0]["compile_config"].enable is compile_enabled


def test_low_precision_all_gather_validation_and_normalization():
    from veomni.arguments.arguments_types import FSDPConfig

    assert FSDPConfig().low_precision_all_gather == []
    assert FSDPConfig(low_precision_all_gather="fp8").low_precision_all_gather == ["fp8"]
    assert FSDPConfig(low_precision_all_gather="mxfp8").low_precision_all_gather == ["mxfp8"]
    assert FSDPConfig(low_precision_all_gather=["mxfp8", "fp8", "mxfp8"]).low_precision_all_gather == [
        "fp8",
        "mxfp8",
    ]
    assert FSDPConfig(low_precision_all_gather=["fp8", "auto"]).low_precision_all_gather == ["auto"]
    assert FSDPConfig(low_precision_all_gather="none").low_precision_all_gather == []
    assert FSDPConfig(low_precision_all_gather=["none"]).low_precision_all_gather == []
    assert FSDPConfig(low_precision_all_gather=None).low_precision_all_gather == []

    with pytest.raises(ValueError, match="not a boolean"):
        FSDPConfig(low_precision_all_gather=True)
    with pytest.raises(ValueError, match="not a boolean"):
        FSDPConfig(low_precision_all_gather=False)
    with pytest.raises(ValueError, match="mixed_precision.param_dtype"):
        FSDPConfig(low_precision_all_gather="bf16")
    with pytest.raises(ValueError, match="Unsupported low_precision_all_gather mode"):
        FSDPConfig(low_precision_all_gather="fp4")
    with pytest.raises(ValueError, match="cannot combine 'none'"):
        FSDPConfig(low_precision_all_gather=["none", "fp8"])


def test_low_precision_all_gather_cli_parsing(monkeypatch):
    import sys

    from veomni.arguments.arguments_types import ModelArguments
    from veomni.arguments.parser import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--config_path",
            "/tmp/cfg",
            "--accelerator.fsdp_config.low_precision_all_gather",
            "mxfp8",
            "fp8",
        ],
    )
    args = parse_args(ModelArguments)
    assert args.accelerator.fsdp_config.low_precision_all_gather == ["fp8", "mxfp8"]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--config_path",
            "/tmp/cfg",
            "--accelerator.fsdp_config.low_precision_all_gather",
            "none",
        ],
    )
    args = parse_args(ModelArguments)
    assert args.accelerator.fsdp_config.low_precision_all_gather == []


def test_low_precision_all_gather_dispatches_per_mode_and_auto(monkeypatch):
    from torch import nn

    from veomni.distributed.fsdp2.low_precision_all_gather import resolve_low_precision_all_gather
    from veomni.ops import OpsSelection, VeomniOp

    _allow_cuda_ops(monkeypatch)

    hybrid = nn.Module()
    hybrid.q_proj = nn.Linear(64, 64)
    hybrid.veomni_q_proj = VeomniOp("linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8"}))
    hybrid.k_proj = nn.Linear(64, 64)
    # torchao with nvfp4 declares no all-gather transport today and stays on ordinary BF16 all-gather.
    hybrid.veomni_k_proj = VeomniOp("linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "nvfp4"}))
    hybrid.experts = nn.Module()
    hybrid.experts.veomni_moe = VeomniOp("moe_experts", "standard", OpsSelection(name="deepgemm"))

    mp = MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")
    assert resolve_low_precision_all_gather(hybrid, [], mp) == ()
    assert resolve_low_precision_all_gather(hybrid, ["fp8"], mp) == ("fp8",)
    assert resolve_low_precision_all_gather(hybrid, ["mxfp8"], mp) == ("mxfp8",)
    assert resolve_low_precision_all_gather(hybrid, ["mxfp8", "fp8"], mp) == ("fp8", "mxfp8")
    assert resolve_low_precision_all_gather(hybrid, ["auto"], mp) == ("fp8", "mxfp8")

    dense = nn.Module()
    dense.q_proj = nn.Linear(64, 64)
    for recipe in (None, "tensorwise", "rowwise_with_gw_hp", "rowwise"):
        dense.veomni_q_proj = VeomniOp(
            "linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "fp8", "recipe": recipe})
        )
        active = ("fp8",) if recipe in (None, "tensorwise") else ()
        assert resolve_low_precision_all_gather(dense, ["auto"], mp) == active
        assert resolve_low_precision_all_gather(dense, ["fp8"], mp) == active
        assert resolve_low_precision_all_gather(dense, ["mxfp8"], mp) == ()

    dense.veomni_q_proj = VeomniOp(
        "linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "fp8", "recipe": "tensor_wise"})
    )
    assert resolve_low_precision_all_gather(dense, [], mp) == ()
    with pytest.raises(ValueError, match="float8 recipe.*tensor_wise"):
        resolve_low_precision_all_gather(dense, ["auto"], mp)

    # DeepGEMM moe_experts respects its handle's dtype instead of assuming every handle is fp8.
    non_fp8_moe = nn.Module()
    non_fp8_moe.veomni_moe = VeomniOp(
        "moe_experts", "standard", OpsSelection(name="deepgemm", kwargs={"dtype": "mxfp8"})
    )
    assert resolve_low_precision_all_gather(non_fp8_moe, ["fp8"], mp) == ()
    assert resolve_low_precision_all_gather(non_fp8_moe, ["auto"], mp) == ()

    plain = nn.Linear(64, 64)
    assert resolve_low_precision_all_gather(plain, ["auto"], mp, fsdp_mode="ddp", compile_enabled=True) == ()


def test_low_precision_all_gather_op_entry_supports_multi_dtype_and_multi_op_same_dtype(monkeypatch):
    """One op row may serve multiple dtypes, and distinct ops may share one dtype with different hooks."""
    from torch import nn

    from veomni.distributed.fsdp2.low_precision_all_gather import (
        prepare_low_precision_all_gather,
        resolve_low_precision_all_gather,
    )
    from veomni.ops import OP_REGISTRY, AllGatherSpec, OpsSelection, VeomniOp, register_op
    from veomni.ops import registry as ops_registry

    monkeypatch.setattr(OP_REGISTRY, "_entries", dict(OP_REGISTRY._entries))
    monkeypatch.setattr(VeomniOp, "_intern", {})
    monkeypatch.setattr(ops_registry, "get_device_type", lambda: "cpu")

    def _multi_dtype_provider(owner, path, attr, op):
        dtype = op.kwargs.get("dtype", "fp8")
        if dtype not in ("fp8", "fp4"):
            return None
        child_name = attr.removeprefix("veomni_")
        return AllGatherSpec(
            dtype=dtype,
            collect_targets=lambda: ((f"{path}.{child_name}.weight", getattr(owner, child_name).weight),),
            build_hook=lambda param, fqn: None,
            key=("multi_op", dtype),
        )

    def _other_fp8_provider(owner, path, attr, op):
        if op.kwargs.get("dtype", "fp8") != "fp8":
            return None
        child_name = attr.removeprefix("veomni_")
        return AllGatherSpec(
            dtype="fp8",
            collect_targets=lambda: ((f"{path}.{child_name}.weight", getattr(owner, child_name).weight),),
            build_hook=lambda param, fqn: None,
            key=("other_fp8_op", "fp8"),
        )

    register_op(
        "test_multi_ag",
        "standard",
        "backend_a",
        wrapper=lambda *a, **k: a[0],
        description="Test op supporting multiple all-gather dtypes",
        all_gather=_multi_dtype_provider,
    )
    register_op(
        "test_other_ag",
        "standard",
        "backend_b",
        wrapper=lambda *a, **k: a[0],
        description="Second test op also declaring fp8 all-gather",
        all_gather=_other_fp8_provider,
    )

    model = nn.Module()
    model.a = nn.Linear(16, 16)
    model.veomni_a = VeomniOp("test_multi_ag", "standard", OpsSelection(name="backend_a", kwargs={"dtype": "fp8"}))
    model.b = nn.Linear(16, 16)
    model.veomni_b = VeomniOp("test_multi_ag", "standard", OpsSelection(name="backend_a", kwargs={"dtype": "fp4"}))
    model.c = nn.Linear(16, 16)
    model.veomni_c = VeomniOp("test_other_ag", "standard", OpsSelection(name="backend_b", kwargs={"dtype": "fp8"}))

    mp = MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")
    # Auto discovers both dtypes across the two ops (including a custom fp4 dtype).
    assert resolve_low_precision_all_gather(model, ["auto"], mp) == ("fp4", "fp8")
    # Explicit fp8 selects only the fp8 handles across both backend_a and backend_b.
    assert resolve_low_precision_all_gather(model, ["fp8"], mp) == ("fp8",)

    # Sharing one weight across two ops with incompatible all-gather keys is rejected.
    model.c.weight = model.a.weight
    with pytest.raises(ValueError, match="conflicting all-gather configs"):
        prepare_low_precision_all_gather(model, ["fp8"])


@pytest.mark.parametrize(
    "options, message",
    [
        ({"enable_fsdp_offload": True}, "no CPU offload"),
        ({"mixed_precision": None}, "BF16"),
        ({"mixed_precision": MixedPrecisionConfig(param_dtype="float16")}, "BF16"),
        ({"extra_parallel_only": True}, "native FSDP2"),
        ({"compile_config": CompileConfig(enable=True)}, "torch.compile"),
    ],
)
def test_mxfp8_transport_checks_selected_rows_before_sharding(monkeypatch, options, message):
    from torch import nn

    from veomni.distributed.torch_parallelize import parallelize_model_fsdp2
    from veomni.ops import OpsSelection, VeomniOp
    from veomni.ops import registry as ops_registry

    # Only row selection is exercised; the policy rejects the run before a GEMM.
    is_available = ops_registry.is_package_available
    monkeypatch.setattr(ops_registry, "is_package_available", lambda name: name == "torchao" or is_available(name))
    monkeypatch.setattr(ops_registry, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(VeomniOp, "_intern", {})
    model = nn.Module()
    model.q_proj = nn.Linear(64, 64)
    model.veomni_q_proj = VeomniOp("linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8"}))
    with pytest.raises(ValueError, match=message):
        parallelize_model_fsdp2(model, low_precision_all_gather=["mxfp8"], **options)


@pytest.mark.parametrize(
    ("fsdp_enabled", "dp_mode", "mixed_precision", "compile_enabled", "message"),
    [
        (True, "ddp", MixedPrecisionConfig(), False, "low_precision_all_gather .* requires"),
        (True, "fsdp2", None, False, "low_precision_all_gather .* requires"),
        (True, "fsdp2", MixedPrecisionConfig(), True, "does not support torch.compile"),
    ],
)
@pytest.mark.parametrize("has_targets", [False, True])
def test_mxfp8_all_gather_validates_policies_only_for_matching_projections(
    monkeypatch, fsdp_enabled, dp_mode, mixed_precision, compile_enabled, message, has_targets
):
    from types import SimpleNamespace

    from torch import nn

    from veomni.distributed import torch_parallelize
    from veomni.ops import OpsSelection, VeomniOp
    from veomni.ops import registry as ops_registry

    is_available = ops_registry.is_package_available
    monkeypatch.setattr(ops_registry, "is_package_available", lambda name: name == "torchao" or is_available(name))
    monkeypatch.setattr(ops_registry, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(VeomniOp, "_intern", {})

    model = nn.Module()
    model.q_proj = nn.Linear(64, 64)
    if has_targets:
        model.veomni_q_proj = VeomniOp(
            "linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": True})
        )

    calls = []
    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=fsdp_enabled, tp_enabled=False, dp_mode=dp_mode),
    )
    for builder in ("parallelize_model_fsdp2", "parallelize_model_ddp"):
        monkeypatch.setattr(torch_parallelize, builder, lambda **kw: calls.append(kw) or kw["model"])

    options = dict(
        low_precision_all_gather=["mxfp8"],
        mixed_precision=mixed_precision if has_targets or mixed_precision is not None else MixedPrecisionConfig(),
        init_device="cuda",
        enable_gradient_checkpointing=False,
        compile_config=CompileConfig(enable=compile_enabled),
    )
    if has_targets:
        with pytest.raises(ValueError, match=message):
            torch_parallelize.build_parallelize_model(model, **options)
        assert not calls
    else:
        assert torch_parallelize.build_parallelize_model(model, **options) is model
        if fsdp_enabled and dp_mode == "fsdp2":
            assert calls[0]["low_precision_all_gather"] == ()
            assert calls[0]["compile_config"].enable is compile_enabled


def test_mxfp8_all_gather_degrades_to_ordinary_all_gather_on_a_single_rank(monkeypatch):
    """A single-rank FSDP2 mesh shards nothing, so the flag falls back instead of raising.

    The DeepGEMM FP8 expert transport already behaves this way on the same job
    (it resolves against the unconditional ``dp_mode`` and is then skipped), so
    an emulated single-GPU MXFP8 run should not fail on a flag that cannot do
    anything.
    """
    from types import SimpleNamespace

    from torch import nn

    from veomni.distributed import torch_parallelize
    from veomni.distributed.fsdp2.low_precision_all_gather import resolve_low_precision_all_gather
    from veomni.ops import OpsSelection, VeomniOp
    from veomni.ops import registry as ops_registry

    is_available = ops_registry.is_package_available
    monkeypatch.setattr(ops_registry, "is_package_available", lambda name: name == "torchao" or is_available(name))
    monkeypatch.setattr(ops_registry, "get_device_type", lambda: "cpu")
    monkeypatch.setattr(VeomniOp, "_intern", {})

    model = nn.Module()
    model.q_proj = nn.Linear(64, 64)
    model.veomni_q_proj = VeomniOp(
        "linear", "standard", OpsSelection(name="torchao", kwargs={"dtype": "mxfp8", "emulated": True})
    )
    mixed_precision = MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")

    # The resolver itself treats "nothing sharded" as "no transport", not an error.
    assert resolve_low_precision_all_gather(model, ["mxfp8"], mixed_precision, sharded=False) == ()
    # Without a sharded FSDP2 wrap it still refuses DDP.
    with pytest.raises(ValueError, match="requires native FSDP2"):
        resolve_low_precision_all_gather(model, ["mxfp8"], mixed_precision, fsdp_mode="ddp", sharded=False)

    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=False, tp_enabled=False, dp_mode="fsdp2"),
    )
    assert (
        torch_parallelize.build_parallelize_model(
            model,
            low_precision_all_gather=["mxfp8"],
            mixed_precision=mixed_precision,
            init_device="cuda",
            enable_gradient_checkpointing=False,
        )
        is model
    )

    # Replica-only HSDP (dp_replicate=2, dp_shard=1, sp=1) still wraps with FSDP2
    # (fsdp_enabled=True), but its shard axis has size 1, so low_precision_all_gather
    # must degrade instead of rejecting disabled mixed precision.
    class _StubMesh:
        def __init__(self, shape):
            self._shape = shape
            self.ndim = len(shape)

        def size(self, dim=None):
            return self._shape[dim] if dim is not None else self._shape

    calls = []
    monkeypatch.setattr(torch_parallelize, "parallelize_model_fsdp2", lambda **kw: calls.append(kw) or kw["model"])
    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(
            fsdp_enabled=True,
            tp_enabled=False,
            dp_mode="fsdp2",
            dp_replicate_enabled=True,
            dp_shard_enabled=True,
            device_mesh=object(),
            fsdp_mesh=_StubMesh((2, 1)),
        ),
    )
    assert (
        torch_parallelize.build_parallelize_model(
            model,
            low_precision_all_gather=["mxfp8"],
            mixed_precision=MixedPrecisionConfig(enable=False),
            init_device="meta",
            enable_gradient_checkpointing=False,
        )
        is model
    )
    assert calls[0]["low_precision_all_gather"] == ()

    # When the shard axis spans > 1 rank (e.g. dp_replicate=2 with dp_shard_sp=2),
    # validation still applies and rejects disabled mixed precision.
    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(
            fsdp_enabled=True,
            tp_enabled=False,
            dp_mode="fsdp2",
            dp_replicate_enabled=True,
            dp_shard_enabled=True,
            device_mesh=object(),
            fsdp_mesh=_StubMesh((2, 2)),
        ),
    )
    with pytest.raises(ValueError, match="requires native FSDP2"):
        torch_parallelize.build_parallelize_model(
            model,
            low_precision_all_gather=["mxfp8"],
            mixed_precision=MixedPrecisionConfig(enable=False),
            init_device="meta",
            enable_gradient_checkpointing=False,
        )


def test_fp8_all_gather_is_opt_in():
    from veomni.arguments.arguments_types import FSDPConfig

    assert FSDPConfig().low_precision_all_gather == []
    assert FSDPConfig(low_precision_all_gather=["fp8"]).low_precision_all_gather == ["fp8"]


@pytest.mark.parametrize("impl", [None, "eager"])
def test_fp8_all_gather_allows_empty_selection(monkeypatch, impl):
    from torch import nn

    from veomni.distributed.fsdp2.low_precision_all_gather import register_deepgemm_fp8_all_gather
    from veomni.ops import VeomniOp

    module = nn.Linear(2, 2)
    if impl is not None:
        module.veomni_moe = VeomniOp("moe_experts", "standard", impl)
    assert register_deepgemm_fp8_all_gather(module) == 0


def test_fp8_all_gather_still_validates_selected_experts(monkeypatch):
    from torch import nn

    from veomni.distributed.fsdp2.low_precision_all_gather import register_deepgemm_fp8_all_gather

    module = nn.Linear(2, 2)
    module.veomni_moe = _make_deepgemm_moe_op(monkeypatch)
    with pytest.raises(ValueError, match="two merged expert weights"):
        register_deepgemm_fp8_all_gather(module)


@pytest.mark.parametrize("value", [2, "0"])
def test_expert_fsdp_shard_dim_rejects_invalid_values(value):
    from veomni.arguments.arguments_types import FSDPConfig

    with pytest.raises(ValueError, match="expert_fsdp_shard_dim"):
        FSDPConfig(expert_fsdp_shard_dim=value)


@pytest.mark.parametrize("value", [None, 0, 1])
def test_expert_fsdp_shard_dim_valid_values(value):
    from veomni.arguments.arguments_types import FSDPConfig

    assert FSDPConfig(expert_fsdp_shard_dim=value).expert_fsdp_shard_dim == value


def test_expert_fsdp_shard_dim_rejects_ddp():
    from veomni.arguments.arguments_types import FSDPConfig

    with pytest.raises(ValueError, match="expert_fsdp_shard_dim"):
        FSDPConfig(expert_fsdp_shard_dim=0, fsdp_mode="ddp")


def test_fsdp2_init_device_error_names_the_single_rank_config():
    # FSDP2 needs meta but is applied only with more than one rank, so the message
    # has to name a configuration that starts on one.
    with pytest.raises(AssertionError, match="fsdp_mode: ddp"):
        AcceleratorConfig(fsdp_config=FSDPConfig(fsdp_mode="fsdp2"), init_device="cuda")


def test_meta_init_without_fsdp_names_the_single_rank_config(monkeypatch):
    # One rank applies no wrapper, so nothing materializes meta parameters there; the
    # error is the only place that can say what to use instead.
    from types import SimpleNamespace

    from torch import nn

    from veomni.distributed import torch_parallelize

    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=False, tp_enabled=False, dp_mode="fsdp2"),
    )
    with pytest.raises(ValueError, match="mixed_precision.enable: false"):
        torch_parallelize.build_parallelize_model(nn.Sequential(nn.Linear(2, 2)), init_device="meta")


def test_ep_balance_is_opt_in_and_requires_sharded_experts(monkeypatch):
    import torch

    from veomni.arguments import TrainingArguments
    from veomni.arguments.arguments_types import MoEEPBalanceConfig

    monkeypatch.setattr("veomni.utils.import_utils.is_torch_mlu_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", None)
    model = ModelArguments(config_path="test-config")
    train = TrainingArguments()
    assert not train.moe_ep_load_balance.enabled and not train._singleton_grad_scaling_groups
    with pytest.raises(ValueError, match="requires load balancing enabled"):
        MoEEPBalanceConfig(optimize_memory=True).validate(model, load_path=None)
    enabled = MoEEPBalanceConfig(enabled=True)
    with pytest.raises(ValueError, match="ep_size > 1"):
        enabled.validate(model, load_path=None)
    with pytest.raises(ValueError, match="positive integer"):
        MoEEPBalanceConfig(enabled=True, max_replicas_per_rank=True).validate(model, load_path=None)

    monkeypatch.setattr(torch.version, "hip", "6.4")
    train.moe_ep_load_balance.validate(model, load_path=None)
    with pytest.raises(ValueError, match="ROCm"):
        enabled.validate(model, load_path=None)


def test_parse_args_supports_tuple_cli_override_and_yaml_coercion(monkeypatch, tmp_path):
    import sys
    from dataclasses import dataclass
    from enum import Enum
    from typing import Any, Literal, Optional, Tuple, Union

    from veomni.arguments import VeOmniArguments, parse_args, save_args
    from veomni.arguments.parser import _instantiate_recursive

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "model:\n  model_path: weights\n  optimizer:\n    betas: [0.85, 0.98]\ndata:\n  train_path: dummy\n"
    )

    # YAML list converts to tuple on load.
    monkeypatch.setattr(sys, "argv", ["prog", str(cfg_path)])
    yaml_args = parse_args(VeOmniArguments)
    assert yaml_args.model.optimizer.betas == (0.85, 0.98)
    assert isinstance(yaml_args.model.optimizer.betas, tuple)

    # CLI override wins over YAML and keeps tuple type, surviving save_args round-trip.
    monkeypatch.setattr(sys, "argv", ["prog", str(cfg_path), "--model.optimizer.betas", "0.9", "0.99"])
    cli_args = parse_args(VeOmniArguments)
    assert cli_args.model.optimizer.betas == (0.9, 0.99)
    assert isinstance(cli_args.model.optimizer.betas, tuple)

    save_dir = tmp_path / "saved"
    save_args(cli_args, str(save_dir))
    monkeypatch.setattr(sys, "argv", ["prog", str(save_dir / "veomni_cli.yaml")])
    reloaded = parse_args(VeOmniArguments)
    assert reloaded.model.optimizer.betas == (0.9, 0.99)
    assert isinstance(reloaded.model.optimizer.betas, tuple)

    # Wrong arity or non-sequence fails fast on both CLI and YAML instantiation.
    monkeypatch.setattr(sys, "argv", ["prog", str(cfg_path), "--model.optimizer.betas", "0.9"])
    with pytest.raises(SystemExit):
        parse_args(VeOmniArguments)
    with pytest.raises(ValueError, match="Expected 2 values for optimizer.betas"):
        _instantiate_recursive(ModelArguments, {"model_path": "weights", "optimizer": {"betas": [0.9]}})
    with pytest.raises(ValueError, match="Expected a sequence for optimizer.betas"):
        _instantiate_recursive(ModelArguments, {"model_path": "weights", "optimizer": {"betas": 0.9}})

    class Level(Enum):
        LOW = 1
        HIGH = 2

    # Variadic, heterogeneous, optional, PEP 604 union, and Any tuple annotations parse cleanly too.
    @dataclass
    class _TupleSample:
        variadic: Tuple[int, ...] = (1,)
        pair: tuple[str, int] = ("a", 1)
        flags: Optional[Tuple[bool, bool]] = None
        bounds: tuple[int, int] | None = None
        raw: Tuple[Any, ...] = ()
        values: tuple[int | None, ...] = ()
        mode: Union[Tuple[int, int], str, None] = None
        flag: Union[bool, str, None] = None
        empty: tuple[()] = ()
        bare: tuple = (1,)
        mixed: Tuple[None, int | str | None] = (None, None)
        sizes: tuple[Literal["auto"] | int, ...] = ()
        layout: tuple[int, int] | Literal["auto"] = "auto"
        switch: Union[bool, tuple[int, int], None] = None
        axes: tuple[Literal["x", "y"], ...] = ()
        levels: tuple[Literal[1, 2], ...] = ()
        groups: tuple[list[int] | str, ...] = ()
        priorities: tuple[Level, ...] = ()
        rate: Union[int, float] = 0

    cfg_path.write_text("mode: auto\nvalues: ['7', null]\nempty: []\nmixed: [null, '7']\nsizes: [auto, '8']\n")
    monkeypatch.setattr(sys, "argv", ["prog", str(cfg_path)])
    loaded = parse_args(_TupleSample)
    assert loaded.mode == "auto"
    assert loaded.values == (7, None)
    assert loaded.empty == ()
    assert loaded.mixed == (None, "7")
    assert loaded.sizes == ("auto", 8)
    assert _instantiate_recursive(_TupleSample, {"mode": [1, 2]}).mode == (1, 2)
    assert _instantiate_recursive(_TupleSample, {"layout": [1, 2]}).layout == (1, 2)
    assert _instantiate_recursive(_TupleSample, {"groups": [[1, 2], "auto"]}).groups == ([1, 2], "auto")

    argv = "prog --variadic 1 2 3 --pair b 7 --flags true false --bounds 4 8 --raw x y"
    monkeypatch.setattr(sys, "argv", (argv + " --values 7 --mode auto --empty --flag false").split())
    sample = parse_args(_TupleSample)
    assert sample.variadic == (1, 2, 3)
    assert sample.pair == ("b", 7)
    assert sample.flags == (True, False)
    assert sample.bounds == (4, 8)
    assert sample.raw == ("x", "y")
    assert sample.values == (7,)
    assert sample.mode == "auto"
    assert sample.empty == ()
    assert sample.flag is False
    monkeypatch.setattr(
        sys, "argv", "prog --variadic --bare --switch false --axes x y --levels 1 2 --layout 2 3".split()
    )
    cleared = parse_args(_TupleSample)
    assert cleared.variadic == cleared.bare == ()
    assert cleared.switch is False
    assert cleared.axes == ("x", "y")
    assert cleared.levels == (1, 2)
    assert cleared.layout == (2, 3)
    monkeypatch.setattr(sys, "argv", "prog --layout auto --switch --priorities 1 2 --rate 0.5".split())
    scalar = parse_args(_TupleSample)
    assert scalar.layout == "auto"
    assert scalar.switch is True
    assert scalar.rate == 0.5
    assert scalar.priorities == (Level.LOW, Level.HIGH)
    assert _instantiate_recursive(_TupleSample, {"priorities": [1, 2]}).priorities == scalar.priorities
    save_args(scalar, str(save_dir))
    monkeypatch.setattr(sys, "argv", ["prog", str(save_dir / "veomni_cli.yaml")])
    assert parse_args(_TupleSample).priorities == scalar.priorities
    monkeypatch.setattr(sys, "argv", ["prog", "--rate", "bad"])
    with pytest.raises(SystemExit):
        parse_args(_TupleSample)
    assert _instantiate_recursive(_TupleSample, {"flags": None, "bounds": None}).bounds is None

    # Invalid element types raise ValueError naming the field instead of silently coercing or leaking argparse errors.
    for bad_cfg, pattern in (
        ({"betas": [True, False]}, r"optimizer\.betas\[0\]"),
        ({"betas": [0.9, None]}, r"optimizer\.betas\[1\]"),
        ({"betas": None}, r"Expected a sequence for optimizer\.betas"),
    ):
        with pytest.raises(ValueError, match=pattern):
            _instantiate_recursive(ModelArguments, {"model_path": "weights", "optimizer": bad_cfg})
    for bad_sample, pattern in (
        ({"variadic": [True, 2]}, r"variadic\[0\]"),
        ({"variadic": [1.5]}, r"variadic\[0\]"),
        ({"flags": [1, 0]}, r"flags\[0\]"),
        ({"flags": ["maybe", "true"]}, r"flags\[0\]"),
        ({"values": ["bad"]}, r"values\[0\]"),
        ({"empty": [1]}, "Expected 0 values for empty"),
        ({"mixed": [1, "ok"]}, r"mixed\[0\]"),
        ({"mixed": [None, [1, 2]]}, r"mixed\[1\]"),
        ({"mode": [1]}, "Expected 2 values for mode"),
        ({"sizes": ["unknown"]}, r"sizes\[0\]"),
        ({"layout": [1]}, "Expected 2 values for layout"),
        ({"layout": None}, "layout"),
        ({"layout": "typo"}, "layout"),
        ({"pair": [["bad"], 7]}, r"pair\[0\]"),
        ({"axes": ["z"]}, r"axes\[0\]"),
        ({"levels": [True]}, r"levels\[0\]"),
        ({"levels": [3]}, r"levels\[0\]"),
        ({"groups": [["bad"]]}, r"groups\[0\]"),
        ({"priorities": [3]}, r"priorities\[0\]"),
    ):
        with pytest.raises(ValueError, match=pattern):
            _instantiate_recursive(_TupleSample, bad_sample)
