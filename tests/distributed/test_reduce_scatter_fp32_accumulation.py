import copy
import gc
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import Replicate, Shard

from scripts.ci.accelerator.launch_plan import LaunchSpec, from_parameter
from veomni.arguments import FSDPConfig, MixedPrecisionConfig
from veomni.arguments.arguments_types import validate_low_precision_reduce_scatter_comm
from veomni.arguments.parser import _instantiate_recursive, parse_args
from veomni.distributed import torch_parallelize
from veomni.distributed.fsdp2 import reduce_scatter as reduce_scatter_module
from veomni.distributed.fsdp2.reduce_scatter import (
    FP32ReduceScatterWithLowPrecisionTransport,
    ReduceScatterTransportPolicy,
    register_fp32_reduce_scatter_with_low_precision_transport,
)
from veomni.distributed.parallel_plan import SpecInfo
from veomni.distributed.parallel_state import _init_parallel_state
from veomni.distributed.torch_parallelize import _configure_fsdp_gradient_reduction
from veomni.utils import device as device_utils
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


_CI_CPU_4 = LaunchSpec(nproc=4, device="cpu")

_CI_ACCELERATOR_4 = LaunchSpec(nproc=4, device="accelerator")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("reduction_scale", [1.0, 0.5, 1.0 / 3.0])
def test_low_precision_transport_accumulates_and_outputs_fp32(monkeypatch, dtype, reduction_scale):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        dist,
        "all_to_all_single",
        lambda output, input, group, async_op: output.copy_(input),
    )

    input_tensor = torch.tensor([256.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    output_tensor = torch.empty(2, dtype=torch.float32)
    comm = FP32ReduceScatterWithLowPrecisionTransport(dtype, reduction_scale)

    result = comm(output_tensor, input_tensor, object(), dist.ReduceOp.SUM)

    assert result is None
    expected = input_tensor.to(dtype).view(2, -1).float().sum(dim=0).mul(reduction_scale)
    torch.testing.assert_close(output_tensor, expected, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("min_bytes", [16, 17])
def test_hccl_selects_transport_at_the_fp32_input_size_threshold(monkeypatch, min_bytes):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    input_tensor = torch.tensor([256.0, 1.002, 1.0, 1.0])
    output_tensor = torch.empty(2)
    group = object()

    def reduce_scatter(output, source, *, op, group, async_op):
        torch.sum(source.view(2, -1), dim=0, out=output)

    with (
        mock.patch.object(dist, "reduce_scatter_tensor", side_effect=reduce_scatter) as native,
        mock.patch.object(
            dist, "all_to_all_single", side_effect=lambda out, src, **kwargs: out.copy_(src)
        ) as exchange,
    ):
        comm = FP32ReduceScatterWithLowPrecisionTransport(torch.bfloat16, 0.25, hccl_min_input_bytes=min_bytes)
        comm(output_tensor, input_tensor, group, dist.ReduceOp.SUM)

    if min_bytes == input_tensor.nbytes:
        native.assert_not_called()
        exchange.assert_called_once()
        assert exchange.call_args.args[1].dtype == torch.bfloat16
        input_tensor = input_tensor.bfloat16().float()
    else:
        exchange.assert_not_called()
        native.assert_called_once_with(output_tensor, input_tensor, op=dist.ReduceOp.SUM, group=group, async_op=False)
    torch.testing.assert_close(output_tensor, input_tensor.view(2, -1).sum(0) * 0.25, rtol=0, atol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_fp16_transport_obeys_fp16_finite_range(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        dist,
        "all_to_all_single",
        lambda output, input, group, async_op: output.copy_(input),
    )

    input_tensor = torch.tensor([70000.0, 0.0], dtype=torch.float32)
    fp16_output = torch.empty(1, dtype=torch.float32)
    bf16_output = torch.empty(1, dtype=torch.float32)

    FP32ReduceScatterWithLowPrecisionTransport(torch.float16, reduction_scale=1.0)(
        fp16_output, input_tensor, object(), dist.ReduceOp.SUM
    )
    FP32ReduceScatterWithLowPrecisionTransport(torch.bfloat16, reduction_scale=1.0)(
        bf16_output, input_tensor, object(), dist.ReduceOp.SUM
    )

    assert torch.isinf(fp16_output).all()
    assert torch.isfinite(bf16_output).all()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_bf16_postscale_can_overflow_before_a_representable_average(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_to_all_single", lambda output, input, group, async_op: output.copy_(input))
    input_tensor = torch.full((2,), torch.finfo(torch.bfloat16).max, dtype=torch.float32)
    output_tensor = torch.empty(1, dtype=torch.float32)
    comm = FP32ReduceScatterWithLowPrecisionTransport(torch.bfloat16, reduction_scale=0.5)

    comm(output_tensor, input_tensor, object(), dist.ReduceOp.SUM)

    # Characterize SUM-before-scale, not a promise of native AVG overflow behavior.
    assert torch.isinf(output_tensor).all()
    assert torch.isfinite((input_tensor * 0.5).sum())


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_reduce_scatter_rejects_async(dtype):
    with pytest.raises(NotImplementedError, match="async_op=True"):
        FP32ReduceScatterWithLowPrecisionTransport(dtype, reduction_scale=0.5)(
            torch.empty(2),
            torch.empty(4),
            object(),
            dist.ReduceOp.SUM,
            async_op=True,
        )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_non_fp32_reduction_buffers_are_rejected():
    with pytest.raises(TypeError, match="requires FP32"):
        FP32ReduceScatterWithLowPrecisionTransport(torch.bfloat16, reduction_scale=0.5)(
            torch.empty(2, dtype=torch.bfloat16),
            torch.empty(4, dtype=torch.bfloat16),
            object(),
            dist.ReduceOp.SUM,
        )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_reduce_scatter_validates_contract(monkeypatch, dtype):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    comm = FP32ReduceScatterWithLowPrecisionTransport(dtype, reduction_scale=0.5)

    with pytest.raises(ValueError, match="one equally sized output shard"):
        comm(torch.empty(3), torch.empty(4), object(), dist.ReduceOp.SUM)
    with pytest.raises(ValueError, match="requires SUM"):
        comm(
            torch.empty(2),
            torch.empty(4),
            object(),
            dist.ReduceOp.AVG,
        )


class _FakeFSDPModule:
    def __init__(self) -> None:
        self.comms = []
        self.gradient_divide_factors = []
        self.force_sum_reductions = []

    def set_gradient_divide_factor(self, factor) -> None:
        self.gradient_divide_factors.append(factor)

    def set_force_sum_reduction_for_comms(self, enable) -> None:
        self.force_sum_reductions.append(enable)

    def set_custom_reduce_scatter(self, comm) -> None:
        self.comms.append(comm)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_registers_only_selected_fsdp_modules_and_moves_scaling_into_hook(monkeypatch):
    class FakeModel:
        def __init__(self) -> None:
            self.fsdp1 = _FakeFSDPModule()
            self.unwrapped = object()
            self.fsdp2 = _FakeFSDPModule()

        def modules(self):
            return [self, self.fsdp1, self.unwrapped, self.fsdp2]

    monkeypatch.setattr(reduce_scatter_module, "FSDPModule", _FakeFSDPModule)
    model = FakeModel()

    count = register_fp32_reduce_scatter_with_low_precision_transport(
        model,
        transport_dtype=torch.bfloat16,
        reduction_scales={model.fsdp1: 0.25},
    )

    assert count == 1
    assert len(model.fsdp1.comms) == 1
    assert model.fsdp1.comms[0]._transport_dtype == torch.bfloat16
    assert model.fsdp1.comms[0]._reduction_scale == 0.25
    assert model.fsdp1.gradient_divide_factors == [1.0]
    assert model.fsdp1.force_sum_reductions == [True]
    assert model.fsdp2.comms == []
    assert model.fsdp2.gradient_divide_factors == []
    assert model.fsdp2.force_sum_reductions == []


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_fsdp_reduce_scatter_size_handles_none_1d_and_2d_hsdp():
    class Fake1DMesh:
        ndim = 1

        def __init__(self, n):
            self._n = n

        def size(self, dim=None):
            return self._n

    class Fake2DMesh:
        ndim = 2

        def __init__(self, shape):
            self._shape = shape

        def size(self, dim=None):
            return self._shape[dim]

    assert torch_parallelize._fsdp_reduce_scatter_size(None) == 1
    assert torch_parallelize._fsdp_reduce_scatter_size(Fake1DMesh(1)) == 1
    assert torch_parallelize._fsdp_reduce_scatter_size(Fake1DMesh(4)) == 4
    assert torch_parallelize._fsdp_reduce_scatter_size(Fake2DMesh((2, 1))) == 1
    assert torch_parallelize._fsdp_reduce_scatter_size(Fake2DMesh((2, 2))) == 2


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("reduce_scatter_size", [1, 4])
@pytest.mark.parametrize("use_low_precision_transport", [False, True])
def test_fsdp_gradient_scaling_uses_custom_path_only_when_needed(reduce_scatter_size, use_low_precision_transport):
    module = _FakeFSDPModule()
    reduction_scales = {}
    _configure_fsdp_gradient_reduction(
        module,
        gradient_divide_factor=8.0,
        reduce_scatter_size=reduce_scatter_size,
        use_low_precision_transport=use_low_precision_transport,
        transport_reduction_scales=reduction_scales,
    )

    if not use_low_precision_transport:
        assert module.gradient_divide_factors == [8.0]
        assert module.force_sum_reductions == ([] if reduce_scatter_size == 1 else [True])
        assert reduction_scales == {}
    else:
        assert module.gradient_divide_factors == []
        assert module.force_sum_reductions == []
        assert reduction_scales == {module: 0.125}


class _FakeReductionMesh:
    def __init__(self, shard_group, replica_group=None):
        self.groups = {"dp_shard_sp": shard_group}
        if replica_group is not None:
            self.groups = {"dp_replicate": replica_group, **self.groups}
        self.mesh_dim_names = tuple(self.groups)

    def get_group(self, name):
        return self.groups[name]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ("9B1E4328-5347-4C5D-8E18-492833332CA1\n", "9b1e4328-5347-4c5d-8e18-492833332ca1"),
        ("", None),
        ("not-a-node-id", None),
        ("00000000-0000-0000-0000-000000000000", None),
        ("ffffffff-ffff-ffff-ffff-ffffffffffff", None),
    ],
)
def test_node_identity_requires_valid_kernel_boot_id(monkeypatch, contents, expected):
    def read_text(path):
        assert str(path) == "/proc/sys/kernel/random/boot_id"
        return contents

    monkeypatch.setattr(Path, "read_text", read_text)
    assert reduce_scatter_module._get_node_id() == expected


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("ndim", [0, 3, 4])
def test_transport_policy_rejects_unsupported_mesh_dimensions_before_communication(ndim):
    def get_group(name):
        raise AssertionError("invalid mesh must be rejected before looking up process groups")

    mesh = SimpleNamespace(mesh_dim_names=tuple(f"dim{i}" for i in range(ndim)), get_group=get_group)
    with pytest.raises(ValueError, match="1D or 2D FSDP mesh"):
        ReduceScatterTransportPolicy().can_use(mesh)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_unreadable_node_identity_does_not_trust_environment(monkeypatch):
    def read_text(path):
        raise PermissionError("kernel identity unavailable")

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setenv("HOSTNAME", "apparently-shared-node")
    monkeypatch.setenv("NODE_NAME", "apparently-shared-node")
    assert reduce_scatter_module._get_node_id() is None


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("node_ids", "expected"),
    [(["node-a", "node-a"], True), (["node-a", "node-b"], False), (["node-a", None], False)],
)
def test_transport_policy_uses_actual_group_and_caches_decision(monkeypatch, node_ids, expected):
    group = object()
    calls = []
    identity_reads = []

    def get_node_id():
        identity_reads.append(True)
        return node_ids[0]

    def gather(output, value, *, group):
        calls.append((group, value))
        output[:] = node_ids

    monkeypatch.setattr(reduce_scatter_module, "_get_node_id", get_node_id)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    # Group members need not be contiguous global ranks.
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [1, 7])
    monkeypatch.setattr(dist, "all_gather_object", gather)
    policy = ReduceScatterTransportPolicy()
    assert policy.can_use(_FakeReductionMesh(group)) is expected
    assert policy.can_use(_FakeReductionMesh(group)) is expected
    assert calls == [(group, node_ids[0])]
    assert identity_reads == [True]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("has_replica_group", [False, True])
def test_singleton_transport_policy_does_not_communicate(monkeypatch, has_replica_group):
    def fail_gather(*args, **kwargs):
        raise AssertionError("singleton shard groups do not need topology communication")

    monkeypatch.setattr(reduce_scatter_module, "_get_node_id", lambda: None)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0])
    monkeypatch.setattr(dist, "all_gather_object", fail_gather)
    mesh = _FakeReductionMesh(object(), object() if has_replica_group else None)
    assert not ReduceScatterTransportPolicy().can_use(mesh)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_transport_policy_does_not_hide_collective_failures(monkeypatch):
    def fail_gather(*args, **kwargs):
        raise RuntimeError("topology collective failed")

    monkeypatch.setattr(reduce_scatter_module, "_get_node_id", lambda: None)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_gather_object", fail_gather)
    with pytest.raises(RuntimeError, match="topology collective failed"):
        ReduceScatterTransportPolicy().can_use(_FakeReductionMesh(object()))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("local_ids", [["node-a", "node-a"], ["node-a", "node-b"], [None, None]])
@pytest.mark.parametrize("peer_status", ["node_local", "cross_node", "unknown"])
@pytest.mark.parametrize("shard_rank", [0, 1])
def test_hsdp_replica_consensus_runs_even_for_rejected_shard(monkeypatch, caplog, local_ids, peer_status, shard_rank):
    # VeOmni's logger does not propagate to pytest's root capture handler.
    monkeypatch.setattr(reduce_scatter_module.logger, "handlers", [caplog.handler])
    caplog.set_level("WARNING", logger=reduce_scatter_module.__name__)
    shard_group, replica_group = object(), object()
    calls = []

    def gather(output, value, *, group):
        calls.append(group)
        output[:] = local_ids if group is shard_group else [value, peer_status]

    monkeypatch.setattr(reduce_scatter_module, "_get_node_id", lambda: local_ids[0])
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: shard_rank)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [1, 7])
    monkeypatch.setattr(dist, "all_gather_object", gather)
    policy = ReduceScatterTransportPolicy()
    mesh = _FakeReductionMesh(shard_group, replica_group)
    expected = local_ids == ["node-a", "node-a"] and peer_status == "node_local"
    assert policy.can_use(mesh) is expected
    assert policy.can_use(mesh) is expected
    assert calls == [shard_group, replica_group]
    warnings = [record for record in caplog.records if record.name == reduce_scatter_module.__name__]
    if expected or shard_rank != 0:
        assert not warnings
    else:
        assert len(warnings) == 1
        assert warnings[0].levelname == "WARNING"
        message = warnings[0].getMessage()
        assert "Using native ReduceScatter for shard group [1, 7]" in message
        reason = "node identity is unavailable" if None in local_ids or peer_status == "unknown" else "spans nodes"
        assert reason in message


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_hsdp_decision_cache_includes_replica_group(monkeypatch):
    shard_group, replica_a, replica_b = object(), object(), object()
    calls = []

    def gather(output, value, *, group):
        calls.append(group)
        output[:] = [value, "cross_node" if group is replica_b else value]

    monkeypatch.setattr(reduce_scatter_module, "_get_node_id", lambda: "node-a")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    policy = ReduceScatterTransportPolicy()
    assert policy.can_use(_FakeReductionMesh(shard_group))
    assert policy.can_use(_FakeReductionMesh(shard_group, replica_a))
    assert not policy.can_use(_FakeReductionMesh(shard_group, replica_b))
    assert policy.can_use(_FakeReductionMesh(shard_group, replica_a))
    assert calls == [shard_group, replica_a, replica_b]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("param_dtype", ["bfloat16", "float16", "float32"])
def test_low_precision_rs_flag_configuration_reaches_builder(monkeypatch, enabled, param_dtype):
    config = _instantiate_recursive(
        FSDPConfig,
        {
            "low_precision_reduce_scatter_comm": enabled,
            "low_precision_reduce_scatter_min_bytes": 33554432,
            "mixed_precision": {"param_dtype": param_dtype, "reduce_dtype": "float32"},
        },
    )
    calls = []

    def parallelize(**kwargs):
        calls.append(kwargs)
        return kwargs["model"]

    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=True, tp_enabled=False, dp_mode="fsdp2"),
    )
    monkeypatch.setattr(torch_parallelize, "parallelize_model_fsdp2", parallelize)
    model = nn.Linear(2, 2)
    assert (
        torch_parallelize.build_parallelize_model(
            model,
            mixed_precision=config.mixed_precision,
            low_precision_reduce_scatter_comm=config.low_precision_reduce_scatter_comm,
            low_precision_reduce_scatter_min_bytes=config.low_precision_reduce_scatter_min_bytes,
            enable_gradient_checkpointing=False,
        )
        is model
    )
    assert len(calls) == 1
    assert calls[0]["low_precision_reduce_scatter_comm"] is enabled
    assert calls[0]["low_precision_reduce_scatter_min_bytes"] == 33554432
    assert calls[0]["mixed_precision"].param_dtype == param_dtype


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("enabled", [False, True])
def test_low_precision_rs_flag_yaml_and_cli(monkeypatch, tmp_path, enabled):
    path = tmp_path / "fsdp.yaml"
    path.write_text(f"low_precision_reduce_scatter_comm: {str(enabled).lower()}\n")
    monkeypatch.setattr("sys.argv", ["test", str(path)])
    assert parse_args(FSDPConfig).low_precision_reduce_scatter_comm is enabled
    monkeypatch.setattr(
        "sys.argv", ["test", str(path), "--low_precision_reduce_scatter_comm", str(not enabled).lower()]
    )
    assert parse_args(FSDPConfig).low_precision_reduce_scatter_comm is not enabled


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("value", [None, "false", "true", "bfloat16", 0, 1, []])
def test_low_precision_rs_flag_requires_boolean(monkeypatch, value):
    with pytest.raises(ValueError, match="must be a boolean"):
        _instantiate_recursive(FSDPConfig, {"low_precision_reduce_scatter_comm": value})
    monkeypatch.setattr(torch_parallelize, "get_parallel_state", object)
    with pytest.raises(ValueError, match="must be a boolean"):
        torch_parallelize.parallelize_model_fsdp2(nn.Linear(2, 2), low_precision_reduce_scatter_comm=value)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_low_precision_rs_flag_defaults_off_and_skips_precision_inspection():
    assert FSDPConfig().low_precision_reduce_scatter_comm is False
    assert not validate_low_precision_reduce_scatter_comm(False, object())


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dp_mode", ["ddp", "eager"])
@pytest.mark.parametrize("flag", [True, "false", None, 0])
def test_public_builder_rejects_unsupported_flags_before_side_effects(monkeypatch, dp_mode, flag):
    monkeypatch.setattr(torch_parallelize, "get_parallel_state", lambda: SimpleNamespace(dp_mode=dp_mode))
    model = nn.Linear(2, 2)

    def fail_conversion():
        raise AssertionError("invalid configuration must fail before model conversion")

    monkeypatch.setattr(model, "float", fail_conversion)
    with pytest.raises(ValueError, match="fsdp_mode='fsdp2'" if flag is True else "must be a boolean"):
        torch_parallelize.build_parallelize_model(model, low_precision_reduce_scatter_comm=flag)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("flag", [False, True])
def test_public_ddp_builder_preserves_native_bypass(monkeypatch, flag):
    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=True, tp_enabled=False, dp_mode="ddp"),
    )
    monkeypatch.setattr(torch_parallelize, "parallelize_model_ddp", lambda model, **kwargs: model)
    model = nn.Linear(2, 2)
    assert (
        torch_parallelize.build_parallelize_model(
            model,
            low_precision_reduce_scatter_comm=flag,
            mixed_precision=MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="bfloat16"),
            enable_gradient_checkpointing=False,
        )
        is model
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_public_singleton_fsdp_builder_preserves_native_path(monkeypatch):
    monkeypatch.setattr(device_utils, "IS_CUDA_AVAILABLE", True)
    monkeypatch.setattr(
        torch_parallelize,
        "get_parallel_state",
        lambda: SimpleNamespace(fsdp_enabled=False, tp_enabled=False, dp_mode="fsdp2"),
    )
    model = nn.Linear(2, 2)
    assert (
        torch_parallelize.build_parallelize_model(
            model,
            low_precision_reduce_scatter_comm=True,
            enable_gradient_checkpointing=False,
            init_device=get_device_type(),
        )
        is model
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("param_dtype", [None, "bfloat16", "float16", "float32"])
@pytest.mark.parametrize("reduce_dtype", [None, "bfloat16", "float16", "float32"])
@pytest.mark.parametrize("enable", [False, True])
def test_disabled_transport_does_not_constrain_precision(param_dtype, reduce_dtype, enable):
    mixed_precision = MixedPrecisionConfig(enable=enable, param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    config = FSDPConfig(fsdp_mode="ddp", mixed_precision=mixed_precision, low_precision_reduce_scatter_comm=False)
    assert not config.low_precision_reduce_scatter_comm
    assert not validate_low_precision_reduce_scatter_comm(False, mixed_precision, fsdp_mode="ddp")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("enable", [False, True])
def test_enabled_equal_dtypes_keep_native_path(dtype, enable):
    mixed_precision = MixedPrecisionConfig(enable=enable, param_dtype=dtype, reduce_dtype=dtype)
    config = FSDPConfig(fsdp_mode="ddp", mixed_precision=mixed_precision, low_precision_reduce_scatter_comm=True)
    assert config.low_precision_reduce_scatter_comm
    assert not validate_low_precision_reduce_scatter_comm(True, mixed_precision, fsdp_mode="ddp")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("param_dtype", ["bfloat16", "float16"])
def test_enabled_transport_inherits_parameter_precision(param_dtype):
    mixed_precision = MixedPrecisionConfig(param_dtype=param_dtype, reduce_dtype="float32")
    config = FSDPConfig(mixed_precision=mixed_precision, low_precision_reduce_scatter_comm=True)
    assert validate_low_precision_reduce_scatter_comm(config.low_precision_reduce_scatter_comm, mixed_precision)
    with pytest.raises(ValueError, match="fsdp_mode='fsdp2'"):
        FSDPConfig(fsdp_mode="ddp", mixed_precision=mixed_precision, low_precision_reduce_scatter_comm=True)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("param_dtype", "reduce_dtype", "enable"),
    [
        ("bfloat16", "float16", True),
        ("float16", "bfloat16", True),
        ("float32", "bfloat16", True),
        ("float32", "float16", True),
        (None, "float32", True),
        (None, None, True),
        ("bfloat16", None, True),
        ("float16", None, True),
        ("bfloat16", "float32", False),
        ("float16", "float32", False),
    ],
)
def test_unsupported_precision_is_rejected_before_backend_check(monkeypatch, param_dtype, reduce_dtype, enable):
    mixed_precision = MixedPrecisionConfig(enable=enable, param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    with pytest.raises(ValueError, match="requires enabled mixed-precision") as config_error:
        FSDPConfig(mixed_precision=mixed_precision, low_precision_reduce_scatter_comm=True)

    monkeypatch.setattr(torch_parallelize, "get_parallel_state", object)

    def fail_backend_check():
        raise AssertionError("invalid precision must be rejected before backend checks")

    monkeypatch.setattr(torch_parallelize, "get_device_type", fail_backend_check)
    with pytest.raises(ValueError) as direct_error:
        torch_parallelize.parallelize_model_fsdp2(
            nn.Linear(2, 2),
            mixed_precision=mixed_precision,
            low_precision_reduce_scatter_comm=True,
        )
    assert str(direct_error.value) == str(config_error.value)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_matching_transport_round_trip_preserves_all_finite_16bit_values(dtype):
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype)
    values = values[torch.isfinite(values)]
    assert torch.equal(values.float().to(dtype).view(torch.int16), values.view(torch.int16))


@pytest.fixture
def mock_fsdp_builder(monkeypatch):
    state = SimpleNamespace(any_extra_parallel_enabled=False, extra_parallel_names=[], fsdp_mesh=None)
    monkeypatch.setattr(torch_parallelize, "get_parallel_state", lambda: state)
    monkeypatch.setattr(torch_parallelize, "fully_shard", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch_parallelize, "_materialize_and_load_weights", lambda *args, **kwargs: None)
    return state


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("enable", [False, True])
@pytest.mark.parametrize("low_precision_comm", [False, True])
def test_native_transport_does_not_register_custom_collective(
    monkeypatch, mock_fsdp_builder, dtype, enable, low_precision_comm
):
    monkeypatch.setattr(torch_parallelize, "get_device_type", lambda: "cpu")

    def fail_registration(*args, **kwargs):
        raise AssertionError("native paths must not register a custom ReduceScatter or inspect topology")

    monkeypatch.setattr(torch_parallelize, "ReduceScatterTransportPolicy", fail_registration)
    monkeypatch.setattr(
        torch_parallelize,
        "register_fp32_reduce_scatter_with_low_precision_transport",
        fail_registration,
    )

    model = nn.Linear(2, 2)
    result = torch_parallelize.parallelize_model_fsdp2(
        model,
        mixed_precision=MixedPrecisionConfig(enable=enable, param_dtype=dtype, reduce_dtype=dtype),
        low_precision_reduce_scatter_comm=low_precision_comm,
        init_device="meta",
    )

    assert result is model


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(("use_npu", "transport_dtype"), [(False, "bfloat16"), (False, "float16"), (True, "bfloat16")])
@pytest.mark.parametrize("node_local", [False, True])
def test_parallelize_registers_transport_only_for_eligible_mesh(
    monkeypatch, mock_fsdp_builder, use_npu, transport_dtype, node_local
):
    mock_fsdp_builder.dp_replicate_enabled = use_npu
    mock_fsdp_builder.fsdp_mesh = SimpleNamespace(size=lambda: 4)
    registration_calls = []
    topology_calls = []

    class FakeTransportPolicy:
        def can_use(self, mesh):
            topology_calls.append(mesh)
            return node_local

    def record_registration(model, *, transport_dtype, reduction_scales, hccl_min_input_bytes):
        assert hccl_min_input_bytes == (4096 if use_npu else None)
        registration_calls.append((model, transport_dtype, dict(reduction_scales)))
        return len(reduction_scales)

    monkeypatch.setattr(torch_parallelize, "ReduceScatterTransportPolicy", FakeTransportPolicy)
    monkeypatch.setattr(device_utils, "IS_CUDA_AVAILABLE", not use_npu)
    monkeypatch.setattr(device_utils, "IS_NPU_AVAILABLE", use_npu)
    monkeypatch.setattr(
        torch_parallelize,
        "register_fp32_reduce_scatter_with_low_precision_transport",
        record_registration,
    )

    model = nn.Linear(2, 2)
    result = torch_parallelize.parallelize_model_fsdp2(
        model,
        mixed_precision=MixedPrecisionConfig(
            enable=True,
            param_dtype=transport_dtype,
            reduce_dtype="float32",
        ),
        low_precision_reduce_scatter_comm=True,
        low_precision_reduce_scatter_min_bytes=4096,
        init_device="meta",
    )

    assert result is model
    assert registration_calls == [(model, getattr(torch, transport_dtype), {model: 0.25} if node_local else {})]
    assert topology_calls == [mock_fsdp_builder.fsdp_mesh]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    ("dtype", "extra_parallel", "reason"),
    [
        ("float16", False, "BF16"),
        ("bfloat16", True, "ExtraParallel"),
    ],
)
def test_hccl_hsdp_rejects_unsupported_transport(monkeypatch, mock_fsdp_builder, dtype, extra_parallel, reason):
    monkeypatch.setattr(torch_parallelize, "get_device_type", lambda: "npu")
    mock_fsdp_builder.dp_replicate_enabled = True
    mock_fsdp_builder.any_extra_parallel_enabled = extra_parallel
    with pytest.raises(ValueError, match=reason):
        torch_parallelize.parallelize_model_fsdp2(
            nn.Linear(2, 2),
            mixed_precision=MixedPrecisionConfig(param_dtype=dtype, reduce_dtype="float32"),
            low_precision_reduce_scatter_comm=True,
            init_device="meta",
        )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("expert_fsdp_size", [1, 4])
@pytest.mark.parametrize("dense_eligible", [False, True])
@pytest.mark.parametrize("expert_eligible", [False, True])
def test_parallelize_checks_dense_and_expert_meshes_independently(
    monkeypatch, mock_fsdp_builder, expert_fsdp_size, dense_eligible, expert_eligible
):
    class FakeMesh:
        mesh_dim_names = ("ep_fsdp", "ep")

        def __init__(self, shard_mesh=None, mesh_size=4):
            self.shard_mesh = shard_mesh
            self.mesh_size = mesh_size

        def __getitem__(self, names):
            assert names == ("ep_fsdp",)
            return self.shard_mesh

        def size(self):
            return self.mesh_size

    dense_mesh = FakeMesh(mesh_size=4)
    expert_mesh = FakeMesh(mesh_size=expert_fsdp_size)

    class ParallelState:
        any_extra_parallel_enabled = True
        extra_parallel_names = ["ep"]
        fsdp_mesh = dense_mesh
        extra_parallel_fsdp_device_mesh = {"ep": FakeMesh(expert_mesh)}

        def extra_parallel_enabled(self, name):
            return True

        def extra_parallel_gradient_divide_factor(self, name):
            return 8.0

    class ToyDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Linear(2, 2)
            self.high_precision = nn.LayerNorm(2)

    model = nn.Module()
    model.decoder = ToyDecoder()
    model._no_split_modules = ["ToyDecoder"]
    model.get_ignore_modules_in_mixed_precision = lambda: (nn.LayerNorm,)
    factors = []
    force_sum_flags = []
    model.decoder.experts.set_gradient_divide_factor = factors.append
    model.decoder.experts.set_force_sum_reduction_for_comms = force_sum_flags.append

    class FakePlan:
        extra_parallel_plan = {"ep": {}}

        def apply(self, model, meshes):
            return {
                fqn: SpecInfo(
                    para_name="ep" if fqn.startswith("decoder.experts.") else None,
                    placement=Shard(0) if fqn.startswith("decoder.experts.") else Replicate(),
                    fqn=fqn,
                    para_fsdp_mesh=meshes["ep"] if fqn.startswith("decoder.experts.") else None,
                )
                for fqn, _ in model.named_parameters()
            }

        def get_extra_parallel_fsdp_no_shard_info(self, model, name):
            return {"decoder.experts": model.decoder.experts}

    topology_calls = []

    class FakeTransportPolicy:
        def can_use(self, mesh):
            topology_calls.append(mesh)
            assert mesh in (dense_mesh, expert_mesh)
            return dense_eligible if mesh is dense_mesh else expert_eligible

    registration_calls = []
    wrapping_calls = {}

    def record_registration(model, *, transport_dtype, reduction_scales, hccl_min_input_bytes):
        assert hccl_min_input_bytes is None
        registration_calls.append(dict(reduction_scales))
        return len(reduction_scales)

    def record_wrap(module, **kwargs):
        wrapping_calls[module] = kwargs

    monkeypatch.setattr(torch_parallelize, "get_parallel_state", ParallelState)
    monkeypatch.setattr(torch_parallelize, "get_runtime_parallel_plan", lambda model: FakePlan())
    monkeypatch.setattr(torch_parallelize, "ReduceScatterTransportPolicy", FakeTransportPolicy)
    monkeypatch.setattr(device_utils, "IS_CUDA_AVAILABLE", True)
    monkeypatch.setattr(torch_parallelize, "fully_shard", record_wrap)
    monkeypatch.setattr(
        torch_parallelize, "register_fp32_reduce_scatter_with_low_precision_transport", record_registration
    )

    assert (
        torch_parallelize.parallelize_model_fsdp2(
            model,
            mixed_precision=MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32"),
            low_precision_reduce_scatter_comm=True,
            init_device="meta",
        )
        is model
    )
    expected_scales = {model.decoder: 0.25, model: 0.25} if dense_eligible else {}
    if expert_eligible:
        expected_scales[model.decoder.experts] = 0.125
    assert registration_calls == [expected_scales]
    assert factors == ([] if expert_eligible else [8.0])
    assert force_sum_flags == ([] if (expert_eligible or expert_fsdp_size == 1) else [True])
    assert topology_calls == [dense_mesh, expert_mesh]
    assert wrapping_calls[model.decoder.experts]["mesh"] is expert_mesh
    assert "mp_policy" not in wrapping_calls[model.decoder.high_precision]
    assert model.decoder.high_precision not in expected_scales


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("reduce_dtype", ["bfloat16", None])
def test_configure_extra_parallel_reduce_scatter_fallback_without_force_sum_api(monkeypatch, reduce_dtype):
    """Older PyTorch builds lacking set_force_sum_reduction_for_comms reject wide BF16 EP."""
    factors = []
    module = SimpleNamespace(set_gradient_divide_factor=factors.append)
    mp = MixedPrecisionConfig(enable=True, param_dtype="bfloat16", reduce_dtype=reduce_dtype)
    monkeypatch.setattr(device_utils, "IS_NPU_AVAILABLE", False)
    monkeypatch.setattr(device_utils, "IS_MLU_AVAILABLE", False)

    # Wide group without set_force_sum_reduction_for_comms fails fast on effective BF16.
    with pytest.raises(RuntimeError, match="set_force_sum_reduction_for_comms"):
        torch_parallelize._configure_extra_parallel_reduce_scatter(
            module, 8.0, reduce_scatter_size=4, mixed_precision=mp
        )

    # Singleton group, FP32 reduction, and HCCL/CNCL backends stay allowed.
    torch_parallelize._configure_extra_parallel_reduce_scatter(module, 8.0, reduce_scatter_size=1, mixed_precision=mp)
    torch_parallelize._configure_extra_parallel_reduce_scatter(
        module,
        8.0,
        reduce_scatter_size=4,
        mixed_precision=MixedPrecisionConfig(enable=True, param_dtype="bfloat16", reduce_dtype="float32"),
    )
    monkeypatch.setattr(device_utils, "IS_NPU_AVAILABLE", True)
    torch_parallelize._configure_extra_parallel_reduce_scatter(module, 8.0, reduce_scatter_size=4, mixed_precision=mp)
    assert factors == [8.0, 8.0, 8.0, 8.0]


def _verify_extra_parallel_bf16_reduce_scatter(device: torch.device) -> None:
    """Verify FSDP2 native BF16 backward scaling via ``_configure_extra_parallel_reduce_scatter``.

    Covers 1D singleton (``ep_fsdp == 1``), 2D HSDP singleton
    (``ep_replicate == 2, ep_fsdp == 1``), and multi-rank (``ep_fsdp == 2``)
    ExtraParallel meshes on both CPU/Gloo and CUDA/NCCL.
    """
    rank = dist.get_rank()
    device_type = device.type
    mp_bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    ep_meshes = (
        (DeviceMesh(device_type, [[0, 1, 2, 3]], mesh_dim_names=("ep_fsdp", "ep"))["ep_fsdp"], 1),
        (
            DeviceMesh(device_type, [[[0, 1]], [[2, 3]]], mesh_dim_names=("ep_replicate", "ep_fsdp", "ep"))[
                ("ep_replicate", "ep_fsdp")
            ],
            1,
        ),
        (DeviceMesh(device_type, [[0, 1], [2, 3]], mesh_dim_names=("ep_fsdp", "ep"))["ep_fsdp"], 2),
    )
    for para_fsdp_mesh, expected_rs_size in ep_meshes:
        torch.manual_seed(99)
        mod = nn.Linear(8, 8, bias=False, device=device)
        fully_shard(mod, mesh=para_fsdp_mesh, mp_policy=mp_bf16)
        rs_size = torch_parallelize._fsdp_reduce_scatter_size(para_fsdp_mesh)
        assert rs_size == expected_rs_size
        torch_parallelize._configure_extra_parallel_reduce_scatter(mod, 4.0, reduce_scatter_size=rs_size)
        x = torch.ones(2, 8, device=device, dtype=torch.bfloat16) * float(rank + 1)
        (mod(x).sum()).backward()
        full_grad = mod.weight.grad.full_tensor().float()
        # On each rank r, d(sum(x @ W.T))/dW[i, j] = sum_b x[b, j] = 2 * (r + 1).
        # Summing over participating ranks in para_fsdp_mesh and dividing ONCE by 4.0:
        participating = para_fsdp_mesh.mesh.flatten().tolist()
        expected_val = sum(2.0 * (r + 1) for r in participating) / 4.0
        torch.testing.assert_close(
            full_grad,
            torch.full_like(full_grad, expected_val),
            rtol=2e-2,
            atol=2e-2,
        )
        del mod, x, full_grad
        gc.collect()
        if device_type != "cpu":
            dist.barrier(device_ids=[device.index])


def _run_transport_policy_gloo(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    original_get_node_id = reduce_scatter_module._get_node_id
    original_gather = dist.all_gather_object
    try:
        # Synthetic node identities isolate placement/consensus logic; all workers run locally.
        # Noncontiguous shard rows ensure rank arithmetic cannot substitute for actual groups.
        mesh = DeviceMesh("cpu", [[0, 2], [1, 3]], mesh_dim_names=("replica", "shard"))
        for identities, expected in (
            (["node-a", "node-b", "node-a", "node-b"], True),
            (["node-a", "node-b", "node-a", "node-c"], False),
            (["node-a", "node-b", "node-a", None], False),
        ):
            calls = []

            def recording_gather(output, value, *, group, calls=calls):
                calls.append(group)
                return original_gather(output, value, group=group)

            reduce_scatter_module._get_node_id = lambda identities=identities: identities[rank]
            dist.all_gather_object = recording_gather
            policy = ReduceScatterTransportPolicy()
            assert policy.can_use(mesh) is expected
            assert policy.can_use(mesh) is expected
            assert calls == [mesh.get_group("shard"), mesh.get_group("replica")]
            decisions = [None] * 4
            original_gather(decisions, policy.can_use(mesh))
            assert decisions == [expected] * 4

        dist.all_gather_object = original_gather
        _verify_extra_parallel_bf16_reduce_scatter(torch.device("cpu"))
    finally:
        reduce_scatter_module._get_node_id = original_get_node_id
        dist.all_gather_object = original_gather
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CI_CPU_4)
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_transport_policy_gloo_noncontiguous_hsdp_consensus(tmp_path):
    mp.spawn(_run_transport_policy_gloo, args=(str(tmp_path / "rendezvous"),), nprocs=_CI_CPU_4.nproc, join=True)


def _run_reduce_scatter_nccl() -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(get_device_type(), int(os.environ.get("LOCAL_RANK", rank)))
    shard_numel = 4096
    values = torch.arange(world_size * shard_numel, device=device, dtype=torch.float32)
    for dtype in (torch.bfloat16, torch.float16):
        input_tensor = (values.remainder(31) + rank * 0.25).to(dtype).float()
        for scale in (1.0, 1.0 / world_size, 1.0 / 3.0):
            reference = torch.empty(shard_numel, device=device, dtype=torch.float32)
            dist.reduce_scatter_tensor(reference, input_tensor, group=dist.group.WORLD, op=dist.ReduceOp.SUM)
            expected = reference.mul(scale)

            output = torch.empty(shard_numel, device=device, dtype=torch.float32)
            comm = FP32ReduceScatterWithLowPrecisionTransport(dtype, reduction_scale=scale)
            comm(output, input_tensor, dist.group.WORLD, dist.ReduceOp.SUM)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _run_fsdp2_optimizer_step() -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(get_device_type(), int(os.environ.get("LOCAL_RANK", rank)))
    mesh = init_device_mesh(get_device_type(), (world_size,), mesh_dim_names=("dp_shard",))

    class RecordingReduceScatter(FP32ReduceScatterWithLowPrecisionTransport):
        def __init__(self, transport_dtype, reduction_scale):
            super().__init__(transport_dtype, reduction_scale)
            self.calls = []

        def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
            self.calls.append((input_tensor.dtype, op))
            return super().__call__(output_tensor, input_tensor, group, op, async_op)

    for transport_dtype in (torch.bfloat16, torch.float16):
        for gradient_divide_factor in (float(world_size), 3.0):
            torch.manual_seed(1234)
            baseline = nn.Linear(32, 16, bias=False, device=device)
            custom = copy.deepcopy(baseline)
            baseline_policy = MixedPrecisionPolicy(param_dtype=transport_dtype, reduce_dtype=torch.float32)
            custom_policy = MixedPrecisionPolicy(param_dtype=transport_dtype, reduce_dtype=torch.float32)
            fully_shard(baseline, mesh=mesh, mp_policy=baseline_policy)
            fully_shard(custom, mesh=mesh, mp_policy=custom_policy)
            baseline.set_gradient_divide_factor(gradient_divide_factor)
            custom.set_gradient_divide_factor(1.0)
            custom.set_force_sum_reduction_for_comms(True)
            comm = RecordingReduceScatter(transport_dtype, 1.0 / gradient_divide_factor)
            custom.set_custom_reduce_scatter(comm)

            torch.manual_seed(9000 + rank)
            inputs = torch.randn(8, 32, device=device, dtype=transport_dtype)
            baseline(inputs).float().square().sum().backward()
            custom(inputs).float().square().sum().backward()

            baseline_grad = baseline.weight.grad.to_local()
            custom_grad = custom.weight.grad.to_local()
            assert baseline_grad.dtype == torch.float32
            assert custom_grad.dtype == torch.float32
            assert comm.calls
            assert all(dtype == torch.float32 for dtype, _ in comm.calls)
            assert all(op == dist.ReduceOp.SUM for _, op in comm.calls)
            torch.testing.assert_close(custom_grad, baseline_grad, rtol=5e-6, atol=5e-6)

            baseline_optim = torch.optim.SGD(baseline.parameters(), lr=1e-3)
            custom_optim = torch.optim.SGD(custom.parameters(), lr=1e-3)
            baseline_optim.step()
            custom_optim.step()
            assert torch.isfinite(custom.weight.to_local()).all()
            del baseline_optim, custom_optim, baseline_grad, custom_grad, inputs, comm, baseline, custom
            gc.collect()
            dist.barrier(device_ids=[device.index])

    baseline = nn.Linear(4, 1, bias=False, device=device)
    custom = copy.deepcopy(baseline)
    baseline_policy = MixedPrecisionPolicy(param_dtype=torch.float16, reduce_dtype=torch.float32)
    custom_policy = MixedPrecisionPolicy(param_dtype=torch.float16, reduce_dtype=torch.float32)
    fully_shard(baseline, mesh=mesh, mp_policy=baseline_policy)
    fully_shard(custom, mesh=mesh, mp_policy=custom_policy)
    custom.set_gradient_divide_factor(1.0)
    custom.set_force_sum_reduction_for_comms(True)
    comm = RecordingReduceScatter(torch.float16, 1.0 / world_size)
    custom.set_custom_reduce_scatter(comm)

    inputs = torch.full((1, 4), 65504.0, device=device, dtype=torch.float16)
    baseline(inputs).sum().backward()
    custom(inputs).sum().backward()
    baseline_grad = baseline.weight.grad.to_local()
    custom_grad = custom.weight.grad.to_local()
    assert torch.isfinite(custom_grad).all()
    torch.testing.assert_close(custom_grad, baseline_grad, rtol=0, atol=0)

    hsdp_mesh = init_device_mesh(
        get_device_type(),
        (2, 2),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    torch.manual_seed(5678)
    baseline = nn.Linear(32, 16, bias=False, device=device)
    custom = copy.deepcopy(baseline)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(baseline, mesh=hsdp_mesh, mp_policy=policy)
    fully_shard(custom, mesh=hsdp_mesh, mp_policy=policy)
    custom.set_gradient_divide_factor(1.0)
    custom.set_force_sum_reduction_for_comms(True)
    comm = RecordingReduceScatter(torch.bfloat16, 1.0 / world_size)
    custom.set_custom_reduce_scatter(comm)

    torch.manual_seed(12000 + rank)
    inputs = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
    baseline(inputs).float().square().sum().backward()
    all_reduce_dtypes = []
    original_all_reduce = dist.all_reduce

    def recording_all_reduce(tensor, *args, **kwargs):
        all_reduce_dtypes.append(tensor.dtype)
        return original_all_reduce(tensor, *args, **kwargs)

    dist.all_reduce = recording_all_reduce
    try:
        custom(inputs).float().square().sum().backward()
    finally:
        dist.all_reduce = original_all_reduce

    assert all_reduce_dtypes == [torch.float32]
    torch.testing.assert_close(custom.weight.grad.to_local(), baseline.weight.grad.to_local(), rtol=5e-6, atol=5e-6)
    _run_transport_policy_fsdp2_gradients(mesh, hsdp_mesh, device)


def _run_transport_policy_fsdp2_gradients(fsdp_mesh, hsdp_mesh, device):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    original_get_node_id = reduce_scatter_module._get_node_id
    original_comm_class = reduce_scatter_module.FP32ReduceScatterWithLowPrecisionTransport
    calls = []

    class RecordingReduceScatter(original_comm_class):
        def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
            calls.append((input_tensor.dtype, op))
            return super().__call__(output_tensor, input_tensor, group, op, async_op)

    boot_ids = [None] * world_size
    dist.all_gather_object(boot_ids, original_get_node_id())
    real_node_local = None not in boot_ids and len(set(boot_ids)) == 1
    # Synthetic identities exercise cross-node fallback on single-node GPU CI;
    # this verifies NCCL integration and gradient scaling, not multi-node performance.
    cases = (
        (fsdp_mesh, None, real_node_local),
        (fsdp_mesh, ["node-a"] * 4, True),
        (fsdp_mesh, ["node-a", "node-a", "node-b", "node-b"], False),
        (fsdp_mesh, ["node-a", "node-a", "node-a", None], False),
        (hsdp_mesh, ["node-a", "node-a", "node-b", "node-b"], True),
        (hsdp_mesh, ["node-a", "node-a", "node-b", "node-c"], False),
        (hsdp_mesh, ["node-a", "node-a", "node-b", None], False),
    )
    try:
        reduce_scatter_module.FP32ReduceScatterWithLowPrecisionTransport = RecordingReduceScatter
        for mesh, identities, expected in cases:
            reduce_scatter_module._get_node_id = (
                original_get_node_id if identities is None else lambda identities=identities: identities[rank]
            )
            topology_policy = ReduceScatterTransportPolicy()
            enabled = topology_policy.can_use(mesh)
            assert enabled is expected
            assert topology_policy.can_use(mesh) is expected
            decisions = [None] * world_size
            dist.all_gather_object(decisions, enabled)
            assert decisions == [expected] * world_size

            torch.manual_seed(137)
            baseline = nn.Linear(16, 8, bias=False, device=device)
            candidate = copy.deepcopy(baseline)
            mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            fully_shard(baseline, mesh=mesh, mp_policy=mp_policy)
            fully_shard(candidate, mesh=mesh, mp_policy=mp_policy)
            registered = register_fp32_reduce_scatter_with_low_precision_transport(
                candidate,
                transport_dtype=torch.bfloat16,
                reduction_scales={candidate: 1.0 / mesh.size()} if enabled else {},
            )
            assert registered == int(expected)

            torch.manual_seed(700 + rank)
            inputs = torch.randn(4, 16, device=device, dtype=torch.bfloat16)
            calls.clear()
            baseline(inputs).float().square().sum().backward()
            candidate(inputs).float().square().sum().backward()
            assert bool(calls) is expected
            assert all(dtype == torch.float32 and op == dist.ReduceOp.SUM for dtype, op in calls)
            baseline_grad = baseline.weight.grad.to_local()
            candidate_grad = candidate.weight.grad.to_local()
            assert baseline_grad.dtype == candidate_grad.dtype == torch.float32
            torch.testing.assert_close(candidate_grad, baseline_grad, rtol=5e-6, atol=5e-6)
            del baseline, candidate, baseline_grad, candidate_grad, inputs
            gc.collect()
            dist.barrier(device_ids=[device.index])
    finally:
        reduce_scatter_module._get_node_id = original_get_node_id
        reduce_scatter_module.FP32ReduceScatterWithLowPrecisionTransport = original_comm_class


def _run_extra_parallel_bf16_reduce_scatter_nccl() -> None:
    rank = dist.get_rank()
    device = torch.device(get_device_type(), int(os.environ.get("LOCAL_RANK", rank)))
    _verify_extra_parallel_bf16_reduce_scatter(device)


def _run_reduce_scatter_nccl_and_fsdp2_step() -> None:
    steps = [_run_reduce_scatter_nccl, _run_fsdp2_optimizer_step, _run_extra_parallel_bf16_reduce_scatter_nccl]
    if os.environ.get("VEOMNI_REVERSE_SCENARIOS") == "1":
        steps = list(reversed(steps))
    for step_fn in steps:
        step_fn()
        dist.barrier()


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_4)
@pytest.mark.skipif(not IS_CUDA_AVAILABLE, reason="requires four CUDA devices")
def test_reduce_scatter_fp32_accumulation_nccl():
    from ..tools.launch_utils import torchrun

    torchrun(_run_reduce_scatter_nccl_and_fsdp2_step, world_size=_CI_ACCELERATOR_4.nproc)


def _run_fsdp2_hccl_optimizer_step(replicas=1):
    class Linear(nn.Linear):
        @torch.no_grad()
        def init_weights(self):
            self.weight.to_local().fill_(0.125)

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    shard_size = world_size // replicas
    _init_parallel_state(dp_size=world_size, dp_replicate_size=replicas, dp_shard_size=shard_size, device_type="npu")
    precision = MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")

    def build(enabled, **kwargs):
        return torch_parallelize.build_parallelize_model(
            Linear(32, 16, bias=False, device="meta"),
            mixed_precision=precision,
            enable_gradient_checkpointing=False,
            low_precision_reduce_scatter_comm=enabled,
            init_device="meta",
            **kwargs,
        )

    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = f"npu:{local_rank}"
    # Defer (256 + 1) / 4 in the four-rank HSDP case so a BF16 cast loses precision.
    # Vary both microsteps by rank to expose missing replica reductions, and weight
    # rows to check shard ownership.
    inputs = torch.full((8, 32), 32.0 if rank == 0 else rank / 8, dtype=torch.bfloat16, device=device)
    loss_weights = torch.arange(1, shard_size + 1, dtype=torch.float32, device=device).repeat_interleave(
        16 // shard_size
    )

    def step(model):
        if replicas > 1:
            model.set_requires_all_reduce(False)
            (model(inputs).float() * loss_weights).sum().backward()
            model.set_requires_all_reduce(True)
            sync_inputs = torch.full_like(inputs, (rank + 1) / 8)
        else:
            sync_inputs = inputs
        (model(sync_inputs).float() * loss_weights).sum().backward()
        grad = model.weight.grad.to_local()
        assert grad.dtype == torch.float32
        mean = (256 + sum(range(1, world_size))) / world_size + ((world_size + 1) / 2 if replicas > 1 else 0)
        expected = torch.full_like(grad, mean * (rank % shard_size + 1))
        torch.testing.assert_close(grad, expected, rtol=0, atol=0)
        torch.optim.SGD(model.parameters(), lr=0.125).step()
        updated = model.weight.to_local()
        torch.testing.assert_close(updated, 0.125 - expected * 0.125, rtol=0, atol=0)
        return updated

    reference = step(build(False))
    for force_transport in (True, False):
        candidate = build(True, low_precision_reduce_scatter_min_bytes=0) if force_transport else build(True)
        with (
            mock.patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange,
            mock.patch.object(dist, "all_reduce", wraps=dist.all_reduce) as replica_reduce,
        ):
            updated = step(candidate)
        if replicas > 1:
            replica_reduce.assert_called_once()
            assert replica_reduce.call_args.args[0].dtype == torch.float32
            assert dist.get_world_size(replica_reduce.call_args.kwargs["group"]) == replicas
        if force_transport:
            assert exchange.call_count == (2 if replicas > 1 else 1)
            for call in exchange.call_args_list:
                assert call.args[1].dtype == torch.bfloat16
                assert dist.get_world_size(call.kwargs["group"]) == shard_size
        else:
            exchange.assert_not_called()
        torch.testing.assert_close(updated, reference, rtol=0, atol=0)


def _run_fsdp2_hccl_expert_optimizer_step():
    from ..utils.test_extra_parallel import ToyMoeAndEmbedModel

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    _init_parallel_state(
        dp_size=world_size,
        dp_shard_size=world_size,
        device_type="npu",
        extra_parallel_sizes=(2, 1),
        extra_parallel_names=("ep", "emb"),
        extra_parallel_placement_innermost=(False, False),
    )
    precision = MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32")

    def build(enabled, **kwargs):
        return torch_parallelize.build_parallelize_model(
            ToyMoeAndEmbedModel(),
            mixed_precision=precision,
            enable_gradient_checkpointing=False,
            low_precision_reduce_scatter_comm=enabled,
            init_device="meta",
            **kwargs,
        )

    baseline = build(False)
    fallback = build(True)
    candidate = build(True, low_precision_reduce_scatter_min_bytes=0)
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    inputs = torch.full((16,), (rank + 1) / 8, dtype=torch.bfloat16, device=f"npu:{local_rank}")
    factor = (rank + 1) / world_size
    (baseline(inputs).float() * factor).backward()
    with mock.patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange:
        (candidate(inputs).float() * factor).backward()
    group_sizes = {dist.get_world_size(call.kwargs["group"]) for call in exchange.call_args_list}
    assert group_sizes == {world_size, world_size // 2}
    assert all(call.args[1].dtype == torch.bfloat16 for call in exchange.call_args_list)
    with (
        mock.patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange,
        mock.patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as native,
    ):
        (fallback(inputs).float() * factor).backward()
    exchange.assert_not_called()
    assert {dist.get_world_size(call.kwargs["group"]) for call in native.call_args_list} == {
        world_size,
        world_size // 2,
    }
    assert all(call.args[1].dtype == torch.float32 for call in native.call_args_list)
    for model in (candidate, fallback):
        for actual, expected in zip(model.parameters(), baseline.parameters(), strict=True):
            torch.testing.assert_close(actual.grad.to_local(), expected.grad.to_local(), rtol=0, atol=0)
    for model in (baseline, candidate, fallback):
        torch.optim.SGD(model.parameters(), lr=0.125).step()
    for model in (candidate, fallback):
        for actual, expected in zip(model.parameters(), baseline.parameters(), strict=True):
            torch.testing.assert_close(actual.to_local(), expected.to_local(), rtol=0, atol=0)


@pytest.mark.launch_plan(provider=from_parameter("world_size"))
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires Ascend NPU devices")
@pytest.mark.parametrize(
    ("world_size", "case"),
    [(2, "dense"), (4, "ep2"), (4, "hsdp")],
    ids=["dense", "ep2", "hsdp"],
)
def test_reduce_scatter_fp32_accumulation_hccl(world_size, case):
    from ..tools.launch_utils import torchrun

    if device_utils.get_torch_device().device_count() < world_size:
        pytest.skip(f"requires {world_size} Ascend NPU devices")
    if case == "ep2":
        torchrun(_run_fsdp2_hccl_expert_optimizer_step, world_size=world_size)
    else:
        torchrun(_run_fsdp2_hccl_optimizer_step, world_size=world_size, replicas=2 if case == "hsdp" else 1)
