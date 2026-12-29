import importlib
from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.clip_grad_norm import veomni_clip_grad_norm, veomni_omni_module_clip_grad_norm
from veomni.distributed.fsdp2.clip_grad_norm import (
    _clip_grads_with_norm,
    _fsdp_grad_norm_reduce_groups,
    _local_pth_sum,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=1))


_fsdp2_clip_grad_norm_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")


def _parallel_state(
    *,
    dp_mode: str = "fsdp2",
    dp_replicate_enabled: bool = False,
    dp_shard_size: int = 1,
    dp_shard_sp_enabled: bool = False,
):
    return SimpleNamespace(
        dp_mode=dp_mode,
        dp_replicate_enabled=dp_replicate_enabled,
        dp_shard_size=dp_shard_size,
        dp_shard_sp_enabled=dp_shard_sp_enabled,
        dp_shard_group=object(),
        dp_shard_sp_group=object(),
        fsdp_group=object(),
    )


def test_fsdp_grad_norm_reduce_groups_use_fsdp_group_for_plain_fsdp2():
    ps = _parallel_state()

    assert _fsdp_grad_norm_reduce_groups(ps) == [("fsdp", ps.fsdp_group)]


def test_fsdp_grad_norm_reduce_groups_use_shard_group_for_hsdp():
    ps = _parallel_state(dp_replicate_enabled=True, dp_shard_size=4)

    assert _fsdp_grad_norm_reduce_groups(ps) == [("fsdp_shard", ps.dp_shard_group)]


def test_fsdp_grad_norm_reduce_groups_include_sp_for_hsdp_sp():
    ps = _parallel_state(dp_replicate_enabled=True, dp_shard_size=4, dp_shard_sp_enabled=True)

    assert _fsdp_grad_norm_reduce_groups(ps) == [("fsdp_shard_sp", ps.dp_shard_sp_group)]


def test_fsdp_grad_norm_reduce_groups_include_sp_for_replicated_sp_only_sharding():
    ps = _parallel_state(dp_replicate_enabled=True, dp_shard_size=1, dp_shard_sp_enabled=True)

    assert _fsdp_grad_norm_reduce_groups(ps) == [("fsdp_shard_sp", ps.dp_shard_sp_group)]


def test_fsdp_grad_norm_reduce_groups_skip_replicated_unsharded_fsdp2():
    ps = _parallel_state(dp_replicate_enabled=True, dp_shard_size=1)

    assert _fsdp_grad_norm_reduce_groups(ps) == []


def test_fsdp_grad_norm_reduce_groups_skip_non_fsdp2_modes():
    ps = _parallel_state(dp_mode="ddp")

    assert _fsdp_grad_norm_reduce_groups(ps) == []


def test_local_pth_sum_skips_missing_grads_and_accumulates_in_fp32():
    p1 = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    p2 = torch.nn.Parameter(torch.tensor([3.0]))
    p3 = torch.nn.Parameter(torch.tensor([5.0]))
    p1.grad = torch.tensor([3.0, 4.0])
    p2.grad = None
    p3.grad = torch.tensor([12.0])

    actual = _local_pth_sum([p1, p2, p3], p=2.0)

    assert actual.dtype == torch.float32
    assert torch.equal(actual.cpu(), torch.tensor(169.0))


def test_local_pth_sum_accumulates_bfloat16_gradients_in_fp32():
    p1 = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.bfloat16))
    p1.grad = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)
    p2.grad = torch.tensor([12.0], dtype=torch.bfloat16)

    actual = _local_pth_sum([p1, p2], p=2.0)

    assert actual.dtype == torch.float32
    assert torch.equal(actual.cpu(), torch.tensor(169.0))


def test_local_pth_sum_supports_float64_gradients():
    param = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    param.grad = torch.tensor([3.0, 4.0], dtype=torch.float64)

    actual = _local_pth_sum([param], p=2.0)

    assert actual.dtype == torch.float32
    assert torch.equal(actual.cpu(), torch.tensor(25.0))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.5])
def test_local_pth_sum_matches_previous_fp32_conversion(dtype, p):
    params = [
        torch.nn.Parameter(torch.zeros(4, dtype=dtype)),
        torch.nn.Parameter(torch.zeros(3, dtype=dtype)),
    ]
    params[0].grad = torch.tensor([0.25, -1.5, 2.0, -0.75], dtype=dtype)
    params[1].grad = torch.tensor([3.0, -0.5, 1.25], dtype=dtype)

    actual = _local_pth_sum(params, p)
    expected = sum(torch.linalg.vector_norm(param.grad.to(torch.float32), ord=p).pow(p) for param in params)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected.cpu())


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("clip_fn", [veomni_clip_grad_norm, veomni_omni_module_clip_grad_norm])
@pytest.mark.parametrize("max_norm", [0.0, -1.0, None])
@pytest.mark.parametrize(
    ("dp_mode", "sp_size", "extra_parallel_only", "expected_sync"),
    [
        ("fsdp2", 1, False, []),
        ("ddp", 2, False, ["ddp_sp"]),
        ("fsdp2", 1, True, ["extra_parallel_only"]),
    ],
)
def test_disabled_clip_grad_norm_skips_clip_and_preserves_grad_sync(
    monkeypatch, clip_fn, max_norm, dp_mode, sp_size, extra_parallel_only, expected_sync
):
    model = torch.nn.Linear(2, 2)
    model(torch.ones(1, 2)).sum().backward()
    original_grads = [param.grad.detach().clone() for param in model.parameters()]

    ps = SimpleNamespace(
        dp_mode=dp_mode, sp_size=sp_size, extra_parallel_only=extra_parallel_only, any_extra_parallel_enabled=False
    )
    sync_calls: list[str] = []

    def fail(*args, **kwargs):
        raise AssertionError("disabled grad clipping should skip norm reduction and clipping")

    monkeypatch.setattr("veomni.distributed.clip_grad_norm.get_parallel_state", lambda: ps)
    monkeypatch.setattr(_fsdp2_clip_grad_norm_mod, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(
        "veomni.distributed.clip_grad_norm._allreduce_ddp_sp_grads", lambda *_: sync_calls.append("ddp_sp")
    )
    monkeypatch.setattr(
        "veomni.distributed.clip_grad_norm._average_extra_parallel_only_replicated_grads",
        lambda *_: sync_calls.append("extra_parallel_only"),
    )
    monkeypatch.setattr(
        _fsdp2_clip_grad_norm_mod,
        "_average_extra_parallel_only_replicated_grads",
        lambda *_: sync_calls.append("extra_parallel_only"),
    )
    monkeypatch.setattr("torch.nn.utils.clip_grad_norm_", fail)
    monkeypatch.setattr("veomni.distributed.clip_grad_norm._fsdp2_reduce_group", fail)

    assert clip_fn(model, max_norm=max_norm) == 0.0
    assert sync_calls == expected_sync
    for param, original_grad in zip(model.parameters(), original_grads):
        torch.testing.assert_close(param.grad, original_grad)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_shards_use_one_external_global_clip_coefficient(dtype):
    # The supplied norm includes other ownership buckets/ranks. Recomputing a
    # local-only norm would produce a different update.
    params = [torch.nn.Parameter(torch.ones(2, dtype=dtype)), torch.nn.Parameter(torch.ones(1, dtype=dtype))]
    params[0].grad = torch.tensor([3.0, 4.0], dtype=dtype)
    params[1].grad = torch.tensor([12.0], dtype=dtype)
    norm = torch.tensor(26.0)
    expected = [p.grad.clone().mul_(torch.clamp(13.0 / (norm + 1e-6), max=1.0)) for p in params]
    _clip_grads_with_norm(params, 13.0, norm)
    for parameter, reference in zip(params, expected, strict=True):
        assert torch.equal(parameter.grad, reference)


@pytest.mark.parametrize(
    "settings",
    [
        {"cpu_offload_extra_parallel_names": ["ep"], "offload": True},
        {"cpu_offload_extra_parallel_names": ["ep"], "fsdp_mode": "ddp"},
        {"cpu_offload_extra_parallel_names": ["ple"]},
        {"cpu_offload_exclude_module_patterns": ["layers.0.experts"]},
    ],
)
def test_selective_expert_offload_rejects_incompatible_configuration(settings):
    from veomni.arguments.arguments_types import FSDPConfig

    with pytest.raises(ValueError):
        FSDPConfig(**settings)


def test_muon_rejects_only_trainable_selectively_offloaded_parameters(monkeypatch):
    from veomni.optim import optimizer as optimizer_module

    model = torch.nn.Linear(4, 4, bias=False)
    parameter = model.weight
    parameter._veomni_optimizer_compute_device = "npu"
    with pytest.raises(ValueError, match="DistributedMuon does not support selectively CPU-offloaded"):
        optimizer_module.build_optimizer(model, optimizer_type="muon")
    sentinel = object()
    monkeypatch.setattr(optimizer_module, "_build_muon_with_adamw", lambda *args, **kwargs: sentinel)
    parameter.requires_grad_(False)
    assert optimizer_module.build_optimizer(model, optimizer_type="muon") is sentinel


def test_adafactor_rejects_only_trainable_selectively_offloaded_parameters(monkeypatch):
    from veomni.optim import optimizer as optimizer_module

    model = torch.nn.Linear(4, 4, bias=True)
    parameter = model.weight
    parameter._veomni_optimizer_compute_device = "npu"
    with pytest.raises(ValueError, match="DistributedAdafactor does not support selectively CPU-offloaded"):
        optimizer_module.build_optimizer(model, optimizer_type="adafactor")
    sentinel = object()
    monkeypatch.setattr(optimizer_module, "DistributedAdafactor", lambda *args, **kwargs: sentinel)
    parameter.requires_grad_(False)
    assert optimizer_module.build_optimizer(model, optimizer_type="adafactor") is sentinel
