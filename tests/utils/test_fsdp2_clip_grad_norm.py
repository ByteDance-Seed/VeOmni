import importlib
from types import SimpleNamespace

import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.clip_grad_norm import (
    veomni_clip_grad_norm,
    veomni_omni_model_clip_grad_norm,
    veomni_omni_module_clip_grad_norm,
)
from veomni.distributed.fsdp2.clip_grad_norm import (
    _fsdp_grad_norm_reduce_groups,
    _local_pth_sum,
)
from veomni.distributed.fsdp2.clip_grad_norm import (
    clip_grad_norm as fsdp2_clip_grad_norm,
)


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


def _make_model_with_grads() -> tuple[torch.nn.Linear, list[torch.Tensor]]:
    model = torch.nn.Linear(2, 2)
    model(torch.ones(1, 2)).sum().backward()
    return model, [param.grad.detach().clone() for param in model.parameters()]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("max_norm", [0.0, -1.0, None])
@pytest.mark.parametrize("dp_mode", ["fsdp2", "ddp"])
def test_veomni_clip_grad_norm_disabled_skips_clip_and_preserves_grads(monkeypatch, max_norm, dp_mode):
    model, original_grads = _make_model_with_grads()
    ps = SimpleNamespace(dp_mode=dp_mode, sp_size=1, extra_parallel_only=False)
    monkeypatch.setattr("veomni.distributed.clip_grad_norm.get_parallel_state", lambda: ps)
    monkeypatch.setattr(_fsdp2_clip_grad_norm_mod, "get_parallel_state", lambda: ps)

    def fail_clip(*args, **kwargs):
        raise AssertionError("disabled grad clipping should not invoke clip_grad_norm_")

    monkeypatch.setattr("torch.nn.utils.clip_grad_norm_", fail_clip)

    grad_norm = veomni_clip_grad_norm(model, max_norm=max_norm)

    assert grad_norm == 0.0
    for param, original_grad in zip(model.parameters(), original_grads):
        torch.testing.assert_close(param.grad, original_grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("max_norm", [0.0, -1.0, None])
def test_veomni_clip_grad_norm_disabled_still_allreduces_ddp_sp_grads(monkeypatch, max_norm):
    model, original_grads = _make_model_with_grads()
    ps = SimpleNamespace(dp_mode="ddp", sp_size=2, extra_parallel_only=False)
    sync_calls: list[tuple[torch.nn.Module, object]] = []

    monkeypatch.setattr("veomni.distributed.clip_grad_norm.get_parallel_state", lambda: ps)
    monkeypatch.setattr(
        "veomni.distributed.clip_grad_norm._allreduce_ddp_sp_grads",
        lambda m, state: sync_calls.append((m, state)),
    )
    monkeypatch.setattr(
        "torch.nn.utils.clip_grad_norm_",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should skip clip_grad_norm_")),
    )

    grad_norm = veomni_clip_grad_norm(model, max_norm=max_norm)

    assert grad_norm == 0.0
    assert sync_calls == [(model, ps)]
    for param, original_grad in zip(model.parameters(), original_grads):
        torch.testing.assert_close(param.grad, original_grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("max_norm", [0.0, -1.0, None])
def test_fsdp2_clip_grad_norm_disabled_still_averages_extra_parallel_only_grads(monkeypatch, max_norm):
    model, original_grads = _make_model_with_grads()
    model._extra_parallel_param_groups = {"non_extra_parallel": list(model.parameters())}
    ps = SimpleNamespace(dp_mode="fsdp2", sp_size=1, extra_parallel_only=True)
    sync_calls: list[torch.nn.Module] = []

    monkeypatch.setattr(_fsdp2_clip_grad_norm_mod, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(
        _fsdp2_clip_grad_norm_mod,
        "_average_extra_parallel_only_replicated_grads",
        lambda m: sync_calls.append(m),
    )
    monkeypatch.setattr(
        _fsdp2_clip_grad_norm_mod,
        "extra_parallel_fsdp2_clip_grad_norm",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("should skip extra_parallel_fsdp2_clip_grad_norm")
        ),
    )
    monkeypatch.setattr(
        "torch.nn.utils.clip_grad_norm_",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should skip clip_grad_norm_")),
    )

    grad_norm = fsdp2_clip_grad_norm(model, max_norm=max_norm)

    assert grad_norm == 0.0
    assert sync_calls == [model]
    for param, original_grad in zip(model.parameters(), original_grads):
        torch.testing.assert_close(param.grad, original_grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("max_norm", [0.0, -1.0, None])
@pytest.mark.parametrize(
    ("dp_mode", "sp_size", "extra_parallel_only", "expected_sync"),
    [
        ("fsdp2", 1, False, None),
        ("ddp", 2, False, "ddp_sp"),
        ("fsdp2", 1, True, "extra_parallel_only"),
    ],
)
def test_veomni_omni_module_clip_grad_norm_disabled_preserves_required_sync(
    monkeypatch, max_norm, dp_mode, sp_size, extra_parallel_only, expected_sync
):
    model, original_grads = _make_model_with_grads()
    ps = SimpleNamespace(
        dp_mode=dp_mode,
        sp_size=sp_size,
        extra_parallel_only=extra_parallel_only,
        any_extra_parallel_enabled=False,
    )
    sync_calls: list[str] = []

    monkeypatch.setattr("veomni.distributed.clip_grad_norm.get_parallel_state", lambda: ps)
    monkeypatch.setattr(
        "veomni.distributed.clip_grad_norm._allreduce_ddp_sp_grads",
        lambda m, state: sync_calls.append("ddp_sp"),
    )
    monkeypatch.setattr(
        "veomni.distributed.clip_grad_norm._average_extra_parallel_only_replicated_grads",
        lambda m: sync_calls.append("extra_parallel_only"),
    )
    monkeypatch.setattr(
        "veomni.distributed.clip_grad_norm._fsdp2_reduce_group",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should skip norm reduction")),
    )

    grad_norm = veomni_omni_module_clip_grad_norm(model, max_norm=max_norm)

    assert grad_norm == 0.0
    assert sync_calls == ([expected_sync] if expected_sync is not None else [])
    for param, original_grad in zip(model.parameters(), original_grads):
        torch.testing.assert_close(param.grad, original_grad)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("max_norm", [0.0, -1.0, None])
def test_veomni_omni_model_clip_grad_norm_global_disabled_skips_norm_reduction(max_norm):
    calls: dict[str, list[float]] = {"a": [], "b": []}

    class _FakeRuntime:
        def __init__(self, name: str):
            self.name = name

        def clip_grad_norm(self, threshold: float) -> float:
            calls[self.name].append(threshold)
            return 0.0

    runtimes = {"a": _FakeRuntime("a"), "b": _FakeRuntime("b")}
    grad_norm = veomni_omni_model_clip_grad_norm(runtimes, max_grad_norm=max_norm, grad_clip_scope="global")

    assert grad_norm == 0.0
    assert calls == {"a": [0.0], "b": [0.0]}
