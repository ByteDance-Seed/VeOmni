"""Ensure error propagation follows the backend of the actual process group."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_capabilities
from tests.tools.launch_utils import spawn_with_rendezvous
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device
from veomni.utils.dist_utils import all_gather, all_reduce, any_rank_failed, raise_if_any_rank_failed


def _all_reduce_worker(rank, world_size, endpoint):
    """`all_reduce` and `all_gather` must follow the group backend and keep dtypes consistent.

    Checks:
    * CPU-only Gloo groups (`"gloo"` and `"cpu:gloo"`) allocate on CPU even when the
      host reports an accelerator via `get_device_type()`.
    * Non-tensor inputs default to `torch.float` across all ranks so mixed `int`/`float`
      inputs across ranks never mismatch tensor byte size.
    * Explicit `dtype=torch.int64` preserves integer reductions for `sum`/`max`/`min`
      and promotes to float for `op="mean"` (as does an integer `torch.Tensor`).
    * `all_gather` allocates its output on `tensor.device` rather than `get_device_type()`.
    """
    dist.init_process_group("cpu:gloo", store=endpoint.connect(), rank=rank, world_size=world_size)
    try:
        subgroup = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        with patch("veomni.utils.dist_utils.get_device_type", return_value="cuda"):
            # Default dtype is float: mixed int on rank 0 and float on rank 1 must match.
            mixed = 0 if rank == 0 else 1.5
            summed = all_reduce(mixed, op="sum")
            assert isinstance(summed, float) and summed == pytest.approx(1.5)
            assert all_reduce(mixed, op="max") == pytest.approx(1.5)
            assert all_reduce(mixed, op="min") == pytest.approx(0.0)
            assert all_reduce(mixed, op="mean") == pytest.approx(0.75)

            # Explicit subgroup and list reductions on CPU-only gloo group.
            assert all_reduce([rank + 1, rank + 2], op="sum", group=subgroup) == [
                pytest.approx(world_size * (world_size + 1) / 2),
                pytest.approx(world_size * (world_size + 1) / 2 + world_size),
            ]
            assert all_reduce([rank + 1], op="mean") == pytest.approx((world_size + 1) / 2)

            # Explicit int64 dtype preserves int for sum/max/min and yields float for mean.
            int_sum = all_reduce(rank + 1, op="sum", dtype=torch.int64)
            int_max = all_reduce(rank + 1, op="max", dtype=torch.int64)
            int_min = all_reduce(rank + 1, op="min", dtype=torch.int64)
            assert type(int_sum) is int and int_sum == world_size * (world_size + 1) // 2
            assert type(int_max) is int and int_max == world_size
            assert type(int_min) is int and int_min == 1

            int_mean = all_reduce(rank + 1, op="mean", dtype=torch.int64)
            assert isinstance(int_mean, float) and int_mean == pytest.approx((world_size + 1) / 2)

            # Integer torch.Tensor under op="mean" must not crash or mutate caller's tensor.
            caller_int_tensor = torch.tensor(rank + 1, dtype=torch.int64)
            tensor_mean = all_reduce(caller_int_tensor, op="mean")
            assert isinstance(tensor_mean, float) and tensor_mean == pytest.approx((world_size + 1) / 2)
            assert caller_int_tensor.item() == rank + 1

            # Tensor with requires_grad=True reduces cleanly without mutating or breaking autograd.
            grad_tensor = torch.tensor(float(rank + 1), requires_grad=True)
            assert all_reduce(grad_tensor, op="mean") == pytest.approx((world_size + 1) / 2)
            assert grad_tensor.item() == pytest.approx(float(rank + 1))

            # all_gather follows tensor.device on a Gloo group even when host reports cuda.
            gathered = all_gather(torch.tensor([rank + 1], dtype=torch.int64), world_size=world_size)
            assert gathered.device.type == "cpu"
            assert gathered.tolist() == [1, 2]
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_all_reduce_follows_the_group_backend_and_handles_explicit_dtype():
    spawn_with_rendezvous(_all_reduce_worker, args=(2,), nprocs=2)


def _default_gloo_worker(rank, world_size, endpoint):
    """Check failure propagation uses CPU for default and explicit Gloo groups."""
    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=world_size)
    try:
        # A host may also expose CUDA/NPU devices while the default group is
        # Gloo; selecting a device from hardware availability would be wrong.
        with patch("veomni.utils.dist_utils.get_device_type", return_value="cuda"):
            assert any_rank_failed(rank == 0)
            assert not any_rank_failed(False)
            expected = ValueError if rank == 0 else RuntimeError
            message = "rank 0" if rank == 0 else "checking a distributed action"
            with pytest.raises(expected, match=message):
                raise_if_any_rank_failed(ValueError("rank 0") if rank == 0 else None, "checking a distributed action")
            group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
            assert any_rank_failed(rank == 1, group=group)
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
def test_default_gloo_group_uses_cpu_even_when_accelerator_is_available():
    spawn_with_rendezvous(_default_gloo_worker, args=(2,), nprocs=2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_any_rank_failed_without_process_group():
    assert any_rank_failed(True)
    assert not any_rank_failed(False)


def _accelerator_group_worker(rank, world_size, endpoint):
    """Check failure propagation uses the assigned accelerator backend."""
    device = get_torch_device()
    device.set_device(rank)
    backend = get_dist_comm_backend()
    dist.init_process_group(backend, store=endpoint.connect(), rank=rank, world_size=world_size)
    try:
        assert dist.get_backend() == backend
        assert any_rank_failed(rank == 0)
        assert not any_rank_failed(False)
    finally:
        dist.destroy_process_group()


def _require_two_accelerators():
    """Allow optional local skips, but fail when accelerator CI is misconfigured."""
    capabilities = runner_capabilities() if os.environ.get("VEOMNI_CI_CAPABILITIES") else None
    assigned = capabilities is not None and capabilities.backend != "cpu"
    device_type = get_device_type()
    if device_type == "cpu" or not get_torch_device().is_available() or get_torch_device().device_count() < 2:
        if assigned:
            pytest.fail("Assigned accelerator runtime must provide two usable devices")
        pytest.skip("Requires two accelerator devices")
    if assigned and device_type != capabilities.backend:
        pytest.fail("Assigned accelerator backend does not match the runtime")


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="accelerator"))
def test_default_accelerator_group_failure_propagation():
    _require_two_accelerators()
    spawn_with_rendezvous(_accelerator_group_worker, args=(2,), nprocs=2)
