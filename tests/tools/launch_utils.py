# tests/utils.py
import os
import signal
import subprocess

import psutil
import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_capabilities
from scripts.ci.accelerator.pytest_plugin import validate_launch
from scripts.ci.accelerator.runtime.ports import find_free_port as find_free_port
from scripts.ci.accelerator.runtime.ports import rendezvous_endpoint
from veomni.utils.device import get_device_type, get_dist_comm_backend, get_torch_device


def musa_launch_plan(context):
    return LaunchSpec(device="accelerator" if context.capabilities.backend == "musa" else "cpu")


def require_musa():
    """Skip locally without MUSA, but fail a misconfigured MUSA worker."""
    if get_device_type() == "musa" and get_torch_device().is_available():
        return
    if os.getenv("VEOMNI_CI_CAPABILITIES") and runner_capabilities().backend == "musa":
        pytest.fail("MUSA worker requires a visible device")
    pytest.skip("Requires a MUSA device")


def _collect_process_tree(root_pid: int) -> tuple[list[psutil.Process], set[int]]:
    """Return all live processes and process-group IDs in the tree rooted at ``root_pid``."""
    procs: list[psutil.Process] = []
    pgids: set[int] = set()
    try:
        pgids.add(os.getpgid(root_pid))
    except ProcessLookupError:
        pass
    try:
        root = psutil.Process(root_pid)
        procs.append(root)
        for child in root.children(recursive=True):
            procs.append(child)
            try:
                pgids.add(os.getpgid(child.pid))
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
    except psutil.NoSuchProcess:
        pass
    return procs, pgids


def _signal_process_groups(pgids: set[int], sig: int) -> None:
    """Send ``sig`` to every process group in ``pgids``, ignoring already-exited groups."""
    for pgid in pgids:
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass


def run_bounded_process_group(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 180.0,
    grace_timeout: float = 35.0,
) -> None:
    """Run ``command`` in a new session and terminate the launcher + worker groups on timeout.

    ``torchrun`` spawns each worker in its own session (``start_new_session=True``), so
    killing only ``process.pid``'s process group before ``torchrun``'s 30s shutdown window
    completes can orphan ``SIGTERM``-ignoring workers. We snapshot all descendant worker
    process groups before signaling, give ``torchrun`` ``grace_timeout`` (>= 30s by default)
    to finish its own shutdown, and then send ``SIGKILL`` to every recorded process group.
    """
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        return_code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        procs, pgids = _collect_process_tree(process.pid)
        _signal_process_groups(pgids, signal.SIGTERM)
        try:
            process.wait(timeout=grace_timeout)
        except subprocess.TimeoutExpired:
            more_procs, more_pgids = _collect_process_tree(process.pid)
            procs.extend(more_procs)
            pgids.update(more_pgids)
        finally:
            launcher_pgid = os.getpgid(process.pid) if process.poll() is None else None
            worker_pgids = {pgid for pgid in pgids if pgid != launcher_pgid}
            worker_procs = [proc for proc in procs if proc.pid != process.pid]
            # Kill descendant worker groups first so the still-alive torchrun
            # launcher can reap its direct children before exiting itself.
            _signal_process_groups(worker_pgids, signal.SIGKILL)
            for proc in worker_procs:
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(worker_procs, timeout=5.0)
            _signal_process_groups(pgids, signal.SIGKILL)
            if process.poll() is None:
                process.kill()
            process.wait()
        raise

    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def spawn_with_rendezvous(func, args=(), *, nprocs):
    """Append a live rendezvous endpoint to each spawned worker's arguments.

    Once spawn returns its context, join or terminate its workers before
    closing the server, including on parent interruption. Startup failures
    before mp.spawn returns still rely on CI's enclosing process-scope cleanup.
    """
    with rendezvous_endpoint() as endpoint:
        context = mp.spawn(func, args=(*args, endpoint), nprocs=nprocs, join=False)
        try:
            while not context.join():
                pass
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
            for process in context.processes:
                process.join(timeout=5)
            for process in context.processes:
                if process.is_alive():
                    process.kill()
                process.join(timeout=5)


def _dist_worker_entry(rank, world_size, func, args, kwargs, endpoint):
    os.environ["MASTER_ADDR"] = endpoint.host
    os.environ["MASTER_PORT"] = str(endpoint.port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    if (
        get_device_type() != "cpu"
        and get_torch_device().is_available()
        and get_torch_device().device_count() >= world_size
    ):
        backend = get_dist_comm_backend()
        get_torch_device().set_device(rank)
    else:
        backend = "gloo"

    try:
        dist.init_process_group(backend=backend, store=endpoint.connect(), rank=rank, world_size=world_size)
        func(*args, **kwargs)
    except Exception as e:
        raise e
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def torchrun(func, world_size: int = 4, *args, **kwargs):
    validate_launch(world_size, record=False)
    if (
        get_device_type() != "cpu"
        and get_torch_device().is_available()
        and get_torch_device().device_count() < world_size
    ):
        pytest.skip(f"Requires {world_size} {get_device_type()} devices")

    spawn_with_rendezvous(_dist_worker_entry, args=(world_size, func, args, kwargs), nprocs=world_size)
