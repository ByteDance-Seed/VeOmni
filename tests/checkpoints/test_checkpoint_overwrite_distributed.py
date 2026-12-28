"""Two-rank fault injection for checkpoint overwrite coordination."""

import json
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from veomni.checkpoint import layout
from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer


class RecordingFuture:
    def __init__(self, fail):
        self.fail = fail
        self.called = False

    def result(self):
        self.called = True
        if self.fail:
            raise RuntimeError("injected async future failure")


def worker(rank, init_file, root, scenario):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=25)
    )
    future = RecordingFuture(scenario == "future_failure" and rank == 1)
    error = None
    try:
        target = str(Path(root) / "model" / "ckpt")
        if scenario == "different_targets" and rank == 1:
            target = str(Path(root) / "other" / "ckpt")
        no_future = scenario in ("sidecar_failure", "sidecar_sync_failure", "writer_failure", "real_async")
        DistributedCheckpointer._save_futures = {} if no_future else {"ckpt": future}
        DistributedCheckpointer._save_targets = {} if no_future else {"ckpt": target}
        DistributedCheckpointer._async_process_groups = {} if scenario == "real_async" else {"ckpt": None}
        try:
            if scenario == "real_async":
                torch.manual_seed(31)
                model = torch.nn.Linear(4, 4)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                for parameter in model.parameters():
                    parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                DistributedCheckpointer.save(
                    root,
                    {"model": model, "optimizer": optimizer},
                    save_async=True,
                    global_steps=5,
                    parallel_state=SimpleNamespace(dp_mode="ddp"),
                )
                step = Path(root) / "global_step_5"
                assert Path(layout.weights_dir(str(step))).is_dir()
                assert Path(layout.optimizer_dir(str(step))).is_dir()
                if rank == 0:
                    layout.write_manifest(str(step), global_step=5, world_size=2)
                dist.barrier()
                DistributedCheckpointer.wait_for_pending_save()
                dist.barrier()
                assert layout.checkpoint_is_complete(str(step))
            elif scenario == "writer_failure":

                def writer(path):
                    if rank == 1:
                        raise RuntimeError("injected writer failure")
                    return object()

                with (
                    patch("veomni.checkpoint.dcp_checkpointer._file_mode_for_checkpoint", return_value=False),
                    patch("veomni.checkpoint.dcp_checkpointer.ModelState", return_value=object()),
                    patch.object(DistributedCheckpointer, "_save_extra_state"),
                    patch.object(DistributedCheckpointer, "_create_storage_writer", side_effect=writer),
                ):
                    DistributedCheckpointer.save(
                        root, {"model": object(), "optimizer": object()}, save_async=True, global_steps=5
                    )
            elif scenario in ("sidecar_failure", "sidecar_sync_failure"):

                def sidecar(**kwargs):
                    if rank == 1:
                        raise RuntimeError("injected sidecar failure")

                with (
                    patch("veomni.checkpoint.dcp_checkpointer._file_mode_for_checkpoint", return_value=False),
                    patch.object(DistributedCheckpointer, "_save_extra_state", side_effect=sidecar),
                ):
                    DistributedCheckpointer.save(
                        root,
                        {"model": object(), "optimizer": object()},
                        save_async=scenario == "sidecar_failure",
                        global_steps=5,
                    )
            else:
                DistributedCheckpointer._drain_overlapping_saves(str(Path(root) / "model"))
        except BaseException as exc:  # test captures coordinated failure on both ranks
            error = f"{type(exc).__name__}: {exc}"
        (Path(root) / f"{scenario}-rank{rank}.json").write_text(
            json.dumps({"error": error, "future_called": future.called})
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "scenario",
    [
        "same_target",
        "different_targets",
        "future_failure",
        "sidecar_failure",
        "sidecar_sync_failure",
        "writer_failure",
        "real_async",
    ],
)
def test_two_rank_checkpoint_coordination(tmp_path, scenario):
    init_file = tmp_path / "gloo-init"
    context = mp.spawn(worker, args=(str(init_file), str(tmp_path), scenario), nprocs=2, join=False)
    deadline = time.monotonic() + 45
    try:
        while time.monotonic() < deadline:
            if context.join(timeout=1):
                break
        else:
            pytest.fail("checkpoint coordination hung")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    rows = [json.loads((tmp_path / f"{scenario}-rank{rank}.json").read_text()) for rank in range(2)]
    if scenario == "same_target":
        assert all(row["error"] is None and row["future_called"] for row in rows)
    elif scenario == "real_async":
        assert all(row["error"] is None for row in rows)
    else:
        assert all(row["error"] is not None for row in rows)
        if scenario == "different_targets":
            assert not any(row["future_called"] for row in rows)
