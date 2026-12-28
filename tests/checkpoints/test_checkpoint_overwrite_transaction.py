"""Regression tests for interrupted same-step DCP rewrites."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.checkpoint import layout
from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer, _promote_staged_checkpoint
from veomni.models.checkpoint.manager import ModelCheckpointManager
from veomni.trainer.callbacks.global_state_callback import GlobalStateCallback
from veomni.utils.checkpoint_utils import _validate_dcp_checkpoint_entry


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def complete_step(root):
    root.mkdir(parents=True)
    for directory in (layout.weights_dir(str(root)), layout.optimizer_dir(str(root))):
        path = Path(directory)
        path.mkdir(parents=True)
        (path / ".metadata").write_text("old")
    layout.write_manifest(str(root), global_step=5, world_size=1)
    assert layout.checkpoint_is_complete(str(root))


def test_rewrite_cannot_pair_new_dcp_with_old_cursor(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    drained = []
    monkeypatch.setattr(DistributedCheckpointer, "_drain_overlapping_saves", lambda path: drained.append(path))
    DistributedCheckpointer._remove_dcp_markers(str(root), "")
    assert drained == [layout.model_dir(str(root))]
    # Simulate DCP succeeding followed by a crash before the trainer cursor.
    for directory in (layout.weights_dir(str(root)), layout.optimizer_dir(str(root))):
        (Path(directory) / ".metadata").write_text("new")
    assert not layout.checkpoint_is_complete(str(root))
    # A successful new cursor/manifest commits the complete pair.
    layout.write_manifest(str(root), global_step=5, world_size=1)
    assert layout.checkpoint_is_complete(str(root))


def test_staged_promotion_keeps_rewrite_incomplete_until_new_cursor(tmp_path):
    root = tmp_path / "global_step_5"
    complete_step(root)
    stage = tmp_path / "stage"
    for name in ("ckpt", "optimizer"):
        (stage / name).mkdir(parents=True)
        (stage / name / ".metadata").write_text("new")
    _promote_staged_checkpoint(str(stage), layout.model_dir(str(root)), step_root=str(root))
    assert not layout.checkpoint_is_complete(str(root))
    layout.write_manifest(str(root), global_step=5, world_size=1)
    assert layout.checkpoint_is_complete(str(root))


def test_failed_staged_drain_keeps_existing_checkpoint_and_removes_stage(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "shard").write_text("candidate")
    monkeypatch.setattr(
        DistributedCheckpointer, "_drain_overlapping_saves", Mock(side_effect=RuntimeError("injected"))
    )
    with pytest.raises(RuntimeError, match="injected"):
        _promote_staged_checkpoint(str(stage), layout.model_dir(str(root)), step_root=str(root))
    assert layout.checkpoint_is_complete(str(root))
    assert not stage.exists()


def test_pending_async_writer_finishes_before_old_markers_are_removed(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    marker = Path(layout.weights_dir(str(root))) / ".metadata"
    future = Mock()
    future.result.side_effect = lambda: marker.write_text("late old marker")
    monkeypatch.setattr(DistributedCheckpointer, "_save_futures", {"ckpt": future})
    monkeypatch.setattr(DistributedCheckpointer, "_save_targets", {"ckpt": layout.weights_dir(str(root))})
    monkeypatch.setattr(DistributedCheckpointer, "_async_process_groups", {})
    DistributedCheckpointer._remove_dcp_markers(str(root), "")
    future.result.assert_called_once_with()
    assert not marker.exists()
    assert layout.overwrite_in_progress(str(root))


def test_unrelated_step_async_writer_is_not_drained(tmp_path, monkeypatch):
    old = tmp_path / "global_step_4"
    root = tmp_path / "global_step_5"
    complete_step(old)
    complete_step(root)
    future = Mock()
    monkeypatch.setattr(DistributedCheckpointer, "_save_futures", {"optimizer": future})
    monkeypatch.setattr(DistributedCheckpointer, "_save_targets", {"optimizer": layout.optimizer_dir(str(old))})
    DistributedCheckpointer._remove_dcp_markers(str(root), "")
    future.result.assert_not_called()
    assert DistributedCheckpointer._save_futures["optimizer"] is future


@pytest.mark.parametrize("alias_mode", ["slot", "root", "shared_slot"])
def test_overlapping_async_writer_drains_across_symlink_aliases(tmp_path, monkeypatch, alias_mode):
    model_root = tmp_path / "model"
    model_root.mkdir()
    (model_root / "ckpt").mkdir()
    target = model_root / "ckpt"
    if alias_mode == "slot":
        target.rmdir()
        shared = tmp_path / "external"
        shared.mkdir()
        target.symlink_to(shared, target_is_directory=True)
    elif alias_mode == "root":
        alias = tmp_path / "model_alias"
        alias.symlink_to(model_root, target_is_directory=True)
        target = alias / "ckpt"
    else:
        target.rmdir()
        shared = tmp_path / "external"
        shared.mkdir()
        (model_root / "ckpt").symlink_to(shared, target_is_directory=True)
        other = tmp_path / "other"
        other.mkdir()
        (other / "ckpt").symlink_to(shared, target_is_directory=True)
        target = other / "ckpt"
    future = Mock()
    monkeypatch.setattr(DistributedCheckpointer, "_save_futures", {"ckpt": future})
    monkeypatch.setattr(DistributedCheckpointer, "_save_targets", {"ckpt": str(target)})
    monkeypatch.setattr(DistributedCheckpointer, "_async_process_groups", {})
    DistributedCheckpointer._drain_overlapping_saves(str(model_root))
    future.result.assert_called_once_with()


@pytest.mark.parametrize("staged", [False, True])
def test_rewriting_legacy_step_blocks_resume_until_new_cursor(tmp_path, staged):
    root = tmp_path / "global_step_5"
    root.mkdir()
    (root / ".metadata").write_text("legacy")
    (root / "extra_state_rank_0.pt").write_text("old cursor")
    if staged:
        stage = tmp_path / "stage"
        for name in ("ckpt", "optimizer"):
            (stage / name).mkdir(parents=True)
            (stage / name / ".metadata").write_text("new")
        _promote_staged_checkpoint(str(stage), layout.model_dir(str(root)), step_root=str(root))
    else:
        DistributedCheckpointer._remove_dcp_markers(str(root), "")
        for directory in (layout.weights_dir(str(root)), layout.optimizer_dir(str(root))):
            path = Path(directory)
            path.mkdir(parents=True)
            (path / ".metadata").write_text("new")
    assert layout.overwrite_in_progress(str(root))
    assert not layout.checkpoint_is_complete(str(root))
    assert _validate_dcp_checkpoint_entry(str(tmp_path), root.name) is None
    layout.write_manifest(str(root), global_step=5, world_size=1)
    assert layout.checkpoint_is_complete(str(root))


def test_legacy_named_module_cursor_is_protected_during_rewrite(tmp_path):
    root = tmp_path / "global_step_5"
    (root / "policy").mkdir(parents=True)
    (root / "policy" / ".metadata").write_text("legacy policy")
    (root / "trainer_state_rank_0.pt").write_text("old cursor")
    DistributedCheckpointer._remove_dcp_markers(str(root), "policy")
    assert layout.overwrite_in_progress(str(root))
    assert _validate_dcp_checkpoint_entry(str(tmp_path), root.name) is None


def test_cursor_only_rewrite_failure_blocks_auto_and_explicit_resume(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    layout.write_manifest(str(root), global_step=5, world_size=1, model_state=False)
    checkpoint = SimpleNamespace(save_path=str(tmp_path), load_path=str(root))
    trainer = SimpleNamespace(
        args=SimpleNamespace(train=SimpleNamespace(checkpoint=checkpoint, world_size=1, global_rank=0))
    )
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    monkeypatch.setattr(callback, "state_dict", Mock(side_effect=RuntimeError("injected cursor failure")))
    with pytest.raises(RuntimeError, match="injected cursor failure"):
        callback.save_global_state(SimpleNamespace(global_step=5))
    assert layout.overwrite_in_progress(str(root))
    assert not layout.checkpoint_is_complete(str(root))
    callback._read_current = Mock()
    with pytest.raises(RuntimeError, match="in progress"):
        callback.load_global_state()
    callback._read_current.assert_not_called()


@pytest.mark.parametrize("module", ["", "policy"])
def test_async_save_publishes_slot_directories_before_manifest(tmp_path, monkeypatch, module):
    root = tmp_path / "global_step_5"
    monkeypatch.setattr(DistributedCheckpointer, "_save_futures", {})
    monkeypatch.setattr(DistributedCheckpointer, "_save_targets", {})
    monkeypatch.setattr("veomni.checkpoint.dcp_checkpointer.ModelState", lambda *args, **kwargs: object())
    monkeypatch.setattr("veomni.checkpoint.dcp_checkpointer.OptimizerState", lambda *args, **kwargs: object())
    monkeypatch.setattr(DistributedCheckpointer, "_save_extra_state", lambda **kwargs: None)
    monkeypatch.setattr(DistributedCheckpointer, "_create_storage_writer", lambda path: SimpleNamespace(path=path))

    def save_slot(**kwargs):
        if kwargs["slot"] == "ckpt":
            (Path(kwargs["storage_writer"].path) / ".metadata").write_text("model done")

    monkeypatch.setattr(DistributedCheckpointer, "execute_save", save_slot)
    DistributedCheckpointer.save(
        str(tmp_path), {"model": object(), "optimizer": object()}, save_async=True, global_steps=5, module=module
    )
    layout.write_manifest(str(root), global_step=5, world_size=1)
    assert Path(layout.optimizer_dir(str(root), module)).is_dir()
    assert not layout.checkpoint_is_complete(str(root))


def test_explicit_full_resume_rejects_in_progress_overwrite(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    # DCP has published the new markers, but the trainer state is still old.
    (root / ".veomni_checkpoint_in_progress").touch()
    manager = ModelCheckpointManager.__new__(ModelCheckpointManager)
    manager.config = SimpleNamespace(load_path=str(root))
    manager.runtime = SimpleNamespace(model=object(), optimizer=object(), lr_scheduler=None)
    manager.checkpointer = SimpleNamespace(wait_for_pending_save=Mock(), load=Mock())
    monkeypatch.setattr(manager, "_checkpointer_kwargs", lambda: {})
    monkeypatch.setattr(manager, "_load_extra_state", lambda state: None)
    monkeypatch.setattr("veomni.models.checkpoint.manager.dist.barrier", lambda: None)
    with pytest.raises(RuntimeError, match="incomplete|in progress"):
        manager.load()
    manager.checkpointer.load.assert_not_called()


def test_explicit_full_resume_rejects_manifest_with_pending_dcp(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    (Path(layout.optimizer_dir(str(root))) / ".metadata").unlink()
    manager = ModelCheckpointManager.__new__(ModelCheckpointManager)
    manager.config = SimpleNamespace(load_path=str(root))
    manager.runtime = SimpleNamespace(model=object(), optimizer=object(), lr_scheduler=None)
    manager.checkpointer = SimpleNamespace(wait_for_pending_save=Mock(), load=Mock())
    monkeypatch.setattr(manager, "_checkpointer_kwargs", lambda: {})
    monkeypatch.setattr(manager, "_load_extra_state", lambda state: None)
    monkeypatch.setattr("veomni.models.checkpoint.manager.dist.barrier", lambda: None)
    with pytest.raises(RuntimeError, match="incomplete"):
        manager.load()
    manager.checkpointer.load.assert_not_called()


def test_in_progress_marker_prevents_legacy_discovery_fallback(tmp_path):
    root = tmp_path / "global_step_5"
    root.mkdir()
    (root / ".metadata").write_text("legacy")
    (root / layout.OVERWRITE_IN_PROGRESS_FILENAME).touch()
    assert _validate_dcp_checkpoint_entry(str(tmp_path), root.name) is None


def test_explicit_full_resume_rejects_invalid_existing_manifest(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    Path(layout.manifest_path(str(root))).write_text("{broken json")
    manager = ModelCheckpointManager.__new__(ModelCheckpointManager)
    manager.config = SimpleNamespace(load_path=str(root))
    manager.runtime = SimpleNamespace(model=object(), optimizer=object(), lr_scheduler=None)
    manager.checkpointer = SimpleNamespace(wait_for_pending_save=Mock(), load=Mock())
    monkeypatch.setattr(manager, "_checkpointer_kwargs", lambda: {})
    monkeypatch.setattr(manager, "_load_extra_state", lambda state: None)
    monkeypatch.setattr("veomni.models.checkpoint.manager.dist.barrier", lambda: None)
    with pytest.raises(RuntimeError, match="incomplete"):
        manager.load()
    manager.checkpointer.load.assert_not_called()


def test_failed_manifest_commit_leaves_rewrite_incomplete(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    complete_step(root)
    layout.mark_step_rewrite(str(root))
    monkeypatch.setattr(layout.os, "replace", Mock(side_effect=OSError("injected rename failure")))
    with pytest.raises(OSError, match="injected"):
        layout.write_manifest(str(root), global_step=5, world_size=1)
    assert layout.overwrite_in_progress(str(root))
    assert not layout.checkpoint_is_complete(str(root))


def test_explicit_legacy_resume_without_manifest_remains_supported(tmp_path, monkeypatch):
    root = tmp_path / "global_step_5"
    root.mkdir()
    (root / ".metadata").write_text("legacy")
    manager = ModelCheckpointManager.__new__(ModelCheckpointManager)
    manager.config = SimpleNamespace(load_path=str(root))
    manager.runtime = SimpleNamespace(model=object(), optimizer=object(), lr_scheduler=None)
    manager.checkpointer = SimpleNamespace(wait_for_pending_save=Mock(), load=Mock())
    monkeypatch.setattr(manager, "_checkpointer_kwargs", lambda: {})
    monkeypatch.setattr(manager, "_load_extra_state", lambda state: None)
    monkeypatch.setattr("veomni.models.checkpoint.manager.dist.barrier", lambda: None)
    manager.load()
    manager.checkpointer.load.assert_called_once()
