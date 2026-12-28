"""
Unit tests for veomni/utils/save_safetensor_utils.py

Covers get_model_save_state and _save_hf_safetensor_distributed,
focusing on the fqn_to_index_mapping filtering fix.

All tests run on CPU without distributed init.

Usage:
    python tests/utils/test_save_safetensor_utils.py -v
"""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _legacy_hf_failure_worker(rank, endpoint):
    from veomni.utils import dist_utils, save_safetensor_utils

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        with (
            patch.object(dist_utils, "get_device_type", return_value="npu"),
            patch.object(save_safetensor_utils, "synchronize"),
            patch.object(save_safetensor_utils, "should_use_distributed_hf_safetensor_save", return_value=False),
            patch.object(
                save_safetensor_utils, "_save_hf_safetensor_legacy", side_effect=OSError("injected I/O failure")
            ),
        ):
            expected = OSError if rank == 0 else RuntimeError
            with pytest.raises(expected, match="injected I/O failure|failed on another rank"):
                save_safetensor_utils.save_hf_safetensor(is_rank_0=rank == 0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
def test_legacy_hf_export_failure_reaches_all_ranks():
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_legacy_hf_failure_worker, nprocs=2)


def _hf_export_preflight_failure_worker(rank, directory, phase, endpoint):
    from veomni.checkpoint import row_crop
    from veomni.utils import save_safetensor_utils

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        error = ValueError("injected export preflight failure") if rank == 1 else None
        with (
            patch.object(save_safetensor_utils, "get_model_save_state", return_value={"weight": torch.ones(2)}),
            patch.object(
                row_crop, "checkpoint_row_counts", side_effect=error if phase == "metadata" else None, return_value={}
            ),
            patch(
                "torch.distributed.checkpoint.HuggingFaceStorageWriter",
                side_effect=error if phase == "writer" else None,
            ),
            patch.object(save_safetensor_utils.dcp, "save") as save,
        ):
            expected = ValueError if rank == 1 else RuntimeError
            with pytest.raises(expected, match="injected export preflight failure|failed on another rank"):
                save_safetensor_utils._save_hf_safetensor_distributed(None, directory, None, None)
            save.assert_not_called()
        value = torch.ones(1)
        dist.all_reduce(value)
        assert value.item() == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
@pytest.mark.parametrize("phase", ["metadata", "writer"])
def test_hf_export_preflight_failure_reaches_all_ranks(tmp_path, phase):
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_hf_export_preflight_failure_worker, args=(str(tmp_path), phase), nprocs=2)


def _hf_export_assets_failure_worker(rank, directory, endpoint):
    from veomni.checkpoint import row_crop
    from veomni.utils import save_safetensor_utils

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        with (
            patch.object(save_safetensor_utils, "get_model_save_state", return_value={"weight": torch.ones(2)}),
            patch.object(row_crop, "checkpoint_row_counts", return_value={}),
            patch.object(save_safetensor_utils.dcp, "save"),
            patch.object(save_safetensor_utils, "save_model_assets", side_effect=OSError("injected asset failure")),
        ):
            expected = OSError if rank == 0 else RuntimeError
            with pytest.raises(expected, match="injected asset failure|failed on another rank"):
                save_safetensor_utils._save_hf_safetensor_distributed(None, directory, None, [object()])
        value = torch.ones(1)
        dist.all_reduce(value)
        assert value.item() == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
def test_hf_export_asset_failure_reaches_all_ranks(tmp_path):
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_hf_export_assets_failure_worker, args=(str(tmp_path),), nprocs=2)


def test_legacy_hf_export_selects_fuse_fallback():
    from veomni.utils import save_safetensor_utils

    model_state = {"weight": torch.ones(2)}
    with (
        patch.object(save_safetensor_utils, "ckpt_to_state_dict", return_value=model_state),
        patch.object(save_safetensor_utils, "save_model_weights") as save_model_weights,
    ):
        save_safetensor_utils._save_hf_safetensor_legacy("checkpoint", "output", None, "dcp", None)
    save_model_weights.assert_called_once_with(
        "output", model_state, model_assets=None, qwen4_gdn_fp32=False, legacy_fuse_fallback=True
    )


def test_lora_adapter_export_uses_fuse_fallback(tmp_path, monkeypatch):
    from safetensors import SafetensorError

    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.lora.state_dict import get_lora_state_dict, load_adapter_state_dict
    from veomni.models.checkpoint import weights
    from veomni.utils.save_safetensor_utils import save_lora_adapter_with_dcp

    base = nn.Module()
    base.linear = nn.Linear(4, 4, bias=False)
    model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))
    with torch.no_grad():
        for name, value in model.named_parameters():
            if ".lora_" in name:
                value.fill_(0.12345679)
    expected = {
        name: tensor.to(torch.bfloat16)
        for name, tensor in get_lora_state_dict(model, config=model.get_lora_config()).items()
    }
    original_save = weights.save_file
    save_attempts = []

    def inject_enosys(data, path, metadata):
        if str(path).startswith(str(tmp_path)):
            save_attempts.append("destination")
            raise SafetensorError("Error while serializing: I/O error: Function not implemented (os error 38)")
        save_attempts.append("local")
        original_save(data, path, metadata=metadata)

    monkeypatch.setattr(weights, "save_file", inject_enosys)
    save_lora_adapter_with_dcp(model, str(tmp_path / "adapter"))
    assert save_attempts == ["destination", "local"]
    actual = load_adapter_state_dict(str(tmp_path / "adapter"))
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_lora_config_write_failure_preserves_previous_adapter(tmp_path, monkeypatch):
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.utils.save_safetensor_utils import save_lora_adapter_with_dcp

    output = tmp_path / "adapter"
    output.mkdir()
    weights = output / "adapter_model.safetensors"
    config = output / "adapter_config.json"
    weights.write_bytes(b"old weights")
    config.write_bytes(b"old config")
    base = nn.Module()
    base.linear = nn.Linear(4, 4, bias=False)
    model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))

    def fail_config(*_args, **_kwargs):
        raise OSError("injected config write failure")

    monkeypatch.setattr(VeOmniLoraConfig, "save_pretrained", fail_config)
    with pytest.raises(OSError, match="injected config write failure"):
        save_lora_adapter_with_dcp(model, str(output))
    assert weights.read_bytes() == b"old weights"
    assert config.read_bytes() == b"old config"


@pytest.mark.parametrize("failure_after_replace", [False, True])
def test_lora_config_publish_failure_can_be_retried(tmp_path, monkeypatch, failure_after_replace):
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.utils import save_safetensor_utils

    output = tmp_path / "adapter"
    output.mkdir()
    weights = output / "adapter_model.safetensors"
    config = output / "adapter_config.json"
    base = nn.Module()
    base.linear = nn.Linear(4, 4, bias=False)
    model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))
    real_replace = save_safetensor_utils.os.replace

    def fail_config_publish(source, destination):
        if destination == str(config):
            if failure_after_replace:
                real_replace(source, destination)
            raise OSError("injected config publish failure")
        return real_replace(source, destination)

    monkeypatch.setattr(save_safetensor_utils.os, "replace", fail_config_publish)
    with pytest.raises(OSError, match="injected config publish failure"):
        save_safetensor_utils.save_lora_adapter_with_dcp(model, str(output))
    assert not weights.exists()
    assert config.exists() == failure_after_replace
    assert not list(output.glob(".veomni-adapter-*"))
    monkeypatch.setattr(save_safetensor_utils.os, "replace", real_replace)
    save_safetensor_utils.save_lora_adapter_with_dcp(model, str(output))
    assert weights.exists() and config.exists()


def test_lora_overwrite_rejects_different_config_without_changing_old_adapter(tmp_path):
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.utils.save_safetensor_utils import save_lora_adapter_with_dcp

    base = nn.Module()
    base.linear = nn.Linear(4, 4, bias=False)
    model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))
    output = tmp_path / "adapter"
    save_lora_adapter_with_dcp(model, str(output))
    weights, config = output / "adapter_model.safetensors", output / "adapter_config.json"
    original_weights, original_config = weights.read_bytes(), config.read_bytes()
    other = nn.Module()
    other.linear = nn.Linear(4, 4, bias=False)
    other = VeOmniLoraModel(other, VeOmniLoraConfig(r=2, lora_alpha=8, target_modules=["linear"]))
    with pytest.raises(ValueError, match="different config"):
        save_lora_adapter_with_dcp(other, str(output))
    assert weights.read_bytes() == original_weights and config.read_bytes() == original_config


@pytest.mark.parametrize("failure_after_replace", [False, True])
def test_lora_weight_replace_error_keeps_matching_config(tmp_path, monkeypatch, failure_after_replace):
    from safetensors.torch import load_file

    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.utils import save_safetensor_utils

    base = nn.Module()
    base.linear = nn.Linear(4, 4, bias=False)
    model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))
    output = tmp_path / "adapter"
    save_safetensor_utils.save_lora_adapter_with_dcp(model, str(output))
    weights, config = output / "adapter_model.safetensors", output / "adapter_config.json"
    old_weights, old_config = weights.read_bytes(), config.read_bytes()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if ".lora_" in name:
                value.fill_(0.625)
    real_replace = save_safetensor_utils.os.replace

    def fail_weight_publish(source, destination):
        if destination == str(weights):
            if failure_after_replace:
                real_replace(source, destination)
            raise OSError("injected weight publish failure")
        return real_replace(source, destination)

    monkeypatch.setattr(save_safetensor_utils.os, "replace", fail_weight_publish)
    with pytest.raises(OSError, match="injected weight publish failure"):
        save_safetensor_utils.save_lora_adapter_with_dcp(model, str(output))
    assert config.read_bytes() == old_config
    assert (weights.read_bytes() != old_weights) == failure_after_replace
    assert load_file(str(weights))
    assert not list(output.glob(".veomni-adapter-*"))


def _lora_export_failure_worker(rank, directory, endpoint):
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.utils import dist_utils, save_safetensor_utils

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        base = nn.Module()
        base.linear = nn.Linear(4, 4, bias=False)
        model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))
        with (
            patch.object(dist_utils, "get_device_type", return_value="npu"),
            patch.object(save_safetensor_utils, "synchronize"),
            patch.object(save_safetensor_utils, "_save_state_dict", side_effect=OSError("injected I/O failure")),
        ):
            expected = OSError if rank == 0 else RuntimeError
            with pytest.raises(expected, match="injected I/O failure|failed on another rank"):
                save_safetensor_utils.save_lora_adapter_with_dcp(model, directory)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
def test_lora_export_failure_reaches_all_ranks(tmp_path):
    from tests.tools.launch_utils import spawn_with_rendezvous

    spawn_with_rendezvous(_lora_export_failure_worker, args=(str(tmp_path),), nprocs=2)


def _lora_fallback_copy_failure_worker(rank, directory, local_temp, endpoint):
    from pathlib import Path

    from safetensors import SafetensorError

    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.models.checkpoint import weights
    from veomni.utils import dist_utils, save_safetensor_utils

    dist.init_process_group("gloo", store=endpoint.connect(), rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        base = nn.Module()
        base.linear = nn.Linear(4, 4, bias=False)
        model = VeOmniLoraModel(base, VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]))
        original_save = weights.save_file
        save_attempts = []

        def inject_enosys(data, path, metadata):
            if str(path).startswith(directory):
                save_attempts.append("destination")
                raise SafetensorError("I/O error: Function not implemented (os error 38)")
            assert Path(path).is_relative_to(local_temp)
            save_attempts.append("local")
            return original_save(data, path, metadata=metadata)

        def fail_after_partial_copy(source, destination, **kwargs):
            destination.write(source.read(8))
            raise OSError("injected fallback copy failure")

        with (
            patch.object(dist_utils, "get_device_type", return_value="npu"),
            patch.object(save_safetensor_utils, "synchronize"),
            patch.object(weights.tempfile, "tempdir", local_temp),
            patch.object(weights, "save_file", side_effect=inject_enosys),
            patch.object(weights.shutil, "copyfileobj", side_effect=fail_after_partial_copy),
        ):
            expected = OSError if rank == 0 else RuntimeError
            with pytest.raises(expected, match="injected fallback copy failure|failed on another rank"):
                save_safetensor_utils.save_lora_adapter_with_dcp(model, directory)
        if rank == 0:
            assert save_attempts == ["destination", "local"]
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu", nproc=2))
def test_lora_fallback_copy_failure_preserves_previous_adapter(tmp_path):
    from tests.tools.launch_utils import spawn_with_rendezvous
    from veomni.lora import VeOmniLoraConfig

    output = tmp_path / "adapter"
    output.mkdir()
    local_temp = tmp_path / "local-temp"
    local_temp.mkdir()
    adapter_path = output / "adapter_model.safetensors"
    adapter_path.write_bytes(b"previous adapter generation")
    VeOmniLoraConfig(r=2, lora_alpha=4, target_modules=["linear"]).save_pretrained(str(output))
    config_path = output / "adapter_config.json"
    original_config = config_path.read_bytes()
    spawn_with_rendezvous(_lora_fallback_copy_failure_worker, args=(str(output), str(local_temp)), nprocs=2)
    assert adapter_path.read_bytes() == b"previous adapter generation"
    assert config_path.read_bytes() == original_config
    assert not list(output.glob(".veomni-safetensors-*"))
    assert not list(local_temp.iterdir())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Deferred imports inside _save_hf_safetensor_distributed:
#   from torch.distributed.checkpoint import HuggingFaceStorageWriter   (line 90)
#   from veomni.checkpoint.dcp_consolidation import apply_dcp_consolidation_patch  (line 95)
#
# These are NOT module-level attributes of save_safetensor_utils, so we must
# patch them at their *source* module rather than the consumer.
#
# Module-level imports (dcp, dist, helper, gc, etc.) can be patched normally
# via "veomni.utils.save_safetensor_utils.<name>".

_MOD = "veomni.utils.save_safetensor_utils"


class _IdentityPlan:
    """Minimal parallel plan: `extra_parallel_stream_load` only requires a plan to exist."""

    extra_parallel_plan = {"emb": {}}
    extra_parallel_persistent_modules = {}

    def shard_tensor(self, tensor, fqn, shape):
        return tensor

    def _get_shard_parameter_groupname(self, name):
        return None

    def apply(self, model, mesh):
        return {}


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 16)
        self.linear = nn.Linear(16, 16)
        self.lm_head = nn.Linear(16, 32, bias=False)


def _call_get_model_save_state(model, fqn_to_index_mapping, fake_state):
    """Invoke get_model_save_state with ModelState mocked at its source module."""
    mock_ms = MagicMock()
    mock_ms.state_dict.return_value = fake_state
    with patch("veomni.checkpoint.dcp_checkpointer.ModelState", return_value=mock_ms):
        from veomni.utils.save_safetensor_utils import get_model_save_state

        return get_model_save_state(model, fqn_to_index_mapping)


def _call_save_distributed(model, save_path, fqn_to_index_mapping, model_assets, fake_save_state):
    """
    Invoke _save_hf_safetensor_distributed with all deps mocked.

    Deferred imports are patched at their source modules;
    module-level imports are patched on save_safetensor_utils directly.

    Returns (mock_get_state, mock_writer_cls, mock_dcp_save, mock_save_assets).
    """
    mock_get_state = MagicMock(return_value=fake_save_state)
    mock_writer_cls = MagicMock()
    mock_dcp_save = MagicMock()
    mock_save_assets = MagicMock()

    with (
        # --- deferred imports: patch at source ---
        patch("torch.distributed.checkpoint.HuggingFaceStorageWriter", mock_writer_cls),
        patch("veomni.checkpoint.dcp_consolidation.apply_dcp_consolidation_patch", MagicMock()),
        # --- module-level imports: patch on consumer ---
        patch(f"{_MOD}._consolidate_hf_safetensors", MagicMock()),
        patch(f"{_MOD}.get_model_save_state", mock_get_state),
        patch(f"{_MOD}.dcp", MagicMock(save=mock_dcp_save)),
        patch(f"{_MOD}.dist", MagicMock(is_initialized=MagicMock(return_value=False))),
        patch(f"{_MOD}.save_model_assets", mock_save_assets),
        patch(f"{_MOD}.helper", MagicMock()),
        patch(f"{_MOD}.gc", MagicMock()),
        patch(f"{_MOD}.synchronize", MagicMock()),
        # The staging directory is never created here, and its cleanup is not
        # mocked, so an unmocked rmtree would delete a real ``<save_path>/sharded``
        # that belongs to something else.
        patch("shutil.rmtree", MagicMock()),
    ):
        from veomni.utils.save_safetensor_utils import _save_hf_safetensor_distributed

        _save_hf_safetensor_distributed(
            model=model,
            save_path=save_path,
            fqn_to_index_mapping=fqn_to_index_mapping,
            model_assets=model_assets,
        )

    return mock_get_state, mock_writer_cls, mock_dcp_save, mock_save_assets


# ===========================================================================
# get_model_save_state tests
# ===========================================================================


class TestGetModelSaveState(unittest.TestCase):
    def setUp(self):
        self.model = _TinyModel()

    def test_returns_all_keys_when_mapping_is_none(self):
        fake = {
            "embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16),
            "linear.weight": torch.randn(16, 16, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        }
        result = _call_get_model_save_state(self.model, None, fake)
        self.assertEqual(set(result), set(fake))

    def test_live_export_strips_extra_parallel_layout_metadata(self):
        from torch.distributed.tensor import Shard

        from veomni.checkpoint.dcp_checkpointer import ModelState, _extra_parallel_layout_key
        from veomni.utils.save_safetensor_utils import _save_hf_safetensor_distributed

        self.model._fqn2spec_info = {
            "linear.weight": SimpleNamespace(
                para_name="ep",
                placement=Shard(0),
                fsdp_shard_dim=0,
                para_fsdp_mesh=None,
                global_shape=tuple(self.model.linear.weight.shape),
                checkpoint_layout_v2=True,
            )
        }
        marker_key = _extra_parallel_layout_key(self.model._fqn2spec_info)
        parallel_state = SimpleNamespace(dp_mode="fsdp2")
        # Keep real ModelState marker emission; only physical mesh restoration
        # and writer I/O are replaced in this CPU unit test.
        for mapping in (None, {"linear.weight": 0, marker_key: 0}):
            with (
                self.subTest(mapping=mapping),
                patch.object(
                    ModelState,
                    "get_state_dict_with_extra_parallel_dim_preprocess",
                    side_effect=lambda state, mode: state,
                ),
                patch("veomni.checkpoint.dcp_checkpointer._check_canonical_spec_coverage"),
                patch("veomni.checkpoint.dcp_checkpointer._reject_unproven_extra_parallel_optimizer"),
                patch("torch.distributed.checkpoint.HuggingFaceStorageWriter") as writer,
                patch(f"{_MOD}._consolidate_hf_safetensors"),
                patch(f"{_MOD}.dcp.save") as save,
                patch(f"{_MOD}.dist.is_initialized", return_value=False),
                patch(f"{_MOD}.save_model_assets"),
                patch(f"{_MOD}.helper"),
                patch(f"{_MOD}.synchronize"),
            ):
                emitted = ModelState(self.model, parallel_state=parallel_state).state_dict()
                self.assertEqual(emitted[marker_key], "ep-outer-v1")
                _save_hf_safetensor_distributed(self.model, "/unused/hf", mapping, None, parallel_state=parallel_state)
                state = save.call_args.kwargs["state_dict"]
                self.assertNotIn(marker_key, state)
                self.assertTrue(state)
                self.assertTrue(all(isinstance(value, torch.Tensor) for value in state.values()))
                self.assertTrue(all(value.dtype == torch.bfloat16 for value in state.values()))
                self.assertTrue(all(value.dtype == torch.float32 for value in self.model.parameters()))
                if mapping is not None:
                    self.assertEqual(set(state), {"linear.weight"})
                    self.assertEqual(writer.call_args.kwargs["fqn_to_index_mapping"], {"linear.weight": 0})

    def test_fp32_converted_to_bf16(self):
        fake = {
            "fp32": torch.randn(4, 4, dtype=torch.float32),
            "bf16": torch.randn(4, 4, dtype=torch.bfloat16),
            "fp16": torch.randn(4, 4, dtype=torch.float16),
            "int64": torch.randint(0, 8, (4, 4), dtype=torch.int64),
        }
        result = _call_get_model_save_state(self.model, None, fake)
        self.assertEqual(result["fp32"].dtype, torch.bfloat16)
        self.assertEqual(result["bf16"].dtype, torch.bfloat16)
        self.assertEqual(result["fp16"].dtype, torch.float16)
        self.assertEqual(result["int64"].dtype, torch.int64)

    def test_tied_weight_filtered_out(self):
        fake = {
            "embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16),
            "linear.weight": torch.randn(16, 16, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        }
        mapping = {"embed_tokens.weight": 0, "linear.weight": 0}
        result = _call_get_model_save_state(self.model, mapping, fake)
        self.assertNotIn("lm_head.weight", result)
        self.assertEqual(set(result), {"embed_tokens.weight", "linear.weight"})

    def test_excluded_module_keys_filtered(self):
        """Core regression test: MTP keys in mapping but not in save_state."""
        fake = {
            "embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16),
            "linear.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        }
        mapping = {
            "embed_tokens.weight": 0,
            "linear.weight": 0,
            "mtp_module.proj.weight": 1,
            "mtp_module.proj.bias": 1,
        }
        result = _call_get_model_save_state(self.model, mapping, fake)
        self.assertEqual(set(result), {"embed_tokens.weight", "linear.weight"})

    def test_empty_mapping_filters_everything(self):
        fake = {"w": torch.randn(4, 4, dtype=torch.bfloat16)}
        self.assertEqual(_call_get_model_save_state(self.model, {}, fake), {})

    def test_empty_state_returns_empty(self):
        self.assertEqual(_call_get_model_save_state(self.model, {"k": 0}, {}), {})

    def test_minimax_hf_save_preserves_fused_expert_layout(self):
        from veomni.models.transformers.minimax_m3_vl.checkpoint_tensor_converter import (
            MiniMaxM3VLCheckpointTensorConverter,
        )

        self.model._create_checkpoint_tensor_converter = lambda model: MiniMaxM3VLCheckpointTensorConverter(
            num_experts=2
        )
        key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        fused = torch.randn(2, 8, 4)
        saved = _call_get_model_save_state(self.model, {key: 0}, {key: fused})
        self.assertEqual(set(saved), {key})
        torch.testing.assert_close(saved[key], fused.bfloat16())

    def test_converter_export_weights_preserves_dtypes_and_filters_mapping(self):
        """Models whose converter defines export_weights bypass ModelState and keep exact dtypes."""
        from veomni.utils.save_safetensor_utils import get_model_save_state

        exported_items = [
            ("embed.weight", torch.ones(4, 4, dtype=torch.bfloat16)),
            ("layers.0.attn.wq_a.weight", torch.zeros(4, 4, dtype=torch.float8_e4m3fn)),
            ("layers.0.attn.wq_a.scale", torch.ones(1, 1, dtype=torch.float32)),
            ("layers.0.ffn.experts.0.w1.weight", torch.ones(4, 2, dtype=torch.int8)),
            ("layers.0.ffn.experts.0.w1.scale", torch.ones(4, 1, dtype=torch.float8_e8m0fnu)),
            ("layers.0.hc_attn_base", torch.ones(4, dtype=torch.float32)),
            ("unmapped.weight", torch.ones(2, dtype=torch.bfloat16)),
        ]

        class _ExportConverter:
            def can_handle(self, name):
                return True

            def convert(self, name, tensor):
                return None

            def export_weights(self, m):
                assert getattr(m, "_veomni_fqn_to_index_mapping", None) == mapping
                yield from exported_items

        model = _TinyModel()
        model._create_checkpoint_tensor_converter = staticmethod(lambda m: _ExportConverter())
        mapping = {k: 1 for k, _ in exported_items if k != "unmapped.weight"}

        with (
            patch("veomni.checkpoint.dcp_checkpointer.ModelState") as mock_ms,
            patch(f"{_MOD}.dist", MagicMock(is_initialized=MagicMock(return_value=False))),
        ):
            result = get_model_save_state(model, mapping)

        mock_ms.assert_not_called()
        self.assertNotIn("unmapped.weight", result)
        self.assertEqual(result["embed.weight"].dtype, torch.bfloat16)
        self.assertEqual(result["layers.0.attn.wq_a.weight"].dtype, torch.float8_e4m3fn)
        self.assertEqual(result["layers.0.attn.wq_a.scale"].dtype, torch.float32)
        self.assertEqual(result["layers.0.ffn.experts.0.w1.weight"].dtype, torch.int8)
        self.assertEqual(result["layers.0.ffn.experts.0.w1.scale"].dtype, torch.float8_e8m0fnu)
        self.assertEqual(result["layers.0.hc_attn_base"].dtype, torch.float32)

    def test_converter_export_weights_partitions_across_ranks_when_distributed(self):
        from veomni.utils.save_safetensor_utils import get_model_save_state

        exported_items = [
            ("k_shard1", torch.ones(2, dtype=torch.bfloat16)),
            ("k_shard2", torch.ones(2, dtype=torch.float32)),
            ("k_shard3", torch.ones(2, dtype=torch.int8)),
        ]
        mapping = {"k_shard1": 1, "k_shard2": 2, "k_shard3": 3}

        class _ExportConverter:
            def can_handle(self, name):
                return True

            def convert(self, name, tensor):
                return None

            def export_weights(self, m):
                yield from exported_items

        model = _TinyModel()
        model._create_checkpoint_tensor_converter = staticmethod(lambda m: _ExportConverter())

        for rank, expected_keys in ((0, {"k_shard2"}), (1, {"k_shard1", "k_shard3"})):
            mock_dist = MagicMock(
                is_initialized=MagicMock(return_value=True),
                get_rank=MagicMock(return_value=rank),
                get_world_size=MagicMock(return_value=2),
            )
            with patch(f"{_MOD}.dist", mock_dist):
                state = get_model_save_state(model, mapping)
            self.assertEqual(set(state.keys()), expected_keys)

    def test_converter_export_weights_passes_should_quantize_and_keeps_scale_on_same_owner(self):
        from veomni.utils.save_safetensor_utils import get_model_save_state

        raw_origins = [
            ("layers.0.attn.wq_a.weight", True),
            ("layers.0.attn.wkv.weight", True),
            ("layers.0.hc_attn_base", False),
        ]
        quant_calls_by_rank: dict[int, list[str]] = {0: [], 1: []}

        class _QuantAwareConverter:
            def can_handle(self, name):
                return True

            def convert(self, name, tensor):
                return None

            def export_weights(self, m, *, should_quantize=None):
                for origin, is_quant in raw_origins:
                    if should_quantize is not None and not should_quantize(origin):
                        continue
                    if is_quant:
                        quant_calls_by_rank[current_rank].append(origin)
                        yield origin, torch.zeros(2, 2, dtype=torch.float8_e4m3fn)
                        yield f"{origin.removesuffix('.weight')}.scale", torch.ones(1, 1, dtype=torch.float32)
                    else:
                        yield origin, torch.ones(2, dtype=torch.float32)

        model = _TinyModel()
        model._create_checkpoint_tensor_converter = staticmethod(lambda m: _QuantAwareConverter())

        states_by_rank = {}
        for current_rank in (0, 1):
            mock_dist = MagicMock(
                is_initialized=MagicMock(return_value=True),
                get_rank=MagicMock(return_value=current_rank),
                get_world_size=MagicMock(return_value=2),
            )
            with patch(f"{_MOD}.dist", mock_dist):
                states_by_rank[current_rank] = get_model_save_state(model, None)

        # Rank 0 owns idx 0 (wq_a + scale) and idx 2 (hc_attn_base); Rank 1 owns idx 1 (wkv + scale)
        self.assertEqual(quant_calls_by_rank[0], ["layers.0.attn.wq_a.weight"])
        self.assertEqual(quant_calls_by_rank[1], ["layers.0.attn.wkv.weight"])
        self.assertEqual(
            set(states_by_rank[0].keys()),
            {"layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale", "layers.0.hc_attn_base"},
        )
        self.assertEqual(
            set(states_by_rank[1].keys()),
            {"layers.0.attn.wkv.weight", "layers.0.attn.wkv.scale"},
        )

    def test_converter_export_weights_passes_should_quantize_with_multi_shard_mapping(self):
        from veomni.utils.save_safetensor_utils import get_model_save_state

        raw_origins = [
            ("layers.0.attn.wq_a.weight", True),
            ("layers.0.attn.wkv.weight", True),
            ("layers.0.hc_attn_base", False),
        ]
        mapping = {
            "layers.0.attn.wq_a.weight": 1,
            "layers.0.attn.wq_a.scale": 1,
            "layers.0.attn.wkv.weight": 2,
            "layers.0.attn.wkv.scale": 2,
            "layers.0.hc_attn_base": 2,
        }
        quant_calls_by_rank: dict[int, list[str]] = {0: [], 1: []}

        class _QuantAwareConverter:
            def can_handle(self, name):
                return True

            def convert(self, name, tensor):
                return None

            def export_weights(self, m, *, should_quantize=None):
                for origin, is_quant in raw_origins:
                    if should_quantize is not None and not should_quantize(origin):
                        continue
                    if is_quant:
                        quant_calls_by_rank[current_rank].append(origin)
                        yield origin, torch.zeros(2, 2, dtype=torch.float8_e4m3fn)
                        yield f"{origin.removesuffix('.weight')}.scale", torch.ones(1, 1, dtype=torch.float32)
                    else:
                        yield origin, torch.ones(2, dtype=torch.float32)

        model = _TinyModel()
        model._create_checkpoint_tensor_converter = staticmethod(lambda m: _QuantAwareConverter())

        states_by_rank = {}
        for current_rank in (0, 1):
            mock_dist = MagicMock(
                is_initialized=MagicMock(return_value=True),
                get_rank=MagicMock(return_value=current_rank),
                get_world_size=MagicMock(return_value=2),
            )
            with patch(f"{_MOD}.dist", mock_dist):
                states_by_rank[current_rank] = get_model_save_state(model, mapping)

        # Rank 0 owns shard 2 (2 % 2 == 0 -> wkv + scale, hc_attn_base); Rank 1 owns shard 1 (1 % 2 == 1 -> wq_a + scale)
        self.assertEqual(quant_calls_by_rank[0], ["layers.0.attn.wkv.weight"])
        self.assertEqual(quant_calls_by_rank[1], ["layers.0.attn.wq_a.weight"])
        self.assertEqual(
            set(states_by_rank[0].keys()),
            {"layers.0.attn.wkv.weight", "layers.0.attn.wkv.scale", "layers.0.hc_attn_base"},
        )
        self.assertEqual(
            set(states_by_rank[1].keys()),
            {"layers.0.attn.wq_a.weight", "layers.0.attn.wq_a.scale"},
        )

    def test_verify_hf_checkpoint_weights_supports_deepseek_v4_release_format(self):
        import os
        import tempfile

        from safetensors.torch import save_file

        from tests.checkpoints.checkpoint_verification_utils import verify_hf_checkpoint_weights
        from tests.models.tiny_configs import tiny_deepseek_v4_config
        from veomni.models.transformers.deepseek_v4.checkpoint_tensor_converter import (
            create_deepseek_v4_checkpoint_tensor_converter,
        )
        from veomni.models.transformers.deepseek_v4.modeling_deepseek_v4 import (
            DeepseekV4ForCausalLM,
        )
        from veomni.utils.save_safetensor_utils import get_model_save_state

        cfg = tiny_deepseek_v4_config()
        model = DeepseekV4ForCausalLM(cfg).float()
        model._create_checkpoint_tensor_converter = staticmethod(create_deepseek_v4_checkpoint_tensor_converter)
        dcp_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        with patch(f"{_MOD}.dist", MagicMock(is_initialized=MagicMock(return_value=False))):
            hf_release_state = get_model_save_state(model, None)

        self.assertIn("embed.weight", hf_release_state)
        self.assertIn("layers.0.ffn.experts.0.w1.weight", hf_release_state)
        self.assertEqual(hf_release_state["layers.0.hc_attn_base"].dtype, torch.float32)

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_file(hf_release_state, os.path.join(tmp_dir, "model.safetensors"))
            self.assertTrue(verify_hf_checkpoint_weights(tmp_dir, dcp_state, safe_serialization=True))

        from tests.checkpoints.checkpoint_verification_utils import (
            _list_hf_checkpoint_keys,
            verify_dcp_to_hf_conversion,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_file(hf_release_state, os.path.join(tmp_dir, "model.safetensors"))
            self.assertEqual(_list_hf_checkpoint_keys(tmp_dir, safe_serialization=True), set(hf_release_state.keys()))
            with patch(
                "tests.checkpoints.checkpoint_verification_utils.load_dcp_checkpoint",
                return_value=dcp_state,
            ):
                self.assertTrue(verify_dcp_to_hf_conversion("/tmp/fake_dcp", tmp_dir, safe_serialization=True))
                self.assertFalse(
                    verify_dcp_to_hf_conversion("/tmp/fake_dcp", "/tmp/nonexistent_hf_dir", safe_serialization=True)
                )


# ===========================================================================
# _save_hf_safetensor_distributed tests
# ===========================================================================


class TestSaveHfSafetensorDistributed(unittest.TestCase):
    def setUp(self):
        self.model = _TinyModel()

    def test_mapping_filtered_before_writer(self):
        """Core test: extra MTP keys should be stripped before reaching the writer."""
        fake = {
            "embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16),
            "linear.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        }
        mapping = {
            "embed_tokens.weight": 0,
            "linear.weight": 0,
            "mtp_head.proj.weight": 1,
            "mtp_head.proj.bias": 1,
        }
        _, writer_cls, _, _ = _call_save_distributed(
            self.model,
            "/tmp/test",
            mapping.copy(),
            None,
            fake,
        )
        passed = writer_cls.call_args.kwargs["fqn_to_index_mapping"]
        self.assertEqual(set(passed), {"embed_tokens.weight", "linear.weight"})

    def test_none_mapping_becomes_size_balanced_files(self):
        fake = {"w": torch.randn(4, 4, dtype=torch.bfloat16), "b": torch.randn(4, dtype=torch.bfloat16)}
        with patch(f"{_MOD}._MAX_SHARD_BYTES", 32), tempfile.TemporaryDirectory() as save_root:
            _, writer_cls, _, _ = _call_save_distributed(
                self.model,
                save_root,
                None,
                None,
                fake,
            )
        self.assertEqual(writer_cls.call_args.kwargs["fqn_to_index_mapping"], {"w": 1, "b": 2})
        self.assertFalse(writer_cls.call_args.kwargs["enable_consolidation"])

    def test_none_mapping_gathers_rank_partitioned_save_state_across_ranks(self):
        """When save_state is rank-partitioned and fqn_to_index_mapping is None, all ranks derive the same global mapping."""
        from veomni.utils.save_safetensor_utils import _size_balanced_index_mapping

        rank0_state = {
            "w0.weight": torch.zeros(4, 4, dtype=torch.bfloat16),  # 32B
            "w0.scale": torch.zeros(2, 2, dtype=torch.uint8),  # 4B
            "w2.weight": torch.zeros(4, 4, dtype=torch.bfloat16),  # 32B
        }
        rank1_state = {
            "w1.weight": torch.zeros(4, 4, dtype=torch.bfloat16),  # 32B
            "w3.weight": torch.zeros(4, 4, dtype=torch.bfloat16),  # 32B
            "w3.scale": torch.zeros(2, 2, dtype=torch.uint8),  # 4B
        }
        rank0_local = [(k, v.numel() * v.element_size()) for k, v in rank0_state.items()]
        rank1_local = [(k, v.numel() * v.element_size()) for k, v in rank1_state.items()]

        def fake_all_gather_object(output_list, obj):
            output_list[0] = rank0_local
            output_list[1] = rank1_local

        mock_dist = MagicMock(
            is_initialized=MagicMock(return_value=True),
            get_world_size=MagicMock(return_value=2),
            all_gather_object=MagicMock(side_effect=fake_all_gather_object),
        )
        with patch(f"{_MOD}.dist", mock_dist), patch(f"{_MOD}._MAX_SHARD_BYTES", 40):
            mapping_rank0 = _size_balanced_index_mapping(rank0_state)
            mapping_rank1 = _size_balanced_index_mapping(rank1_state)

        expected = {
            "w0.weight": 1,
            "w0.scale": 1,
            "w1.weight": 2,
            "w2.weight": 3,
            "w3.weight": 4,
            "w3.scale": 4,
        }
        self.assertEqual(mapping_rank0, expected)
        self.assertEqual(mapping_rank1, expected)

    def test_none_mapping_consolidates_into_several_loadable_files(self):
        import tempfile
        from pathlib import Path

        from safetensors.torch import load_file

        fake = {f"layer{i}.weight": torch.randn(8, 8, dtype=torch.bfloat16) for i in range(5)}
        fake["ids"] = torch.arange(6, dtype=torch.int64)
        with tempfile.TemporaryDirectory() as output_dir, patch(f"{_MOD}._MAX_SHARD_BYTES", 300):
            with (
                patch(f"{_MOD}.get_model_save_state", MagicMock(return_value=dict(fake))),
                patch(f"{_MOD}.helper", MagicMock()),
            ):
                from veomni.utils.save_safetensor_utils import _save_hf_safetensor_distributed

                _save_hf_safetensor_distributed(self.model, output_dir, None, None)

            files = sorted(Path(output_dir).glob("model-*.safetensors"))
            self.assertGreater(len(files), 1)
            self.assertTrue((Path(output_dir) / "model.safetensors.index.json").exists())
            self.assertFalse((Path(output_dir) / "sharded").exists())
            loaded = {}
            for file in files:
                loaded.update(load_file(file))
        self.assertEqual(set(loaded), set(fake))
        for key, value in fake.items():
            torch.testing.assert_close(loaded[key], value)

    def test_consolidation_opens_each_shard_once(self):
        import builtins
        import tempfile
        from pathlib import Path

        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint import HuggingFaceStorageWriter
        from torch.distributed.checkpoint._consolidate_hf_safetensors import consolidate_safetensors_files

        from veomni.checkpoint.dcp_consolidation import apply_dcp_consolidation_patch

        apply_dcp_consolidation_patch()
        fake = {f"t{i}": torch.randn(4, 4, dtype=torch.bfloat16) for i in range(6)}
        with tempfile.TemporaryDirectory() as output_dir:
            sharded = str(Path(output_dir) / "sharded")
            mapping = dict.fromkeys(fake, 1)
            dcp.save(
                fake,
                storage_writer=HuggingFaceStorageWriter(sharded, save_distributed=True, fqn_to_index_mapping=mapping),
            )

            opened = []
            real_open = builtins.open

            def counting_open(file, *args, **kwargs):
                if str(file).startswith(sharded):
                    opened.append(str(file))
                return real_open(file, *args, **kwargs)

            with patch("builtins.open", counting_open):
                consolidate_safetensors_files(sharded, output_dir, mapping)

        shards = set(opened)
        self.assertEqual(len(shards), 1)
        # One read of the header while parsing metadata, one handle for all six tensors.
        self.assertEqual(len(opened), 2)

    def test_consolidation_keeps_e8m0_block_scales(self):
        """Block-scaled exports store their scales as e8m0, which older safetensors cannot name."""
        import tempfile
        from pathlib import Path

        import torch.distributed.checkpoint as dcp
        from safetensors.torch import load_file
        from torch.distributed.checkpoint import HuggingFaceStorageWriter
        from torch.distributed.checkpoint._consolidate_hf_safetensors import consolidate_safetensors_files

        from veomni.checkpoint.dcp_consolidation import apply_dcp_consolidation_patch

        apply_dcp_consolidation_patch()
        fake = {
            "w.weight": torch.randn(4, 64).to(torch.float8_e4m3fn),
            "w.scale": torch.randint(120, 135, (4, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu),
        }
        with tempfile.TemporaryDirectory() as output_dir:
            sharded = str(Path(output_dir) / "sharded")
            mapping = dict.fromkeys(fake, 1)
            dcp.save(
                fake,
                storage_writer=HuggingFaceStorageWriter(sharded, save_distributed=True, fqn_to_index_mapping=mapping),
            )
            consolidate_safetensors_files(sharded, output_dir, mapping)
            loaded = {}
            for file in Path(output_dir).glob("*.safetensors"):
                loaded.update(load_file(file))

        for key, value in fake.items():
            self.assertEqual(loaded[key].dtype, value.dtype)
            self.assertTrue(torch.equal(loaded[key].view(torch.uint8), value.view(torch.uint8)), key)

    def test_consolidation_streams_dim0_shards_without_full_bytearray_and_keeps_dim1_fallback(self):
        """Contiguous dim-0 shards stream directly without full-tensor bytearray allocation; dim-1 still falls back."""
        import json
        import tempfile
        from pathlib import Path

        import torch.distributed.checkpoint._consolidate_hf_safetensors as consolidate_mod
        from safetensors.torch import load_file, save_file
        from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY, SAVED_OFFSETS_KEY

        from veomni.checkpoint.dcp_consolidation import apply_dcp_consolidation_patch

        apply_dcp_consolidation_patch()
        row_table = torch.arange(7 * 8, dtype=torch.bfloat16).view(7, 8)
        replicated = torch.arange(4 * 4, dtype=torch.float32).view(4, 4)
        col_sharded = torch.arange(4 * 8, dtype=torch.bfloat16).view(4, 8)

        with tempfile.TemporaryDirectory() as output_dir:
            sharded = Path(output_dir) / "sharded"
            sharded.mkdir()

            def _write_shard(name, tensors, offsets):
                custom = {k: {SAVED_OFFSETS_KEY: v} for k, v in offsets.items()}
                save_file(tensors, str(sharded / name), metadata={CUSTOM_METADATA_KEY: json.dumps(custom)})

            # Write shards intentionally out of row order, with unequal row counts, an empty 0-row shard,
            # and a replicated tensor present on two shards (last shard wins).
            _write_shard(
                "shard-02.safetensors",
                {"row_table": row_table[5:7].contiguous(), "replicated": replicated + 1.0},
                {"row_table": [5, 0], "replicated": [0, 0]},
            )
            _write_shard(
                "shard-00.safetensors",
                {
                    "row_table": row_table[0:3].contiguous(),
                    "replicated": replicated.contiguous(),
                    "col_sharded": col_sharded[:, 0:4].contiguous(),
                },
                {"row_table": [0, 0], "replicated": [0, 0], "col_sharded": [0, 0]},
            )
            _write_shard(
                "shard-01.safetensors",
                {
                    "row_table": row_table[3:5].contiguous(),
                    "col_sharded": col_sharded[:, 4:8].contiguous(),
                },
                {"row_table": [3, 0], "col_sharded": [0, 4]},
            )
            _write_shard(
                "shard-03.safetensors",
                {"row_table": row_table[7:7].contiguous()},
                {"row_table": [7, 0]},
            )

            allocated_sizes = []
            real_bytearray = bytearray

            def tracking_bytearray(size=0, *args, **kwargs):
                if isinstance(size, int):
                    allocated_sizes.append(size)
                return real_bytearray(size, *args, **kwargs)

            mapping = {"row_table": 1, "replicated": 1, "col_sharded": 2}
            with patch.dict(consolidate_mod.__dict__, {"bytearray": tracking_bytearray}):
                consolidate_mod.consolidate_safetensors_files(str(sharded), output_dir, mapping, num_threads=1)

            loaded = {}
            for file in Path(output_dir).glob("*.safetensors"):
                loaded.update(load_file(file))

        # Only ``col_sharded`` (dim-1 sharded, 64 bytes) should allocate a bytearray;
        # ``row_table`` (112 bytes) and ``replicated`` (64 bytes) stream without allocating one.
        self.assertEqual(allocated_sizes, [col_sharded.numel() * col_sharded.element_size()])
        self.assertTrue(torch.equal(loaded["row_table"], row_table))
        self.assertTrue(torch.equal(loaded["col_sharded"], col_sharded))
        # ``replicated`` matches whichever shard came last in glob order (either original or +1).
        self.assertTrue(
            torch.equal(loaded["replicated"], replicated) or torch.equal(loaded["replicated"], replicated + 1.0)
        )

    def test_naflatten_and_unflatten_roundtrip_keeps_shape_on_cpu(self):
        from veomni.utils.tensor_utils import naflatten, unflatten

        tensors_3d = [torch.randn(2, 3, 8), torch.randn(1, 5, 8)]
        flat_3d, shape_3d = naflatten(tensors_3d)
        self.assertEqual(shape_3d.device.type, "cpu")
        for a, b in zip(tensors_3d, unflatten(flat_3d, shape_3d), strict=True):
            torch.testing.assert_close(a, b)

        tensors_1d = [torch.randn(4), torch.randn(7)]
        flat_1d, shape_1d = naflatten(tensors_1d)
        self.assertEqual(shape_1d.device.type, "cpu")
        for a, b in zip(tensors_1d, unflatten(flat_1d, shape_1d), strict=True):
            torch.testing.assert_close(a, b)

        with torch.device("meta"):
            meta_3d = [torch.empty(2, 3, 8), torch.empty(1, 5, 8)]
            meta_1d = [torch.empty(4), torch.empty(7)]
            _, meta_shape_3d = naflatten(meta_3d)
            _, meta_shape_1d = naflatten(meta_1d)
        self.assertEqual(meta_shape_3d.device.type, "cpu")
        self.assertEqual(meta_shape_1d.device.type, "cpu")

    def test_no_filtering_when_all_keys_match(self):
        fake = {"a": torch.randn(2, 2, dtype=torch.bfloat16), "b": torch.randn(2, 2, dtype=torch.bfloat16)}
        mapping = {"a": 0, "b": 0}
        _, writer_cls, _, _ = _call_save_distributed(
            self.model,
            "/tmp/test",
            mapping.copy(),
            None,
            fake,
        )
        self.assertEqual(writer_cls.call_args.kwargs["fqn_to_index_mapping"], mapping)

    def test_save_state_passed_to_dcp_save(self):
        fake = {
            "weight": torch.randn(4, 4, dtype=torch.bfloat16),
            "int64_buffer": torch.randint(0, 8, (4, 4), dtype=torch.int64),
            "bool_buffer": torch.tensor([True, False]),
        }
        _, _, dcp_save, _ = _call_save_distributed(
            self.model,
            "/tmp/test",
            None,
            None,
            fake,
        )
        dcp_save.assert_called_once()
        saved_state = dcp_save.call_args.kwargs["state_dict"]
        self.assertEqual(set(saved_state), {"weight", "int64_buffer", "bool_buffer"})
        self.assertEqual(saved_state["int64_buffer"].dtype, torch.int64)

        import json
        import tempfile
        from pathlib import Path

        import torch.distributed.checkpoint as dcp
        from safetensors.torch import load_file
        from torch.distributed.checkpoint import HuggingFaceStorageWriter
        from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY

        from veomni.checkpoint.dcp_consolidation import apply_dcp_consolidation_patch

        apply_dcp_consolidation_patch()
        with tempfile.TemporaryDirectory() as output_dir:
            storage_writer = HuggingFaceStorageWriter(
                path=output_dir,
                save_distributed=True,
                enable_consolidation=True,
                fqn_to_index_mapping=dict.fromkeys(fake, 1),
            )
            dcp.save(fake, storage_writer=storage_writer)

            consolidated_files = list(Path(output_dir).glob("*.safetensors"))
            self.assertEqual(len(consolidated_files), 1)
            loaded_state = load_file(consolidated_files[0])

        torch.testing.assert_close(loaded_state["int64_buffer"], fake["int64_buffer"])
        torch.testing.assert_close(loaded_state["bool_buffer"], fake["bool_buffer"])

        import torch.distributed.checkpoint._consolidate_hf_safetensors as hf_module

        input_files_data = {
            "shard_0": hf_module._InputFileData(
                metadata={
                    "int64_buffer": {hf_module.SHAPE_KEY: [2, 4], hf_module.DTYPE_KEY: "I64"},
                    hf_module.DEFAULT_EXTRA_METADATA_KEY: {
                        CUSTOM_METADATA_KEY: json.dumps({"int64_buffer": {hf_module.SAVED_OFFSETS_KEY: [0, 0]}})
                    },
                }
            ),
            "shard_1": hf_module._InputFileData(
                metadata={
                    "int64_buffer": {hf_module.SHAPE_KEY: [2, 4], hf_module.DTYPE_KEY: "I64"},
                    hf_module.DEFAULT_EXTRA_METADATA_KEY: {
                        CUSTOM_METADATA_KEY: json.dumps({"int64_buffer": {hf_module.SAVED_OFFSETS_KEY: [2, 0]}})
                    },
                }
            ),
        }
        output_files_data = {
            "model.safetensors": hf_module._OutputFileData(fqn_data={"int64_buffer": hf_module._FqnData()})
        }

        hf_module._parse_input_metadata(input_files_data, output_files_data)

        int64_buffer_data = output_files_data["model.safetensors"].fqn_data["int64_buffer"]
        self.assertEqual(int64_buffer_data.shape_in_file, [4, 4])
        self.assertEqual(int64_buffer_data.dtype_size, torch.empty((), dtype=torch.int64).element_size())

        if hasattr(torch, "float8_e8m0fnu"):
            e8m0_input = {
                "shard_0": hf_module._InputFileData(
                    metadata={
                        "scale": {hf_module.SHAPE_KEY: [4, 2], hf_module.DTYPE_KEY: "F8_E8M0"},
                        hf_module.DEFAULT_EXTRA_METADATA_KEY: {
                            CUSTOM_METADATA_KEY: json.dumps({"scale": {hf_module.SAVED_OFFSETS_KEY: [0, 0]}})
                        },
                    }
                ),
            }
            e8m0_output = {"model.safetensors": hf_module._OutputFileData(fqn_data={"scale": hf_module._FqnData()})}
            hf_module._parse_input_metadata(e8m0_input, e8m0_output)
            self.assertEqual(e8m0_output["model.safetensors"].fqn_data["scale"].dtype_size, 1)

    def test_model_assets_saved(self):
        fake = {"w": torch.randn(2, 2, dtype=torch.bfloat16)}
        assets = [MagicMock()]
        _, _, _, save_assets = _call_save_distributed(
            self.model,
            "/tmp/test",
            None,
            assets,
            fake,
        )
        save_assets.assert_called_once_with("/tmp/test", assets)

    def test_mapping_filtered_against_global_keys_when_distributed(self):
        """When save_state keys are partitioned across ranks, every rank must pass the global key union to writer."""
        rank0_state = {"k_shard2": torch.ones(2, dtype=torch.bfloat16)}
        mapping = {"k_shard1": 1, "k_shard2": 2, "mtp.0.weight": 3}

        def fake_all_gather_object(output_list, obj):
            # Also used by the deferred-set gather, whose payload is a dict.
            if isinstance(obj, dict):
                for index in range(len(output_list)):
                    output_list[index] = {}
                return
            output_list[0] = ["k_shard2"]
            output_list[1] = ["k_shard1"]

        mock_dist = MagicMock(
            is_initialized=MagicMock(return_value=True),
            get_world_size=MagicMock(return_value=2),
            get_rank=MagicMock(return_value=0),
            all_gather_object=MagicMock(side_effect=fake_all_gather_object),
        )
        mock_writer_cls = MagicMock()

        with (
            patch("torch.distributed.checkpoint.HuggingFaceStorageWriter", mock_writer_cls),
            patch("veomni.checkpoint.dcp_consolidation.apply_dcp_consolidation_patch", MagicMock()),
            patch(f"{_MOD}._consolidate_hf_safetensors", MagicMock()),
            patch(f"{_MOD}.get_model_save_state", MagicMock(return_value=rank0_state)),
            patch(f"{_MOD}.dcp", MagicMock(save=MagicMock())),
            patch(f"{_MOD}.dist", mock_dist),
            patch(f"{_MOD}.save_model_assets", MagicMock()),
            patch(f"{_MOD}.helper", MagicMock()),
            patch(f"{_MOD}.gc", MagicMock()),
            patch(f"{_MOD}.synchronize", MagicMock()),
            patch("shutil.rmtree", MagicMock()),
        ):
            from veomni.utils.save_safetensor_utils import _save_hf_safetensor_distributed

            _save_hf_safetensor_distributed(
                model=self.model,
                save_path="/tmp/test",
                fqn_to_index_mapping=mapping.copy(),
                model_assets=None,
            )

        passed = mock_writer_cls.call_args.kwargs["fqn_to_index_mapping"]
        self.assertEqual(passed, {"k_shard1": 1, "k_shard2": 2})


# ===========================================================================
# Execution ordering: get_model_save_state BEFORE HuggingFaceStorageWriter
# ===========================================================================


class TestExecutionOrdering(unittest.TestCase):
    def test_save_state_computed_before_writer(self):
        call_order = []

        def fake_get_state(model, mapping, parallel_state=None):
            call_order.append("get_state")
            return {"a": torch.randn(2, 2, dtype=torch.bfloat16)}

        def fake_writer(**kwargs):
            call_order.append("writer_init")
            return MagicMock()

        with (
            patch("torch.distributed.checkpoint.HuggingFaceStorageWriter", MagicMock(side_effect=fake_writer)),
            patch("veomni.checkpoint.dcp_consolidation.apply_dcp_consolidation_patch", MagicMock()),
            patch(f"{_MOD}._consolidate_hf_safetensors", MagicMock()),
            patch(f"{_MOD}.get_model_save_state", fake_get_state),
            patch(f"{_MOD}.dcp", MagicMock(save=MagicMock())),
            patch(f"{_MOD}.dist", MagicMock(is_initialized=MagicMock(return_value=False))),
            patch(f"{_MOD}.save_model_assets", MagicMock()),
            patch(f"{_MOD}.helper", MagicMock()),
            patch(f"{_MOD}.gc", MagicMock()),
            patch(f"{_MOD}.synchronize", MagicMock()),
        ):
            from veomni.utils.save_safetensor_utils import _save_hf_safetensor_distributed

            _save_hf_safetensor_distributed(
                model=_TinyModel(),
                save_path="/tmp/test",
                fqn_to_index_mapping={"a": 0, "removed": 1},
                model_assets=None,
            )

        idx_get = call_order.index("get_state")
        idx_writer = call_order.index("writer_init")
        self.assertLess(idx_get, idx_writer, f"Wrong order: {call_order}")


class TestConsolidationWait(unittest.TestCase):
    def test_ranks_wait_for_consolidation_on_a_long_timeout_cpu_group(self):
        import veomni.utils.save_safetensor_utils as mod

        group = object()
        fake_dist = MagicMock(
            is_initialized=MagicMock(return_value=True),
            get_world_size=MagicMock(return_value=2),
            new_group=MagicMock(return_value=group),
        )
        consolidate = MagicMock()
        with (
            patch("torch.distributed.checkpoint.HuggingFaceStorageWriter", MagicMock()),
            patch("veomni.checkpoint.dcp_consolidation.apply_dcp_consolidation_patch", MagicMock()),
            patch(f"{_MOD}._consolidate_hf_safetensors", consolidate),
            patch(f"{_MOD}.get_model_save_state", lambda m, f, parallel_state=None: {"a": torch.zeros(2)}),
            patch(f"{_MOD}.dcp", MagicMock(save=MagicMock())),
            patch(f"{_MOD}.dist", fake_dist),
            patch(f"{_MOD}._consolidation_group", None),
            patch(f"{_MOD}._consolidation_group_owner", None),
            patch(f"{_MOD}.save_model_assets", MagicMock()),
            patch(f"{_MOD}.helper", MagicMock()),
            patch(f"{_MOD}.gc", MagicMock()),
            patch("shutil.rmtree", MagicMock()),
        ):
            mod._save_hf_safetensor_distributed(
                model=_TinyModel(), save_path="/tmp/test", fqn_to_index_mapping=None, model_assets=None
            )

        kwargs = fake_dist.new_group.call_args.kwargs
        self.assertEqual(kwargs["backend"], "gloo")
        self.assertGreaterEqual(kwargs["timeout"].total_seconds(), 3600)
        self.assertIs(consolidate.call_args.kwargs["process_group"], group)


class TestLegacySaveModelWeights(unittest.TestCase):
    def test_save_dtype_only_casts_floating_tensors(self):
        import tempfile
        from pathlib import Path

        from safetensors.torch import load_file

        from veomni.models.checkpoint.weights import _get_shard_info, save_model_weights

        state_dict = {
            "weight": torch.ones(4, dtype=torch.float32),
            "expert_ids": torch.arange(4, dtype=torch.int64),
            "enabled": torch.tensor([True, False]),
        }

        _, total_size, _ = _get_shard_info(state_dict, "bfloat16", 5_000_000_000, True)
        expected_size = 4 * 2 + 4 * 8 + 2
        self.assertEqual(total_size, expected_size)

        with tempfile.TemporaryDirectory() as output_dir:
            save_model_weights(output_dir, state_dict, save_dtype="bfloat16")
            loaded = load_file(Path(output_dir) / "model.safetensors")

        self.assertEqual(loaded["weight"].dtype, torch.bfloat16)
        self.assertEqual(loaded["expert_ids"].dtype, torch.int64)
        self.assertEqual(loaded["enabled"].dtype, torch.bool)
        torch.testing.assert_close(loaded["expert_ids"], state_dict["expert_ids"])

    def test_native_dtypes_use_actual_size_for_torch_serialization(self):
        from veomni.models.checkpoint.weights import _get_shard_info

        state_dict = {
            "complex": torch.ones(3, dtype=torch.complex64),
            "quantized": torch.quantize_per_tensor(torch.ones(5), scale=0.1, zero_point=0, dtype=torch.qint8),
        }

        _, total_size, _ = _get_shard_info(state_dict, None, 5_000_000_000, False)
        expected_size = sum(tensor.numel() * tensor.element_size() for tensor in state_dict.values())
        self.assertEqual(total_size, expected_size)

    def test_safetensors_rejects_unsupported_native_dtype(self):
        from veomni.models.checkpoint.weights import _get_shard_info

        with self.assertRaisesRegex(ValueError, "Unsupported dtype for safetensors serialization: torch.complex64"):
            _get_shard_info({"complex": torch.ones(1, dtype=torch.complex64)}, None, 5_000_000_000, True)

    def test_invalid_save_dtype_is_rejected_for_integer_only_state(self):
        from veomni.models.checkpoint.weights import _get_shard_info

        with self.assertRaisesRegex(ValueError, "Unknown save dtype: not_a_dtype"):
            _get_shard_info({"ids": torch.arange(4)}, "not_a_dtype", 5_000_000_000, False)

    def test_materialize_and_load_weights_caches_fqn_mapping_when_skipping_hf_load(self):
        from veomni.distributed.torch_parallelize import _materialize_and_load_weights
        from veomni.models.checkpoint import init_empty_weights

        with init_empty_weights():
            model = _TinyModel()
        model.init_weights = lambda: None
        mapping = {"embed_tokens.weight": 1, "linear.weight": 2}

        _materialize_and_load_weights(
            model,
            weights_path="/tmp/nonexistent",
            materialize_device="cpu",
            should_skip_hf_weight_load=True,
            is_peft_model=False,
            adapter_path=None,
            broadcast_from_rank0=False,
            fqn_to_index_mapping=mapping,
        )

        self.assertEqual(getattr(model, "_veomni_fqn_to_index_mapping", None), mapping)
        self.assertEqual(getattr(model, "_veomni_prepared_fqn_to_index_mapping", None), mapping)

    def test_materialize_keeps_the_plan_spec_info_on_every_parameter(self):
        """``to_empty`` rebuilds each Parameter, dropping the ``spec_info`` the plan set.

        Without it a plan shard looks like a plain local tensor: the optimizer then
        classifies rows that differ per rank as a replica and averages them, which
        corrupts every plan-sharded update.
        """
        from types import SimpleNamespace

        from veomni.distributed.torch_parallelize import _materialize_and_load_weights
        from veomni.models.checkpoint import init_empty_weights

        with init_empty_weights():
            model = _TinyModel()
        model.init_weights = lambda: None
        spec = SimpleNamespace(para_name="emb", placement=object())
        model.embed_tokens.weight.spec_info = spec

        _materialize_and_load_weights(
            model,
            weights_path="/tmp/nonexistent",
            materialize_device="cpu",
            should_skip_hf_weight_load=True,
            is_peft_model=False,
            adapter_path=None,
            broadcast_from_rank0=False,
        )

        self.assertIs(getattr(model.embed_tokens.weight, "spec_info", None), spec)
        self.assertFalse(getattr(model.linear.weight, "spec_info", None))

    def test_a_pretrained_load_keeps_the_plan_spec_info(self):
        """Drive each real loader and check the tag survives it.

        The plan tags meta parameters *before* the loader runs, and the loader
        materializes the model itself -- so this is the path that decides whether a
        plan shard still looks sharded to the optimizer afterwards. Asserted by
        running the loader rather than by inspecting its source: a source-string
        check fails on harmless refactors and passes when the call is unreachable.
        """
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from safetensors.torch import save_file

        import veomni.models.checkpoint.weights as checkpoint_weights
        from veomni.models.checkpoint import init_empty_weights

        class _LoadableModel(nn.Module):
            """`_TinyModel` plus the config the tie step reads.

            No `tie_word_embeddings` attribute, so that step returns early and the
            test does not need a real HF config.
            """

            config = SimpleNamespace()

            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(32, 16)
                self.linear = nn.Linear(16, 16)

            def get_input_embeddings(self):
                return self.embed_tokens

            def get_output_embeddings(self):
                return None

        spec = SimpleNamespace(para_name="emb", placement=object())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(
                {
                    "embed_tokens.weight": torch.zeros(32, 16, dtype=torch.bfloat16),
                    "linear.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
                    "linear.bias": torch.zeros(16, dtype=torch.bfloat16),
                },
                str(root / "model.safetensors"),
            )
            (root / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

            # Both loaders materialize the model themselves, so both must keep the
            # tag. A plain loop rather than `parametrize`: this class is a
            # `TestCase`, whose methods pytest does not parameterize.
            for loader_name in ("load_model_weights", "load_model_weights_ep_sharded"):
                with init_empty_weights():
                    model = _LoadableModel()
                model.embed_tokens.weight.spec_info = spec
                if loader_name == "load_model_weights_ep_sharded":
                    # It refuses a model with no plan; one identity entry is enough
                    # for it to take the streaming path.
                    model.get_parallel_plan = _IdentityPlan

                getattr(checkpoint_weights, loader_name)(model, str(root), init_device="cpu")

                self.assertFalse(model.embed_tokens.weight.is_meta, f"{loader_name} must materialize")
                self.assertIs(model.embed_tokens.weight.spec_info, spec, f"{loader_name} dropped the plan tag")
                self.assertFalse(getattr(model.linear.weight, "spec_info", None))


def _lora_extra_parallel_export_worker(rank, rendezvous, output_dir, ep_dim, fsdp_dim):
    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    from veomni.distributed.parallel_plan import SpecInfo
    from veomni.utils.save_safetensor_utils import save_lora_adapter_with_dcp

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("ep_fsdp", "ep"))
        fsdp_rank, ep_rank = mesh.get_coordinate()
        shape = (6, 4, 4) if ep_dim == 0 else (4, 6, 4)
        full = torch.arange(96, dtype=torch.bfloat16).reshape(shape)
        ep_local = torch.tensor_split(full, 2, dim=ep_dim)[ep_rank].contiguous()
        local = torch.tensor_split(ep_local, 2, dim=fsdp_dim)[fsdp_rank].contiguous()
        tensor = DTensor.from_local(
            local, mesh["ep_fsdp"], [Shard(fsdp_dim)], run_check=False, shape=ep_local.shape, stride=ep_local.stride()
        )
        name = "layers.0.experts.gate_proj.lora_A.weight"
        spec_name = name.replace(".weight", ".default.weight")
        spec = SpecInfo(
            para_name="ep",
            placement=Shard(ep_dim),
            fqn=spec_name,
            para_fsdp_mesh=mesh,
            global_shape=tuple(full.shape),
            fsdp_shard_dim=fsdp_dim,
            checkpoint_layout_v2=True,
        )

        class TinyAdapter(nn.Module):
            _fqn2spec_info = {spec_name: spec}

            def __init__(self):
                super().__init__()
                self.adapter_weight = nn.Parameter(tensor)

            def get_lora_config(self):
                return self

            def save_pretrained(self, path):
                Path(path, "adapter_config.json").write_text("{}", encoding="utf-8")

        model = TinyAdapter()
        with (
            patch("veomni.lora.state_dict.get_lora_state_dict", return_value={name: model.adapter_weight}),
            patch("veomni.lora.is_veomni_lora_model", return_value=True),
        ):
            save_lora_adapter_with_dcp(model, output_dir)
        if rank == 0:
            restored = load_file(f"{output_dir}/adapter_model.safetensors")
            torch.testing.assert_close(restored[name], full, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=4, device="cpu"))
@pytest.mark.parametrize(("ep_dim", "fsdp_dim"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_lora_ep_export_preserves_global_shape(tmp_path, ep_dim, fsdp_dim):
    import torch.multiprocessing as mp

    mp.start_processes(
        _lora_extra_parallel_export_worker,
        args=(str(tmp_path / "rdzv"), str(tmp_path / "adapter"), ep_dim, fsdp_dim),
        nprocs=4,
        join=True,
        start_method="fork",
    )


if __name__ == "__main__":
    unittest.main()
