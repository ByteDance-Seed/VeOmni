# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""DPO loader buffers must not silently cross data-semantics versions."""

import copy
import io
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.data_loader import DistributedDataloader
from veomni.data.data_transform import dpo_producer_identity, process_dpo_example
from veomni.data.dataset import DynamicBatchingSizeDataset, MappingDataset, get_length_fn
from veomni.data.dynamic_batching import DynamicBatchSizeDataLoader, TextBatchingStrategy
from veomni.trainer.callbacks.global_state_callback import GlobalStateCallback
from veomni.trainer.text_dpo_trainer import TextDPOTrainer, _dpo_objective_parameters, _dpo_recovery_geometry
from veomni.utils.dpo_provenance import DPO_FEATURE_KEY, dpo_tokenizer_fingerprint


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _native_map_loader(samples, *, workers=0, shuffle=False, collate_fn=None):
    import hashlib

    class FingerprintedSamples(list):
        pass

    source = FingerprintedSamples(samples)
    source._fingerprint = hashlib.sha256(repr(samples).encode()).hexdigest()
    dataset = MappingDataset(source)
    sampler = StatefulDistributedSampler(dataset, num_replicas=1, rank=0, shuffle=shuffle, seed=42)
    options = {"multiprocessing_context": "fork", "prefetch_factor": 1} if workers else {}
    return DistributedDataloader(
        dataset, sampler=sampler, batch_size=1, num_workers=workers, collate_fn=collate_fn, drop_last=True, **options
    )


class _DeclaredTokenizer:
    dpo_unpadded_output_contract = True
    dpo_unpadded_output_contract_id = "checkpoint-test-tokenizer-v1"


def _trainer(enabled, allow_legacy=False, allow_legacy_objective=False):
    trainer = TextDPOTrainer.__new__(TextDPOTrainer)
    config = SimpleNamespace(
        explicit_segment_provenance=enabled,
        allow_legacy_data_resume=allow_legacy,
        allow_legacy_objective_resume=allow_legacy_objective,
        beta=0.1,
        label_smoothing=0.0,
        reference_free=False,
        loss_type="sigmoid",
        average_log_prob=False,
        refer_model_precision="bfloat16",
    )
    checkpoint = SimpleNamespace(load_path="/unused")
    train = SimpleNamespace(
        checkpoint=checkpoint,
        global_rank=0,
        world_size=1,
        micro_batch_size=1,
        global_batch_size=1,
        gradient_accumulation_steps=1,
        dataloader_batch_size=1,
        dyn_bsz=True,
        dyn_bsz_runtime="main",
        dyn_bsz_count_mode="total",
        dyn_bsz_physical_overflow_ratio=1.5,
        pad_to_length=False,
        bsz_warmup_ratio=0,
        bsz_warmup_init_mbtoken=200,
        seed=42,
        num_train_epochs=1,
        max_steps=None,
    )
    loader = SimpleNamespace(
        type="native",
        num_workers=0,
        worker_num_threads=None,
        prefetch_factor=None,
        persistent_workers=False,
        in_order=True,
        drop_last=True,
        shuffle=False,
        pin_memory=False,
        use_background_prefetcher=False,
    )
    data = SimpleNamespace(
        train_path="fixture",
        train_size=64,
        train_sample=1,
        dyn_bsz_buffer_size=1,
        max_seq_len=64,
        data_type="dpo",
        datasets_type="mapping",
        dataset_repeat=False,
        multisource_datasets_type="mapping",
        dataset_name="mapping",
        enable_multisource=False,
        text_keys="chosen",
        silent_exception=False,
        resume_input_contract="sha256:" + "1" * 64,
        resume_input_deterministic=True,
        dataloader=loader,
    )
    accelerator = SimpleNamespace(
        dp_size=1,
        dp_replicate_size=1,
        dp_shard_size=1,
        ep_size=1,
        ep_outside=False,
        extra_parallel_sizes=[],
        extra_parallel_names=[],
        extra_parallel_placement_innermost=[],
        tp_size=1,
        pp_size=1,
        ulysses_size=1,
        cp_size=1,
    )
    args = SimpleNamespace(
        dpo_config=config, train=train, data=data, model=SimpleNamespace(accelerator=accelerator), train_steps=10
    )
    trainer.base = SimpleNamespace(
        args=args,
        train_dataloader=MagicMock(),
    )
    trainer.base.train_dataloader._dataloader.dataset._data._fingerprint = "mock-fingerprint"
    trainer.policy_model = SimpleNamespace(
        tokenizer=_DeclaredTokenizer(),
        chat_template=None,
        parallel_state=SimpleNamespace(dp_size=1, dp_rank=0),
        has_trainable_parameters=False,
    )
    trainer._dpo_producer_identity = dpo_producer_identity(trainer.policy_model.tokenizer, None, None)
    trainer._dpo_transform_max_seq_len = 64
    trainer._dpo_objective_parameters = _dpo_objective_parameters(config)
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(args)
    trainer._dpo_epoch_step = 0
    trainer._dpo_epoch_complete = False
    return trainer


@pytest.mark.parametrize(
    "current,saved,allow_legacy,allow_legacy_objective,raises",
    [
        (False, None, False, False, True),
        (False, None, True, False, True),
        (False, None, True, True, True),
        (True, None, True, True, True),
        (True, {"version": 2, "enabled": True, "plaintext_transform_version": 1}, False, False, True),
        (True, {"version": 2, "enabled": True, "plaintext_transform_version": 1}, False, True, True),
        (False, {"version": 2, "enabled": False, "plaintext_transform_version": 1}, False, True, True),
        (False, {"version": 2, "enabled": True, "plaintext_transform_version": 1}, True, True, True),
        (True, {"version": 1, "enabled": True}, True, True, True),
        (True, {"version": 4, "enabled": True}, True, True, True),
        (True, {"version": 2, "enabled": 1, "plaintext_transform_version": 1}, True, True, True),
        (True, {"version": 2, "enabled": True, "plaintext_transform_version": 2}, True, True, True),
        (
            True,
            {
                "version": 3,
                "enabled": True,
                "plaintext_transform_version": 1,
                "objective_normalization": "global_pair_mean_v1",
            },
            False,
            False,
            True,
        ),
        (
            False,
            {
                "version": 3,
                "enabled": False,
                "plaintext_transform_version": 1,
                "objective_normalization": "global_pair_mean_v1",
            },
            False,
            False,
            True,
        ),
        (
            True,
            {
                "version": 5,
                "enabled": True,
                "plaintext_transform_version": 1,
                "conversation_transform_version": 1,
                "objective_normalization": "global_pair_mean_v1",
                "producer_contract_version": 1,
                "audited_unpadded_tokenizer_sha256": None,
                "producer_identity": dpo_producer_identity(_DeclaredTokenizer(), None, None),
                "transform_max_seq_len": 64,
                "objective_parameters": {
                    "beta": 0.1,
                    "label_smoothing": 0.0,
                    "reference_free": False,
                    "loss_type": "sigmoid",
                    "average_log_prob": False,
                    "refer_model_precision": "bfloat16",
                    "audited_unpadded_tokenizer_sha256": None,
                },
            },
            False,
            False,
            False,
        ),
        (
            True,
            {"version": 3, "enabled": True, "plaintext_transform_version": 1, "objective_normalization": "unknown"},
            True,
            True,
            True,
        ),
    ],
)
def test_checkpoint_mode_contract(current, saved, allow_legacy, allow_legacy_objective, raises):
    trainer = _trainer(current, allow_legacy, allow_legacy_objective)
    if not raises:
        saved = trainer.dpo_provenance_checkpoint_state()
    if raises:
        with pytest.raises(ValueError):
            trainer.validate_dpo_provenance_checkpoint(saved)
    else:
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_portable_fingerprint_checkpoint_recovery_across_tokenizer_directories(tmp_path):
    from tokenizers import Tokenizer as BackendTokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from veomni.utils.dpo_provenance import dpo_tokenizer_fingerprint

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=BackendTokenizer(WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]")), unk_token="[UNK]"
    )
    roots = [tmp_path / "one", tmp_path / "two"]
    for root in roots:
        tokenizer.save_pretrained(root)
    first, second = [PreTrainedTokenizerFast.from_pretrained(root) for root in roots]
    fingerprint = dpo_tokenizer_fingerprint(first, portable=True)
    trainer = _trainer(True)
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = fingerprint
    trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    trainer.policy_model.tokenizer = first
    trainer._dpo_producer_identity = dpo_producer_identity(first, None, fingerprint)
    saved = trainer.dpo_provenance_checkpoint_state()
    trainer.policy_model.tokenizer = second
    trainer.validate_dpo_provenance_checkpoint(saved)
    second.add_tokens(["changed"])
    with pytest.raises(ValueError):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_checkpoint_rejects_implicit_legacy_to_portable_fingerprint_migration():
    trainer = _trainer(True)
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = "a" * 64
    trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    saved = trainer.dpo_provenance_checkpoint_state()
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = "v2:" + "a" * 64
    trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_checkpoint_rejects_a_different_audited_tokenizer():
    trainer = _trainer(True)
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = "a" * 64
    trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    saved = trainer.dpo_provenance_checkpoint_state()
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = "b" * 64
    trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(saved)


@pytest.mark.parametrize("fingerprint", ["a" * 64, "v2:" + "b" * 64])
def test_dpo_config_accepts_versioned_and_legacy_audit(fingerprint):
    trainer = _trainer(True)
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = fingerprint
    assert _dpo_objective_parameters(trainer.base.args.dpo_config)["audited_unpadded_tokenizer_sha256"] == fingerprint


@pytest.mark.parametrize("selection_kind", ["torchao", "qat", "deepgemm", "per_site"])
def test_dpo_resume_binds_reference_low_precision_ops(selection_kind):
    from veomni.ops.registry import OpsSelection, SiteOverride

    trainer = _trainer(True)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    args = trainer.base.args
    old = trainer.dpo_provenance_checkpoint_state()
    trainer.validate_dpo_provenance_checkpoint(old)
    selection = (
        selection_kind
        if selection_kind != "per_site"
        else OpsSelection(name="eager", overrides=[SiteOverride("proj", "torchao", {"dtype": "fp8"})])
    )
    args.model.ops_implementation = SimpleNamespace(linear_implementation=selection)
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(args)
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(old)
    current = trainer.dpo_provenance_checkpoint_state()
    trainer.validate_dpo_provenance_checkpoint(current)

    args.model.ops_implementation.linear_implementation = "eager"
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(args)
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(current)


@pytest.mark.parametrize(("before", "after"), [("none", "eager"), ("eager", "none"), ("eager", "triton")])
def test_dpo_resume_requires_same_scalar_kv_rounding(before, after):
    trainer = _trainer(True)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    args = trainer.base.args
    args.model.ops_implementation = SimpleNamespace(kv_round_implementation=before)
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(args)
    saved = trainer.dpo_provenance_checkpoint_state()
    assert saved["recovery_geometry"]["reference_model"]["site_ops"]["kv_round_implementation"] == before
    trainer.validate_dpo_provenance_checkpoint(saved)

    args.model.ops_implementation.kv_round_implementation = after
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(args)
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_dpo_resume_rejects_v9_checkpoint_without_scalar_kv_proof():
    trainer = _trainer(True)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    saved = copy.deepcopy(trainer.dpo_provenance_checkpoint_state())
    saved["version"] = 9
    saved["recovery_geometry"]["reference_model"].pop("site_ops")
    with pytest.raises(ValueError, match="v9 does not attest KV rounding"):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_dpo_resume_rejects_changed_dataset_fingerprint():
    trainer = _trainer(True)
    saved = trainer.dpo_provenance_checkpoint_state()
    trainer.base.train_dataloader._dataloader.dataset._data._fingerprint = "different"
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(saved)


@pytest.mark.parametrize("source_change", ["generator", "sampler_drop_last", "worker_init"])
def test_dpo_resume_rejects_unproven_source_runtime_at_save(source_change):
    trainer = _trainer(True)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    source = trainer.base.train_dataloader
    if source_change == "generator":
        source.generator = torch.Generator().manual_seed(999)
    elif source_change == "sampler_drop_last":
        source.sampler.drop_last = True
    else:
        source.worker_init_fn = lambda _: torch.manual_seed(33)
    saved = trainer.dpo_provenance_checkpoint_state()
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    with pytest.raises(ValueError, match="provenance mode"):
        trainer.validate_dpo_provenance_checkpoint(saved)


@pytest.mark.parametrize("field", ["resume_input_contract", "resume_input_deterministic"])
def test_dpo_resume_requires_attested_deterministic_input(field):
    trainer = _trainer(True)
    setattr(trainer.base.args.data, field, None)
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    saved = trainer.dpo_provenance_checkpoint_state()
    with pytest.raises(ValueError, match="attest"):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_dpo_resume_rejects_missing_rng_before_loading_cursor(monkeypatch):
    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0, epoch=0)
    trainer.base.train_dataloader = _native_map_loader(list(range(6)))
    cursor = trainer.base.train_dataloader.state_dict()
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="saved CPU RNG"):
        callback.load_global_state()
    assert trainer.base.state.global_step == 0


@pytest.mark.parametrize("fingerprint", ["v2:" + "A" * 64, "v2:" + "a" * 63, "v2:v2:" + "a" * 64, 42])
def test_dpo_config_rejects_malformed_versioned_audit(fingerprint):
    trainer = _trainer(True)
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = fingerprint
    with pytest.raises(ValueError, match="lowercase SHA-256 digest"):
        _dpo_objective_parameters(trainer.base.args.dpo_config)


@pytest.mark.parametrize(
    "dynamic,ending",
    [
        (False, "step"),
        (True, "step"),
        (True, "step_buffer"),
        (False, "early_eof"),
        (False, "within"),
        (True, "within"),
    ],
)
def test_dpo_epoch_boundary_resume_starts_fresh_sampler(monkeypatch, dynamic, ending):
    def build():
        data = [{"id": i, "attention_mask": torch.ones(1, dtype=torch.int64)} for i in range(6)]
        loader = _native_map_loader(data, shuffle=True, collate_fn=lambda x: x[0])
        if dynamic:
            return DynamicBatchSizeDataLoader(
                loader,
                TextBatchingStrategy(token_micro_bsz=1, buffer_size=2 if ending == "step_buffer" else 1),
                num_micro_batch=1,
                length=3,
            )
        return loader

    def sample_id(item):
        return item[0][0]["id"] if dynamic else item["id"]

    original = build()
    original.set_epoch(0)
    it = iter(original)
    n = {"step": 3, "step_buffer": 3, "early_eof": 6, "within": 2}[ending]
    for _ in range(n):
        next(it)
    if ending == "early_eof":
        with pytest.raises(StopIteration):
            next(it)
    cursor = copy.deepcopy(original.state_dict())
    if ending == "within":
        expected = [sample_id(next(it))]
    else:
        original.set_epoch(1)
        expected_iter = iter(original)
        expected = [sample_id(next(expected_iter)) for _ in range(3)]

    trainer = _trainer(True)
    trainer.base.args.train.num_train_epochs = 2
    trainer.base.args.train.dyn_bsz = dynamic
    trainer.base.args.train_steps = 10 if ending == "early_eof" else 3
    trainer.base.args.data.dataloader.shuffle = True
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    trainer.base.train_dataloader = build()
    trainer.base.state = SimpleNamespace(global_step=0, epoch=0)
    checkpoint = {
        "global_step": n,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": n, "epoch_complete": ending == "early_eof"},
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
        "train_dataloader": cursor,
    }
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: checkpoint
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    callback.load_global_state()
    expected_position = (0, 2) if ending == "within" else (1, 0)
    assert (trainer.start_epoch, trainer.start_step) == expected_position
    trainer.train_dataloader.set_epoch(expected_position[0])
    restored_iter = iter(trainer.train_dataloader)
    actual = [sample_id(next(restored_iter)) for _ in range(len(expected))]
    assert actual == expected


def test_dpo_epoch_end_refreshes_checkpoint_position_without_changing_sft_behavior():
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = _trainer(True)
    callback.dcp_every_n_epochs = 0
    callback.save_hf_weights = False
    callback._last_saved_step = 3
    callback.save_global_state = MagicMock()
    state = SimpleNamespace(epoch=0, global_step=3)
    callback.on_epoch_end(state)
    callback.save_global_state.assert_called_once_with(
        state, require_optimizer_checkpoint=False, refresh_epoch_state=True
    )

    callback.trainer = SimpleNamespace()
    callback.save_global_state.reset_mock()
    callback.on_epoch_end(state)
    callback.save_global_state.assert_not_called()


def test_dpo_epoch_refresh_capture_failure_preserves_the_step(tmp_path):
    from tests.checkpoints.test_multi_optimizer_trainer_step import _complete_stub_checkpoint, _trainer
    from veomni.checkpoint import layout

    trainer = _trainer(tmp_path)
    trainer.args.train.world_size = 1
    root = layout.step_dir(str(tmp_path), 3)
    _complete_stub_checkpoint(root, world_size=1)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._last_saved_step = 3
    callback.state_dict = MagicMock(side_effect=ValueError("injected cursor failure"))
    before = Path(layout.manifest_path(root)).read_bytes()
    with pytest.raises(ValueError, match="injected cursor failure"):
        callback.save_global_state(SimpleNamespace(global_step=3, epoch=0), refresh_epoch_state=True)
    assert layout.checkpoint_is_complete(root)
    assert Path(layout.manifest_path(root)).read_bytes() == before


@pytest.mark.parametrize("same_output", [False, True])
def test_finished_dpo_resume_preserves_position_at_train_end(monkeypatch, same_output):
    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0, epoch=0)
    trainer.base.args.train.dyn_bsz = False
    trainer.base.train_dataloader = _native_map_loader(list(range(6)))
    trainer.base.environ_meter = MagicMock()
    trainer.base.args.train.checkpoint.save_path = "/output/checkpoints"
    trainer.base.args.train.checkpoint.load_path = (
        "/output/checkpoints/global_step_2" if same_output else "/old/checkpoints/global_step_2"
    )
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    cursor = trainer.train_dataloader.state_dict()
    position = {"epoch": 0, "step_in_epoch": 2, "epoch_complete": True}
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 2,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": position,
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    callback.load_global_state()
    assert (trainer.start_epoch, trainer.start_step) == (1, 0)
    assert (trainer.state.epoch, trainer._dpo_epoch_step, trainer._dpo_epoch_complete) == (0, 2, True)
    callback.save_hf_weights = True
    saved = []
    callback.save_global_state = lambda state: saved.append(callback.state_dict(state))
    callback.on_train_end(trainer.state)
    if same_output:
        assert not saved
    else:
        assert saved[0]["dpo_position"] == position
        assert saved[0]["train_dataloader"] is cursor


@pytest.mark.parametrize("dynamic", [False, True])
def test_pending_epoch_end_does_not_prefetch_the_previous_epoch(monkeypatch, dynamic):
    def build():
        data = [{"id": i, "attention_mask": torch.ones(1, dtype=torch.int64)} for i in range(12)]
        loader = _native_map_loader(data, workers=2, shuffle=True, collate_fn=lambda x: x[0])
        if dynamic:
            return DynamicBatchSizeDataLoader(
                loader,
                TextBatchingStrategy(token_micro_bsz=1, buffer_size=2),
                num_micro_batch=1,
                length=3,
            )
        return loader

    def sample_id(item):
        return item[0][0]["id"] if dynamic else item["id"]

    original = build()
    original.set_epoch(0)
    iterator = iter(original)
    for _ in range(3):
        next(iterator)
    cursor = copy.deepcopy(original.state_dict())
    original.set_epoch(1)
    iterator = iter(original)
    expected = [sample_id(next(iterator)) for _ in range(3)]

    trainer = _trainer(True)
    trainer.base.args.train.num_train_epochs = 2
    trainer.base.args.train_steps = 3
    trainer.base.args.train.dyn_bsz = dynamic
    trainer.base.args.data.dataloader.num_workers = 2
    trainer.base.args.data.dataloader.shuffle = True
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    trainer.base.train_dataloader = build()
    trainer.base.state = SimpleNamespace(global_step=0, epoch=0)
    trainer.base.environ_meter = MagicMock()
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 3,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 3, "epoch_complete": False},
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
        "train_dataloader": cursor,
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    callback.load_global_state()
    assert trainer._dpo_pending_epoch_end == (0, 3)
    trainer._dpo_epoch_complete = True
    callback.dcp_every_n_epochs = 1
    callback.save_hf_weights = False
    saved_states = []
    callback.save_global_state = lambda state, **_: saved_states.append(callback.state_dict(state))
    callback.on_epoch_end(trainer.state)
    assert saved_states[0]["dpo_position"]["epoch_complete"] is True
    trainer._dpo_pending_epoch_end = None
    trainer._dpo_pending_loader_state = None
    trainer.train_dataloader.set_epoch(1)
    resumed = iter(trainer.train_dataloader)
    actual = [sample_id(next(resumed)) for _ in range(3)]
    assert actual == expected


def test_checkpoint_mode_is_checked_before_loader_restore(monkeypatch):
    trainer = _trainer(True)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {"global_step": 3, "train_dataloader": {"cursor": 7}}
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError), match="trainer state|provenance"):
        callback.load_global_state()
    trainer.train_dataloader.load_state_dict.assert_not_called()


def test_checkpoint_requires_rank_local_loader_cursor(monkeypatch):
    trainer = _trainer(True)
    protocol = trainer.dpo_provenance_checkpoint_state()
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {"global_step": 3, "dpo_provenance_protocol": protocol}
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError), match="rank-local dataloader cursor"):
        callback.load_global_state()
    trainer.train_dataloader.load_state_dict.assert_not_called()


@pytest.mark.parametrize("field", ["gradient_accumulation_steps", "global_batch_size", "dyn_bsz_count_mode"])
def test_checkpoint_rejects_changed_batch_geometry(field):
    trainer = _trainer(True)
    saved = copy.deepcopy(trainer.dpo_provenance_checkpoint_state())
    setattr(trainer.base.args.train, field, "changed")
    with pytest.raises(ValueError, match="geometry changed"):
        trainer.validate_dpo_provenance_checkpoint(saved)


@pytest.mark.parametrize("field", ["dataset_repeat", "datasets_type", "multisource_datasets_type"])
def test_checkpoint_rejects_changed_dataset_policy(field):
    trainer = _trainer(True)
    saved = copy.deepcopy(trainer.dpo_provenance_checkpoint_state())
    setattr(trainer.base.args.data, field, "changed")
    with pytest.raises(ValueError, match="geometry changed"):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_checkpoint_rejects_changed_loader_type():
    trainer = _trainer(True)
    saved = copy.deepcopy(trainer.dpo_provenance_checkpoint_state())
    trainer.base.args.data.dataloader.type = "other"
    with pytest.raises(ValueError, match="geometry changed"):
        trainer.validate_dpo_provenance_checkpoint(saved)


@pytest.mark.parametrize("dataset_name", ["iterable", "interleave", "veomni_weighted_multisource"])
def test_checkpoint_rejects_unverified_iterable_and_multisource_cursor(dataset_name):
    trainer = _trainer(True)
    trainer.base.args.data.dataset_name = dataset_name
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    saved = trainer.dpo_provenance_checkpoint_state()
    with pytest.raises(ValueError, match="mapping dataset with a verified cursor"):
        trainer.validate_dpo_provenance_checkpoint(saved)


@pytest.mark.parametrize(
    ("epoch", "step", "complete", "expected"),
    [(0, 5, False, (0, 5)), (0, 5, True, (1, 0)), (0, 10, False, (1, 0)), (1, 2, False, (1, 2))],
)
def test_dpo_restores_explicit_position_after_short_epoch(epoch, step, complete, expected):
    trainer = _trainer(True)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._restore_position(
        {
            "global_step": 12,
            "torch_rng_state": torch.get_rng_state(),
            "dpo_position": {"epoch": epoch, "step_in_epoch": step, "epoch_complete": complete},
        }
    )
    assert (trainer.start_epoch, trainer.start_step) == expected


@pytest.mark.parametrize("case", ["out_of_order", "worker_dynamic", "prefetch_flush"])
def test_dpo_rejects_unsupported_exact_resume_data_loader(case):
    trainer = _trainer(True)
    if case == "out_of_order":
        trainer.base.args.data.dataloader.num_workers = 2
        trainer.base.args.data.dataloader.in_order = False
    elif case == "worker_dynamic":
        trainer.base.args.train.dyn_bsz_runtime = "worker"
    else:
        trainer.base.args.data.dataloader.use_background_prefetcher = True
        trainer.base.args.data.dataloader.drop_last = False
    with pytest.raises(ValueError, match="DPO exact recovery"):
        _dpo_recovery_geometry(trainer.base.args)


@pytest.mark.parametrize("case", ["persistent_workers", "background_prefetch"])
def test_dpo_unsupported_rng_recovery_does_not_disable_fresh_training(case):
    trainer = _trainer(True)
    loader = trainer.base.args.data.dataloader
    if case == "persistent_workers":
        loader.num_workers = 2
        loader.persistent_workers = True
    else:
        loader.use_background_prefetcher = True
        loader.drop_last = True
    # These settings can still run fresh training and be described in a save.
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    saved = trainer.dpo_provenance_checkpoint_state()
    with pytest.raises(ValueError, match="DPO exact recovery does not yet support"):
        trainer.validate_dpo_provenance_checkpoint(saved)


def test_dpo_recovery_rejects_changed_dynamic_microbatch_count(monkeypatch):
    from veomni.data.dynamic_batching import DynamicBatchSizeDataLoader, TextBatchingStrategy

    trainer = _trainer(True)
    trainer.base.train_dataloader = DynamicBatchSizeDataLoader(
        _native_map_loader(list(range(8))),
        TextBatchingStrategy(token_micro_bsz=2, buffer_size=1),
        num_micro_batch=2,
        length=8,
    )
    cursor = trainer.base.train_dataloader.state_dict()
    cursor["num_micro_batch"] = 1
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError), match="microbatch geometry"):
        callback.load_global_state()


def test_dpo_recovery_rejects_boolean_dynamic_microbatch_count(monkeypatch):
    trainer = _trainer(True)
    trainer.base.train_dataloader = DynamicBatchSizeDataLoader(
        _native_map_loader(list(range(8))), TextBatchingStrategy(token_micro_bsz=1, buffer_size=1), length=8
    )
    cursor = trainer.base.train_dataloader.state_dict()
    cursor["num_micro_batch"] = True
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="microbatch geometry"):
        callback.load_global_state()


@pytest.mark.parametrize("cursor_step", [0, 2, True])
def test_dpo_recovery_rejects_cursor_and_position_step_mismatch(monkeypatch, cursor_step):
    trainer = _trainer(True)
    trainer.base.train_dataloader = DynamicBatchSizeDataLoader(
        _native_map_loader(list(range(8))), TextBatchingStrategy(token_micro_bsz=1, buffer_size=1), length=8
    )
    cursor = trainer.base.train_dataloader.state_dict()
    cursor["step"] = cursor_step
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="cursor step differs"):
        callback.load_global_state()


@pytest.mark.parametrize("boundary", [False, True])
def test_dpo_recovery_rejects_private_cursor_fields(monkeypatch, boundary):
    trainer = _trainer(True)
    loader = DynamicBatchSizeDataLoader(
        _native_map_loader([0]), TextBatchingStrategy(token_micro_bsz=1, buffer_size=1), length=1
    )
    trainer.base.train_dataloader = loader
    cursor = loader.state_dict()
    cursor["step"] = 1
    cursor["_dpo_disallow_implicit_restart"] = False
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": boundary},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="unsupported fields"):
        callback.load_global_state()
    with pytest.raises(ValueError, match="unsupported fields"):
        loader.load_next_epoch_buffer(cursor)
    loader._dpo_disallow_implicit_restart = True
    with pytest.raises(ValueError, match="unsupported fields"):
        loader.load_state_dict(cursor)


@pytest.mark.parametrize("mutation", ["missing_strategy", "token_budget", "buffer_size", "missing_source"])
def test_dpo_recovery_rejects_incomplete_or_incompatible_dynamic_cursor(monkeypatch, mutation):
    trainer = _trainer(True)
    loader = DynamicBatchSizeDataLoader(
        _native_map_loader([0]), TextBatchingStrategy(token_micro_bsz=1, buffer_size=1), length=1
    )
    trainer.base.train_dataloader = loader
    cursor = loader.state_dict()
    cursor["step"] = 1
    cursor["dataloader_state"] = {"cursor": 1}
    if mutation == "missing_strategy":
        cursor.pop("batching_strategy")
    elif mutation == "token_budget":
        cursor["batching_strategy"].token_micro_bsz = 2
    elif mutation == "buffer_size":
        cursor["batching_strategy"].buffer_size = 2
    else:
        cursor.pop("dataloader_state")
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="batching configuration differs|missing required fields|exactly one"):
        callback.load_global_state()


def test_dpo_custom_dynamic_source_is_rejected_before_set_epoch_or_restore(monkeypatch):
    class CustomSource:
        def __init__(self):
            self.epoch_calls = 0
            self.restore_calls = 0
            self.dataset = SimpleNamespace(_data=SimpleNamespace(_fingerprint="custom-fixture"))

        def state_dict(self):
            return {"cursor": 1}

        def set_epoch(self, _epoch):
            self.epoch_calls += 1

        def load_state_dict(self, _state):
            self.restore_calls += 1

    trainer = _trainer(True)
    source = CustomSource()
    loader = DynamicBatchSizeDataLoader(source, TextBatchingStrategy(token_micro_bsz=1, buffer_size=1), length=1)
    trainer.base.train_dataloader = loader
    cursor = loader.state_dict()
    cursor["step"] = 1
    cursor["_veomni_resume_phase"] = "after_yield"
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="native dataloader and stateful sampler"):
        callback.load_global_state()
    assert source.epoch_calls == source.restore_calls == 0


@pytest.mark.parametrize(
    "mismatch",
    [
        "shuffle",
        "seed",
        "workers",
        "in_order",
        "batch_size",
        "drop_last",
        "dp_size",
        "dp_rank",
        "batching_mode",
        "generator",
        "snapshot",
        "sampler_drop_last",
    ],
)
def test_dpo_recovery_rejects_native_loader_configuration_mismatch(monkeypatch, mismatch):
    trainer = _trainer(True)
    trainer.base.args.train.dyn_bsz = False
    trainer.base.state = SimpleNamespace(global_step=0)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    cursor = trainer.base.train_dataloader.state_dict()
    config = trainer.base.args.data.dataloader
    if mismatch == "shuffle":
        config.shuffle = True
    elif mismatch == "seed":
        trainer.base.args.train.seed = 43
    elif mismatch == "workers":
        config.num_workers = 1
    elif mismatch == "in_order":
        config.in_order = False
    elif mismatch == "batch_size":
        trainer.base.args.train.dataloader_batch_size = 2
    elif mismatch == "drop_last":
        config.drop_last = False
    elif mismatch == "dp_size":
        trainer.policy_model.parallel_state.dp_size = 2
    elif mismatch == "dp_rank":
        trainer.policy_model.parallel_state.dp_rank = 1
    elif mismatch == "generator":
        trainer.base.train_dataloader.generator = torch.Generator().manual_seed(999)
    elif mismatch == "snapshot":
        trainer.base.train_dataloader.snapshot_every_n_steps = 5
    elif mismatch == "sampler_drop_last":
        trainer.base.train_dataloader.sampler.drop_last = True
    else:
        trainer.base.args.train.dyn_bsz = True
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="runtime differs|batching mode differs"):
        callback.load_global_state()
    assert trainer.state.global_step == 0


@pytest.mark.parametrize(
    ("cursor", "expected"), [({}, "rank-local dataloader cursor"), ({"bogus": 7}, "_num_yielded")]
)
def test_real_stateful_loader_rejects_empty_or_lazy_invalid_cursor(monkeypatch, cursor, expected):
    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0)
    trainer.base.start_step = 1
    trainer.base.args.train.dyn_bsz = False
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 3,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 3, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError, AssertionError), match=expected):
        callback.load_global_state()


def test_real_stateful_loader_eager_validation_preserves_next_item(monkeypatch):
    original = _native_map_loader(list(range(8)))
    iterator = iter(original)
    next(iterator)
    next(iterator)
    cursor = original.state_dict()
    expected = next(iterator)
    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0)
    trainer.base.start_step = 1
    trainer.base.start_epoch = 0
    trainer.base.args.train.dyn_bsz = False
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
    trainer.base.train_dataloader = _native_map_loader(list(range(8)))
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 2,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 2, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    callback.load_global_state()
    torch.testing.assert_close(next(iter(trainer.train_dataloader)), expected, rtol=0, atol=0)


def test_dpo_recovery_rejects_legacy_dynamic_cursor_without_phase(monkeypatch):
    from veomni.data.dynamic_batching import DynamicBatchSizeDataLoader, TextBatchingStrategy

    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0)
    trainer.base.train_dataloader = DynamicBatchSizeDataLoader(
        _native_map_loader(list(range(8))), TextBatchingStrategy(token_micro_bsz=2, buffer_size=1), length=8
    )
    cursor = {"step": 1, "num_micro_batch": 1, "dataloader_state": {"cursor": 1}}
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError), match="exact-resume phase"):
        callback.load_global_state()


@pytest.mark.parametrize("workers", [0, 2])
def test_dpo_recovery_eager_validation_preserves_dynamic_loader_cursor(monkeypatch, workers):
    def build():
        samples = [{"id": i, "attention_mask": torch.ones(1, dtype=torch.int64)} for i in range(100)]
        source = _native_map_loader(samples, workers=workers, collate_fn=lambda x: x[0])
        loader = DynamicBatchSizeDataLoader(
            source,
            TextBatchingStrategy(token_micro_bsz=4, buffer_size=1, bsz_warmup_steps=3, bsz_warmup_init_mbtoken=1),
            num_micro_batch=1,
            length=10,
        )
        loader._strict_resume_contract = True
        loader._dpo_disallow_implicit_restart = True
        return loader

    original = build()
    iterator = iter(original)
    next(iterator)
    cursor = original.state_dict()
    expected = [[sample["id"] for sample in batch] for batch in next(iterator)]
    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0)
    trainer.base.start_step = 1
    trainer.base.start_epoch = 0
    trainer.base.train_dataloader = build()
    trainer.args.data.dataloader.num_workers = workers
    trainer.args.data.dataloader.prefetch_factor = 1 if workers else None
    trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.args)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    callback.load_global_state()
    actual = [[sample["id"] for sample in batch] for batch in next(iter(trainer.train_dataloader))]
    assert actual == expected


def test_dpo_recovery_rejects_exhausted_cursor_inside_an_epoch(monkeypatch):
    samples = [{"id": i, "attention_mask": torch.ones(1, dtype=torch.int64)} for i in range(20)]
    source = _native_map_loader(samples, collate_fn=lambda x: x[0])
    loader = DynamicBatchSizeDataLoader(source, TextBatchingStrategy(token_micro_bsz=4, buffer_size=1), length=10)
    loader._strict_resume_contract = True
    next(iter(loader))
    cursor = loader.state_dict()
    assert cursor["_veomni_resume_phase"] == "after_yield"
    cursor["_veomni_resume_phase"] = "done"
    trainer = _trainer(True)
    trainer.base.state = SimpleNamespace(global_step=0)
    trainer.base.start_step = 1
    trainer.base.start_epoch = 0
    trainer.base.train_dataloader = loader
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 1,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 1, "epoch_complete": False},
        "train_dataloader": cursor,
        "dpo_provenance_protocol": trainer.dpo_provenance_checkpoint_state(),
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises(ValueError, match="exhausted before its epoch is complete"):
        callback.load_global_state()


@pytest.mark.parametrize("mutation", ["template", "tokenizer", "split_special_tokens", "max_seq_len", "beta"])
def test_live_producer_is_checked_before_loader_restore(monkeypatch, mutation):
    from tokenizers import Tokenizer as BackendTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    from veomni.data.chat_template import ChatmlTemplate, DefaultTemplate

    trainer = _trainer(True)
    backend = BackendTokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "a": 2}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    trainer.policy_model.tokenizer = tokenizer
    trainer.policy_model.chat_template = ChatmlTemplate(tokenizer)
    trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256 = dpo_tokenizer_fingerprint(tokenizer)
    trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    trainer._dpo_producer_identity = dpo_producer_identity(
        tokenizer, trainer.policy_model.chat_template, trainer.base.args.dpo_config.audited_unpadded_tokenizer_sha256
    )
    saved = trainer.dpo_provenance_checkpoint_state()
    if mutation == "template":
        trainer.policy_model.chat_template = DefaultTemplate(tokenizer)
    elif mutation == "tokenizer":
        tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
            single="[PAD] [PAD] $A", special_tokens=[("[PAD]", 1)]
        )
    elif mutation == "split_special_tokens":
        tokenizer.split_special_tokens = not tokenizer.split_special_tokens
    elif mutation == "max_seq_len":
        trainer._dpo_transform_max_seq_len = 32
    else:
        trainer.base.args.dpo_config.beta = 0.2
        trainer._dpo_objective_parameters = _dpo_objective_parameters(trainer.base.args.dpo_config)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: {
        "global_step": 3,
        "torch_rng_state": torch.get_rng_state(),
        "dpo_position": {"epoch": 0, "step_in_epoch": 3, "epoch_complete": False},
        "train_dataloader": {"cursor": 7, "buffer": [{"input_ids": [1, 2, 3]}]},
        "dpo_provenance_protocol": saved,
    }
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError)):
        callback.load_global_state()
    trainer.train_dataloader.load_state_dict.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_missing_checkpoint_trainer_state_does_not_assume_safe_mode(monkeypatch, enabled):
    trainer = _trainer(enabled)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: None
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError), match="trainer state|provenance"):
        callback.load_global_state()
    trainer.train_dataloader.load_state_dict.assert_not_called()


def test_explicit_legacy_resume_cannot_bypass_required_provenance(monkeypatch):
    trainer = _trainer(False, allow_legacy=True, allow_legacy_objective=True)
    callback = GlobalStateCallback.__new__(GlobalStateCallback)
    callback.trainer = trainer
    callback._read_current = lambda _: None
    monkeypatch.setattr("veomni.trainer.callbacks.global_state_callback.dist.is_initialized", lambda: False)
    with pytest.raises((ValueError, RuntimeError), match="provenance"):
        callback.load_global_state()
    trainer.train_dataloader.load_state_dict.assert_not_called()


def test_full_sample_buffer_serialization_keeps_typed_provenance():
    class Tokenizer:
        dpo_unpadded_output_contract = True
        dpo_unpadded_output_contract_id = "test-tokenizer-v1"

        def encode(self, text, add_special_tokens=True):
            return list(range(len(text)))

    feature = process_dpo_example(
        {"chosen": "abc", "rejected": "d"}, tokenizer=Tokenizer(), record_segment_provenance=True
    )[0]
    buffer = io.BytesIO()
    torch.save(copy.deepcopy({"buffer": [feature]}), buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False)["buffer"][0]
    marker = restored[DPO_FEATURE_KEY]
    assert (marker.chosen, marker.rejected, marker.producer_contract_version) == (3, 1, 1)


@pytest.mark.parametrize("exhausted", [False, True])
def test_next_epoch_buffer_validates_legacy_exhaustion_marker(exhausted):
    loader = DynamicBatchSizeDataLoader([], TextBatchingStrategy(token_micro_bsz=1, buffer_size=1), length=1)
    state = loader.state_dict()
    state["dataloader_state"] = {"cursor": 0}
    state["_veomni_source_exhausted"] = exhausted
    if exhausted:
        with pytest.raises(RuntimeError, match="exhausted one-shot"):
            loader.load_next_epoch_buffer(state)
    else:
        loader.load_next_epoch_buffer(state)
        assert "_veomni_source_exhausted" not in vars(loader)


@pytest.mark.parametrize("save_by_idx", [False, True])
def test_dynamic_batch_buffer_restore_preserves_provenance(save_by_idx):
    class Tokenizer:
        dpo_unpadded_output_contract = True
        dpo_unpadded_output_contract_id = "test-tokenizer-v1"

        def encode(self, text, add_special_tokens=True):
            return list(range(len(text)))

    class Dataset(torch.utils.data.IterableDataset):
        output_index_for_resume = False

        def get_item(self, index):
            return process_dpo_example(
                {"chosen": "abc", "rejected": "d"}, tokenizer=Tokenizer(), record_segment_provenance=True
            )

        def __iter__(self):
            return iter([])

    def build():
        return DynamicBatchingSizeDataset(
            Dataset(),
            micro_batch_seq_length=8,
            ready_for_micro_batch_threshold=2,
            dynamic_batching_collate_fn=lambda x: x,
            get_length_fn=get_length_fn,
            save_by_idx=save_by_idx,
        )

    original = build()
    feature = original.dataset.get_item(0)[0]
    original._buffer = [(feature, 4, 4)]
    original._buffer_of_output_index = [(0, 0)]
    original._buffer_token_count = original._buffer_physical_token_count = 4
    serialized = io.BytesIO()
    torch.save(original.state_dict(), serialized)
    serialized.seek(0)
    resumed = build()
    resumed.load_state_dict(torch.load(serialized, weights_only=False))
    marker = resumed._buffer[0][0][DPO_FEATURE_KEY]
    assert (marker.chosen, marker.rejected, marker.producer_contract_version) == (3, 1, 1)


@pytest.mark.parametrize("path_style", ["trailing_slash", "relative", "symlink"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_strict_multi_dpo_pending_epoch_sidecar_survives_second_resume(tmp_path, monkeypatch, path_style, dynamic):
    from tests.data.test_dpo_epoch_resume import _unpack
    from veomni.checkpoint import layout
    from veomni.trainer.callbacks.base import TrainerState

    root = layout.step_dir(str(tmp_path), 3)

    def make_trainer(loaded):
        trainer = _trainer(True)
        train = trainer.base.args.train
        train.dyn_bsz = dynamic
        train.num_train_epochs = 2
        trainer.base.args.train_steps = 3
        train.checkpoint.save_path = str(tmp_path)
        if not loaded:
            train.checkpoint.load_path = None
        elif path_style == "trailing_slash":
            train.checkpoint.load_path = root + "/"
        elif path_style == "symlink":
            alias = tmp_path / "loaded-checkpoint"
            if not alias.exists():
                alias.symlink_to(root, target_is_directory=True)
            train.checkpoint.load_path = str(alias)
        else:
            train.checkpoint.load_path = os.path.relpath(root)
        train.checkpoint.save_steps = 0
        train.checkpoint.save_epochs = 0
        train.checkpoint.save_hf_weights = False
        train.checkpoint.hf_save_steps = 0
        train.checkpoint.hf_save_epochs = 0
        samples = [
            {"id": i, "attention_mask": torch.ones(1, dtype=torch.int64), "labels": torch.ones(1, dtype=torch.int64)}
            for i in range(6)
        ]
        loader = _native_map_loader(samples, collate_fn=_unpack)
        if dynamic:
            loader = DynamicBatchSizeDataLoader(
                loader,
                TextBatchingStrategy(token_micro_bsz=1, buffer_size=1),
                num_micro_batch=1,
                length=3,
                drop_last=True,
            )
            loader._dpo_disallow_implicit_restart = True
            loader._strict_resume_contract = True
        trainer.base.train_dataloader = loader
        trainer.base.data_iterator = None
        trainer.base.environ_meter = MagicMock()
        trainer.base.environ_meter.state_dict.return_value = {}
        trainer.base.channel_loss_callback = None
        trainer.base.offline_cache_writer = None
        trainer.base.state = TrainerState()
        trainer._dpo_recovery_geometry = _dpo_recovery_geometry(trainer.base.args)
        trainer._dpo_pending_epoch_end = None
        trainer._dpo_pending_loader_state = None
        trainer.policy_model.optimizer = SimpleNamespace(_is_multi_optimizer=True)

        class CheckpointStub(SimpleNamespace):
            def confirm_loaded_checkpoint_for_reuse(self, step, generation):
                if (step, generation) != (self._loaded_optimizer_global_step, self._loaded_optimizer_generation):
                    raise RuntimeError("Unproven test checkpoint")
                self._last_saved_step = step
                self._last_saved_optimizer_generation = generation

        trainer.policy_model.checkpoint = CheckpointStub(
            runtime=trainer.policy_model,
            _last_saved_step=-1 if loaded else 3,
            _last_saved_optimizer_generation=None if loaded else "source",
            _loaded_optimizer_global_step=3 if loaded else None,
            _loaded_optimizer_generation="source" if loaded else None,
            _loaded_checkpoint_path=train.checkpoint.load_path if loaded else None,
        )
        return trainer

    monkeypatch.setattr(layout, "checkpoint_is_complete", lambda _: True)
    original = make_trainer(False)
    iterator = iter(original.train_dataloader)
    for _ in range(3):
        next(iterator)
    original._dpo_epoch_step = 3
    original._dpo_epoch_complete = False
    callback = GlobalStateCallback(original)
    callback.save_global_state(TrainerState(global_step=3, epoch=0), require_optimizer_checkpoint=True)
    original.train_dataloader.set_epoch(1)
    expected_iterator = iter(original.train_dataloader)
    expected = [next(expected_iterator) for _ in range(3)]

    resumed = make_trainer(True)
    first = GlobalStateCallback(resumed)
    first.load_global_state()
    assert resumed._dpo_pending_epoch_end == (0, 3)
    assert resumed.model.checkpoint._last_saved_step == 3
    assert resumed.model.checkpoint._last_saved_optimizer_generation == "source"
    resumed._dpo_epoch_complete = True
    first.on_epoch_end(resumed.state)
    extra = torch.load(
        layout.extra_state_path(layout.trainer_state_root(root), 0), map_location="cpu", weights_only=False
    )
    assert extra["_veomni_optimizer_generations"] == {"model": "source"}
    assert extra["dpo_position"]["epoch_complete"] is True

    second = make_trainer(True)
    GlobalStateCallback(second).load_global_state()
    assert (second.start_epoch, second.start_step) == (1, 0)
    assert second.model.checkpoint._last_saved_step == 3
    assert second.model.checkpoint._last_saved_optimizer_generation == "source"
    second.train_dataloader.set_epoch(second.start_epoch)
    restored_iterator = iter(second.train_dataloader)
    actual = [next(restored_iterator) for _ in range(3)]

    def sample_ids(items):
        if dynamic:
            return [tuple(micro[0]["id"] for micro in item) for item in items]
        return [item["id"] for item in items]

    assert sample_ids(actual) == sample_ids(expected)
