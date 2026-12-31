import types
from functools import partial
from typing import Literal

import pytest
from utils import DummyDataset, process_dummy_example

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data import build_dataloader, build_dataset
from veomni.data.dynamic_batching import DynamicBatchSizeDataLoader, TextBatchingStrategy


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _fake_ps(sp_size: int):
    sp_enabled = sp_size > 1
    return types.SimpleNamespace(
        dp_size=1,
        dp_rank=0,
        sp_enabled=sp_enabled,
        sp_size=sp_size,
        sp_rank=0,
    )


@pytest.fixture(scope="session")
def dummy_dataset_ci():
    dummy = DummyDataset(size=40, num_shard=1, dataset_name="ci_dyn_bsz_shared")
    yield dummy
    dummy.clean_cache()


@pytest.mark.parametrize("dataset_name", ["iterable", "mapping"])
@pytest.mark.parametrize("dyn_bsz", [True, False])
@pytest.mark.parametrize("sp_size", [1, 2])
@pytest.mark.parametrize("dyn_bsz_runtime", ["main", "worker"])
def test_build_dataloader_dyn_bsz_sp_filling(
    monkeypatch,
    dummy_dataset_ci,
    dataset_name: str,
    dyn_bsz: bool,
    sp_size: int,
    dyn_bsz_runtime: Literal["main", "worker"],
):
    import veomni.data.data_collator as m_col
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    ps = _fake_ps(sp_size=sp_size)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_col, "get_parallel_state", lambda: ps)

    global_batch_size = 8
    micro_batch_size = 2
    max_seq_len = 100

    if dyn_bsz:
        if dyn_bsz_runtime == "main":
            dataloader_batch_size = 1
        else:
            dataloader_batch_size = global_batch_size // micro_batch_size
    else:
        dataloader_batch_size = global_batch_size

    transform = partial(process_dummy_example, max_seq_len=max_seq_len)

    dataset = build_dataset(
        dataset_name=dataset_name,
        train_path=dummy_dataset_ci.save_path,
        transform=transform,
        seed=0,
    )
    dl = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        dataloader_batch_size=dataloader_batch_size,
        max_seq_len=max_seq_len,
        train_steps=1,
        num_workers=0,
        dyn_bsz=dyn_bsz,
        dyn_bsz_runtime=dyn_bsz_runtime,
        dyn_bsz_buffer_size=1,
        drop_last=True,
        prefetch_factor=None,
        seed=0,
    )

    micro_batches = next(iter(dl))

    if dyn_bsz:
        assert len(micro_batches) == global_batch_size // micro_batch_size
        for micro_batch in micro_batches:
            assert max_seq_len * (micro_batch_size - 1) <= sum(micro_batch["id"]) <= max_seq_len * micro_batch_size
    else:
        assert len(micro_batches) == global_batch_size // micro_batch_size
        for micro_batch in micro_batches:
            assert len(micro_batch["id"]) == micro_batch_size


@pytest.mark.parametrize("dyn_bsz_runtime", ["main", "worker"])
def test_build_dataloader_dyn_bsz_count_mode(
    monkeypatch, dummy_dataset_ci, dyn_bsz_runtime: Literal["main", "worker"]
):
    import veomni.data.data_collator as m_col
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_col, "get_parallel_state", lambda: ps)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    dl = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1 if dyn_bsz_runtime == "main" else 2,
        max_seq_len=16,
        train_steps=1,
        num_workers=0,
        dyn_bsz=True,
        dyn_bsz_runtime=dyn_bsz_runtime,
        dyn_bsz_count_mode="effective",
        dyn_bsz_buffer_size=1,
        drop_last=True,
        prefetch_factor=None,
        seed=0,
    )

    if dyn_bsz_runtime == "main":
        assert isinstance(dl, DynamicBatchSizeDataLoader)
        assert isinstance(dl.batching_strategy, TextBatchingStrategy)
        assert dl.batching_strategy.buffer._get_length_fn is m_ds.get_length_by_labels_fn
        assert dl.batching_strategy.physical_token_cap == 48
        assert dl.batching_strategy.buffer._get_physical_length_fn is m_ds.get_length_fn
    else:
        assert isinstance(dl.dataset, m_ds.DynamicBatchingSizeDataset)
        assert dl.dataset.get_length_fn is m_ds.get_length_by_labels_fn
        assert dl.dataset.physical_token_cap == 48
        assert dl.dataset.get_physical_length_fn is m_ds.get_length_fn


def test_build_dataloader_dyn_bsz_physical_overflow_ratio(monkeypatch, dummy_dataset_ci):
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    dl = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1,
        max_seq_len=16,
        train_steps=1,
        num_workers=0,
        dyn_bsz=True,
        dyn_bsz_runtime="main",
        dyn_bsz_count_mode="effective",
        dyn_bsz_physical_overflow_ratio=1.25,
        dyn_bsz_buffer_size=1,
        drop_last=True,
        prefetch_factor=None,
        seed=0,
    )

    assert dl.batching_strategy.physical_token_cap == 40


def test_build_dataloader_suppresses_persistent_workers_with_zero_workers(monkeypatch, dummy_dataset_ci):
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    dl = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1,
        max_seq_len=16,
        train_steps=1,
        num_workers=0,
        dyn_bsz=True,
        dyn_bsz_runtime="main",
        dyn_bsz_buffer_size=1,
        drop_last=True,
        prefetch_factor=None,
        persistent_workers=True,
        in_order=False,
        seed=0,
    )

    assert dl._dataloader.persistent_workers is False
    assert dl._dataloader.in_order is False


def test_build_dataloader_forwards_worker_scheduling_kwargs(monkeypatch, dummy_dataset_ci):
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    captured = {}

    class FakeDistributedDataloader:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_dl, "DistributedDataloader", FakeDistributedDataloader)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1,
        max_seq_len=16,
        train_steps=1,
        num_workers=2,
        dyn_bsz=False,
        drop_last=True,
        prefetch_factor=2,
        persistent_workers=True,
        in_order=False,
        seed=0,
    )

    assert captured["persistent_workers"] is True
    assert captured["in_order"] is False


def test_build_dataloader_rejects_invalid_physical_overflow_ratio(monkeypatch, dummy_dataset_ci):
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    with pytest.raises(ValueError, match="dyn_bsz_physical_overflow_ratio must be >= 1.0"):
        build_dataloader(
            "native",
            dataset=dataset,
            micro_batch_size=2,
            global_batch_size=4,
            dataloader_batch_size=1,
            max_seq_len=16,
            train_steps=1,
            num_workers=0,
            dyn_bsz=True,
            dyn_bsz_runtime="main",
            dyn_bsz_count_mode="effective",
            dyn_bsz_physical_overflow_ratio=0.5,
            dyn_bsz_buffer_size=1,
            drop_last=True,
            prefetch_factor=None,
            seed=0,
        )


def _capture_snapshot_interval(monkeypatch, dummy_dataset_ci, **kwargs):
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    captured = {}

    class FakeDistributedDataloader:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_dl, "DistributedDataloader", FakeDistributedDataloader)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1,
        max_seq_len=16,
        num_workers=2,
        drop_last=True,
        prefetch_factor=2,
        seed=0,
        **kwargs,
    )
    return captured["snapshot_every_n_steps"]


@pytest.mark.parametrize("dyn_bsz, dyn_bsz_runtime", [(False, "main"), (True, "worker")])
@pytest.mark.parametrize(
    "save_kwargs, expected",
    [
        (dict(save_steps=100), 100),
        (dict(save_steps=0, save_hf_weights=True, hf_save_steps=30), 30),
        (dict(save_steps=100, save_hf_weights=True, hf_save_steps=30), 10),
        (dict(save_steps=100, save_hf_weights=False, hf_save_steps=30), 100),
        (dict(save_steps=0, save_hf_weights=False, save_epochs=1), 50),
        (dict(save_steps=0, save_hf_weights=True, hf_save_steps=0, save_epochs=0), 50),
        (dict(save_steps=0, save_hf_weights=False, save_epochs=0), None),
    ],
)
def test_build_dataloader_snapshot_interval_follows_checkpoint_cadence(
    monkeypatch, dummy_dataset_ci, dyn_bsz, dyn_bsz_runtime, save_kwargs, expected
):
    got = _capture_snapshot_interval(
        monkeypatch,
        dummy_dataset_ci,
        train_steps=50,
        dyn_bsz=dyn_bsz,
        dyn_bsz_runtime=dyn_bsz_runtime,
        **save_kwargs,
    )
    assert got == expected


def test_build_dataloader_snapshot_interval_dyn_bsz_main_keeps_every_step(monkeypatch, dummy_dataset_ci):
    got = _capture_snapshot_interval(
        monkeypatch,
        dummy_dataset_ci,
        train_steps=50,
        dyn_bsz=True,
        dyn_bsz_runtime="main",
        save_steps=100,
        hf_save_steps=30,
    )
    assert got == 1


def test_build_dataloader_moves_pin_memory_to_dyn_bsz_wrapper(monkeypatch, dummy_dataset_ci):
    import veomni.data.data_loader as m_dl
    import veomni.data.dataset as m_ds

    ps = _fake_ps(sp_size=1)
    monkeypatch.setattr(m_dl, "get_parallel_state", lambda: ps)
    monkeypatch.setattr(m_ds, "get_parallel_state", lambda: ps)

    dataset = build_dataset(
        dataset_name="iterable",
        train_path=dummy_dataset_ci.save_path,
        transform=partial(process_dummy_example, max_seq_len=16),
        seed=0,
    )
    dl_pinned = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1,
        max_seq_len=16,
        train_steps=1,
        num_workers=0,
        dyn_bsz=True,
        dyn_bsz_runtime="main",
        dyn_bsz_buffer_size=1,
        drop_last=True,
        prefetch_factor=None,
        pin_memory=True,
        seed=0,
    )
    assert isinstance(dl_pinned, DynamicBatchSizeDataLoader)
    assert dl_pinned.pin_memory is True
    assert dl_pinned._dataloader.pin_memory is False

    dl_unpinned = build_dataloader(
        "native",
        dataset=dataset,
        micro_batch_size=2,
        global_batch_size=4,
        dataloader_batch_size=1,
        max_seq_len=16,
        train_steps=1,
        num_workers=0,
        dyn_bsz=True,
        dyn_bsz_runtime="main",
        dyn_bsz_buffer_size=1,
        drop_last=True,
        prefetch_factor=None,
        pin_memory=False,
        seed=0,
    )
    assert isinstance(dl_unpinned, DynamicBatchSizeDataLoader)
    assert dl_unpinned.pin_memory is False
    assert dl_unpinned._dataloader.pin_memory is False


def test_dynamic_batch_size_dataloader_pins_collated_batch_and_falls_back(monkeypatch):
    import torch

    import veomni.data.dynamic_batching as m_db

    pin_calls = []

    def _fake_pin(self):
        pin_calls.append(self.shape)
        return self

    monkeypatch.setattr(m_db, "get_device_type", lambda: "accelerator")
    monkeypatch.setattr(torch.Tensor, "pin_memory", _fake_pin)

    strategy = TextBatchingStrategy(token_micro_bsz=4, buffer_size=1)
    sample = {
        "input_ids": torch.tensor([1, 2, 3, 4]),
        "attention_mask": torch.ones(4, dtype=torch.long),
        "meta": ("keep", [torch.tensor([5, 6])]),
    }

    def _collate(items):
        return {"input_ids": torch.stack([x["input_ids"] for x in items]), "nested": items[0]["meta"]}

    dl = DynamicBatchSizeDataLoader(
        [sample],
        batching_strategy=strategy,
        collate_fn=_collate,
        num_micro_batch=1,
        length=1,
        pin_memory=True,
    )
    batch = next(iter(dl))
    assert len(batch) == 1
    assert torch.Size([1, 4]) in pin_calls
    assert torch.Size([2]) in pin_calls

    warnings = []
    monkeypatch.setattr(m_db.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))

    def _failing_pin(self):
        raise RuntimeError("pin failed")

    monkeypatch.setattr(torch.Tensor, "pin_memory", _failing_pin)
    dl2 = DynamicBatchSizeDataLoader(
        [sample, sample],
        batching_strategy=TextBatchingStrategy(token_micro_bsz=4, buffer_size=1),
        collate_fn=_collate,
        num_micro_batch=1,
        length=2,
        pin_memory=True,
    )
    it2 = iter(dl2)
    assert len(next(it2)) == 1
    assert dl2.pin_memory is False
    assert len(warnings) == 1 and "pin failed" in warnings[0]
    assert len(next(it2)) == 1
    assert len(warnings) == 1


def test_dynamic_batch_size_dataloader_state_dict_excludes_pin_memory():
    import torch

    class _StatefulList:
        def __init__(self, items):
            self._items = items
            self.loaded = None

        def __iter__(self):
            return iter(self._items)

        def state_dict(self):
            return {"pos": 0}

        def load_state_dict(self, st):
            self.loaded = st

    sample = {"input_ids": torch.tensor([1, 2, 3, 4]), "attention_mask": torch.ones(4, dtype=torch.long)}
    dl = DynamicBatchSizeDataLoader(
        _StatefulList([sample]),
        batching_strategy=TextBatchingStrategy(token_micro_bsz=4, buffer_size=1),
        num_micro_batch=1,
        length=1,
        pin_memory=True,
    )
    state = dl.state_dict()
    assert "pin_memory" not in state

    # A checkpoint containing a degraded pin_memory=False must not overwrite live pin_memory=True.
    state["pin_memory"] = False
    dl.load_state_dict(state)
    assert dl.pin_memory is True
    assert state["pin_memory"] is False


def test_background_prefetcher_sets_worker_device(monkeypatch):
    import veomni.trainer.base as m_base

    set_calls = []
    monkeypatch.setattr(m_base, "get_device_type", lambda: "accelerator")
    monkeypatch.setattr(m_base, "get_device_id", lambda: 3)
    monkeypatch.setattr(m_base, "set_device", lambda dev_id: set_calls.append(dev_id))

    prefetcher = m_base.BackgroundPrefetcher([{"x": 1}, {"x": 2}], maxsize=2)
    try:
        items = list(prefetcher)
    finally:
        prefetcher.stop()

    assert items == [{"x": 1}, {"x": 2}]
    assert set_calls == [3]


def test_background_prefetcher_propagates_set_device_error(monkeypatch):
    import veomni.trainer.base as m_base

    monkeypatch.setattr(m_base, "get_device_type", lambda: "accelerator")
    monkeypatch.setattr(m_base, "get_device_id", lambda: 2)

    def _boom(_dev_id):
        raise RuntimeError("set_device failed")

    monkeypatch.setattr(m_base, "set_device", _boom)
    prefetcher = m_base.BackgroundPrefetcher([{"x": 1}], maxsize=1)
    try:
        with pytest.raises(RuntimeError, match="set_device failed"):
            next(prefetcher)
    finally:
        prefetcher.stop()
